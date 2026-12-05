"""Selected-file answers and permission queries within a conversation."""

import json
import hashlib
import logging
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Callable

from fastapi import HTTPException, Request
from fastapi.responses import StreamingResponse

from app.api.artifact_routes import ArtifactEditRequest
from app.api.artifacts import CompositionConflict, CompositionNoEvidence, SourceVersionChanged
from app.agent.tool_registry import ToolScope, _input_fingerprint, run_tool_task, tool_specs
from app.api.collaboration import OpenAICollaborationModel
from app.api.content import relevant_sentences
from app.api.file_access_questions import (FileAccessQuery, answer_file_access,
                                           model_permission_fallback_allowed,
                                           parse_file_access_query)
from app.api.intent import route_file_intent
from app.api.hybrid_runtime import scoped_hybrid_hits
from app.api.knowledge_schemas import AnswerResponse, Citation
from app.api.prompt_boundary import evidence_lines, is_instruction_line
from app.security.policy import ResourceAction, Subject


_OVERVIEW_QUESTION = re.compile(
    r"概括|总结|摘要|简介|介绍|主要内容|讲.{0,3}(?:什么|哪些|内容)|内容.{0,3}(?:是什么|有哪些)"
)
_BROAD_COMPARISON = re.compile(
    r"(?:比较|对比|异同|区别|差异|分别).{0,18}(?:重点|主要内容|核心内容|大意)"
    r"|(?:重点|主要内容|核心内容|大意).{0,18}(?:比较|对比|异同|区别|差异)"
    r"|(?:这|两|多).{0,8}(?:文件|文档|资料).{0,12}(?:不同|区别|异同|差异|共同点)"
)
_COMPARISON_REQUEST = re.compile(
    r"比较|对比|异同|区别|差异|不同|共同点|相同点"
    r"|(?:这|两|多).{0,8}(?:文件|文档|资料).{0,36}分别"
)
_FILE_REFERENCE = re.compile(
    r"(?:这|那|所选|选中)(?:两|几|多)?(?:份|个)?(?:文件|文档|资料)"
    r"|(?:两|几|多)(?:份|个)(?:文件|文档|资料)"
)
_QUESTION_SCAFFOLD = re.compile(
    r"分别|如何|怎么|怎样|描述|介绍|说明|比较|对比|异同|区别|差异|共同点|相同点|"
    r"有什么|哪些|什么|重点|主要内容"
)
_RAW_SOURCE_INDEX = re.compile(
    r"(?:来源|文件)?[0-3](?:[、，,和与]|列出|说明|侧重|介绍|提到)"
    r"|[（(][0-3](?:[、，,][0-3])+[）)]"
)
_OVERVIEW_SECTION = re.compile(r"^#{1,6}\s*(?:关于|概述|简介|项目介绍|摘要|背景|产品定位|核心功能|功能概览)\s*$")
logger = logging.getLogger(__name__)
_EXPLICIT_FILE_EDIT = re.compile(
    r"(?:^(?:请|帮我)?(?:修改|编辑|润色|重写|删除|删掉|精简|补充|新增|添加)"
    r".{0,30}(?:文件|文档|草稿|段|句|标题|摘要|正文))"
    r"|(?:^(?:请|帮我)?(?:把|将).{0,35}(?:文件|文档|草稿|段|句|标题|摘要|正文)"
    r".{0,35}(?:写短|写长|修改|改为|改成|精简|润色|重写|删除|删掉|补充))"
)
_EXPLICIT_NO_FILE = re.compile(r"(?:不|不要|无需).{0,5}(?:看|用|参考|依赖).{0,12}(?:文件|资料|文档)")
_PPT_REQUEST = re.compile(
    r"(?:制作|生成|创建|做|整理成|转成|转为|改成|改为|准备|产出).{0,50}(?:PPT|幻灯片|演示文稿|演示稿)"
    r"|(?:PPT|幻灯片|演示文稿|演示稿).{0,35}(?:制作|生成|创建|做|整理|改|准备|产出)",
    re.IGNORECASE,
)


def refers_to_selected_title(question: str, titles: list[str]) -> bool:
    """Recognize distinctive product names without treating common title words as proof."""
    normalized = question.casefold()
    return any(token.casefold() in normalized for title in titles
               for token in re.findall(r"[A-Za-z][A-Za-z0-9]{7,}", title))


def selected_file_evidence_query(question: str) -> str:
    """Remove reference phrasing while retaining the user's topic words."""
    topic = _QUESTION_SCAFFOLD.sub(" ", _FILE_REFERENCE.sub(" ", question))
    topic = topic.strip(" ，。？！?、\t\n")
    return topic if len(topic) >= 2 else question


def slide_source_plan(selected_files: list[tuple]) -> tuple[list[dict[str, str]], int]:
    """Give the planner bounded evidence and a page budget proportional to source material."""
    briefs = []
    safe_characters = 0
    for record, content in selected_files:
        safe_text = "\n".join(evidence_lines(content))
        safe_characters += len(safe_text)
        briefs.append({"title": record.title, "excerpt": safe_text[:700]})
    max_pages = min(10, 2 + safe_characters // 400 + max(0, len(selected_files) - 1))
    return briefs, max_pages


def compact_slide_headings(headings: list[str]) -> list[str]:
    """Keep sentence-like model headings readable while retaining their detail in slide copy."""
    result = []
    for heading in headings:
        candidate = heading
        if sum(2 if ord(char) > 127 else 1 for char in heading) > 36:
            lead = re.split(r"[，,：:；;]", heading, maxsplit=1)[0].strip()
            if 6 <= len(lead) <= 18 and lead not in result:
                candidate = lead
        result.append(candidate)
    return result


def classify_selected_intent(question: str, titles: list[str], model,
                             source_guard: Callable[[], bool] | None = None) -> str:
    """Choose whether a selected file is relevant before any source search."""
    fallback = route_file_intent(question)
    if (model is None and re.search(r"ppt|幻灯片|演示文稿", question, re.IGNORECASE)
            and re.search(r"制作|生成|创建|做一份|做个|整理成|转成|转为", question)):
        fallback = "create_ppt"
    if fallback == "general" or model is None or (source_guard is not None and not source_guard()):
        return fallback
    try:
        payload = {"question": question, "file_title": titles[0]}
        if len(titles) > 1:
            payload["selected_file_titles"] = titles[:10]
        routed = model.complete("file_intent", payload)
        intent = routed.get("intent")
    except Exception as exc:
        logger.warning("Selected file intent fallback error_type=%s", type(exc).__name__)
        return fallback
    if intent not in ("general", "answer", "edit", "create_ppt", "permission_read", "permission_download"):
        return fallback
    if intent == "create_ppt" and not _PPT_REQUEST.search(question):
        return "answer"
    if intent != "create_ppt" and fallback == "edit" and _EXPLICIT_FILE_EDIT.search(question):
        return "edit"
    if (intent == "general" and refers_to_selected_title(question, titles)
            and not _EXPLICIT_NO_FILE.search(question)):
        return "answer"
    # A model classification cannot independently authorize a write.
    return "answer" if intent == "edit" and fallback != "edit" else intent


def substantive_line(line: str) -> bool:
    return bool(line and not line.startswith(("#", "![", "[![", "<!--"))
                and "<" not in line and ">" not in line and "](http" not in line
                and not line.startswith(("http://", "https://"))
                and (len(line) >= 28 or line.endswith(("。", "！", "？"))))


def overview_evidence(content: str, *, limit: int = 7) -> list[str]:
    """Select a short, exact source span for broad selected-file questions."""
    lines = [line.strip() for line in content.splitlines()]
    heading_index = next((index for index, line in enumerate(lines)
                          if _OVERVIEW_SECTION.match(line)), None)
    candidates = lines[heading_index + 1:] if heading_index is not None else lines
    selected = []
    for line in candidates:
        if heading_index is not None and line.startswith("## ") and selected:
            break
        if not substantive_line(line):
            continue
        selected.append(line[:450])
        if len(selected) >= limit:
            break
    return selected


def safe_overview_source(content: str) -> str:
    """Keep a whole original line only when all of its pieces passed the trust filter."""
    allowed_pieces = set(evidence_lines(content))
    kept = []
    for line in content.splitlines():
        pieces = evidence_lines(line)
        if (pieces and not is_instruction_line(line)
                and all(piece in allowed_pieces for piece in pieces)):
            kept.append(line)
    return "\n".join(kept)


def validated_file_quote(candidate: object, source: str, evidence_text: str) -> str:
    """Accept only source-exact text; repair a model's concatenated evidence lines."""
    if not isinstance(candidate, str) or not candidate or is_instruction_line(candidate):
        return ""
    if len(candidate) <= 450 and candidate in source:
        return candidate
    if candidate not in evidence_text:
        return ""
    for line in candidate.splitlines():
        line = line.strip()
        if 0 < len(line) <= 450 and substantive_line(line) and line in source:
            return line
    return ""


def validated_comparison(output: object, expected_quotes: list[str]) -> str:
    """Accept synthesis only when it references every verified source in order."""
    if (not isinstance(output, dict)
            or output.get("source_indices") != list(range(len(expected_quotes)))):
        return ""
    shared = output.get("shared")
    difference = output.get("difference")
    if (not isinstance(shared, str) or not isinstance(difference, str)
            or len(shared) > 500 or len(difference) > 500
            or any("\n" in value or "\r" in value or is_instruction_line(value)
                   or _RAW_SOURCE_INDEX.search(value)
                   for value in (shared, difference))):
        return ""
    parts = []
    if shared.strip():
        parts.append("共同点：" + shared.strip())
    if difference.strip():
        parts.append("侧重点：" + difference.strip())
    return "\n".join(parts)


def comparison_fallback(sources: list[dict]) -> str:
    """Keep a comparison readable without adding claims beyond verified file answers."""
    rows = []
    for index, source in enumerate(sources, start=1):
        answer = re.sub(r"\s+", " ", source["answer"]).strip()
        snippet = answer[:160] + ("…" if len(answer) > 160 else "")
        rows.append(f"{index}.《{source['title']}》：{snippet}")
    return "各文件侧重点：\n" + "\n".join(rows)


def create_file_conversation_handlers(conversation_question, conversation_answer,
                                      preferred_answer_style, propose_artifact_edit,
                                      collaboration_runs_repository):
    ConversationQuestion = conversation_question
    ConversationAnswer = conversation_answer
    def answer_document_permission(body: ConversationQuestion, request: Request,
                                   subject: Subject, *, stream: bool,
                                   query: FileAccessQuery | None = None):
        if body.mode not in ("extract", "gpt"):
            raise HTTPException(status_code=422, detail="INVALID_ANSWER_MODE")
        if body.conversation_id and not request.app.state.conversations.owns(subject, body.conversation_id):
            raise HTTPException(status_code=404, detail="CONVERSATION_NOT_FOUND")
        query = query or parse_file_access_query(body.question)
        if query is None:
            raise HTTPException(status_code=422, detail="INVALID_PERMISSION_QUESTION")
        result = answer_file_access(query, subject, request.app.state.documents, body.source_document_id)
        if result is None:
            raise HTTPException(status_code=404, detail="DOCUMENT_NOT_FOUND")
        answer = AnswerResponse(status="file_access", paragraphs=[result.text], citations=[],
                                target_document_id=result.document_id,
                                target_document_version=result.version)

        def still_current() -> bool:
            if result.document_id is None:
                return True
            current = answer_file_access(query, subject, request.app.state.documents, result.document_id)
            return current is not None and current.version == result.version and current.text == result.text

        if not stream:
            if not still_current():
                raise HTTPException(status_code=409, detail="SOURCE_VERSION_CHANGED")
            conversation_id = request.app.state.conversations.append(
                subject, body.conversation_id, body.question, "file_access", answer.model_dump())
            if conversation_id is None:
                raise HTTPException(status_code=404, detail="CONVERSATION_NOT_FOUND")
            return ConversationAnswer(conversation_id=conversation_id, answer=answer)

        def event(kind: str, payload: dict) -> str:
            return f"data: {json.dumps({'type': kind, **payload}, ensure_ascii=False)}\n\n"

        def generate():
            yield event("meta", {"intent": "file_access", "workflow_run_id": None})
            for index in range(0, len(result.text), 24):
                if not still_current():
                    yield event("error", {"code": "SOURCE_UNAVAILABLE"})
                    return
                yield event("delta", {"text": result.text[index:index + 24]})
            if not still_current():
                yield event("error", {"code": "SOURCE_UNAVAILABLE"})
                return
            conversation_id = request.app.state.conversations.append(
                subject, body.conversation_id, body.question, "file_access", answer.model_dump())
            if conversation_id is None:
                yield event("error", {"code": "CONVERSATION_NOT_FOUND"})
                return
            yield event("done", {"conversation_id": conversation_id, "answer": answer.model_dump(),
                                 "intent": "file_access"})

        return StreamingResponse(generate(), media_type="text/event-stream", headers={
            "Cache-Control": "no-cache", "X-Accel-Buffering": "no",
        })

    def stream_selected_file(body: ConversationQuestion, request: Request, subject: Subject,
                             general_stream):
        if body.conversation_id and not request.app.state.conversations.owns(subject, body.conversation_id):
            raise HTTPException(status_code=404, detail="CONVERSATION_NOT_FOUND")
        documents = request.app.state.documents
        artifacts = request.app.state.artifacts
        selected_ids = body.selected_document_ids or ([body.source_document_id]
                                                      if body.source_document_id else [])
        selected_files = []
        if selected_ids:
            for document_id in selected_ids:
                selected = documents.text_for(subject, document_id, ResourceAction.READ)
                if selected is None:
                    raise HTTPException(status_code=404, detail="DOCUMENT_NOT_FOUND")
                selected_files.append(selected)
            record, content = selected_files[0]
            version = record.version
            title = record.title
        else:
            item = artifacts.get(subject, body.artifact_id, documents)
            if item is None or item["source_status"] != "current":
                raise HTTPException(status_code=404, detail="ARTIFACT_NOT_FOUND")
            version = item["draft_token"]
            title = item["title"]
            content = "\n".join(section.get("ai_text") or section["text"]
                                for section in item["section_drafts"])

        model = None
        if request.app.state.collaboration_enabled:
            model = request.app.state.collaboration_model or OpenAICollaborationModel()
        approval_blocked = bool(model is not None and selected_files and not all(
            documents.model_use_allowed(subject, record.document_id, record.version)
            for record, _ in selected_files))
        if approval_blocked:
            model = None
        started = time.monotonic()
        titles = [record.title for record, _ in selected_files] if selected_files else [title]
        brief = body.presentation_brief.model_dump() if body.presentation_brief else None
        intent = "create_ppt" if brief is not None else classify_selected_intent(
            body.question, titles, model,
            source_guard=lambda: all(documents.model_use_allowed(
                subject, record.document_id, record.version) for record, _ in selected_files)
                if selected_files else (
                    (current := artifacts.get(subject, body.artifact_id, documents)) is not None
                    and current["source_status"] == "current"
                    and current["draft_token"] == version))
        logger.info("Selected file intent=%s source_count=%d latency_ms=%d",
                    intent, len(titles), round((time.monotonic() - started) * 1000))

        if intent == "general":
            return general_stream()

        if approval_blocked and intent not in ("permission_read", "permission_download"):
            raise HTTPException(status_code=409, detail="MODEL_USE_APPROVAL_REQUIRED")

        if (intent in ("permission_read", "permission_download") and len(selected_ids) == 1
                and model_permission_fallback_allowed(body.question)):
            titles = re.findall(r"《([^《》]{1,120})》", body.question)
            if len(titles) <= 1:
                permission_query = FileAccessQuery(
                    ResourceAction.DOWNLOAD if intent == "permission_download" else ResourceAction.READ,
                    re.sub(r"\s+", "", titles[0]) if titles else None)
                return answer_document_permission(body, request, subject, stream=True,
                                                  query=permission_query)

        def still_current() -> bool:
            if selected_ids:
                return all((current := documents.text_for(subject, record.document_id,
                                                            ResourceAction.READ)) is not None
                           and current[0].version == record.version
                           and (model is None or documents.model_use_allowed(
                               subject, record.document_id, record.version))
                           for record, _ in selected_files)
            current = artifacts.get(subject, body.artifact_id, documents)
            return current is not None and current["source_status"] == "current" and current["draft_token"] == version

        def event(kind: str, payload: dict) -> str:
            return f"data: {json.dumps({'type': kind, **payload}, ensure_ascii=False)}\n\n"

        if intent == "create_ppt" and selected_ids:
            def ppt_events():
                yield event("meta", {"intent": "ppt_draft", "workflow_run_id": None})
                yield event("progress", {"stage": "planning"})
                if model is None or not still_current():
                    yield event("error", {"code": "SOURCE_UNAVAILABLE" if model is not None else "COLLABORATION_NOT_CONFIGURED"})
                    return
                scope = ToolScope(tuple(selected_ids))
                request_id = body.task_request_id or "chat-ppt-" + hashlib.sha256(json.dumps({
                    "owner": subject.user_id, "conversation": body.conversation_id,
                    "question": body.question, "sources": selected_ids,
                    "versions": [record.version for record, _ in selected_files],
                    "presentation_brief": brief,
                }, ensure_ascii=False, sort_keys=True).encode()).hexdigest()[:48]
                source_briefs, source_max_pages = slide_source_plan(selected_files)
                try:
                    existing = artifacts.composed_for(
                        subject, documents, question=body.question,
                        request_id="tool:" + request_id,
                        input_hash=_input_fingerprint(body.question, scope, None, brief))
                    if existing is not None:
                        choice = {"tool": "create_artifact_draft", "arguments": {
                            "kind": "pptx", "title": existing["title"], "goal": existing["goal"],
                            "headings": existing["outline"], "theme": existing["theme"]}}
                    else:
                        max_pages = min(source_max_pages, brief["page_count"]) if brief and brief["page_count"] else source_max_pages
                        if not any(brief["excerpt"].strip() for brief in source_briefs):
                            yield event("error", {"code": "NO_SLIDE_EVIDENCE"})
                            return
                        candidate_headings = artifacts.suggest_slide_outline(
                            subject, documents, selected_ids, 10) or []
                        candidate_headings = [heading for heading in candidate_headings
                                              if not is_instruction_line(heading)]
                        if not still_current():
                            yield event("error", {"code": "SOURCE_UNAVAILABLE"})
                            return
                        choice = model.complete("tool_router", {
                            "question": body.question,
                            "presentation_brief": brief,
                            "sources": source_briefs,
                            "max_pages": max_pages,
                            "selected_file_titles": [record.title for record, _ in selected_files],
                            "suggested_headings": candidate_headings,
                            "allowed_tools": [spec for spec in tool_specs(scope)
                                              if spec["name"] == "create_artifact_draft"],
                        })
                except CompositionConflict:
                    yield event("error", {"code": "REQUEST_ID_CONFLICT"})
                    return
                except (CompositionNoEvidence, SourceVersionChanged):
                    yield event("error", {"code": "SOURCE_UNAVAILABLE"})
                    return
                except Exception:
                    yield event("error", {"code": "MODEL_UNAVAILABLE"})
                    return
                if (not isinstance(choice, dict) or choice.get("tool") != "create_artifact_draft"
                        or not isinstance(choice.get("arguments"), dict)
                        or choice["arguments"].get("kind") != "pptx"
                        or not isinstance(choice["arguments"].get("headings"), list)
                        or not all(isinstance(heading, str)
                                   for heading in choice["arguments"]["headings"])
                        or any(is_instruction_line(heading)
                               for heading in choice["arguments"]["headings"])):
                    yield event("error", {"code": "INVALID_SLIDE_PLAN"})
                    return
                if existing is None:
                    choice["arguments"]["headings"] = compact_slide_headings(
                        choice["arguments"]["headings"][:max_pages])
                    if brief:
                        choice["arguments"]["theme"] = brief["theme"]
                        choice["arguments"]["goal"] = (
                            f"用途：{brief['purpose']}；受众：{brief['audience']}；重点：{brief['focus']}")[:500]
                if not still_current():
                    yield event("error", {"code": "SOURCE_UNAVAILABLE"})
                    return
                yield event("progress", {"stage": "generating"})
                result = run_tool_task(
                    body.question, scope, subject, documents, artifacts,
                    collaboration_runs_repository(), model, request_id,
                    photo_provider=request.app.state.slide_photo_provider,
                    selection=choice, fingerprint_selection=False,
                    fingerprint_context=brief)
                for _ in range(75):
                    if result["status"] != "in_progress":
                        break
                    time.sleep(2)
                    result = run_tool_task(
                        body.question, scope, subject, documents, artifacts,
                        collaboration_runs_repository(), model, request_id,
                        photo_provider=request.app.state.slide_photo_provider,
                        selection=choice, fingerprint_selection=False,
                        fingerprint_context=brief)
                artifact_id = result["data"].get("artifact_id")
                item = artifacts.get(subject, artifact_id, documents) if artifact_id else None
                if item is None or item["source_status"] != "current" or not still_current():
                    yield event("error", {"code": result["error_code"] or "SLIDE_DRAFT_FAILED"})
                    return
                text = ("PPT 初稿已生成，请逐页核对内容、引用和配图后导出。" if result["status"] == "completed"
                        else "PPT 提纲已保存，部分 AI 生成步骤尚未完成；可打开草稿继续生成。")
                if brief and brief["page_count"] and brief["page_count"] > source_max_pages:
                    text += f" 你希望生成 {brief['page_count']} 页，所选资料仅支持约 {source_max_pages} 页，已按证据量缩减。"
                elif existing is None and len(item["outline"]) == max_pages and max_pages < 10:
                    text += f" 本次按所选资料的信息量生成 {max_pages} 页。"
                answer = AnswerResponse(
                    status="ppt_draft", paragraphs=[text], citations=[],
                    target_document_id=selected_ids[0] if len(selected_ids) == 1 else None,
                    target_document_version=version if len(selected_ids) == 1 else None,
                    target_documents=[{"id": record.document_id, "version": record.version}
                                      for record, _ in selected_files] if len(selected_ids) > 1 else [],
                    created_artifact_id=item["id"], created_artifact_token=item["draft_token"],
                    created_artifact_title=item["title"],
                )
                conversation_id = request.app.state.conversations.append(
                    subject, body.conversation_id, body.question, "ppt_draft", answer.model_dump(), None)
                if conversation_id is None:
                    yield event("error", {"code": "CONVERSATION_NOT_FOUND"})
                    return
                yield event("delta", {"text": text})
                yield event("done", {"conversation_id": conversation_id,
                                     "answer": answer.model_dump(), "intent": "ppt_draft"})

            return StreamingResponse(ppt_events(), media_type="text/event-stream", headers={
                "Cache-Control": "no-cache", "X-Accel-Buffering": "no",
            })

        if intent == "edit":
            if selected_ids and len(selected_ids) != 1:
                raise HTTPException(status_code=422, detail="EDIT_REQUIRES_SINGLE_FILE")
            if not still_current():
                raise HTTPException(status_code=409, detail="SOURCE_VERSION_CHANGED")
            edited = propose_artifact_edit(ArtifactEditRequest(
                artifact_id=body.artifact_id, source_document_id=selected_ids[0] if selected_ids else None,
                instruction=body.question, conversation_id=body.conversation_id), request, subject)
            answer = AnswerResponse(status="edit_proposed", paragraphs=["请核对修改内容后确认。"],
                                    citations=[], edit=edited["proposal"],
                                    target_document_id=selected_ids[0] if selected_ids else None,
                                    target_document_version=version if selected_ids else None,
                                    target_artifact_id=body.artifact_id,
                                    target_artifact_token=version if body.artifact_id else None)

            def edit_events():
                yield event("meta", {"intent": "edit", "workflow_run_id": None})
                yield event("done", {"conversation_id": edited["conversation_id"],
                                     "answer": answer.model_dump(), "intent": "edit"})

            return StreamingResponse(edit_events(), media_type="text/event-stream", headers={
                "Cache-Control": "no-cache", "X-Accel-Buffering": "no",
            })

        def answer_events():
            yield event("meta", {"intent": "file_answer", "workflow_run_id": None})
            yield event("progress", {"stage": "retrieving"})
            answer_started = time.monotonic()
            overview = bool(_OVERVIEW_QUESTION.search(body.question) or
                            (len(selected_ids) > 1 and _BROAD_COMPARISON.search(body.question)))
            evidence_query = selected_file_evidence_query(body.question)
            hybrid_by_document: dict[str, list[tuple[str, str]]] = {}
            client = request.app.state.hybrid_client
            if selected_ids and client is not None:
                for hit in scoped_hybrid_hits(documents, subject, evidence_query, selected_ids, client):
                    hybrid_by_document.setdefault(hit.document.document_id, []).append((hit.text, hit.location))
            retrieval_ms = round((time.monotonic() - answer_started) * 1000)

            sources = selected_files if selected_ids else [(None, content)]
            source_question = body.question if len(sources) == 1 else (
                "请根据提供的当前文件片段，概括这份文件的主要内容或重点，"
                "用于回答用户对多份文件各自重点的比较。只描述当前文件，"
                "不要推测其他文件。" if overview else
                f"用户原问题：{body.question}\n请只回答当前这份文件与原问题相关的部分，"
                "用于和其他已选文件并列展示；不要假装看过其他文件。")
            style = preferred_answer_style(request, subject) if model is not None else None
            prepared = []
            for source_record, source_content in sources:
                safe_content = "\n".join(evidence_lines(source_content))
                raw_hybrid = (hybrid_by_document.get(source_record.document_id, [])
                              if source_record else [])
                hybrid_evidence = [(line, place) for text, place in raw_hybrid
                                   for line in evidence_lines(text) if substantive_line(line.strip())]
                lexical_evidence = [line for line in relevant_sentences(
                    evidence_query, safe_content, limit=8,
                    minimum_matches=1 if model is not None else None)
                    if substantive_line(line)]
                candidates = ((overview_evidence(safe_overview_source(source_content))
                               + lexical_evidence[:3] + [text for text, _ in hybrid_evidence])
                              if overview else lexical_evidence[:4]
                              + [text for text, _ in hybrid_evidence][:3])
                evidence = list(dict.fromkeys(candidates))[:7]
                source_title = source_record.title if source_record else title
                payload = {"question": source_question, "title": source_title,
                           "text": "\n".join(evidence)[:6000]} if evidence else None
                if payload is not None and style:
                    payload["presentation_style"] = style
                prepared.append((source_record, source_content, safe_content,
                                 hybrid_evidence, evidence, payload))

            def complete_file(source_record, payload: dict | None) -> dict | None:
                if payload is None or model is None or not still_current():
                    return None
                if (source_record is not None and not documents.model_use_allowed(
                        subject, source_record.document_id, source_record.version)):
                    return None
                try:
                    output = model.complete("file_answer", payload)
                    return output if isinstance(output, dict) else None
                except Exception as exc:
                    logger.warning("Selected file answer failed error_type=%s", type(exc).__name__)
                    return None

            payloads = [item[5] for item in prepared]
            yield event("progress", {"stage": "answering"})
            model_started = time.monotonic()
            outputs = [None] * len(payloads)
            active_payloads = [(index, payload) for index, payload in enumerate(payloads)
                               if model is not None and payload is not None]
            if len(active_payloads) > 1:
                # Completion events may arrive out of order; answers keep selected-file order.
                with ThreadPoolExecutor(max_workers=min(3, len(active_payloads))) as executor:
                    pending = {executor.submit(complete_file, prepared[index][0], payload): index
                               for index, payload in active_payloads}
                    for completed, future in enumerate(as_completed(pending), start=1):
                        outputs[pending[future]] = future.result()
                        yield event("progress", {"stage": "answering", "completed": completed,
                                                 "total": len(active_payloads)})
            elif active_payloads:
                index, payload = active_payloads[0]
                outputs[index] = complete_file(prepared[index][0], payload)
                yield event("progress", {"stage": "answering", "completed": 1, "total": 1})
            model_ms = round((time.monotonic() - model_started) * 1000)

            paragraphs = []
            citations = []
            comparison_sources = []
            for (source_record, source_content, safe_content, hybrid_evidence,
                 evidence, payload), output in zip(prepared, outputs):
                source_title = source_record.title if source_record else title
                if not evidence:
                    if len(sources) > 1 and source_record is not None:
                        paragraphs.append(f"《{source_title}》：未找到足够依据。")
                    continue
                quote = ""
                answer_text = ""
                model_declined = False
                if output is not None and payload is not None:
                    candidate = output.get("quote")
                    proposed = output.get("answer")
                    model_declined = candidate == "" and proposed == ""
                    checked_quote = validated_file_quote(candidate, source_content, payload["text"])
                    if (checked_quote and isinstance(proposed, str)
                            and 0 < len(proposed.strip()) <= 1200
                            and not is_instruction_line(proposed)):
                        quote, answer_text = checked_quote, proposed.strip()
                if not quote and model is not None:
                    # A model refusal is authoritative; an invalid model response may
                    # only fall back to a direct lexical match, never a weak vector hit.
                    evidence = ([] if model_declined else [line for line in relevant_sentences(
                        evidence_query, safe_content, limit=8) if substantive_line(line)][:3])
                    if not evidence:
                        if len(sources) > 1 and source_record is not None:
                            paragraphs.append(f"《{source_title}》：未找到足够依据。")
                        continue
                if not quote:
                    quote = evidence[0][:450]
                    answer_text = "\n".join(evidence[:3])
                paragraphs.append(f"《{source_title}》：{answer_text}" if len(sources) > 1 else answer_text)
                if source_record is not None:
                    location = next((place for text, place in hybrid_evidence if quote in text),
                                    source_record.location)
                    citations.append(Citation(document_id=source_record.document_id,
                                              title=source_title, version=source_record.version,
                                              location=location, excerpt=quote))
                    comparison_sources.append({"title": source_title,
                                               "answer": answer_text, "quote": quote})
            comparison_started = time.monotonic()
            if (model is not None and _COMPARISON_REQUEST.search(body.question)
                    and 2 <= len(sources) <= 4
                    and len(comparison_sources) == len(sources) and still_current()):
                yield event("progress", {"stage": "comparing"})
                comparison = ""
                try:
                    if not still_current():
                        yield event("error", {"code": "SOURCE_UNAVAILABLE"})
                        return
                    synthesis = model.complete("file_compare", {
                        "question": body.question, "sources": comparison_sources})
                    comparison = validated_comparison(
                        synthesis, [item["quote"] for item in comparison_sources])
                except Exception as exc:
                    logger.warning("Selected file comparison failed error_type=%s",
                                   type(exc).__name__)
                paragraphs.insert(0, "对比结论：\n" +
                                  (comparison or comparison_fallback(comparison_sources)))
            comparison_ms = round((time.monotonic() - comparison_started) * 1000)
            if not paragraphs:
                paragraphs = ["所选文件中没有找到足够依据回答这个问题。"]
            answer = AnswerResponse(status="answered" if citations or (not selected_ids and len(paragraphs) > 0 and paragraphs[0] != "所选文件中没有找到足够依据回答这个问题。") else "no_evidence", paragraphs=paragraphs,
                                    citations=citations, target_artifact_id=body.artifact_id,
                                    target_artifact_token=version if body.artifact_id else None,
                                    target_document_id=selected_ids[0] if len(selected_ids) == 1 else None,
                                    target_document_version=version if len(selected_ids) == 1 else None,
                                    target_documents=[{"id": record.document_id, "version": record.version}
                                                      for record, _ in selected_files] if len(selected_ids) > 1 else [])
            logger.info("Selected file answer source_count=%d status=%s citations=%d "
                        "retrieval_ms=%d model_ms=%d comparison_ms=%d total_ms=%d",
                        len(sources), answer.status, len(citations), retrieval_ms, model_ms,
                        comparison_ms, round((time.monotonic() - answer_started) * 1000))

            text = "\n\n".join(paragraphs)
            for index in range(0, len(text), 24):
                if not still_current():
                    yield event("error", {"code": "SOURCE_UNAVAILABLE"})
                    return
                yield event("delta", {"text": text[index:index + 24]})
            if not still_current():
                yield event("error", {"code": "SOURCE_UNAVAILABLE"})
                return
            conversation_id = request.app.state.conversations.append(
                subject, body.conversation_id, body.question, "file_answer", answer.model_dump(), None)
            if conversation_id is None:
                yield event("error", {"code": "CONVERSATION_NOT_FOUND"})
                return
            yield event("done", {"conversation_id": conversation_id, "answer": answer.model_dump(),
                                 "intent": "file_answer"})

        return StreamingResponse(answer_events(), media_type="text/event-stream", headers={
            "Cache-Control": "no-cache", "X-Accel-Buffering": "no",
        })

    return answer_document_permission, stream_selected_file
