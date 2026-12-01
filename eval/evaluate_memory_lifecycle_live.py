"""One synthetic model check of profile utilization; never uses product memory."""

import json
import os
import time
from pathlib import Path

from app.api.general_chat import OpenAIGeneralResponder
from app.llm.client import create_llm_client


QUESTION = "请解释 Agent 中观察和行动如何循环。"
PREFERENCE = "以后解释 Agent 原理时，回答以‘讲解：’开头，只讲原理，不提供代码示例。"


def main() -> None:
    model = os.getenv("GENERAL_OPENAI_MODEL", os.getenv("OPENAI_MODEL", "gpt-6-sol"))
    responder = OpenAIGeneralResponder(
        create_llm_client(timeout=45.0, max_retries=0), model,
        os.getenv("GENERAL_API_STYLE", "responses"))
    results = []
    for name, profile in (("without_memory", {}),
                          ("with_memory", {"answer_preference": PREFERENCE})):
        started = time.monotonic()
        try:
            answer = "".join(responder.stream(QUESTION, [], profile)).strip()
            results.append({"case": name, "status": "ok", "answer": answer,
                            "starts_with_requested_prefix": answer.startswith("讲解："),
                            "has_code_fence": "```" in answer,
                            "elapsed_ms": round((time.monotonic() - started) * 1000)})
        except Exception as error:
            results.append({"case": name, "status": "error",
                            "error_type": type(error).__name__,
                            "elapsed_ms": round((time.monotonic() - started) * 1000)})
    output = Path("eval/memory_lifecycle_live_2026_11_27.json")
    output.write_text(json.dumps({"model": model, "question": QUESTION,
                                  "preference": PREFERENCE, "results": results},
                                 ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(output), "results": [
        {key: value for key, value in result.items() if key != "answer"}
        for result in results]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
