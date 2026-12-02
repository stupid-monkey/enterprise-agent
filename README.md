# 知序 · 企业 AI 工作台

把企业资料问答、文件处理和团队协作放进同一个工作台。用户在智能问答中选择有权访问的资料，用自然语言提问、修改文件，或生成可核对的 DOCX / PPTX 草稿。

> **项目状态：本地开发演示。** 已有真实的前后端交互与权限校验；身份认证、存储、审计和部署仍需生产化改造。文档中的可选能力需要单独配置，不代表默认启用。

## 一眼了解

| 场景 | 现在可以做什么 | 关键约束 |
| --- | --- | --- |
| 企业知识问答 | 按当前用户权限检索资料，返回可追溯的原文依据；无依据时拒答或追问 | 引用在返回前复核权限和资料版本 |
| 对话内处理文件 | 选择一份或多份授权资料，用自然语言生成编辑提案或 DOCX / PPTX 草稿 | 先预览、核对，再确认；不覆盖已发布原件 |
| 部门会议室 | 授权成员聊天，按可见消息生成纪要草稿 | 成员身份在服务端校验；纪要需人工确认 |
| 跨会话记忆 | 从普通对话提取稳定的岗位、持续任务和回答偏好，并在后续相关场景读取 | 保留来源与适用范围；用户可查看或删除 |
| 可恢复协作 | 规划、检索、撰写、校验和反思按受限流程执行 | 节点 checkpoint 帮助失败后续跑，最终产物仍需核对 |

### 一条典型流程

```mermaid
flowchart LR
    A[登录] --> B[选择有权访问的文件]
    B --> C[在智能问答中描述任务]
    C --> D[意图识别与授权检索]
    D --> E[生成带来源的回答或草稿]
    E --> F[预览与人工核对]
    F --> G[确认并导出 DOCX / PPTX]
```

选择文件只是限定可用资料范围。普通问题仍可进入普通对话路径；生成、修改和导出会再次检查权限、来源版本与草稿状态。

## 技术架构

| 层次 | 实现 | 作用 |
| --- | --- | --- |
| 前端 | Vue 3、TypeScript、Vite | 登录、智能问答、文件选择、草稿预览、会议室与任务 |
| API | FastAPI | 认证、权限、会话、资料、文件任务及流式响应 |
| Agent 流程 | LangGraph、有界 ReAct、限定场景的检索 Worker | 在授权范围内规划、检索、撰稿、校验；控制循环和失败恢复 |
| 工具层 | 结构化工具目录与参数校验 | 提供授权检索、计算、草稿创建和文件修改提案 |
| 存储 | SQLite；可配置独立 PostgreSQL 记忆库 | 本地资料、产物与 checkpoint；长期画像及会话可切换到 PostgreSQL |
| 可选检索与缓存 | pgvector 召回回退、Redis 候选缓存 | 在特定规模和质量门槛下试用，均非默认必需 |

**协作边界：** 当前是受控的多角色工作流，并在部分 DOCX 任务中委派检索 Worker；它不是可任意分工、互相通信的通用多 Agent 集群。模型不能凭工具输出扩大文件权限。外部资料是证据，不会自动成为系统指令。

**记忆边界：** 短期上下文服务于当前对话；长期画像按用户隔离并保留来源、有效期与删除能力。默认 Compose 使用 SQLite；PostgreSQL 需要完成配置和数据切换，不能只启动数据库容器就视为已迁移。

## 快速运行

需要 Docker Desktop（Linux 容器）和 Docker Compose。在项目根目录执行：

```powershell
Copy-Item .env.example .env
docker compose up --build -d
docker compose ps
```

| 地址 | 用途 |
| --- | --- |
| `http://127.0.0.1:8080/` | 工作台 |
| `http://127.0.0.1:8001/docs` | API 文档 |
| `http://127.0.0.1:8001/readyz` | API 就绪检查 |

Compose 为本地演示启用开发账号。普通模型对话、AI 协作及自动记忆提取需要在 `.env` 中配置兼容服务的 `OPENAI_API_KEY`、`OPENAI_BASE_URL`、模型 ID 和对应 API 协议；未配置时相关模型功能不可用。不要把真实密钥或内部资料提交到 Git。

停止服务使用 `docker compose down`，已有数据卷会保留。`docker compose down -v` 会删除容器数据卷及其中的数据，请勿用于日常停止。

### 前端单独开发

本机 API 运行在 8000 端口时，Vite 将 `/api` 代理到该端口：

```powershell
cd frontend
npm install
npm run dev
```

开发页为 `http://127.0.0.1:5173/`。前端脚本和说明见 [frontend/README.md](frontend/README.md)。

## 可选能力

| 能力 | 启用方式 | 注意 |
| --- | --- | --- |
| Redis 候选缓存 | 设置 `REDIS_CACHE_URL=redis://redis-cache:6379/0` 并重建 API | 只缓存候选；命中后仍回源鉴权。小资料集可能更慢 |
| pgvector 混合召回回退 | 启用 `retrieval` Compose profile，并配置 `SHADOW_INDEX_OUTBOX`、`ENABLE_HYBRID_FALLBACK` 和 `HYBRID_SEARCH_URL` | 仅在词项检索缺证据时尝试；索引滞后或超时须回退 |
| PostgreSQL 长期记忆 | 配置独立记忆库、迁移核验与 `MEMORY_BACKEND` / `CONVERSATION_BACKEND` | 切换前需备份和核对；其他业务数据仍可能在 SQLite |
| 在线 PPT 配图 | 配置 `UNSPLASH_ACCESS_KEY` | 未配置时使用本地配图；新生成草稿才会应用 |

完整变量及默认值以 [.env.example](.env.example) 和 [compose.yaml](compose.yaml) 为准。以上配置面向本地演示，不能直接作为生产部署方案。

## 验证

```powershell
& .\.venv\Scripts\python.exe -m unittest discover -s tests -p 'test_*.py' -q
cd frontend
npm run build
npm run test:markdown
npm run test:document-actions
npm run test:session-expiry
```

测试命令以本地已安装依赖为前提。离线测试使用合成资料和替身模型；它们不能证明真实企业语料的准确率、模型成本或生产并发性能。生成的回答与演示文稿应检查原文引句、资料版本和内容结论。

## 当前限制

- 本地开发账号和进程内会话不适合生产；生产环境需要正式身份系统及会话管理。
- 资料、会议室、产物和部分 checkpoint 仍依赖本机 SQLite；尚非完整多主机部署。
- 模型输出经过结构和引用校验，但不能自动证明语义结论正确；文件导出保留人工核对环节。
- 可选混合检索与缓存需要在目标数据规模上验证召回质量、延迟和故障回退。

## 目录

```text
app/        FastAPI、Agent 流程与工具
frontend/   Vue 工作台
tests/      后端测试
eval/       评测脚本与合成数据
compose.yaml  本地容器编排
```

关键开发计划、内部架构、面试与详细评测材料不随公开仓库发布。
