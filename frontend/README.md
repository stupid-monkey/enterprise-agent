# 知序前端

Vue 3、TypeScript 和 Vite 构建的企业 AI 工作台。实际页面通过 FastAPI 提供登录、权限、资料、会话、会议室与 DOCX / PPTX 草稿能力；“查看产品演示”使用独立的前端演示数据，不代表已登录，也不能访问受保护接口。

## 本地启动

先在项目根目录启动 API，默认地址为 `http://127.0.0.1:8000`。再运行：

```powershell
cd frontend
npm install
npm run dev
```

打开 `http://127.0.0.1:5173/`。Vite 把 `/api` 请求代理到本地 API；如使用 Docker Compose 的整套服务，直接访问 `http://127.0.0.1:8080/`。

## 页面与交互

| 页面 | 主要能力 |
| --- | --- |
| 智能问答 | 流式对话、选择授权资料、文件编辑提案、DOCX / PPTX 草稿入口 |
| 知识库 | 资料查看、上传与审核；可见操作取决于服务端权限 |
| 部门会议室 | 成员聊天与会议纪要草稿 |
| 我的任务 | 恢复、核对、确认和导出待处理草稿 |

会话、文件与权限均以服务端返回为准。前端筛选与按钮隐藏只是界面表现，不能代替 API 鉴权。

## 检查命令

```powershell
npm run build
npm run test:markdown
npm run test:document-actions
npm run test:session-expiry
```

`build` 包含 TypeScript 类型检查与 Vite 构建。仓库当前没有单独的 `lint` 脚本；上面列出的三个脚本覆盖回答 Markdown、文档操作及会话过期的前端回归检查。

项目全貌、Docker 启动方式和功能边界见 [根 README](../README.md)。
