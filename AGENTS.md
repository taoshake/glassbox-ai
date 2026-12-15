# GlassBox AI — Agent & Contributor Engineering Guide

> 本仓库为 **GlassBox AI**（大模型底层原理全数值·逐运算·参数级可视化系统）。所有实现者（含 Codex）在改动代码前必须遵守以下工程规范。

## 1. 运行环境与工具路径
- **项目根目录**：`c:\Users\tsk1\Desktop\ai项目\glassbox-ai`
- **Python 虚拟环境**：`.venv\Scripts\python.exe`（Python 3.12 + PyTorch CUDA 12.8+，RTX 5070 Ti 12GB）
- **后端测试命令**：`.venv\Scripts\python.exe -m pytest backend/tests -v`
- **前端目录**：`frontend/`（Node v24 + npm + TypeScript + Vite + React + WebGL2 + Three.js）
- **前端检查命令**：
  - `npm --prefix frontend run typecheck`
  - `npm --prefix frontend run test`
  - `npm --prefix frontend run build`

## 2. 核心设计铁律
1. **100% 真实数值，严禁伪造/近似**：所有前端展示的向量、矩阵、标量、梯度、权重更新均必须来自真实 PyTorch 计算张量（默认 `float32` 保证数值审查精度，精度对比模式另行运行 `fp16/bf16/int8`）。
2. **严格遵守契约**：所有 REST JSON、二进制 `Float32Array` 协议、WebSocket 消息、算子命名规范以 [docs/API_CONTRACT.md](docs/API_CONTRACT.md) 为唯一权威标准；如确需扩展字段，只能向后兼容追加，不能破坏已有字段。
3. **文件归属隔离**：每个阶段只修改当前 `docs/PHASE_XX_SPEC.md` 明确授权的目录/文件，不得擅自重构其他阶段已验收的模块。
4. **数值安全（JSON 兼容）**：含 `-inf` / `+inf` / `NaN` 的张量（例如因果掩码后的注意力分数）：
   - 二进制切片端点直接传输原始 IEEE 754 float32 字节（前端 `Float32Array` 原生支持 `-Infinity`）；
   - JSON 统计与溯源响应绝不能出现非法 JSON `Infinity`/`NaN`——须按契约转换（有限值参与 `min/max/mean/std/hist`，单独报告 `neg_inf_count`/`pos_inf_count`/`nan_count`，单值表示为字符串 `"-Infinity"` 或 `null` + `special` 标记）。
5. **中文教学友好**：用户可见文本、算子说明、错误提示均为**简体中文**，专业术语首次或卡片标题附英文（如 `注意力打分 (QKᵀ MatMul)`）。代码标识符与日志使用清晰英文。
6. **最小可验收交付**：每个阶段完成前必须自跑全部对应测试与语法/类型检查，确保零报错、零未通过用例。
7. **多 AI 协同变更记录（强制）**：本项目由多个 AI 交替协作修改，所有 AI 必须遵守：
   - **动手前**：先阅读 [CHANGELOG.md](CHANGELOG.md) 最新 2–3 条记录，确认前后端最新状态与接口变动；
   - **改完后**：在 [CHANGELOG.md](CHANGELOG.md) 的「变更历史」最顶部按模板倒序追加本次改动说明（包含时间、执行 AI、改动目的、前后端变更、关键文件、验证结果与交接提示）；
   - **契约与服务同步**：若改动了后端 REST/WS 字段或行为，必须同步更新 [docs/API_CONTRACT.md](docs/API_CONTRACT.md)，并在变更记录中注明本地 `:8000` 后端是否已重启生效。

## 3. 每轮完成后自动同步 GitHub

维护者已要求在本项目的授权工作区执行以下收尾流程。每轮完成后由执行该轮的 AI 主动完成同步，无需等待再次提醒。用户明确要求暂缓、仅保留本地或指定其他分支时，按该轮要求执行。其他贡献者的工作区和复刻仓库不受此授权约束。

1. 完成对应检查并更新变更记录。核对工作区、暂存区和待推送提交，只提交本轮完成的改动。保留无关修改及其他人尚未完成的工作。排除凭据、私有数据、模型权重、依赖缓存和本地发行包。
2. 确认 `origin` 指向 `taoshake/glassbox-ai`，沿用当前工作分支。用清晰的提交信息创建 Git 提交，随后执行 `git push origin HEAD:refs/heads/<当前分支>`。当前主分支是 `master`。不强制推送、不改写远端历史。
3. 用 `git ls-remote origin refs/heads/<当前分支>` 核对远端提交与 `git rev-parse HEAD`。交付时报告分支和 GitHub 提交链接。无新改动时无需创建空提交。
4. 遇到网络或认证失败，先用已有授权安全重试。若仍受阻或分支出现冲突，保留本地提交，明确说明哪些内容尚未同步及原因。

## 4. 权威文档索引
- 多 AI 协同变更记录（每次改动必读必写）：[CHANGELOG.md](CHANGELOG.md)
- 总架构设计：[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)
- 前后端接口与二进制协议契约：[docs/API_CONTRACT.md](docs/API_CONTRACT.md)
- MiniMind 基准参考实现：[reference/minimind/model_minimind.py](reference/minimind/model_minimind.py)
- 分阶段任务书：`docs/PHASE_01_SPEC.md` ~ `docs/PHASE_08_SPEC.md`
