# GlassBox AI — 大模型底层原理「全数值·逐运算·参数级」可视化显微镜

一个偏大型、工程化的大模型底层原理交互式可视化与解剖工作室，基于 **PyTorch CUDA 12.8 (RTX 5070 Ti) + FastAPI 二进制流 + React 19 / TypeScript / WebGL2 `R32F` / Three.js R3F / React Flow / ECharts / KaTeX** 构建。

## 快速启动（Windows 一键启动）

**发行版**：完整解压交接 ZIP，双击 `GlassBoxAI/GlassBoxAI.exe`。包内附带生产界面、后端和私有 Python/PyTorch，默认使用本机窗口。系统条件见 [桌面说明](desktop/README.md)。

**美术接手**：从 [美术与二次开发交接](docs/ART_HANDOFF.md) 开始。文档包含设计理由、场景/材质文件地图、插画提示词位置和仅更新桌面界面的操作步骤。

**源码开发模式**：配置 Python 与前端依赖后，使用下方启动器。

直接双击根目录的 **`start.bat`**，脚本会自动：
1. 启动 FastAPI 后端计算与追踪引擎（`http://127.0.0.1:8000`）；
2. 启动 Vite 前端可视化工作台（`http://127.0.0.1:5173`）；
3. 待 `/api/health` 与代理就绪后自动在默认浏览器中打开。

## 七大核心工作台

| 编号 | 工作台 | 核心能力 |
| :---: | :--- | :--- |
| **01** | **宏观计算图 & 3D 张量城** | React Flow + ELK 三级可折叠计算图（宏观 / 子模块 / 原子微算子）+ Three.js `InstancedMesh` 3D 张量空间、残差流高速路与 **3D 矩阵乘法光束扫掠** |
| **02** | **逐运算单步执行机** | 完整原子微操作时间轴（每层 30+ 步），四联对照舞台（输入 / KaTeX 公式+源码行+权重 / 输出 / Delta 差值透镜），点击任意输出格展开 **7 类标量级微算子显微镜**（MatMul 瀑布、RMSNorm 5 步、RoPE 极坐标时钟、Softmax、Elementwise、Lookup、MoE）与跨层维度演化轨迹 |
| **03** | **全维度张量显微镜** | 自研 **WebGL2 `R32F` 百万格热力图**（60FPS 缩放平移、多色带、`-∞/NaN` 专色、深度放大直接叠加精确浮点数）+ 双向虚拟滚动全数值电子表格 + 64 桶统计直方图与任意两张量 `B − A` Diff |
| **04** | **模型参数解剖室 & 手术台** | 完整 `state_dict` 参数树、权重矩阵 WebGL2 全景、**SVD 奇异值谱与有效秩**、词嵌入余弦近邻检索、参数↔算子双向跳转，以及**非破坏性手术台**（改任意单格权重/激活或消融任意注意力头/层/专家，GPU 实时双轨 Diff） |
| **05** | **训练整机与反传实验室** | 在可剖开的三维模型中观察前向预测、损失、梯度回传与 AdamW 更新；选中模块后读取同一步的前向值、梯度与参数更新。另提供二维教学和持续训练检查点。 |
| **06** | **机械可解释性与精度透镜** | **Logit Lens** 逐层词表解码矩阵、**直接 Logit 归因（DLA）** 精确可加瀑布、Clean vs Corrupted **因果激活修补**热力图、以及 **FP32 vs FP16 / BF16 / INT8** 逐层精度误差对比 |
| **07** | **模型与权重中心** | 6 档内置 MiniMind 预设（`minimind-micro` 到 `minimind-3-moe 198M`）、自定义结构编辑器与本地 `.pth/.safetensors` 权重加载 |

## 开发与测试命令

```powershell
# 后端全量测试（CPU + CUDA，82 项）
.venv\Scripts\python.exe -m pytest backend/tests -v

# 前端类型检查、单元测试与生产构建
npm --prefix frontend run typecheck
npm --prefix frontend run test
npm --prefix frontend run build
```

## 文档索引
- [系统总体架构](docs/ARCHITECTURE.md)
- [前后端 REST / 二进制协议契约](docs/API_CONTRACT.md)
- [工程规范](AGENTS.md)
