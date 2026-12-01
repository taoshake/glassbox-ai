# Wave 2C 规格书：宏观分层计算图 (React Flow) & 3D 张量城 (Three.js R3F) (Workbench 1)

> **并发边界声明**：本任务只允许新增/修改以下文件：
> - `frontend/src/workbenches/Macro3DWorkbench.tsx`
> - `frontend/src/components/macro/*`（新建目录与组件，可使用 `.module.css` 或 Tailwind 工具类）
> - `frontend/src/__tests__/macro3d.test.ts`
>
> **严禁修改任何其他已有文件**（尤其是 `App.tsx`, `registry.ts`, `index.css`, `useAppStore.ts`, `api/*`, `types/*`）。其他并行 Codex 正在同时开发工作台 2、4、7！

请先阅读：`AGENTS.md`、`frontend/src/types/api.ts`、`frontend/src/api/client.ts`、`frontend/src/store/useAppStore.ts`、`frontend/src/components/webgl/MatrixHeatmapGL.tsx`。

## 1. 核心设计目标（融合 Transformer Explainer 2D 清晰度 + bbycroft `llm-viz` 3D 空间感）

`Macro3DWorkbench.tsx` 顶部提供视图切换：**「2D 分层计算图 (React Flow)」** | **「3D 张量空间 (Three.js)」** | **「左右联动分屏」**，右侧始终提供选中节点的即时详情与快捷跳转按钮（「在单步执行机拆解公式」/「在张量显微镜看全数值」/「查看关联权重」）。

### A. 2D 分层可折叠计算图 (`frontend/src/components/macro/ComputeGraph2D.tsx`)
- 使用 **`@xyflow/react`**（记得在本文件内 `import '@xyflow/react/dist/style.css'`！）+ **`elkjs`**（注意使用 `elkjs/lib/elk.bundled.js` 避免浏览器/Vite Worker 打包问题！）实现自动层次布局。
- 支持 **三级缩放粒度切换**：
  1. **宏观级 (Macro)**：`Embedding → Layer 0..L 整体块 → Final Norm → LM Head → Sampling`
  2. **子模块级 (Block)**：每层展开为 `Input RMSNorm → Self-Attention → Residual + → Post RMSNorm → MLP/MoE → Residual +`（显示残差旁路跳跃连线！）
  3. **原子微算子级 (Atomic)**：展开指定层（或全部层）内全部 30+ 个真实 `OpRecord` 节点，按真实 `inputs[].tensor_id` 依赖构建有向边！
- **自定义科研风节点卡片**：展示中文名、类别色条、输出张量形状（如 `[3, 32]`）、L2 范数、耗时 `ms`、以及该步的迷你 1D 能量色条。
- 选中节点同步更新全局 `selectOp(op_id)`，高亮上下游数据流边，带 MiniMap、缩放控制、搜索定位按钮。

### B. 3D 交互式张量城 & 矩阵乘法光束 (`frontend/src/components/macro/TensorCity3D.tsx`)
- 使用 **`three` + `@react-three/fiber` + `@react-three/drei`**（含 `OrbitControls`、安全 ErrorBoundary 防止无 WebGL 环境崩溃）。
- 根据当前真实 `activeTrace` 动态生成 3D 模型空间：
  - 沿 Z/Y 轴依次排布：**词嵌入层块 → 第 `0..L-1` 层 Transformer 塔楼**（每层包含：Input RMSNorm 柱、Q/K/V 权重矩阵墙、多头注意力 `H × T × T` 立方体、O 投影板、SwiGLU Gate/Up/Down 巨板或 MoE 多专家阵列、以及贯穿全模型的发光 **残差流高速路 Residual Highway**）→ **Final Norm → LM Head 词表塔**。
  - **真实数值驱动着色**：加载当前选中层或代表性核心张量的真实 `Float32Array` 数据（通过 `fetchPlane`），使用 **`THREE.InstancedMesh`** 在单次 Draw Call 内把张量格子映射为 3D 微立方体阵列，高度/颜色实时反映真实数值正负（蓝负红正）与幅值！
  - **3D 矩阵乘法扫掠动画模式（受 bbycroft `llm-viz` 启发）**：
    - 提供「播放 3D MatMul 扫掠演示」开关，针对当前选中的矩阵乘法算子（默认 `layer0.self_attn.q_proj`），在 3D 空间正交排布输入激活矩阵 $X$、权重矩阵 $W^\top$ 与输出矩阵 $Y$，用发光光束实时扫过输入行与权重列，汇聚到输出格并实时显示当前扫过格子的真实坐标与数值！
  - **视角预设按钮**：`全景俯瞰`、`跟踪当前算子`、`聚焦注意力立方体`、`3D MatMul 特写`、`自动缓慢环绕`。
  - 点击任意 3D 模块或算子块，同步高亮并更新全局 `selectedOpId` / `selectedTensorId`！

## 2. 验收要求
1. 编写 `frontend/src/__tests__/macro3d.test.ts` 测试三级计算图构建器（Macro/Block/Atomic 节点与残差连线生成逻辑）和 3D 布局坐标计算纯函数。
2. 运行：
   - `npm --prefix frontend run typecheck`
   - `npm --prefix frontend run test -- src/__tests__/macro3d.test.ts`
   全部零报错通过！
