# GlassBox AI — 大模型底层原理全数值·逐运算·参数级显微镜

一个偏大型、工程化的大模型底层原理交互式解剖与可视化实验室，基于 **PyTorch CUDA + FastAPI 二进制流 + React / TypeScript / WebGL2 / Three.js / React Flow** 构建。

## 核心能力
- **每一层每一个向量的精确数值 100% 可见**：WebGL2 百万格 `R32F` 浮点热力图 + 虚拟化全数值电子表格 + 跨层维度追踪。
- **模型全部参数（`state_dict`）全面可视化**：参数树、权重热力图、SVD 奇异值谱、词嵌入近邻检索、权重↔运算双向跳转、手术台实时改值与双轨 Diff。
- **每一次原子运算的变化单独可见**：把前向传播拆解为每层 30+ 个原子微算子，输入 / 真值公式 + 源码 / 输出 / Delta 四联对照，点击任意单元格打开标量级点积瀑布、RMSNorm、RoPE 极坐标时钟、Softmax 与 SwiGLU 显微镜。
- **反向传播、AdamW 与机械可解释性**：反向单步倒放、AdamW 六元组更新拆解、RTX 5070 Ti GPU 实时训练时间机器、Logit Lens、直接 Logit 归因（DLA）、因果激活修补与多精度误差对比。

## 架构文档
- [系统总体架构](docs/ARCHITECTURE.md)
- [前后端接口与二进制协议契约](docs/API_CONTRACT.md)
- [Phase 1 规格书](docs/PHASE_01_SPEC.md)
