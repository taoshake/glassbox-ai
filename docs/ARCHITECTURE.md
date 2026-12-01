# GlassBox AI — 系统总体架构设计 (ARCHITECTURE.md)

## 1. 项目愿景
构建一套**大型、显微镜级、全链路透明**的 AI 底层原理交互式可视化工作室：
1. **每一层每一个向量的具体数值完全可见**（零截断，支持 WebGL2 百万格热力图 + 虚拟化全数值电子表格 + 跨层维度追踪）；
2. **模型全部参数（`state_dict`）全面可视化**（全景热力图、精确数值表、分布统计、SVD 奇异值谱、词嵌入近邻、与运算双向跳转、手术台实时修改）；
3. **每一次原子运算的变化单独可看、标量级可拆解**（输入 / 带真值 KaTeX 公式与源码行 / 输出 / 前后 Delta 差值，点击任意输出单元即可展开逐项乘积、累加瀑布、旋转时钟、Softmax 拆步等）；
4. **前向推理 + 反向传播 + AdamW 优化 + GPU 实时训练 + 机械可解释性** 全打通。

## 2. 仓库目录结构

```text
glassbox-ai/
├── AGENTS.md                        # Codex / 开发者工程铁律
├── .gitignore
├── start.bat                        # [P8] Windows 一键启动器
├── docs/
│   ├── ARCHITECTURE.md              # 本文件：全局架构与目录归属
│   ├── API_CONTRACT.md              # 前后端 REST / Binary / WS 权威契约
│   ├── PHASE_01_SPEC.md             # Phase 1 后端核心追踪引擎任务书
│   └── PHASE_02..08_SPEC.md         # 后续阶段任务书
├── reference/
│   └── minimind/                    # 独立拷贝的 MiniMind 源码与词表基准
│       ├── model_minimind.py
│       ├── tokenizer.json
│       └── tokenizer_config.json
├── backend/
│   ├── pyproject.toml
│   ├── app/
│   │   ├── main.py                  # [P1] FastAPI 入口、CORS、生命周期
│   │   ├── config.py                # [P1] 运行时配置（设备、缓存上限、路径）
│   │   ├── schemas/                 # [P1+] Pydantic 数据模型（严格对齐 API_CONTRACT）
│   │   │   ├── common.py
│   │   │   ├── model.py
│   │   │   ├── trace.py
│   │   │   ├── provenance.py
│   │   │   ├── surgery.py           # [P4]
│   │   │   ├── training.py          # [P6]
│   │   │   └── interp.py            # [P7]
│   │   ├── models/
│   │   │   ├── minimind_ref.py      # [P1] 严格对齐 reference/minimind/model_minimind.py
│   │   │   ├── minimind_presets.py  # [P1] Micro / Lab / MiniMind2-Small / MiniMind3 / MoE 预设
│   │   │   ├── tokenizer_wrap.py    # [P1] 真实 ByteLevel BPE + 逐步合并追踪
│   │   │   ├── registry.py          # [P1] 模型实例生命周期、设备切换、权重加载
│   │   │   └── hf_adapter.py        # [P8] HuggingFace 通用模型适配器
│   │   ├── tracer/
│   │   │   ├── vault.py             # [P1] TensorVault：张量存储、统计、二进制切片、坐标查询
│   │   │   ├── ops_catalog.py       # [P1] 微算子元数据目录（中文人话、LaTeX 模板、源码行号）
│   │   │   ├── minimind_tracer.py   # [P1] InstrumentedMiniMind 原子级前向追踪器
│   │   │   ├── provenance.py        # [P1] 按需标量级单格溯源计算引擎
│   │   │   ├── surgery.py           # [P4] 权重/激活手术干预与双轨 Diff 引擎
│   │   │   ├── backward_tracer.py   # [P6] 反向传播原子梯度 + AdamW 六元组追踪
│   │   │   └── interp.py            # [P7] Logit Lens / DLA / Activation Patching / 精度透镜
│   │   ├── training/                # [P6] GPU 实时训练管理器与检查点快照时间机器
│   │   └── api/
│   │       ├── health.py            # [P1]
│   │       ├── models_api.py        # [P1] 模型预设、创建、参数树、参数切片
│   │       ├── trace_api.py         # [P1] 运行追踪、Op 列表、单格溯源、Delta 对比
│   │       ├── tensor_api.py        # [P1] 二进制 Float32Array 切片、统计、行/列向量查询
│   │       ├── params_api.py        # [P4] SVD、词嵌入近邻、权重↔算子反查
│   │       ├── surgery_api.py       # [P4] 实时编辑权重/激活、双轨 Diff
│   │       ├── training_api.py      # [P6] 反向追踪、单步/持续训练、WebSocket、时间机器
│   │       └── interp_api.py        # [P7] Logit Lens / DLA / Patching / 精度对比
│   └── tests/
│       ├── test_minimind_parity.py  # [P1] 与原版 model_minimind.py 严格数值一致性测试
│       ├── test_tracer_ops.py       # [P1] 全 30+ 微算子结构、形状、统计、NaN/Inf 安全测试
│       ├── test_provenance.py       # [P1] 标量溯源公式加和验证（MatMul/RMSNorm/RoPE/Attn/SwiGLU/MoE）
│       ├── test_api_binary.py       # [P1] FastAPI REST + Binary Float32 切片端到端测试
│       └── ...                      # [P4/P6/P7/P8]
└── frontend/
    ├── package.json
    ├── tsconfig.json
    ├── vite.config.ts
    ├── index.html
    └── src/
        ├── main.tsx
        ├── App.tsx                  # [P2] 深色科研 IDE 顶栏 + 侧栏 + 工作台切换
        ├── types/api.ts             # [P2] 严格对齐 API_CONTRACT.md 的 TS 类型定义
        ├── api/client.ts            # [P2] REST + 二进制 Float32Array 流客户端 + LRU 切片缓存
        ├── store/useAppStore.ts     # [P2] Zustand 全局选中态（当前模型/Trace/Op/张量/单元格）
        ├── components/
        │   ├── webgl/
        │   │   └── MatrixHeatmapGL.tsx  # [P2] 自研 WebGL2 R32F 百万格热力图引擎
        │   ├── inspector/
        │   │   ├── VirtualTensorGrid.tsx # [P2] 虚拟化全数值电子表格
        │   │   ├── TensorStatsPanel.tsx  # [P2] 统计摘要、64 桶直方图、异常值面板
        │   │   └── TrajectoryTracker.tsx # [P3] 跨层维度演化追踪器
        │   ├── micro/               # [P3] 各类算子专属标量级微计算器 (KaTeX + 瀑布图 + 极坐标)
        │   └── common/              # [P2] KaTeX 渲染器、源码高亮器、中文术语提示
        └── workbenches/
            ├── Macro3DWorkbench.tsx     # [P5] React Flow 分层计算图 + Three.js 3D 张量城
            ├── StepperWorkbench.tsx     # [P3] 逐运算单步执行机（四联对照舞台）
            ├── TensorWorkbench.tsx      # [P2] 全维度向量与张量显微镜
            ├── ParamsWorkbench.tsx      # [P4] 模型参数解剖室 & 手术台
            ├── BackpropWorkbench.tsx    # [P6] 反向传播、AdamW 与训练时间机器
            ├── InterpWorkbench.tsx      # [P7] Logit Lens / DLA / Patching / 精度透镜
            └── ModelHubWorkbench.tsx    # [P8] 多模型管理、结构编辑器与权重中心
```

## 3. 性能与精度原则
- **计算精度**：前向/反向追踪引擎默认在 `float32` 下运行（即使在 RTX 5070 Ti GPU 上也禁用 TF32 矩阵近似 `torch.backends.cuda.matmul.allow_tf32 = False`），确保页面展示的每一项标量点积加和与实际输出在小数点后 5~6 位严格吻合。
- **张量存储**：`TensorVault` 保存 `contiguous float32 CPU numpy` 数组（单次前向追踪即使对 64M 模型也仅占 10~150 MB 内存），支持 LRU 淘汰旧 trace（默认保留最近 8 次完整 trace），参数张量直接引用模型的 `state_dict` 视图（不重复拷贝）。
- **二进制传输**：任何大于 256 个元素的张量传输均走 `/api/tensors/{tensor_id}/slice` 返回原始 `float32` 小端字节流，附加自定义响应头 `X-Tensor-Shape`, `X-Tensor-Dtype`, `X-Slice-Shape`, `X-Slice-Offsets`。
