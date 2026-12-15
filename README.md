# GlassBox AI — 大模型底层原理「全数值·逐运算·参数级」可视化显微镜

输入一句话，看一个小语言模型怎样把词变成向量、用注意力查找上下文，再给下一个词打分。你可以点开三维模型中的一层，选中一个注意力头，核对某个输出值的每一项贡献。训练视图沿同一台模型展示损失、反向梯度与参数更新。所有读数来自本机的 PyTorch 计算。

![从四季接龙入门，猜模型会如何续写](docs/acceptance/spatial-math/cover.png)

## 在三维空间里拆开一个公式

[看操作录屏](docs/acceptance/spatial-math/preview.webm) · [看各步截图和实测读数](docs/acceptance/spatial-math/README.md)

1. 从「推理过程」运行「我爱数学」，打开第 2 层，选注意力头 3。点部件上的公式或画布上方的「3D 公式」。
2. 查询选「爱」，来源选「数学」。在「点积打分」看一对数字怎么相乘，在「分配权重」观察未来位置变为 −∞，最后在「加权求和」看这支箭头缩到原点。
3. 换来源为「我」，拖动演算进度，看箭头乘上权重，再首尾相接。点「在模型中定位」找到运算所在部件，或点「在原运算中查看」核对相同坐标。

**移动视角**　默认左键旋转、右键或中键平移、滚轮缩放。点「平移」后可用左键或单指平移，按住 Shift 可临时切换左键用途。双指同向移动可平移，捏合可缩放。点圆形箭头复位。

![注意力的实际权重如何作用于值向量](docs/acceptance/spatial-math/weighted.png)

## 从源码启动（Windows）

准备好 Git、64 位 Python 3.12 和 Node.js 24（含 npm）。以下命令在 PowerShell 执行，使用 CPU 即可完成首次推理。模型按固定随机种子在本地初始化，示例所用的分词器已随仓库提供。

```powershell
git clone https://github.com/taoshake/glassbox-ai.git
cd glassbox-ai
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r backend/requirements.txt
npm.cmd --prefix frontend ci
.\start.bat
```

启动器会打开后端和前端窗口，然后在浏览器进入 `http://127.0.0.1:5173`。下次使用可直接双击 `start.bat`。如需使用支持 CUDA 12.8 的 NVIDIA 显卡，可在新虚拟环境按[开发环境说明](docs/ART_HANDOFF.md#前后端联调与重新出包)安装 GPU 版依赖。

**第一次试用**　从「入门课」开始。猜一猜「春生，夏长，」后面接什么，再点句子里的两个逗号，比较它们能读到的前文。亲手训练一个课堂专用的小模型后，在真实的 3D 模型里找出词嵌入、注意力头和词表投影，最后去工作台核对原文答案的概率。[入门课实拍](docs/acceptance/first-lesson/README.md)

**跟一个数走两层**　在「推理过程」运行「我爱数学」，点「第 1 层」→「代入数字」。选「第 3 个 · 数学」，分量编号填 7，也就是向量里的第 8 个数。看注意力和前馈各加了多少，再切到「第 2 层」。第一层的输出去哪了？勾选「完整数值」，和第二层的输入核对。点「公式」可以把两次加法与符号一一对应。[两层实测与操作截图](docs/acceptance/teaching-review/README.md)

**自由探索**　打开「第 1 层」，点「注意力头 3」→「逐格数值回放」→「注意力七步」，核对它怎样把其他位置的信息加权求和。宽屏左侧可以收起导航，窄屏在顶部切换页面。随时点「入门课」回来。

构建 Windows 桌面程序请看[桌面说明](desktop/README.md)；修改插画、三维部件和教学界面请看[美术与二次开发交接](docs/ART_HANDOFF.md)。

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
# 后端测试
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

## 开源许可

GlassBox AI 的原创代码、文档和项目插画采用 Apache License 2.0，允许在遵守许可证和署名要求的前提下使用、修改、再分发及商用。MiniMind 参考代码与分词器、WebView2 SDK 等第三方组件保留各自的许可证。[项目许可证](LICENSE) · [第三方来源与声明](NOTICE)
