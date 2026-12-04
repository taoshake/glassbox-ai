# 三维结构设计参考

| 原作 | 观察到的做法 | 在 GlassBox AI 中的应用 |
| --- | --- | --- |
| [3Blue1Brown · Attention in transformers](https://www.3blue1brown.com/lessons/attention/) 与[配套动画源码](https://github.com/3b1b/videos/blob/master/_2024/transformers/attention.py) | 用具体句子固定上下文，依次框出当前讨论的词，由箭头解释哪些词影响这一次更新。 | 选中模块后保留整层轮廓，沿模型已有的边先指示输入，再指示输出。静止后仍有箭头与选中外圈。 |
| [Brendan Bycroft · LLM Visualization](https://bbycroft.net/llm) 与[项目源码](https://github.com/bbycroft/llm-viz) | 同一个模型可以整机浏览，也能靠近嵌入或注意力等步骤细看。 | 打开层盒或放大部件时平滑移动相机；用户手动拖动即可接管。按实际层、头和专家数量生成阵列。 |
| [Polo Club · Transformer Explainer](https://github.com/poloclub/transformer-explainer) | 交互图把同一次输入的模型预测和逐组件讲解放在一起。 | 在原有稠密、MoE 及训练工作台上共享一套造型。看完结构可直接进入被选中的模块与原始记录。 |

## 造型约定

打开「第 1 层」后，左侧的查询透镜、梳齿形的键和三棱镜形的值分别代表 Q、K、V。三者与多枚头部镜头相连；右侧的门控组件和乘号显示前馈合流。MoE 层在同一区域按配置排列路由器、专家盒和合并器。训练时，损失用天平表示，一阶和二阶动量通过不同的线轴纹路区分。

镜片的大小、颜色深浅、动效速度仅服务空间识别。部件名称、层和头数量、接线、专家执行状态与可打开的数值来自应用的结构模型和计算记录。窄屏保留选中的部件名称，若只有一个下游则一并标示。视觉取舍、材质入口和桌面更新方式见[美术交接](../../ART_HANDOFF.md)。

这套模型由本地 Three.js 几何、原创建模轮廓和程序生成的摄影棚反射构成，可离线运行。以上原作用作教学和构图参考，交付中的模型、纹理和部件均在本项目内生成。
