# 阶段十五 · 第一次打开就能跟做的入门课

首次打开时，让学习者先猜一句话的下一个词元，随后在同一段真实计算中查词向量、试注意力、读候选概率，最后亲手训练一个独立小模型并比较同一答案。每屏给出一个具体动作、可观察的变化和含义。保留随时退出、返回和进入自由探索的入口。

本阶段可修改 `frontend/src/App.tsx`、`index.css`、`components/intro/`、`components/common/seasonExperiment.ts`、相关导航入口、示例插画、`store/useAppStore.ts`、课程落点 `components/micro/VectorLesson.tsx` 及相关样式与测试。复用四季实验与现有接口，学习用模型独立于用户打开的模型。所有向量、权重、概率与计算示例读取自实际记录。演示与变更记录放在 `docs/acceptance/first-lesson/` 和 `CHANGELOG.md`。

验收初次进入、猜错与尝试、回看、训练前后、同一句话进入工作台、跳过和重新打开、异常重试、手机和电脑布局。同步 `README.md`、`desktop/使用说明.txt` 及 `docs/HANDOFF_START.txt` 中的首次进入路径，运行前端检查，刷新本机桌面应用和现有交接包。
