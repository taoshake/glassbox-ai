# 第一课 · 你和 AI 会接同一个字吗？

已经进了完整工作台时，点顶栏「入门课」。第一次打开的用户从下面这道题开始。

![春生，夏长，下一字接什么](opening.png)

1. **猜一个字。** 点任一答案。看原文、小模型的首选，以及它给原文答案的概率。你猜的字只用于对比，模型看到的始终是空格前的文字。[查看结果](guess.png)
2. **比较两个逗号。** 点第 3 格和第 6 格。它们的编号相同，查到的 32 个数逐个相同。点任一色格可核对两行中对应的数。
3. **看前文如何起作用。** 在第一个逗号处，后面三个位置还不能提供信息。换到第二个逗号后，这些位置已经读到了。展开「这些份额怎么用」可看第一个注意力头怎样乘上每个位置的份额并求和。[注意力与第一层输出](attention.png)
4. **选下一个词元。** 上一屏的份额分给输入位置。这一屏的概率分给整个词表。找出最长的一条，点它验证自己的判断。图中只摘出前三名和原文答案。
5. **动手训练。** 选择一种学习方法，按提示运行 100 步，比较相同输入下「秋」的概率和查表权重。本次实测从 0.01749% 到 94.01%，每次重新训练都可能不同。[训练实拍](training.png)
6. **在完整工具中复现。** 先找词嵌入，再打开第一层、点注意力头，回到总览后找词表投影。遇到困难可点「帮我定位」。点「去核对『秋』的概率」，对照编号 3580 的实际输出。最后把输入缩短成「春生，」，自己运行一次推理。[三维练习](practice.png) · [课堂答案落点](answer.png)

## 验证与素材

2026-12-12 在本机 Chrome 走查了从猜字、点错重试、训练到核对记录和换句推理的路径。另用 [390 × 844 模拟视口](mobile.png)检查布局。训练前、后读同一个独立小模型的全词表原始概率。步骤中的比较图按同一色标绘制，计算明细取后端逐项贡献。

首屏使用内置 ImageGen 生成的[春夏插画](../../../frontend/src/assets/illustrations/season-lesson.png)。练习文字和选项由应用绘制。生成提示词如下。

Use case: illustration-story. A single extra wide panoramic image, ratio 3:1, for the opening exercise of a modern Chinese AI learning app. Original refined hand-painted editorial watercolor and gouache Chinese countryside in early summer, leading from spring to summer. It is a landscape image filling the frame edge to edge. Graceful peach-blossom branch and a few small tender leaves enter at the far upper LEFT over misty rice terraces. On the RIGHT, beautifully observed pink lotus flowers, a seedpod and big round jade lotus leaves on calm shallow water in the foreground. Far shore has a tiny white Jiangnan farmhouse with charcoal tiled roof. Two small black swallows wheel over distant layered atmospheric blue mountains. Low golden morning sunshine, a pale sky, luminous cobalt blues, aqua greens and delicate coral pink. Superbly detailed brushstrokes, ink accents, modern sophisticated illustrated storybook, joyful, clean, mature and uncluttered. The central third is still pale desaturated mist and reflective water, deliberately very quiet and light for a dark text overlay inserted later. Place all flowers, house and prominent details in the outer thirds; landscape is continuous. No people, no characters, no typography or writing, no Chinese characters, no text of any kind, no border, collage, graphic interface, decorative frame or seal.
