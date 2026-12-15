# GlassBox AI 界面与插画交接

## 视觉思路

新人先猜一次，再看到模型的选择。第一屏用深色背景把注意力放在题目、三个答案和一座四季玻璃盒上。下一页把练习放在浅色区域，保留同一条进度导航。自由探索后，宽屏使用可收起的侧栏，窄屏使用顶部导航。推理和训练有各自的主题插画。打开具体运算时收起大标题，把空间留给能操作的图。

- 深色演算背景用墨蓝，亮色模式使用纸白。输入、另一份输入和输出分别使用蓝、粉、金。颜色之外还有变量名、位置与数值，方便辨认相同词元。
- 分量按原始编号标记。位置和头按人类习惯从第 1 个算起。投影取所选分量以及接下来的两个编号，到末端后从 0 继续。旋转只展示实际配对的两个分量。
- 公式和数值取自记录。标量逐项展开采用已有后端的溯源结果，几何过渡只控制画面，不用过渡帧给出读数。视图可暂时放大短箭头，用户可取消自动放大。
- 公式文字保持正向可读。空间锚点每帧经过当前相机投影，箭头、圆弧、网格和连接路径用 Three.js 构建。所有浮标共用外层 React 组件，不为每个符号另建 React 根。
- 入门页、推理和训练的图片只表达主题。颜色、光束、玻璃片数量和曲面形状均不编码模型数据。

## 参考与使用方式

| 参考 | 在项目里的应用 |
| --- | --- |
| [3Blue1Brown 的逐步注意力讲解](https://www.3blue1brown.com/lessons/attention/) 和 [线性变换讲解](https://www.3blue1brown.com/lessons/linear-transformations/) | 用颜色联系公式和几何对象，按乘法、缩放、平移与求和拆解。空间场景和素材独立绘制。 |
| [shadcn/ui 侧栏](https://ui.shadcn.com/blocks/sidebar) 与 [分组按钮](https://ui.shadcn.com/docs/components/radix/toggle-group) | 宽屏把学习路径和五个工具分组，并提供图标模式。相机用分段按钮明确当前拖动行为。 |
| [Radix Toolbar](https://www.radix-ui.com/primitives/docs/components/toolbar) 和 [Segmented Control](https://www.radix-ui.com/themes/docs/components/segmented-control) | 拖动模式、复位、配色、放大与播放分别成组。保留中文可访问名称和键盘焦点。 |
| [Vercel 界面规范](https://vercel.com/design/guidelines) | 比较数字时使用等宽数字，保留暂停、拖动和减少动态偏好。 |
| [Impeccable 设计提示词项目](https://github.com/pbakaus/impeccable) | 按梳理信息层级、精简文字、检查窄屏以及校正最后细节分轮审视截图。 |
| [Lucide 图标库](https://lucide.dev/guide/) | 复用已有的 lucide-react，统一旋转、平移、复位、课程和导航符号。 |

这些参考没有增加运行时依赖。应用不需要联网加载图标、字体或插画。本次没有复制第三方页面的代码、插图或影片画面。

## 可继续使用的界面设计提示词

> 你在为第一次接触神经网络的中文学习者设计一台可拆开的模型。打开后先让人做一个有反馈的动作。让人一眼分辨哪一部分可以点击、哪一个数字刚刚发生变化。用透明玻璃、冷蓝轮廓和一处暖光建立视觉联系。只在封面用大图，进入学习后让真实模型和运算成为画面主体。公式和箭头使用一致的颜色与标签。每个演算阶段只解释一件事。保留真实记录、坐标、所有高级操作和手势。请分别以桌面、窄屏、鼠标、触屏和减少动态模式审视，特别检查最小屏幕上的字、同一行数字、按钮边界以及暂停后的可读性。

## 插画原始提示词

三幅 PNG 均使用内置 image_gen 生成，保留原图。入口样式和裁切由 CSS 控制。下列文本为生成时的原始提示词。

### 四季接龙

[season-cube.png](../../../frontend/src/assets/illustrations/season-cube.png)

```text
Use case: stylized-concept
Asset type: original square key artwork for an interactive Chinese math and AI course, the four seasons word game, displayed next to text and buttons. Only supply the image, no page layout, no typography.
A single levitating optical glass cube is an exquisitely detailed miniature living landscape. Three-quarter isometric view, one vertical corner towards us and a clear view of the top, very legible silhouette. The top surface is like a magical small island, with four climates that flow naturally into one another, one beautifully sculpted pale pink cherry blossom tree at the left, little blue and turquoise summer hills, a brilliant amber orange maple on the right, a small distant snowy alpine peak enclosing the scene. A luminous thin silvery stream falls over the front glass lip as a silky fine waterfall, becomes a little arc of small warm golden particles outside the cube. In the transparent lower body of the cube, delicate sheets of cobalt light and fine golden filaments linking a few bright points give the suggestion of a neural network. A few stray blossom petals and tiny amber leaves escape the top. Each detail intentional. Make it a premium surreal sculpture with depth and texture, high-end ray-traced macro, handcrafted and quietly poetic, unusual and stunning even at a small size. Beautiful glass refraction, delicate beveled edges, luminous cyan rim, restrained soft gold side light, tactile trees and frosted ceramic, deep ultramarine and apricot color grading. A refined seamless, very dark ink navy studio background #0b1428, faint blue ambient light just behind the cube and a soft reflected glow underneath it. Not outer space, no busy ornament, no surface horizon. The single compact cube is centered and fully in frame, filling 72 percent of the image width. Clean dark margins on all four sides to blend into the surrounding UI. No pedestal, no people, no letters, no numbers, no logotype, no watermark, no captions, no diagram, no HUD.
```

### 推理光路

[optical-path.png](../../../frontend/src/assets/illustrations/optical-path.png)

```text
Use case: stylized-concept. A boutique scientific illustration for a Chinese interactive AI learning app. Wide landscape macro product render. A single luminous strand of tiny amber light points and multiple fine golden curves flows from left to right through four separated transparent, thin, parallel rectangular optical glass wafers that float in midair in three-quarter axonometric view. The unbroken stream fans out into a prismatic set of sky blue, pale violet and warm gold filaments, converging back into one small brilliant amber bead on the right. Etched points, subtle facets and bright polished beveled edges with physically convincing refractions. A tactile, elegant tabletop science museum exhibit in motion. Sculptural glass, luminous cyan and sapphire edge lights, fine soft caustics, tiny details, crisp, restrained, dramatic contrast. The plates should be clearly distinguishable, with even gaps. Dark ink navy seamless studio, #091931 seamless background fades to near-black ink at all edges. Center subject framed completely, nearly horizontal composition, 2:1 wide image, composition fits a shallow wide banner, the important objects occupy the central 70 percent. No large base or pedestal, no horizon, no stars, no people, absolutely no words or characters, no number, no glyphs, no logo, no typography, no UI, no diagram or labels.
```

### 训练曲面

[training-surface.png](../../../frontend/src/assets/illustrations/training-surface.png)

```text
Use case: stylized-concept. Original wide banner artwork for a Chinese interactive science museum course on training neural networks. A highly refined mathematical sculpture, a single thin continuous valley of clear folded cobalt and cyan glass floating against a seamless nearly black navy background, with a precise elegant glowing azure wireframe grid engraved on the flowing glass sheet, giving it the shape of a draped silky undulating mountain landscape. One polished amber glass marble sits on the slope heading into the lowest point, leaving a short curved dotted gold trail of tiny light behind it. Seen obliquely from the front and above, dramatic but quiet, editorial-grade ray-traced glass and optical caustics, pale cyan and electric indigo edges, one strong small amber point of interest. Groundless, seamless deep ink navy studio, dark on all edges, very minimal. Wide 2.5:1 composition, fully framed and low in height for a shallow UI banner crop, centered. No axes, no typography or symbols, no characters or numbers, no watermark, no annotations, no particles outside the trail, no graphs or UI.
```
