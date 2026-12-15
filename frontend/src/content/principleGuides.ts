import type { StructurePart, StructureStage } from '../components/macro/structureTypes';
import type { TrainPhase } from '../components/backprop/trainingStructure';

export interface Equation {
  latex: string;
  reading: string;
}
export interface PrincipleGuide {
  badge: string;
  summary: string;
  analogy: string;
  why: string;
  watch: string;
  equations: Equation[];
}
export interface SectionGuide {
  title: string;
  badge: string;
  lead: string;
  points: { label: string; text: string }[];
}
const tex = String.raw;
const eq = (latex:string,reading:string): Equation => ({latex,reading});

export const INFERENCE_OVERVIEW_GUIDE: PrincipleGuide = {
  badge: '预测下一个词元',
  summary: '先把文字切成小块，叫作词元。每一层都更新每个位置的一排数字，最后用末尾那一排预测接下来的一块。',
  analogy: '同一个逗号，接在「春生」和「夏长」后面，能读到的前文不同。初始查表结果相同，经过各层后的数字可以不同。',
  why: '模型一次给出下一个词元的分布。把选中的词元接回句尾再重复这个过程，就能一步步续写。',
  watch: '打开第一层，点蓝色镜头看注意力，再沿箭头找到右侧的加号。下方播放条可以逐步走，也能直接拖到指定步骤。',
  equations: [
    eq(tex`H_0=E[\mathrm{ids}]`,'E 是词嵌入表。按词元编号逐行取数，得到第一层的输入。'),
    eq(tex`H_\ell=B_\ell(H_{\ell-1})`,'B 表示一整个模型层。上一层输出的每一行都会进入下一层。'),
    eq(tex`L=\mathrm{RMSNorm}(H_N)W_{\rm lm}^{\top}`,'N 是层数。把最后一层输出归一化，再与词表中各行权重做点积，得到分数 L。'),
  ],
};

const norm = [
    eq(tex`r=1/\sqrt{\frac{1}{D}\sum_{j=0}^{D-1}x_j^2+\varepsilon}`,'x 是一个位置的向量，D 是这一行的长度。平方后取平均，加上防止除零的小量 ε，开方后取倒数。'),
  eq(tex`y_d=\gamma_d\,x_d r`,'同一行都乘以 r，再分别乘上可学习的缩放量 γ。d 指这一行里的一个分量。'),
];

export function layerGuide(layerIndex:number, moe:boolean): PrincipleGuide {
  const level = layerIndex + 1;
  const input = 'H_{'+(level-1)+'}';
  const branch = moe ? 'MoE' : 'FFN';
  return {
    badge: '第 '+level+' 层 · 两次相加',
    summary: (level===1 ? '这一层从词嵌入开始。' : '这一层接收第 '+(level-1)+' 层的输出。') +
      '先汇集前文信息，再'+(moe?'由选中的专家分别加工并合并。':'单独加工每个位置的向量。')+'每次都把新算出的量加回原来的向量。',
    analogy: '选同一个词元、同一个分量，比较进层、第一次相加后和出层的三个数。前后两次加上的量可以一正一负。',
    why: '注意力处理位置之间的关系，前馈部分处理一个位置内部的各个分量。两条残差连接让原来的表示也有直接通路。',
    watch: '看两个加号。第一条旁路从层输入出发，第二条从第一个加号出发。点加号就能单独检查那次相加。',
    equations: [
      eq(tex`R=`+input+tex`+\mathrm{Attn}(N_1(`+input+'))','第一步。N₁ 是注意力前的归一化。把多头注意力的输出加回输入，得到中间向量 R。'),
      eq('H_{'+level+'}=R+\\mathrm{'+branch+'}(N_2(R))','第二步。N₂ 是前馈前的归一化。把'+(moe?'专家加权合并的向量':'前馈网络算出的更新')+'加回 R，得到第 '+level+' 层的输出。'),
    ],
  };
}

const parts: Record<string,PrincipleGuide> = {
  embedding: {
    badge:'词嵌入 · Embedding',
    summary:'词元编号告诉模型去表中找哪一行。取出的那排数字，就是这个词元的起始向量。',
    analogy:'两个位置的逗号如果编号相同，取到的是同一行。此时还没有把前文混进来。',
    why:'编号只用来定位。向量中的每个数都能参加后面的乘法和加法，训练也可以调整表里的数。',
    watch:'打开向量，切换句中的词元。先对比编号，再点高亮行看每个分量。',
    equations:[eq(tex`H_0[t,d]=E[i_t,d]`,'t 是句中位置，iₜ 是这里的词元编号。读表 E 的对应行、第 d 个分量。')],
  },
  input: {
    badge:'层输入',
    summary:'同一份层输入走两条路。一条进入注意力计算，另一条直接送到第一次相加的位置。',
    analogy:'沿弧线走到第一个加号，送到这里的那份输入没有经过归一化。',
    why:'新算出的结果只需给出一个更新量。前一层的输出会直接参与这次相加。',
    watch:'先找到层输入，再沿虚线找到注意力残差相加。检查加号左侧输入是否和层输入相同。',
    equations:[eq(tex`X=N_1(H),\quad H'=H+Y`,'H 是本层输入。归一化后的 X 用来计算注意力更新 Y，旁路保留 H。')],
  },
  inputNorm: {
    badge:'输入归一化 · RMSNorm',
    summary:'逐行估计数字的整体大小，先调整尺度，再把结果同时交给查询、键和值三个分支。',
    analogy:'把某一行的数字都放大一倍，均方根也会随之变大，除过之后整体尺度就比较接近。',
    why:'先平方，正数和负数就不会互相抵消。每一行独立计算，别的词元不会改变这一行的分母。',
    watch:'用步骤目录依次看平方、平均、开方取倒数、乘回原数、逐维缩放。注意哪两步每行只剩一个数。',
    equations:norm,
  },
  query: {
    badge:'查询 · Query',
    summary:'当前词元的向量乘上查询权重，得到一组用于比较的数字。每个查询头都用自己的那一段。',
    analogy:'看打分矩阵的一行。换一个查询位置，就换了整行用来和各列比较的向量。',
    why:'同一份输入可以分别用于寻找线索和提供线索。查询与键使用不同的投影权重。',
    watch:'在本模块的运算中切换查询投影、头内归一化和查询旋转。观察形状和数值分别在哪里改变。',
    equations:[
      eq(tex`Q=XW_Q^\top`,'X 是归一化后的层输入。W 的每一行与 X 的一行做点积，得到一个查询分量。'),
      eq(tex`Q''=\mathrm{RoPE}(\mathrm{RMSNorm}(Q))`,'投影结果分头后，在每个头内归一化，再按位置旋转。'),
    ],
  },
  key: {
    badge:'键 · Key',
    summary:'每个位置生成一把键。查询和这把键做点积，得到这个位置的匹配分数。',
    analogy:'固定一个查询，沿打分矩阵横着读。每一列换了一把键，比较用的查询保持不变。',
    why:'多个查询头可以共用一组键和值。这样只需要生成较少的键值向量。',
    watch:'先看键投影和键旋转，再看分组复制。比较复制前后的头数和同组内的读数。',
    equations:[
      eq(tex`K=XW_K^\top`,'X 与查询分支的输入相同，键使用自己的权重 Wₖ。'),
      eq(tex`K''=\mathrm{RoPE}(\mathrm{RMSNorm}(K))`,'按键头分别归一化，再用键所在位置的角度旋转。'),
    ],
  },
  value: {
    badge:'值 · Value',
    summary:'这个分支生成各位置可以提供的内容。注意力权重决定每个位置的内容乘上多大的系数。',
    analogy:'算一个输出分量时，沿 V 的同一列向下读，每个词元提供一个数。',
    why:'匹配分数用查询和键计算。单独的值投影让模型能用另一组权重决定传递哪些内容。',
    watch:'在注意力头的加权求和步骤，观察同一行的权重如何分别乘上各列的值。',
    equations:[eq(tex`V=XW_V^\top`,'V 的每行对应一个来源位置。值向量跳过位置旋转，直接用于加权求和。')],
  },
  position: {
    badge:'旋转位置编码 · RoPE',
    summary:'把查询和键的分量两两配对。每对使用自己的频率，转过的角度取决于词元位置。',
    analogy:'第一处位置的索引是 0，角度也是 0。沿着同一对分量往后看，角度随位置改变。',
    why:'当查询和键用同一套频率旋转时，它们的点积会随相对距离变化。',
    watch:'打开逐格数值回放，切换词元位置，对比同一对分量旋转前后的方向。',
    equations:[
      eq(tex`C=a\cos(t\omega),\quad S=a\sin(t\omega)`,'t 从 0 开始，ω 是这一对的频率，a 是所用频率表的缩放因子。'),
      eq(tex`(u',v')=(uC-vS,\ vC+uS)`,'u 和 v 分别取自向量前半段和后半段的对应位置。'),
    ],
  },
  head: {
    badge:'注意力头 · Attention',
    summary:'查询与键算匹配分数，遮住未来位置，再把分数变成份额。这个头用这些份额汇集信息。',
    analogy:'固定「爱」所在的行。它能看见「我」和自己，后面的「数学」被遮住，分到的份额为零。',
    why:'不同的头使用不同的查询，可以得到不同的份额分布。哪些位置权重大，要看本次实际计算。',
    watch:'切换同组注意力头，比较同一位置的权重。它们能共享键和值，但各自的查询仍可不同。',
    equations:[
      eq(tex`S'_{ij}=Q_i K_j^\top/\sqrt{D_h}`,'i 是查询位置，j 是被比较的位置。每一对都做点积，再除以头宽的平方根。'),
      eq(tex`P_i=\mathrm{softmax}(M_i)`,'M 保留当前位置和之前的缩放分数，未来位置改成负无穷。每行的权重合计约为 1。'),
      eq(tex`O_{id}=\sum_{j\le i} P_{ij} V_{jd}`,'用同一行权重乘值向量的第 d 列，再把乘积相加。'),
    ],
  },
  attentionOutput: {
    badge:'多头输出投影',
    summary:'先把各头在同一位置的结果首尾拼接，再做一次投影，把它们组合成和层输入一样宽的更新。',
    analogy:'拼接只改变分量的排列。投影时，一行权重可以同时读取来自多个头的数。',
    why:'只有宽度对齐，注意力更新才能与原来的向量逐项相加。',
    watch:'先选拼接各头，再选注意力输出投影。对照输入输出的轴名，看哪一步开始做乘加。',
    equations:[eq(tex`Z=[O_1|\cdots|O_h]`,'每个 O 是一个头的输出，在同一个词元位置拼成一行。'),
      eq(tex`Y=ZW_O^\top`,'W 的每一行决定如何组合各头，Y 将送到第一个加号。')],
  },
  'after-attention': {
    badge:'第一次残差相加',
    summary:'注意力带回的更新和原来的层输入按相同坐标相加，结果流向前馈分支。',
    analogy:'新加上的数可以为负。此时即使叫作相加，这个分量的值也会变小。',
    why:'保留直接的输入通路，让注意力分支可以在已有表示上增减信息。',
    watch:'选同一个词元和分量，对照层输入、注意力更新和本次输出。',
    equations:[eq(tex`H'=H+Y`,'H 是层输入，Y 已经过多头输出投影，H′ 是第一次相加的结果。')],
  },
  postNorm: {
    badge:'前馈前归一化 · RMSNorm',
    summary:'第一次相加后，再对每个位置独立归一化，为前馈网络准备输入。',
    analogy:'同一个词元在两个归一化节点上的分母可能不同，因为中间已经加上了注意力更新。',
    why:'第二次归一化用自己的缩放权重。前馈旁路仍然保留第一次相加的结果。',
    watch:'比较两次归一化的平方均值。注意第二条残差弧线从第一个加号出发。',
    equations:norm,
  },
  gate: {
    badge:'门控激活 · SiLU',
    summary:'每个通道先算出门控分数，再把分数乘以自己的开度。得到的系数会调节旁边的上投影。',
    analogy:'开度在 0 和 1 之间，但它还要乘回原分数。因此最后的门控系数可以为负，也可以大于 1。',
    why:'通过这个乘法，前馈分支能根据当前词元动态改变各个通道的贡献。',
    watch:'固定同一个通道，依次切换门控投影、Sigmoid 和 SiLU，比较三个输出。',
    equations:[eq(tex`G=XW_g^\top,\quad s=\frac{1}{1+e^{-G}}`,'X 是前馈前归一化的结果。G 是分数，s 是逐项计算的开度。'),
      eq(tex`A=G\odot s`,'⊙ 表示相同位置的数字相乘，A 是激活结果。')],
  },
  up: {
    badge:'上投影 · Up',
    summary:'把前馈输入投影到中间通道，生成要交给门控分支调节的特征。',
    analogy:'从上投影和门控的同一列各取一个数。它们来自同一个词元，使用的权重不同。',
    why:'两条分支的中间通道一一对应，才能逐项相乘。',
    watch:'观察输出矩阵的列数，再切到门控激活。两边的列数应当相同。',
    equations:[eq(tex`U=XW_u^\top`,'Wᵤ 每行产生一个中间分量。输入 X 与门控投影相同。')],
  },
  mix: {
    badge:'逐项门控 · SwiGLU',
    summary:'将门控激活与上投影中位置相同的数字相乘，每个通道得到一个结果。',
    analogy:'如果一个门控系数接近 0，即使同一位置的上投影分量较大，乘积也会被缩小。',
    why:'本次相乘只组合相同通道。不同通道之间的信息将在下投影中混合。',
    watch:'点一个输出值，核对同一位置两个输入的乘积。',
    equations:[eq(tex`Z=A\odot U`,'A 是 SiLU 的输出，U 是上投影。每个格子只用这两张表的对应格。')],
  },
  down: {
    badge:'下投影 · Down',
    summary:'把门控后的各通道组合回原来的向量宽度，得到前馈更新。',
    analogy:'点输出的一个分量，看中间通道各自乘上权重后，如何共同组成这一个数。',
    why:'下一次相加需要两侧形状匹配，下投影把通道数调回层输入的宽度。',
    watch:'比较门控乘积和下投影的列数，检查下投影与层输入的宽度是否一致。',
    equations:[eq(tex`F=ZW_d^\top`,'Z 是门控乘积，W 的每一行产生前馈更新 F 的一个分量。')],
  },
  router: {
    badge:'专家路由 · MoE',
    summary:'给每个词元分别计算各专家的分数，转成概率，再选出排在前面的几个专家。',
    analogy:'同一句话里，两个词元可能被分给不同的专家。一个词元也可以同时交给多个专家。',
    why:'只在被选中的分支上运行前馈计算。是否把入选权重重新归一化，取决于模型配置。',
    watch:'切换「专家编号」和「入选权重」。同一个位置、同一个入选序号对应同一位专家。',
    equations:[eq(tex`p=\mathrm{softmax}(XW_R^\top)`,'一个词元得到一行概率 p，每列对应一个专家。'),
      eq(tex`I=\mathrm{TopKIndices}(p,K)`,'I 保存入选编号。K 是每个词元选几位专家，合并使用本次记录的权重。')],
  },
  expert: {
    badge:'专家前馈网络',
    summary:'每位专家都有自己的前馈权重，只处理路由器分配给它的词元。',
    analogy:'专家里的第一行可能对应原句中间的词元。先看行号映射，再去比较两个专家的输出。',
    why:'不同专家可以学到不同的变换。具体分工需要在多条输入上验证。',
    watch:'先检查本句是否调用了该专家。有记录时，可核对专家内行号与原句位置。',
    equations:[eq(tex`A_e=\mathrm{SiLU}(X_e W_{g,e}^\top)`,'Xₑ 只含分给专家 e 的行，Aₑ 是该专家的门控激活。'),
      eq(tex`F_e=(A_e\odot X_e W_{u,e}^\top)W_{d,e}^\top`,'先把门控和上投影的结果逐项相乘，再用下投影组合回原宽度。')],
  },
  combine: {
    badge:'合并专家输出',
    summary:'把各专家的结果按原句位置放回去。同一位置收到多份结果时，先乘各自的权重，再相加。',
    analogy:'一个词元被两位专家处理，就在同一列取两个数，分别乘上对应的路由权重。',
    why:'路由按词元分配、专家按批计算。合并要恢复原句顺序，才能接到残差相加。',
    watch:'在输出矩阵中选一行，检查该词元入选的专家和逐项贡献。',
    equations:[eq(tex`F_t=\sum_{e\in I_t}w_{te}F_e(X_t)`,'Iₜ 是位置 t 选中的专家集合。每位专家的输出乘以实际入选权重 w，再求和。')],
  },
  'after-ffn': {
    badge:'第二次残差相加',
    summary:'前馈更新加到第一次相加的结果上，得到这一层最终交出的向量。',
    analogy:'固定同一格，从层输入开始加两次，就能追踪它走完一层的变化。',
    why:'前馈分支直接在注意力处理后的表示上追加更新，下一层可以继续使用这个结果。',
    watch:'查看层输出。若还有下一层，切换到它的层输入，比较相同词元、相同分量。',
    equations:[eq(tex`H''=H'+F`,'H′ 是第一次相加的结果，F 是前馈更新，H″ 是本层输出。')],
  },
  finalNorm: {
    badge:'最终归一化 · RMSNorm',
    summary:'最后一层算完后，按词元再调整一次尺度。这个结果直接用于词表打分。',
    analogy:'取最后一行比较前后数值。这里仍然保留一整排数字，还没有为候选词元打分。',
    why:'最后一次归一化对进入输出投影的尺度进行调整，并使用独立的逐维缩放权重。',
    watch:'对比这一步和下一步的列数。前者是向量宽度，后者是词表大小。',
    equations:norm,
  },
  vocabulary: {
    badge:'词表投影 · LM Head',
    summary:'把归一化后的向量和词表权重的每一行分别做点积。每个候选词元得到一个原始分数。',
    analogy:'固定句尾位置，换一个候选。输入向量相同，参与乘法的权重行变了。',
    why:'分数可以为负，也可以大于 1。要知道某个候选的概率，还需要和同一行里的其他分数比较。',
    watch:'先选句尾的词元，再选一个候选列。点输出数字，看哪些乘积抬高或压低了这个分数。',
    equations:[eq(tex`L_{tv}=\sum_d H_{td} W_{vd}`,'H 是最终归一化后的向量，v 是词表编号，沿分量 d 把乘积加起来。')],
  },
  sampling: {
    badge:'选择下一个词元',
    summary:'读取最后一个位置的分数。先看原始概率，再按本次设置处理分数，最后选出一个词元。',
    analogy:'随机抽取时，概率最高的词元有更大机会被选中。贪心选择时，直接取最高分。',
    why:'温度、重复惩罚和候选筛选都可能改变最后的分布。比较训练效果时，要固定同一个词和同一种概率。',
    watch:'切换原始候选概率和最终采样概率。检查同一词元的数值，并确认哪些筛选在本次运行中生效。',
    equations:[eq(tex`p_v=\frac{\exp L_v}{\sum_j\exp L_j}`,'在同一位置，把每个候选的指数值除以总和。用原始分数得到原始概率，用处理后的分数得到最终概率。')],
  },
};

const chain = [
  eq(tex`g_x=J_f(x)^\top g_y`,'从 y=f(x) 的输出梯度 gᵧ 出发。J 记录每个输出对各输入的导数，转置后乘回去得到输入梯度。'),
  eq(tex`g_H=g_R+J_f(H)^\top g_R`,'若 R=H+f(H)，原路和计算分支各传回一份梯度，在 H 处相加。'),
];
const update = [
  eq(tex`\hat m_t=\frac{m_t}{1-\beta_1^t},\quad\hat v_t=\frac{v_t}{1-\beta_2^t}`,'m 和 v 分别追踪梯度和梯度平方，帽子表示已用步号 t 做过偏差校正。'),
  eq(tex`W'=(1-\eta\lambda)W-\eta\frac{\hat m_t}{\sqrt{\hat v_t}+\varepsilon}`,'η 是学习率，λ 是权重衰减率。先对旧权重做衰减，再减去按梯度大小调节的更新量。'),
];
export const TRAINING_PHASE_GUIDES: Record<TrainPhase,PrincipleGuide> = {
  forward:{
    badge:'前向预测',
    summary:'每个位置用自己和前面的词元，预测原文中紧跟着它的那一个。一次前向计算可以同时做出多次预测。',
    analogy:'「我 / 爱 / 数学」产生两道题。看到「我」的目标是「爱」，看到「我爱」的目标是「数学」。',
    why:'因果掩码限制了可见范围。即使一次输入多个位置，前面的位置也读不到未来的答案。',
    watch:'选择不同的预测位置，同时看已读到的文字、正确词元和它分到的概率。',
    equations:[eq(tex`L_t=H_tW_{\rm lm}^\top`,'Hₜ 是最终归一化后的向量。它给每个候选产生一个原始分数。'),
      eq(tex`p_t=\mathrm{softmax}(L_t)`,'在位置 t 的全部候选之间分配概率，训练时对照原文的下一个词元。')],
  },
  loss:{
    badge:'预测损失',
    summary:'只取各位置给正确词元的概率。概率越小，这个位置的损失越大。再对所有有效位置取平均。',
    analogy:'即使两次都把正确答案排在第二，给它的概率也可能不同。损失能把这种差异记录下来。',
    why:'损失提供了可求导的训练目标。只看最后选了哪个词，会丢掉概率变化的细节。',
    watch:'点击各位置的损失条，对比正确词元的概率和损失。最后看是否另有专家路由的辅助项。',
    equations:[eq(tex`\ell_t=-\ln p_t(y_t)`,'yₜ 是原文中的下一个词元，pₜ(yₜ) 是它在该位置的概率。'),
      eq(tex`L=\frac{1}{N}\sum_t\ell_t+L_{\rm aux}`,'N 是有效预测位置数。把逐位置损失取平均，再加上适用的辅助损失。')],
  },
  backward:{
    badge:'梯度回传',
    summary:'沿计算关系反向求导，得到损失对各个输入和权重的梯度。梯度描述当前位置附近的变化趋势。',
    analogy:'保持其他数不变，若某个权重的梯度为正，稍微增大这个权重，损失通常会随之增大。',
    why:'一条中间结果可能被多处使用。反向传播要把这些路径传回的影响都算进去，再交给优化器。',
    watch:'从损失往回看。点同一个模块，比较输出端和输入端的梯度，再看参数梯度。',
    equations:chain,
  },
  update:{
    badge:'权重更新 · AdamW',
    summary:'优化器先拿到裁剪后的梯度，再结合一阶和二阶统计量，分别计算每个参数这次要改多少。',
    analogy:'固定一个权重格子，对照旧值、衰减项和梯度更新项，检查它们合起来是否得到新值。',
    why:'梯度给出局部变化趋势。实际改变量还取决于学习率、动量、权重衰减和稳定常数。',
    watch:'在一步实验中，动量从零开始，指定步号影响偏差校正。要看历史如何累积，请用连续训练。',
    equations:update,
  },
};

const training: Record<string,PrincipleGuide> = {
  scores:{
    badge:'训练分数 · Logits',
    summary:'每个预测位置都有一整行词表分数。训练会使用这整行来计算正确词元的概率。',
    analogy:'行号决定读到了哪里，列号决定现在检查哪个候选。同一个候选在不同位置的分数可能不同。',
    why:'单独一个分数无法决定概率，还要看这一行里其他候选的分数。',
    watch:'选择一个位置，先找该行的正确词元，再换一行观察它的分数。',
    equations:TRAINING_PHASE_GUIDES.forward.equations,
  },
  targets:{
    badge:'原文中的正确答案',
    summary:'把原文向前错开一格，就得到每个位置要预测的词元编号。',
    analogy:'在「我 / 爱 / 数学」里，输入两格是「我 / 爱」，对应的答案是「爱 / 数学」。',
    why:'最后一个词元后面没有更多原文，这个样本无法为它提供下一词元的答案。',
    watch:'切换位置，检查当前输入末尾的词元与原文中紧接着它的词元。',
    equations:[eq(tex`y_t=i_{t+1},\qquad N=T-1`,'i 是原文的编号序列。对本次长度为 T 的单句，能组成 N 对输入与答案。')],
  },
  nll:{
    badge:'逐位置损失 · NLL',
    summary:'取正确答案的概率，求自然对数再加负号。越接近 1，损失越接近 0。',
    analogy:'概率每缩小相同的倍数，损失就增加相同的量。这就是用对数计量的效果。',
    why:'这个量同时反映正确答案排得怎样，以及模型究竟给了它多少概率。',
    watch:'找两个位置，对比正确答案的概率。概率较低的那个位置，损失条应更高。',
    equations:[TRAINING_PHASE_GUIDES.loss.equations[0]],
  },
  aux:{
    badge:'路由辅助损失 · MoE',
    summary:'训练时可以加入额外一项，鼓励路由器把计算分散到不同专家。总损失会包含这一项。',
    analogy:'同时看一个专家实际被选了多少次、路由器平均给它多少概率，这两个量并不相同。',
    why:'当大量位置持续集中到少数专家时，其他专家得到的训练机会就会减少。',
    watch:'检查模型是否启用专家以及辅助系数。稠密模型的辅助项为零。',
    equations:[eq(tex`L_\ell=\alpha E\sum_e f_e\bar p_e`,'这一层有 E 个专家，α 是辅助系数。fₑ 是每个位置平均选中专家 e 的次数，平均概率用全部路由分数计算。'),
      eq(tex`L_{\rm aux}=\sum_\ell L_\ell`,'把各层的辅助项加起来。关闭辅助项时，这部分为零。')],
  },
  total:{
    ...TRAINING_PHASE_GUIDES.loss,
    badge:'总损失',
    summary:'把平均预测损失和各层的专家辅助损失相加。总损失是本次梯度回传的起点。',
  },
  seed:{
    badge:'反向起点',
    summary:'先问总损失本身增加一点会怎样。它对自己的导数为 1，反向传播从这个数开始。',
    analogy:'总损失由两项相加。只把其中一项提高一点，总损失也提高同样多。',
    why:'有了起始梯度，才能沿着每一步的导数把影响传回输入和参数。',
    watch:'先看损失端的单个数，再看词表分数端按位置和候选排列的梯度。',
    equations:[eq(tex`\frac{\partial L}{\partial L}=1,\quad \frac{\partial L}{\partial L_{\rm CE}}=1`,'L 是总损失。平均交叉熵在总损失中按系数 1 相加。')],
  },
  logitsGrad:{
    badge:'词表分数的梯度',
    summary:'预测概率减去答案标记，再除以有效位置数。把正确答案标为 1，其余候选标为 0。',
    analogy:'一个错误候选得到的概率越大，相应分数的正梯度就越大。沿负梯度方向会压低这个分数。',
    why:'梯度给出了各个候选分数对平均预测损失的局部影响，可继续传入词表投影。',
    watch:'找到正确答案的那一列。它的梯度应为非正数，其余列应为非负数。',
    equations:[eq(tex`\frac{\partial L}{\partial L_{tv}}=\frac{p_{tv}-\mathbf 1[v=y_t]}{N}`,'左侧分母中的 Lₜᵥ 是位置 t 的候选 v 的原始分数。方括号条件为真时取 1，否则取 0。')],
  },
  gradient:{
    badge:'全局梯度裁剪',
    summary:'一起计算所有参数梯度的长度。超过上限时，把每个梯度乘以同一个小于 1 的系数。',
    analogy:'所有分量都按同一倍率缩小，因此整体方向保持不变。',
    why:'限制过大的梯度，控制传入优化器的数值范围。最终的权重更新还要经过 AdamW。',
    watch:'对照裁剪前后的全局范数和实际缩放系数，确认本次是否发生缩放。',
    equations:[eq(tex`c=\min(1,C/(\|g\|_2+10^{-6}))`,'C 是上限，g 汇集全部参数梯度。每个分量乘 c 后再交给优化器。')],
  },
  first:{
    badge:'一阶动量',
    summary:'对梯度做带符号的滑动平均。方向一致时会累积，正负交替时会互相抵消。',
    analogy:'比较同一格的梯度和一阶动量，看看当前梯度在这一步占多少。',
    why:'连续训练时，前几步的方向也能影响本次更新。独立的一步实验把历史动量初始化为零。',
    watch:'对照本次 β₁ 和裁剪后的梯度，再看偏差校正前后的值。',
    equations:[eq(tex`m_t=\beta_1m_{t-1}+(1-\beta_1)g_t`,'gₜ 是裁剪后的梯度。β₁ 控制保留多少旧动量。')],
  },
  second:{
    badge:'二阶动量',
    summary:'先把梯度平方再做滑动平均。这个数反映梯度的量级，正负号不会互相抵消。',
    analogy:'负梯度和绝对值相同的正梯度，对二阶动量贡献相同。',
    why:'在其他条件相同时，校正后的二阶动量越大，AdamW 梯度项的分母越大。',
    watch:'对照同一格的一阶和二阶动量。二阶动量非负，一阶动量保留方向信息。',
    equations:[eq(tex`v_t=\beta_2v_{t-1}+(1-\beta_2)g_t^2`,'gₜ² 是逐项平方，β₂ 决定保留多少历史信息。')],
  },
  old:{
    badge:'更新前的权重',
    summary:'这是优化器执行本步调整之前的参数。所有变化都以这一刻的数值为起点。',
    analogy:'在同一个坐标上，用新值减去旧值就能得到这次实际变化了多少。',
    why:'同一权重可能在多处共用。先确定参数名和坐标，才能把更新前后对应起来。',
    watch:'选一个数，记下它的旧值，再分别看衰减项和梯度项。',
    equations:[eq(tex`\Delta W=W_{\rm new}-W_{\rm old}`,'正的变化量表示新值更大。它和梯度本身是两个不同的量。')],
  },
  apply:{...TRAINING_PHASE_GUIDES.update,badge:'应用更新 · AdamW'},
};

export function inferencePartGuide(part?: StructurePart | null): PrincipleGuide {
  if (!part) return INFERENCE_OVERVIEW_GUIDE;
  if (part.kind==='layer') {
    const stage=part as StructureStage;
    return layerGuide(part.layer ?? 0,stage.parts?.some(item=>item.kind==='router') ?? false);
  }
  const key = part.id.split('/').at(-1)!;
  return parts[key] ?? parts[part.kind] ?? INFERENCE_OVERVIEW_GUIDE;
}

export function trainingPartGuide(part: StructurePart | undefined, phase: TrainPhase): PrincipleGuide {
  if (!part) return TRAINING_PHASE_GUIDES[phase];
  const suffix = part.id.split('/').at(-1)!;
  if (part.id.startsWith('training:') && training[suffix]) return training[suffix];
  if (part.kind==='loss') return TRAINING_PHASE_GUIDES[phase==='backward' ? 'backward' : 'loss'];
  if (part.kind==='optimizer') return TRAINING_PHASE_GUIDES.update;
  if (phase==='backward') {
    const residual = part.kind==='residual';
    return {
      ...TRAINING_PHASE_GUIDES.backward,
      badge:'回传 · '+part.label,
      summary:residual ? '相加的两端都会收到输出梯度。沿不同路径传回同一个输入的梯度，最后相加。' :
        '查看「'+part.label+'」所在模块的回传方向。训练记录按模块收集梯度，同一模块里的头或专家共享这份读数。',
      equations:residual ? [eq(tex`z=x+y,\quad g_x=g_y=g_z`,'这里列出从该加号传回的两份梯度。若输入还用于其他运算，需要再加上那些路径的贡献。')] : chain,
    };
  }
  if (phase==='update') return {...TRAINING_PHASE_GUIDES.update,badge:'更新 · '+part.label,
    watch:'选择与这个部件关联的参数，确认参数名和坐标后对照旧值、新值。共享权重可能连接多个位置。'};
  return inferencePartGuide(part);
}

export const SECTION_GUIDES: Record<string, SectionGuide> = {
  stepper_2d: {
    title:'从哪里开始看推理图？',badge:'读图指南',
    lead:'先找词嵌入和最后的采样，再打开中间一层。每条箭头都指向用到这份结果的下一步。',
    points:[
      {label:'先选位置',text:'点第 1 层，再点一个词元所在行的圆点。右侧矩阵会定位到这个位置。'},
      {label:'再看计算',text:'点高亮行展开向量。想知道一个数的来源，进入具体运算后点输出值。'},
      {label:'沿同一条记录走',text:'用上一步和下一步检查相邻运算。想找某类运算时，打开步骤目录筛选。'},
    ],
  },
  stepper_trajectory: {
    title:'同一个词元怎样变化？',badge:'读曲线',
    lead:'先固定一个词元。横轴是经过的步骤，纵轴是所选分量的值或整个向量的长度。',
    points:[
      {label:'跟一条线',text:'一条线代表向量中的一个分量。换词元时，先比较同一条线。'},
      {label:'长度和方向',text:'长度差接近零时，分量仍可能变了。两个方向不同的向量可以一样长。'},
      {label:'点回原始读数',text:'点曲线上的点或表中的数字，回到对应步骤检查向量。'},
    ],
  },
  training_live: {
    title:'训练真的在起作用吗？',badge:'连续训练',
    lead:'每步用一批训练样本更新权重。先看损失曲线的整体趋势，再对照同一段开头在不同步数时的续写。',
    points:[
      {label:'先看趋势',text:'不同批次的题目可能不同。一次损失升高或降低，还需要结合后面的点判断。'},
      {label:'学习率',text:'它控制更新的整体步幅。结合当前步的实际学习率和梯度范数一起看。'},
      {label:'检查点',text:'固定层、注意力头和词元位置，切换已保存的步数。对照同一坐标，观察注意力的变化。'},
    ],
  },
  tool_macro: {
    title:'同一次推理，两种视角',badge:'模型结构',
    lead:'三维视图把相关运算放进同一个部件，二维图标出一份结果接下来被哪些运算使用。',
    points:[
      {label:'打开一层',text:'沿着注意力和前馈两条支路找两个加号。虚线代表直接加回的输入。'},
      {label:'对照计算图',text:'点节点再切换图的层级。观察哪个模块被拆成了哪些更小的运算。'},
      {label:'核对公式',text:'先看选中节点的输出形状，再从公式里找出哪一维被加总。'},
    ],
  },
  tool_tensor: {
    title:'一个格子是什么？',badge:'张量读数',
    lead:'张量可以看作一组按坐标排列的数。先看行列各代表什么，再读颜色和格子的完整数值。',
    points:[
      {label:'对齐坐标',text:'若有多个注意力头，先固定一个头。注意力矩阵中，每行对应一个查询位置，每列对应一个来源位置。'},
      {label:'先看色标',text:'默认橙蓝色带用橙色表示负值、蓝色表示正值。负无穷用深紫标记。切换色带后对照当前图例。'},
      {label:'比较两张表',text:'差值按 B 减 A 计算。对齐两边的轴和坐标，正值说明这个位置在 B 中更大。'},
    ],
  },
  tool_params: {
    title:'一个权重会影响哪一步？',badge:'参数实验',
    lead:'先在矩阵中选一个格子，看看哪些运算会读取它，再用同一句话做改动前后的对照。',
    points:[
      {label:'先看原值',text:'记下参数名、行列和数值。词嵌入表的一行对应一个词元编号。'},
      {label:'读谱分析',text:'奇异值展示矩阵在不同方向上的放大程度。先看数值集中在前几个方向，还是分散在许多方向。'},
      {label:'一次只改一处',text:'在实验副本里改动所选权重，固定输入，检查同一候选的分数或概率变化。'},
    ],
  },
  tool_interp: {
    title:'如何判断哪个部件影响了结果？',badge:'对照实验',
    lead:'固定输入、位置和候选词元，可以查看各层的预测、分数贡献或替换中间结果后的变化。',
    points:[
      {label:'看分数',text:'逐层解码读取中间结果。直接归因把最后一个候选的分数按来源拆开。'},
      {label:'换一个条件',text:'因果修补替换指定位置的激活。精度实验改用另一种数值表示，然后和原记录比较。'},
    ],
  },
  tool_models: {
    title:'选哪一个模型做实验？',badge:'模型配置',
    lead:'初次尝试用小型稠密模型。想看专家如何分工，再切换到同规模的混合专家预设。',
    points:[
      {label:'读参数量',text:'总参数量包含全部专家。每个词元的激活参数量只计入它会用到的分支。'},
      {label:'共享权重',text:'开启共享后，输入查表和输出打分读取同一份权重。统计总数时只计算一次。'},
      {label:'对照时固定输入',text:'切换当前模型并重新推理。先看模型是否经过训练，再比较同一位置的分布。'},
    ],
  },
  interp_lens: {
    title:'如果在这一层提前预测呢？',badge:'逐层解码',
    lead:'把不同层的中间向量依次送入相同的最终归一化和词表投影，比较各层会给出怎样的分布。',
    points:[
      {label:'固定一列',text:'同一列对应相同位置。往下读，看看排名第一的候选在哪里发生变化。'},
      {label:'选择指标',text:'目标概率跟踪最终排名第一的词元。分布熵衡量候选概率有多分散。'},
    ],
  },
  interp_dla: {
    title:'哪些分支抬高了目标分数？',badge:'直接归因',
    lead:'固定本次最终归一化的尺度，把目标的原始分数拆成词嵌入、注意力和前馈各自的贡献。',
    points:[
      {label:'正负贡献',text:'正值抬高这个候选的分数，负值压低它。概率还取决于其余候选。'},
      {label:'核对总和',text:'把各项相加，与实际分数比较。删除某个分支会改变后续计算，效果可能与这项贡献不同。'},
    ],
  },
  interp_patch: {
    title:'替换哪一步会改变答案？',badge:'因果修补',
    lead:'准备分词后长度相同的两句输入。用原句在指定位置的中间结果替换对照句的相应结果，再算一次。',
    points:[
      {label:'先看差距',text:'比较替换前两句话给同一目标的分数。差距很小时，注意同时检查原始读数。'},
      {label:'再看替换结果',text:'观察哪一处替换让分数更接近原句。这个结论适用于所选的句子、位置和干预方式。'},
    ],
  },
  interp_precision: {
    title:'改变精度以后，预测变了多少？',badge:'精度对照',
    lead:'固定模型、输入和位置，以全精度计算为参照，分别比较中间向量和最终概率分布。',
    points:[
      {label:'看数值误差',text:'信噪比越高，误差相对于原始信号越小。比较时要看同一层、同一指标。'},
      {label:'看候选分布',text:'KL 散度越接近 0，两个分布越接近。即使首选词元相同，其他概率也可能不同。'},
    ],
  },
};
