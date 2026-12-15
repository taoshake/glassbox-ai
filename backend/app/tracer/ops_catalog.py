"""教学卡片与仓库中 MiniMind 基准实现的源码位置。"""

from dataclasses import dataclass, replace


@dataclass(frozen=True)
class Operation:
    title: str
    category: str
    latex: str
    explanation: str
    start: int
    end: int
    provenance: bool = True

    def metadata(self) -> dict:
        return {
            "display_name": self.title,
            "category": self.category,
            "formula_latex": self.latex,
            "zh_explain": self.explanation,
            "source_ref": {
                "file": "reference/minimind/model_minimind.py",
                "start_line": self.start,
                "end_line": self.end,
            },
            "supports_provenance": self.provenance,
        }


CATALOG = {
    "embed_lookup": Operation("词嵌入查表 (Embedding Lookup)", "lookup", r"X_{td}=E_{i_t,d}",
        "用位置 t 的词元编号找到嵌入表 E 中的一行。这一行的数字组成初始向量，相同编号查到同一行。", 219, 219),
    "rmsnorm.pow2": Operation("逐维平方 (Square)", "rmsnorm", r"s_d=x_d^2",
        "把向量里的每个数乘以自己。平方消除了正负号，下一步求平均时正负分量就不会相互抵消。", 57, 57),
    "rmsnorm.mean": Operation("平方均值 (Mean Square)", "rmsnorm", r"m=\frac{1}{D}\sum_{d=0}^{D-1}s_d",
        "把同一个词元的 D 个平方值相加，再除以 D。每行只留下一个数，描述这行数的整体大小。", 57, 57),
    "rmsnorm.rsqrt": Operation("均方根倒数 (Reciprocal RMS)", "rmsnorm", r"r=\frac{1}{\sqrt{m+\epsilon}}",
        "给平方均值加上很小的正数 ε，防止分母为零。开平方并取倒数，得到整行共用的缩放倍数。", 57, 57),
    "rmsnorm.normalize": Operation("按尺度归一化 (RMS Normalize)", "rmsnorm", r"\hat{x}_d=x_d r",
        "取回平方前的原向量，把整行乘以刚算出的倍数。各分量的正负号和相互比例保留下来。", 57, 57),
    "rmsnorm.scale": Operation("可学习缩放 (RMS Scale)", "rmsnorm", r"y_d=\gamma_d\hat{x}_d",
        "将归一化后的每个数乘以它对应的权重 γ。不同分量可以有不同的缩放倍数，训练时能调整这些权重。", 60, 60),
    "attn.q_proj": Operation("查询投影 (Q Projection)", "matmul", r"Q=XW_Q^\top",
        "把每个词元的输入向量与查询权重表的各行做点积。得到的查询 Q 将用来衡量各位置与当前位置的匹配程度。", 113, 113),
    "attn.k_proj": Operation("键投影 (K Projection)", "matmul", r"K=XW_K^\top",
        "取与查询分支相同的输入，改用键权重表做点积。得到每个位置的键 K，供各个查询逐一比较。", 113, 113),
    "attn.v_proj": Operation("值投影 (V Projection)", "matmul", r"V=XW_V^\top",
        "把输入向量与值权重表的各行做点积，得到值 V。稍后，注意力会按各位置分到的份额，汇总这些值。", 113, 113),
    "attn.q_norm": Operation("查询头归一化 (Q Norm)", "rmsnorm",
        r"Q'_d=\frac{\gamma_d Q_d}{\sqrt{\mathrm{mean}(Q^2)+\epsilon}}",
        "把查询分给各个头，再在每个头内分别做均方根归一化。这里的平均值只用一个词元在这个头里的分量。", 114, 117),
    "attn.k_norm": Operation("键头归一化 (K Norm)", "rmsnorm",
        r"K'_d=\frac{\gamma_d K_d}{\sqrt{\mathrm{mean}(K^2)+\epsilon}}",
        "把键分给各个键值头，再在每个头内分别做均方根归一化。与查询头的计算方法相同，缩放权重来自键分支。", 115, 117),
    "attn.rope_freqs": Operation("旋转频率表 (RoPE Frequencies)", "rope",
        r"C_{tj}=a\cos(t\omega_j),\quad S_{tj}=a\sin(t\omega_j)",
        "位置从 0 起算，乘以每对分量的频率就是转角。取出乘过振幅 a 的余弦表和正弦表，供查询和键共用。", 62, 78, False),
    "attn.rope_q": Operation("查询旋转 (RoPE Query)", "rope",
        r"Q''=Q'\odot C+\mathrm{rotateHalf}(Q')\odot S",
        "把查询向量前半段和后半段的分量一一配对。每对按当前位置的角度旋转，稍后与旋转过的键比较。", 81, 82),
    "attn.rope_k": Operation("键旋转 (RoPE Key)", "rope",
        r"K''=K'\odot C+\mathrm{rotateHalf}(K')\odot S",
        "把键的每对分量按键所在的位置旋转。查询与键做点积时，两处转角的差会把相对位置带入分数。", 81, 83),
    "attn.gqa_repeat_k": Operation("分组复制键头 (GQA Repeat K)", "reshape",
        r"K_{htd}=\tilde K_{\lfloor h/r\rfloor,t,d}",
        "把每个键头连续映射到同一组的 r 个查询头。用从 0 开始的查询头索引 h 除以 r 并向下取整，即可找到原键头。", 124, 124, False),
    "attn.gqa_repeat_v": Operation("分组复制值头 (GQA Repeat V)", "reshape",
        r"V_{htd}=\tilde V_{\lfloor h/r\rfloor,t,d}",
        "按键分支的分组方式对齐值头。同组的 r 个查询头读取相同的值向量，但可以给它们分配不同份额。", 124, 124, False),
    "attn.qk_matmul": Operation("注意力打分 (QKᵀ MatMul)", "matmul",
        r"S_{hij}=\sum_d Q_{hid}K_{hjd}",
        "在同一个头里，用已经归一化并旋转过的查询和键做点积。选第 i 行、第 j 列，就能看到这两个位置的分量怎样逐项相乘再求和。", 128, 128),
    "attn.qk_scale": Operation("注意力缩放 (Score Scaling)", "elementwise",
        r"S'=\frac{S}{\sqrt{D_h}}", "把每个点积分数除以头内维度的平方根。分数的顺序保留，彼此的差距缩小，后续分配份额时更平缓。", 128, 128),
    "attn.causal_mask": Operation("因果掩码 (Causal Mask)", "elementwise",
        r"M_{ij}=\begin{cases}S'_{ij}&j\le i\\-\infty&j>i\end{cases}",
        "每行保留当前位置和之前的分数，把后面位置的分数设为负无穷。看对角线右上方，这些格子在转成概率后都会变成零。", 129, 129),
    "attn.softmax_max": Operation("行最大值 (Softmax Max)", "softmax",
        r"m_i=\max_j M_{ij}", "沿每一行找出最高的可见分数。下一步要减去它，所以每个头的每一行只需要保留一个数。", 131, 131, False),
    "attn.softmax_exp": Operation("平移后取指数 (Softmax Exp)", "softmax",
        r"e_{ij}=\exp(M_{ij}-m_i)", "每个分数先减去本行最大值，再取指数。最高分变成 1，负无穷变成 0，其余位置落在两者之间。", 131, 131, False),
    "attn.softmax_prob": Operation("注意力概率 (Softmax)", "softmax",
        r"P_{ij}=\frac{e_{ij}}{\sum_k e_{ik}}", "把每个指数值除以本行的指数总和。这一行的份额合计为 1，决定当前位置从各个位置取多少信息。", 131, 131),
    "attn.pv_matmul": Operation("注意力加权求和 (PV MatMul)", "matmul",
        r"O_{hid}=\sum_j P_{hij}V_{hjd}", "选一个输出分量，把各位置的值分量乘以它分到的份额，再全部相加。未来位置的份额为 0，对结果没有贡献。", 131, 131),
    "attn.concat_heads": Operation("拼接注意力头 (Concat Heads)", "reshape",
        r"Z_{t,hD_h+d}=O_{htd}", "按头的顺序，把同一位置的输出接成一个长向量。原来的头索引 h 和头内分量 d 合成一个列索引，数值保持原样。", 132, 132, False),
    "attn.o_proj": Operation("注意力输出投影 (O Projection)", "matmul", r"Y=ZW_O^\top",
        "把各头拼接出的长向量与输出权重表的每一行做点积。结果与层输入一样宽，下一步就能逐项相加。", 133, 133),
    "residual.add_attn": Operation("注意力残差相加 (Residual Add)", "elementwise",
        r"H'=H+Y", "把注意力输出 Y 逐项加到这层原始输入 H 上。选定一个位置和分量，比较相加前后的数值。", 197, 197),
    "residual.add_mlp": Operation("前馈残差相加 (Residual Add)", "elementwise",
        r"H''=H'+F", "把前馈分支给出的更新 F 加到上一次残差相加的结果上。得到这一层的输出，交给下一层或最终归一化。", 198, 198),
    "moe.router_logits": Operation("专家路由打分 (Router Logits)", "matmul",
        r"L=XW_R^\top", "每个词元的向量分别与路由器权重表的各行做点积。输出矩阵的每行对应一个词元，每列是它与一个专家的匹配分数。", 159, 159),
    "moe.router_softmax": Operation("专家路由概率 (Router Softmax)", "softmax",
        r"p_e=\frac{\exp(L_e)}{\sum_j\exp(L_j)}", "在同一个词元内部，把全部专家的分数换成概率。各专家分到的概率合计为 1，下一步从中选择。", 159, 159),
    "moe.topk_select": Operation("选择专家 (Top-K Routing)", "moe_route",
        r"I=\operatorname{TopK}(p,K)", "选出每个词元路由概率最高的 K 个专家。切换两个输出，可对照同一入选位置的专家编号和合并权重。", 160, 166),
    "moe.weighted_combine": Operation("合并专家输出 (Weighted Combine)", "moe_route",
        r"F_{td}=\sum_{e\in I_t}w_{te}F_e(X_t)_d",
        "在每个专家的结果中找到这个词元对应的行。把各行乘以对应的入选权重，再加回这个词元原来的位置。", 168, 173),
    "lm_head.proj": Operation("词表输出投影 (LM Head)", "matmul", r"L=HW_{\mathrm{lm}}^\top",
        "把最终归一化后的每个向量与词表权重的各行做点积。每个位置都得到一整行候选分数，预测下一词元时取最后一行。", 253, 253),
    "sampling.raw_probs": Operation("原始候选概率 (Raw Probabilities)", "softmax",
        r"p=\operatorname{softmax}(L_{T-1})", "把最后一个位置的原始分数换成全词表概率。它用于对照，下一步调整的是原始分数。", 273, 283),
    "sampling.temperature": Operation("温度调整 (Temperature)", "sampling",
        r"y_i=x_i/\tau", "把分数除以温度 τ。温度越低，分数差距越大，概率越集中。", 273, 273, False),
    "sampling.repetition_penalty": Operation("重复惩罚 (Repetition Penalty)", "sampling",
        r"y_i=\begin{cases}x_i/r&i\in I,\ x_i>0\\r x_i&i\in I,\ x_i\le0\\x_i&i\notin I\end{cases}",
        "只调整提示中出现过的词元集合 I，每个编号处理一次。系数 r 大于 1 时降低这些词元的非零分数，小于 1 时提高。", 274, 276, False),
    "sampling.top_k": Operation("候选数量过滤 (Top-K)", "sampling",
        r"y_i=\begin{cases}x_i&x_i\ge x_{(K)}\\-\infty&x_i<x_{(K)}\end{cases}",
        "找出第 K 高的分数，将更低的分数设为负无穷。与门槛并列的候选都保留，留下的数量可能超过 K。", 277, 278, False),
    "sampling.top_p": Operation("累计概率过滤 (Top-P)", "sampling",
        r"y_{(j)}=\begin{cases}x_{(j)}&\sum_{i<j}p_{(i)}\le P\\-\infty&\sum_{i<j}p_{(i)}>P\end{cases}",
        "先将当前分数从高到低排列并换算概率。保留累计概率首次超过阈值 P 的候选及其之前的候选，遮住后面的候选。", 279, 282, False),
    "sampling.final_probs": Operation("最终采样概率 (Sampling Softmax)", "softmax",
        r"p=\operatorname{softmax}(x),\quad c\sim p", "把最后的候选分数换成概率，被过滤掉的候选概率为 0。按这份分布随机抽取一个词元，最高概率的词元也可能没有抽中。", 283, 283),
}

_FFN = {
    "gate_proj": ("门控投影 (Gate Projection)", "matmul", r"G=XW_g^\top",
                  "把输入与门控权重表的各行做点积。每个中间分量都得到一个门控分数。"),
    "sigmoid": ("门控开度 (Sigmoid)", "elementwise", r"s=\frac{1}{1+\exp(-G)}",
                "对每个门控分数单独计算开度。分数为 0 时开度是 0.5，分数越大，开度越接近 1。"),
    "silu": ("门控激活 (SiLU)", "elementwise", r"A=G\odot\sigma(G)",
             "把每个门控分数与它的开度相乘。得到的激活值保留正负号，接下来会调节上投影的各个分量。"),
    "up_proj": ("上投影 (Up Projection)", "matmul", r"U=XW_u^\top",
                "取门控投影使用的那份输入，改用上投影权重表做点积。两条支路的输出一样宽，可以一一配对。"),
    "swiglu_mul": ("门控乘积 (SwiGLU)", "elementwise", r"Z=A\odot U",
                   "把门控激活值与上投影的对应分量相乘。门控值接近 0 时削弱该分量，门控值为负时改变它的符号。"),
    "down_proj": ("下投影 (Down Projection)", "matmul", r"F=ZW_d^\top",
                  "用下投影权重把乘积重新组合，恢复到输入的宽度。输出的每个分量都来自对一整行乘积的加权求和。"),
}
for _key, (_title, _category, _latex, _explanation) in _FFN.items():
    for _prefix, _label in (("ffn", ""), ("moe.expert", "专家")):
        CATALOG[f"{_prefix}.{_key}"] = Operation(
            _label + _title, _category, _latex, _explanation, 146, 146,
        )


def recorded_operation(kind, attrs, *, do_sample, vocab_size):
    """Describe the branch that actually ran, without changing the shared catalog."""
    op = CATALOG[kind]
    if kind == "moe.topk_select":
        k = attrs["num_experts_per_tok"]
        if not attrs["norm_topk_prob"]:
            weight = r"w_e=p_e"
            rule = "直接使用入选专家的原始路由概率，权重之和可能小于 1。"
        elif k == 1:
            weight = "w_e=1"
            rule = "只选一个专家且启用归一化，它的合并权重为 1。"
        else:
            weight = r"w_e=\frac{p_e}{\sum_{j\in I}p_j+10^{-20}}"
            rule = "每个入选概率除以入选概率之和加极小常数，权重之和约为 1。"
        return replace(op, latex=op.latex + r",\quad " + weight,
                       explanation=f"每个词元选出概率最高的 {k} 个专家，编号与权重按位置配对，顺序不代表排名。{rule}")
    if kind.startswith("moe.expert."):
        return replace(op, explanation=f"专家 {attrs['expert_idx']} 只处理分给它的词元。{op.explanation}")
    if kind in {"attn.gqa_repeat_k", "attn.gqa_repeat_v"} and attrs["n_rep"] == 1:
        symbol = "K" if kind.endswith("_k") else "V"
        return replace(op, latex=rf"{symbol}=\tilde {symbol}",
                       explanation="本次查询头与键值头数量相同，每个头一一对应。对比输入和输出，各分量保持原值。")
    if kind == "sampling.temperature":
        if not do_sample:
            return replace(op, latex="y=x", explanation="本次选择最高分词元，跳过温度调整。输出沿用原始分数。")
        if attrs["temperature"] == 1:
            return replace(op, latex="y=x", explanation="本次温度为 1。每个分数除以 1 后保持原值。")
    if kind == "sampling.repetition_penalty" and attrs["repetition_penalty"] == 1:
        return replace(op, latex="y=x", explanation="本次重复惩罚系数为 1。已出现的词元和其他候选一样，都保留原分数。")
    if kind in {"sampling.top_k", "sampling.top_p"}:
        if not do_sample:
            return replace(op, latex="y=x", explanation="本次用贪心方式选取最高分词元，跳过候选过滤。所有分数原样传给下一步。")
        if kind == "sampling.top_k" and not 0 < attrs["top_k"] < vocab_size:
            reason = "本次 K 为 0，关闭了按数量过滤。" if not attrs["top_k"] else "本次 K 已覆盖整个词表。"
            return replace(op, latex="y=x", explanation=reason + "所有候选的分数都原样保留。")
        if kind == "sampling.top_p" and attrs["top_p"] == 1:
            return replace(op, latex="y=x", explanation="本次累计概率阈值为 1。保留上一步的所有分数，包括已经被遮住的位置。")
    if kind == "sampling.final_probs" and not do_sample:
        return replace(op, latex=r"p=\operatorname{softmax}(x),\quad c=\arg\max_i x_i",
                       explanation="把调整后的分数换成概率，便于比较。这里采用贪心选择，直接取分数最高的词元。")
    return op
