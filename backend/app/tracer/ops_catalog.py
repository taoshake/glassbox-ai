"""教学卡片与仓库中 MiniMind 基准实现的源码位置。"""

from dataclasses import dataclass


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
        "按词元编号取出嵌入表中对应的一行，作为这个位置的初始向量。", 219, 219),
    "rmsnorm.pow2": Operation("逐维平方 (Square)", "rmsnorm", r"s_d=x_d^2",
        "对词元的每个分量求平方，正值与负值都参与后续的尺度估计。", 57, 57),
    "rmsnorm.mean": Operation("平方均值 (Mean Square)", "rmsnorm", r"m=\frac{1}{D}\sum_d s_d",
        "沿特征轴取平方值的平均数，每个词元得到一个标量。", 57, 57),
    "rmsnorm.rsqrt": Operation("均方根倒数 (Reciprocal RMS)", "rmsnorm", r"r=(m+\epsilon)^{-1/2}",
        "给均值加上稳定常数，再取平方根的倒数，得到缩放倍数。", 57, 57),
    "rmsnorm.normalize": Operation("按尺度归一化 (RMS Normalize)", "rmsnorm", r"\hat{x}_d=x_d r",
        "同一词元的各分量乘以同一个均方根倒数。", 57, 57),
    "rmsnorm.scale": Operation("可学习缩放 (RMS Scale)", "rmsnorm", r"y_d=\gamma_d\hat{x}_d",
        "用训练得到的权重逐维调整归一化后的向量。", 60, 60),
    "attn.q_proj": Operation("查询投影 (Q Projection)", "matmul", r"Q=XW_Q^\top",
        "把词元向量投影为查询向量，各注意力头将用它给历史词元打分。", 113, 113),
    "attn.k_proj": Operation("键投影 (K Projection)", "matmul", r"K=XW_K^\top",
        "把词元向量投影为键向量，作为与查询匹配的依据。", 113, 113),
    "attn.v_proj": Operation("值投影 (V Projection)", "matmul", r"V=XW_V^\top",
        "提取每个词元可以传递给其他位置的值向量。", 113, 113),
    "attn.q_norm": Operation("查询头归一化 (Q Norm)", "rmsnorm",
        r"Q'_d=\gamma_d Q_d/\sqrt{\mathrm{mean}(Q^2)+\epsilon}",
        "在各查询头内部独立计算均方根，再用可学习权重缩放。", 114, 117),
    "attn.k_norm": Operation("键头归一化 (K Norm)", "rmsnorm",
        r"K'_d=\gamma_d K_d/\sqrt{\mathrm{mean}(K^2)+\epsilon}",
        "在各键头内部独立调整尺度，让键与查询使用相应的归一化表示。", 115, 117),
    "attn.rope_freqs": Operation("旋转频率表 (RoPE Frequencies)", "rope",
        r"C_{tj}=a\cos(t\omega_j),\quad S_{tj}=a\sin(t\omega_j)",
        "取出各词元位置的余弦和正弦，启用 YaRN 时使用调整后的频率。", 62, 78, False),
    "attn.rope_q": Operation("查询旋转 (RoPE Query)", "rope",
        r"Q''=Q'\odot C+\mathrm{rotateHalf}(Q')\odot S",
        "把查询的前半维和后半维成对旋转，使点积能感知相对位置。", 81, 82),
    "attn.rope_k": Operation("键旋转 (RoPE Key)", "rope",
        r"K''=K'\odot C+\mathrm{rotateHalf}(K')\odot S",
        "按键所在的位置旋转同一对维度，角度来自共享的频率表。", 81, 83),
    "attn.gqa_repeat_k": Operation("分组复制键头 (GQA Repeat K)", "reshape",
        r"K_{htd}=\tilde K_{\lfloor h/r\rfloor,td}",
        "将键头映射到同组的多个查询头，让它们读取同一份键。", 124, 124, False),
    "attn.gqa_repeat_v": Operation("分组复制值头 (GQA Repeat V)", "reshape",
        r"V_{htd}=\tilde V_{\lfloor h/r\rfloor,td}",
        "为每个查询头找到同组值头，使后续加权求和的头数一致。", 124, 124, False),
    "attn.qk_matmul": Operation("注意力打分 (QKᵀ MatMul)", "matmul",
        r"S_{hij}=\sum_d Q_{hid}K_{hjd}",
        "将查询位置与每个键位置做点积，得到逐头的原始匹配分数。", 128, 128),
    "attn.qk_scale": Operation("注意力缩放 (Score Scaling)", "elementwise",
        r"S'=S/\sqrt{D_h}", "用头维度的平方根除点积，以控制分数的幅度。", 128, 128),
    "attn.causal_mask": Operation("因果掩码 (Causal Mask)", "elementwise",
        r"M_{ij}=S'_{ij}+\begin{cases}0&j\le i\\-\infty&j>i\end{cases}",
        "在未来位置加上负无穷，使当前查询只能读取自己和之前的值。", 129, 129),
    "attn.softmax_max": Operation("行最大值 (Softmax Max)", "softmax",
        r"m_i=\max_j M_{ij}", "找到每行最高分，供稳定的指数运算使用。", 131, 131, False),
    "attn.softmax_exp": Operation("平移后取指数 (Softmax Exp)", "softmax",
        r"e_{ij}=\exp(M_{ij}-m_i)", "减去最大值后取指数，被屏蔽的位置得到零。", 131, 131, False),
    "attn.softmax_prob": Operation("注意力概率 (Softmax)", "softmax",
        r"P_{ij}=e_{ij}/\sum_j e_{ij}", "把各位置的指数值除以行和，形成注意力权重。", 131, 131),
    "attn.pv_matmul": Operation("注意力加权求和 (PV MatMul)", "matmul",
        r"O_{hid}=\sum_j P_{hij}V_{hjd}", "按每个历史位置的注意力权重累加值向量。", 131, 131),
    "attn.concat_heads": Operation("拼接注意力头 (Concat Heads)", "reshape",
        r"O_{t,hD_h+d}=O_{htd}", "把各头的结果排到同一词元向量中。", 132, 132, False),
    "attn.o_proj": Operation("注意力输出投影 (O Projection)", "matmul", r"Y=OW_O^\top",
        "混合各头提供的信息，并映射回残差流的维度。", 133, 133),
    "residual.add_attn": Operation("注意力残差相加 (Residual Add)", "elementwise",
        r"H'=H+Y", "把注意力分支的更新量逐项加回原词元表示。", 197, 197),
    "residual.add_mlp": Operation("前馈残差相加 (Residual Add)", "elementwise",
        r"H''=H'+F", "将前馈分支的更新量逐项加回残差流。", 198, 198),
    "moe.router_logits": Operation("专家路由打分 (Router Logits)", "matmul",
        r"L=XW_R^\top", "为每个词元计算它与各个专家的匹配分数。", 159, 159),
    "moe.router_softmax": Operation("专家路由概率 (Router Softmax)", "softmax",
        r"p_e=\exp(L_e)/\sum_j\exp(L_j)", "把专家分数换算成同一词元上的路由概率。", 159, 159),
    "moe.topk_select": Operation("选择专家 (Top-K Routing)", "moe_route",
        r"(w,I)=\mathrm{TopK}(p)", "保留概率最高的专家编号和权重，并按配置对所选权重归一化。", 160, 166),
    "moe.weighted_combine": Operation("合并专家输出 (Weighted Combine)", "moe_route",
        r"Y_{td}=\sum_{e\in I_t}w_{te}F_e(X_t)_d",
        "把活跃专家的结果乘以路由权重，累加到各词元原来的位置。", 168, 180),
    "lm_head.proj": Operation("词表输出投影 (LM Head)", "matmul", r"L=HW_{\rm lm}^\top",
        "将最后一层词元表示与词表各行做点积，得到每个候选词元的分数。", 253, 253),
    "sampling.raw_probs": Operation("原始候选概率 (Raw Probabilities)", "softmax",
        r"p=\mathrm{softmax}(L_{T-1})", "查看最后一个位置的原始预测分布，作为采样变换的比较基准。", 273, 283),
    "sampling.temperature": Operation("温度调整 (Temperature)", "sampling",
        r"L'_i=L_i/\tau", "随机采样时用温度调整分数的差距，贪心选择保留原分数。", 273, 273, False),
    "sampling.repetition_penalty": Operation("重复惩罚 (Repetition Penalty)", "sampling",
        r"L_i\gets\begin{cases}L_i/r&L_i>0\\rL_i&L_i\le0\end{cases}",
        "对已出现的词元按分数正负应用重复惩罚。", 274, 276, False),
    "sampling.top_k": Operation("候选数量过滤 (Top-K)", "sampling",
        r"L_i\gets-\infty\quad(L_i<L_{(k)})", "随机采样时将低于第 k 高分的候选设为负无穷。", 277, 278, False),
    "sampling.top_p": Operation("累计概率过滤 (Top-P)", "sampling",
        r"L_{(j)}\gets-\infty\quad(\sum_{i<j}p_{(i)}>p)",
        "按概率排序，保留累计概率首次越过阈值的词元及其之前的候选。", 279, 282, False),
    "sampling.final_probs": Operation("最终采样概率 (Sampling Softmax)", "softmax",
        r"p'=\mathrm{softmax}(L_{\rm filtered})", "从最终概率分布采样，或在贪心模式下选得分最高的词元。", 283, 283),
}

_FFN = {
    "gate_proj": ("门控投影 (Gate Projection)", "matmul", r"G=XW_g^\top", "生成各中间通道的门控信号。"),
    "sigmoid": ("门控开度 (Sigmoid)", "elementwise", r"s=(1+e^{-G})^{-1}", "将门控分数映射到零和一之间。"),
    "silu": ("门控激活 (SiLU)", "elementwise", r"A=G\odot\sigma(G)", "将门控信号乘以开度，得到平滑的激活值。"),
    "up_proj": ("上投影 (Up Projection)", "matmul", r"U=XW_u^\top", "从输入中提取供门控选择的中间特征。"),
    "swiglu_mul": ("门控乘积 (SwiGLU)", "elementwise", r"Z=A\odot U", "将激活值与上投影逐通道相乘。"),
    "down_proj": ("下投影 (Down Projection)", "matmul", r"F=ZW_d^\top", "将门控后的特征组合回隐藏维度。"),
}
for _key, (_title, _category, _latex, _explanation) in _FFN.items():
    for _prefix, _label in (("ffn", ""), ("moe.expert", "专家")):
        CATALOG[f"{_prefix}.{_key}"] = Operation(
            _label + _title, _category, _latex, _explanation, 146, 146,
        )
