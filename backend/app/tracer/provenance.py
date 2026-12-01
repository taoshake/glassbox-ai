"""Reconstruct a selected scalar from the operands recorded during inference."""

import math

import numpy as np
import torch

from .vault import formatted_scalar


def _safe(value):
    """Keep ordinary numbers scalar and attach explicit tags to IEEE special values."""
    if isinstance(value, dict):
        result = {}
        for key, item in value.items():
            if isinstance(item, (float, np.floating)) and not math.isfinite(item):
                scalar = formatted_scalar(item)
                result[key] = None
                result[key + "_special"] = scalar["special"]
                if key == "output_value":
                    result["special"] = scalar["special"]
            else:
                result[key] = _safe(item)
        return result
    if isinstance(value, (list, tuple, np.ndarray)):
        return [_safe(item) for item in value]
    if isinstance(value, (float, np.floating)):
        return float(value) if math.isfinite(value) else formatted_scalar(value)
    if isinstance(value, np.integer):
        return int(value)
    return value


class _Cell:
    def __init__(self, summary, vault, op, coord, limit, output_slot):
        self.summary, self.vault, self.op = summary, vault, op
        self.name = op["op_type"]
        self.attrs = op["attributes"]
        self.coord = tuple(coord)
        self.limit = limit
        slots = {s["slot"]: s["tensor_id"] for s in op["outputs"]}
        self.slot = output_slot if output_slot is not None else next(iter(slots))
        if self.slot not in slots:
            raise ValueError("所选算子没有该输出槽")
        output = vault.array(slots[self.slot])
        if len(coord) != output.ndim or any(
            type(i) is not int or not 0 <= i < n for i, n in zip(coord, output.shape)
        ):
            raise ValueError("输出坐标与张量形状不符或下标越界")
        self.actual = float(output[self.coord])

    def operand(self, slot=None, *, op=None, group="inputs"):
        bindings = (self.op if op is None else op)[group]
        binding = bindings[0] if slot is None else next(b for b in bindings if b["slot"] == slot)
        return self.vault.array(binding["tensor_id"])

    def sibling(self, name):
        return next(op for op in self.summary["ops"] if op["op_type"] == name
                    and op["layer_idx"] == self.op["layer_idx"] and op["block"] == self.op["block"])

    def matmul(self):
        if self.name == "attn.qk_matmul":
            head, token, key = self.coord
            a, b = self.operand("q")[head, token], self.operand("k")[head, key]
            labels = ("查询 Q", "键 K")
        elif self.name == "attn.pv_matmul":
            head, token, dim = self.coord
            a, b = self.operand("p")[head, token], self.operand("v")[head, :, dim]
            labels = ("注意力概率 P", "值 V")
        else:
            token, dim = self.coord
            a = self.operand("x")[token]
            b = self.operand("weight", group="params")[dim]
            labels = ("输入向量", self.op["params"][0]["param_name"])
        products = a.astype(np.float64) * b
        cumsum = np.cumsum(products)
        def ranked(positive):
            ids = np.flatnonzero(products > 0 if positive else products < 0)
            ids = ids[np.argsort(-np.abs(products[ids]), kind="stable")[:self.limit]]
            return [dict(k=i, product=products[i], a=a[i], b=b[i]) for i in ids]
        terms = (f"({float(x):.9g} × {float(y):.9g})" for x, y in zip(a, b))
        return cumsum[-1], dict(kind="matmul", k_len=len(a), a_label=labels[0], b_label=labels[1],
                                a_values=a, b_values=b, products=products, cumsum=cumsum,
                                top_positive=ranked(True), top_negative=ranked(False),
                                formula_substituted=" + ".join(terms))

    def rmsnorm(self):
        token, dim = self.coord[-2:]
        eps = self.attrs["eps"]
        if self.name.startswith("attn."):
            row = self.operand("x")[self.coord[:-1]]
            weight = self.operand("weight", group="params")
            # The head norm is one recorded op. Replay its internal float32
            # kernels on the inference device to expose the intermediate scalars.
            source = torch.tensor(row, device=self.attrs["device"])
            squares = source.square()
            mean = squares.mean()
            rsqrt = (mean + eps).rsqrt()
            mean_sq, inverse = mean.item(), rsqrt.item()
            squared = squares.cpu().numpy()
            norm = (source[dim] * rsqrt).item()
            scaled = np.float32(norm) * weight[dim]
            result = scaled
            formula = f"({row[dim]} / √({mean_sq} + {eps})) × {weight[dim]}"
        else:
            row = self.operand("x", op=self.sibling("rmsnorm.pow2"))[token]
            weight = self.operand("weight", op=self.sibling("rmsnorm.scale"), group="params")
            def recorded(stage):
                return self.operand(op=self.sibling("rmsnorm." + stage), group="outputs")[token]
            squared = recorded("pow2")
            mean_sq, inverse = recorded("mean")[0], recorded("rsqrt")[0]
            norm, scaled = recorded("normalize")[dim], recorded("scale")[dim]
            # Reconstruct this stage from its own inputs. For the explanation of
            # neighboring stages use the actual rounded results passed downstream.
            if self.name == "rmsnorm.pow2":
                result, formula = row[dim] * row[dim], f"{row[dim]}²"
            elif self.name == "rmsnorm.mean":
                result = squared.mean(dtype=np.float64)
                formula = f"Σ x² / {len(row)} = {result}"
            elif self.name == "rmsnorm.rsqrt":
                mean = torch.tensor(mean_sq, device=self.attrs["device"])
                result, formula = (mean + eps).rsqrt().item(), f"1 / √({mean_sq} + {eps})"
            elif self.name == "rmsnorm.normalize":
                result, formula = row[dim] * inverse, f"{row[dim]} × {inverse}"
            else:
                result, formula = norm * weight[dim], f"{norm} × {weight[dim]}"
        rms = np.sqrt(np.float32(mean_sq) + np.float32(eps))
        ids = np.argsort(-squared, kind="stable")[:self.limit]
        return result, dict(kind="rmsnorm", token_idx=token, dim_idx=dim, x_val=row[dim], x_sq=squared[dim],
                            mean_sq=mean_sq, eps=eps, rms=rms, rsqrt=inverse, x_norm=norm,
                            gamma=weight[dim], y_val=scaled, formula_substituted=formula,
                            all_x_sq_top_contributors=[dict(dim_idx=i, x_sq=squared[i]) for i in ids])

    def rope(self):
        head, token, dim = self.coord
        row = self.operand("x")[head, token]
        half = len(row) // 2
        pair = dim % half
        x_a, x_b = row[pair], row[pair + half]
        cos = self.operand("cos")[token, pair]
        sin = self.operand("sin")[token, pair]
        out_a, out_b = x_a * cos - x_b * sin, x_b * cos + x_a * sin
        theta = self.attrs["inv_freqs"][pair]
        if dim < half:
            result, formula = out_a, f"{x_a} × {cos} − {x_b} × {sin}"
        else:
            result, formula = out_b, f"{x_b} × {cos} + {x_a} × {sin}"
        return result, dict(kind="rope", head_idx=head, token_idx=token, pair_idx=pair, dim_a=pair,
                            dim_b=pair + half, x_a=x_a, x_b=x_b, theta=theta, angle=token * theta,
                            cos=cos, sin=sin, out_a=out_a, out_b=out_b, formula_substituted=formula)

    def softmax(self):
        row = self.operand("scores")[self.coord[:-1]].astype(np.float64)
        col = self.coord[-1]
        maximum = row.max()
        shifted = row - maximum
        exponentials = np.exp(shifted)
        total = exponentials.sum()
        probs = exponentials / total
        ids = np.argsort(-probs, kind="stable")[:self.limit]
        return probs[col], dict(kind="softmax", row_coord=self.coord[:-1], col_idx=col,
                                raw_score=row[col], row_max=maximum, shifted=shifted[col],
                                exp_val=exponentials[col], sum_exp=total, prob=probs[col],
                                row_top_entries=[dict(col_idx=i, score=row[i], prob=probs[i]) for i in ids],
                                formula_substituted=f"exp({row[col]} − {maximum}) / {total}")

    def elementwise(self):
        lhs = self.operand()[self.coord]
        rhs, scalar = None, None
        if self.name == "attn.qk_scale":
            scalar = self.attrs["divisor"]
            result, formula = lhs / np.float32(scalar), f"{lhs} / {scalar}"
        elif self.name == "attn.causal_mask":
            scalar = -math.inf if self.coord[-1] > self.coord[-2] else 0.
            result, formula = lhs + np.float32(scalar), f"{lhs} + ({scalar})"
        elif self.name.endswith(".sigmoid"):
            t = np.exp(-abs(float(lhs)))
            result = 1 / (1 + t) if lhs >= 0 else t / (1 + t)
            formula = f"1 / (1 + exp(−({lhs})))"
        else:
            rhs = self.operand(self.op["inputs"][1]["slot"])[self.coord]
            if self.name.startswith("residual.add_"):
                result, formula = lhs + rhs, f"{lhs} + {rhs}"
            else:
                result, formula = lhs * rhs, f"{lhs} × {rhs}"
        return result, dict(kind="elementwise", coord=self.coord, lhs_value=lhs, rhs_value=rhs,
                            scalar_const=scalar, formula_substituted=formula)

    def lookup(self):
        token, dim = self.coord
        token_id = int(self.operand("ids")[token])
        result = self.operand("weight", group="params")[token_id, dim]
        return result, dict(kind="lookup", token_idx=token, token_id=token_id, dim_idx=dim,
                            token_text=self.summary["tokens"][token]["display"], weight_row_index=token_id,
                            formula_substituted=f"嵌入权重[{token_id}, {dim}] = {result}")

    def moe_route(self):
        token, dim = self.coord
        selection = self.sibling("moe.topk_select")
        logits = self.operand(op=self.sibling("moe.router_logits"), group="outputs")[token]
        scores = self.operand("probs", op=selection)
        experts = self.operand("indices", op=selection, group="outputs")[token].astype(int)
        weights = self.operand("weights", op=selection, group="outputs")[token]
        outputs = []
        for expert in experts:
            op = next(op for op in self.summary["ops"] if op["op_type"] == "moe.expert.down_proj"
                      and op["layer_idx"] == self.op["layer_idx"] and op["attributes"]["expert_idx"] == expert)
            row = op["attributes"]["routed_tokens"].index(token)
            activation = self.operand(op=op, group="outputs")
            if dim < activation.shape[-1]:
                outputs.append(activation[row, dim])
        combined = float(np.dot(np.float64(weights), outputs)) if len(outputs) == len(weights) else None
        if self.name == "moe.weighted_combine":
            result = combined
            formula = " + ".join(f"({w} × {x})" for w, x in zip(weights, outputs))
        elif self.slot == "indices":
            # Replicate unsorted top-k on the original device, including tie handling.
            device = selection["attributes"].get("device", "cpu")
            ids = torch.topk(torch.tensor(scores, device=device), len(experts), sorted=False).indices
            result, formula = int(ids[token, dim]), f"TopK(路由概率, {len(experts)})[{dim}].索引"
        else:
            selected = scores[token, experts]
            result = selected[dim]
            formula = f"路由概率[{experts[dim]}] = {result}"
            if selection["attributes"]["norm_topk_prob"]:
                if len(experts) == 1:
                    formula, result = f"{result} − {result} + 1", np.float32(1)
                else:
                    denominator = selected.sum(dtype=np.float64) + 1e-20
                    formula, result = f"{result} / ({denominator})", result / denominator
        return result, dict(kind="moe_route", token_idx=token, dim_idx=dim, expert_logits=logits,
                            expert_probs=scores[token], selected_experts=experts, selected_weights=weights,
                            expert_outputs_at_dim=outputs, combined_value=combined, formula_substituted=formula)

    def reconstruct(self):
        if self.name == "embed_lookup":
            return self.lookup()
        if self.name.startswith("rmsnorm.") or self.name in ("attn.q_norm", "attn.k_norm"):
            return self.rmsnorm()
        if self.name in ("attn.rope_q", "attn.rope_k"):
            return self.rope()
        if self.name in ("moe.topk_select", "moe.weighted_combine"):
            return self.moe_route()
        if self.name in ("attn.softmax_prob", "moe.router_softmax", "sampling.final_probs", "sampling.raw_probs"):
            return self.softmax()
        if self.name.endswith(("_proj", ".proj", "_matmul")) or self.name == "moe.router_logits":
            return self.matmul()
        if self.name.endswith((".sigmoid", ".silu", ".swiglu_mul")) or self.name in (
            "attn.qk_scale", "attn.causal_mask", "residual.add_mlp", "residual.add_attn"
        ):
            return self.elementwise()
        raise ValueError("该算子不支持标量溯源")


def provenance(summary, vault, op_id, output_coord, top_k_contributors=32, *, output_slot=None):
    if type(top_k_contributors) is not int or top_k_contributors < 0:
        raise ValueError("贡献项数量必须为非负整数")
    op = next((op for op in summary["ops"] if op["op_id"] == op_id), None)
    if op is None:
        raise KeyError(op_id)
    cell = _Cell(summary, vault, op, output_coord, top_k_contributors, output_slot)
    with np.errstate(over="ignore", under="ignore", invalid="ignore", divide="ignore"):
        result, fields = cell.reconstruct()
    result = float(result)
    # Absolute error has no numeric meaning for non-finite operands.
    error = abs(result - cell.actual) if math.isfinite(result) and math.isfinite(cell.actual) else None
    fields.update(output_coord=cell.coord, output_slot=cell.slot, output_value=cell.actual,
                  reconstructed_sum=result, numerical_error=error)
    return _safe(fields)
