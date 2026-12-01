import torch

from .minimind_tracer import _candidate_token
from .vault import json_number, tensor_stats


def parameters(model):
    return dict(model.named_parameters(remove_duplicate=False))


def norm_curve(values):
    return {"min": values.min().item(), "max": values.max().item(),
            "mean": values.mean().item(), "std": values.std(correction=0).item(),
            "values": values[:512].tolist()}


@torch.inference_mode()
def spectrum(model, name, max_rank):
    weight = parameters(model)[name].detach().cpu()
    result = {"param_name": name, "shape": list(weight.shape), "is_1d": weight.ndim == 1}
    if weight.ndim == 1:
        return {**result, "stats": tensor_stats(weight.numpy()),
                "values_preview": [json_number(value) for value in weight[:512]]}
    if weight.ndim != 2 or not weight.isfinite().all():
        raise ValueError("奇异值分解需要有限的二维权重矩阵")
    matrix = weight.double()
    singular = torch.linalg.svdvals(matrix)
    energy = singular.square()
    total = energy.sum()
    probabilities = singular[singular > 0] / singular.sum()
    cumulative = (energy.cumsum(0) / total).clamp(max=1) if total else energy
    return {**result, "rank_total": len(singular), "singular_values": singular[:max_rank].tolist(),
            "cumulative_energy": cumulative[:max_rank].tolist(),
            "effective_rank": (-(probabilities * probabilities.log()).sum()).exp().item() if total else 0.,
            "spectral_norm": singular[0].item(), "frobenius_norm": total.sqrt().item(),
            "condition_number": (singular[0] / singular[-1].clamp_min(1e-12)).item(),
            "row_norms": norm_curve(matrix.norm(dim=1)), "col_norms": norm_curve(matrix.norm(dim=0))}


@torch.inference_mode()
def neighbors(model, tokenizer, token_id, text, top_k):
    if (text is None) == (token_id is None):
        raise ValueError("请提供词元编号或文本，两者只能选一个")
    if text is not None:
        ids = tokenizer.encode(text, False)
        if not ids:
            raise ValueError("文本未编码出词元")
        token_id = ids[0]
    matrix = model.model.embed_tokens.weight.detach().double()
    if not 0 <= token_id < len(matrix):
        raise ValueError("词元编号超出模型词表")
    if not matrix.isfinite().all():
        raise ValueError("词嵌入包含非有限值")
    norms = matrix.norm(dim=1)
    products = norms * norms[token_id]
    cosine = torch.where(products > 0, (matrix @ matrix[token_id]) / products, 0.).clamp(-1, 1)
    distances = (matrix - matrix[token_id]).norm(dim=1)
    indices = torch.arange(len(matrix), device=matrix.device)
    self_first = torch.cat((indices[token_id:token_id + 1], indices[indices != token_id]))
    order = self_first[cosine[self_first].argsort(descending=True, stable=True)]

    def describe(index):
        token = _candidate_token(tokenizer, index)
        return {"token_id": index, "token": token["token"], "display": token["display"],
                "cosine_similarity": cosine[index].item(), "l2_distance": distances[index].item(),
                "norm": norms[index].item()}

    return {"token_id": token_id, "neighbors": [describe(index) for index in order[:top_k].tolist()],
            "farthest": [describe(index) for index in order[-5:].flip([0]).tolist()]}


def parameter_usage(model, summary, name):
    weights = parameters(model)
    target = weights[name]
    aliases = {key for key, value in weights.items() if value is target}
    fields = ("op_id", "op_index", "op_type", "display_name", "layer_idx", "block")
    ops = [{**{key: op[key] for key in fields}, "output_tensor_id": op["outputs"][0]["tensor_id"]}
           for op in summary["ops"] if any(param["param_name"] in aliases for param in op["params"])]
    return {"trace_id": summary["trace_id"], "param_name": name, "ops": ops}
