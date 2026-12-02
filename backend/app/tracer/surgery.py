from copy import deepcopy
from uuid import uuid4

import torch

from ..models.registry import register_parameters
from .minimind_tracer import InstrumentedMiniMind, _candidate_token, _Recording
from .param_analysis import parameters
from .vault import TensorVault


def apply_edit(tensor, edit):
    target = tensor
    if edit.coord is not None:
        if len(edit.coord) != tensor.ndim or any(index >= size for index, size in zip(edit.coord, tensor.shape)):
            raise ValueError("编辑坐标超出目标张量范围")
        target = tensor[tuple(edit.coord)]
    if edit.mode == "set":
        target.fill_(edit.value)
    elif edit.mode == "add":
        target.add_(edit.value)
    else:
        target.mul_(edit.value)


class SurgeryRecording(_Recording):
    def __init__(self, model, vault, request, tokenizer):
        super().__init__(model, vault, request.model_id)
        self.request = request
        self.tokenizer = tokenizer
        self.modified = set()
        self.hits = set()
        self.sample_override = None

    def sample(self, logits, ids, settings):
        result = super().sample(logits, ids, settings)
        return self.sample_override or result

    def emit(self, kind, inputs, outputs, axes, **options):
        slot = next(iter(outputs))
        original = outputs[slot]
        value = original
        attrs = options.get("attrs") or {}

        def changed(input_name):
            return inputs[input_name].tensor_id in self.modified

        if kind in {"attn.rope_q", "attn.rope_k"} and changed("cos"):
            source = inputs["x"].data
            first, second = source.chunk(2, dim=-1)
            value = source * inputs["cos"].data + torch.cat((-second, first), -1) * inputs["sin"].data
        if kind == "attn.softmax_prob" and changed("exp"):
            exponent = inputs["exp"].data
            value = exponent / exponent.sum(-1, keepdim=True)
        if kind.endswith(".silu") and changed("sigmoid"):
            value = inputs["gate"].data * inputs["sigmoid"].data
        if kind == "sampling.final_probs" and changed("scores"):
            value = inputs["scores"].data.softmax(-1)

        for index, edit in enumerate(self.request.activation_edits):
            if (edit.op_type, edit.layer_idx) == (kind, self.layer):
                value = value.clone()
                apply_edit(value, edit)
                self.hits.add(index)
        for ablation in self.request.ablations:
            if ablation.layer_idx != self.layer:
                continue
            if kind == "attn.pv_matmul" and ablation.kind == "head":
                value = value.clone()
                value[ablation.head_idx].zero_()
            elif ((kind == "attn.o_proj" and ablation.kind in {"layer", "attn"})
                  or (kind in {"ffn.down_proj", "moe.weighted_combine"} and ablation.kind in {"layer", "mlp"})
                  or (kind == "moe.expert.down_proj" and ablation.kind == "expert"
                      and attrs["expert_idx"] == ablation.expert_idx)):
                value = torch.zeros_like(value)

        modified = value is not original
        if modified and kind == "moe.topk_select":
            original.copy_(value)
        if modified and kind == "sampling.final_probs":
            if not value.isfinite().all() or value.min() < 0 or value.sum() <= 0:
                raise ValueError("干预后的采样概率必须非负、有限且总和大于零")
            sampling = self.request.sampling
            if sampling.do_sample:
                generator = torch.Generator(device=value.device).manual_seed(sampling.seed)
                selected = torch.multinomial(value, 1, generator=generator).item()
            else:
                selected = value.argmax().item()
            token = _candidate_token(self.tokenizer, selected)
            top = value.topk(min(20, len(value)))
            attrs = {"sampled_token_id": selected, "sampled_token_text": token["display"],
                     "sampled_prob": value[selected].item(), "top_candidates": [
                         {**_candidate_token(self.tokenizer, index), "prob": prob}
                         for index, prob in zip(top.indices.tolist(), top.values.tolist())]}
            options["attrs"] = attrs
            self.sample_override = {**token, **attrs, "prob": attrs["sampled_prob"]}
        result = super().emit(kind, inputs, {**outputs, slot: value}, axes, **options)
        if modified or (kind == "attn.softmax_exp" and changed("row_max")):
            self.modified.add(result[slot].tensor_id)
        if modified:
            self.ops[-1]["supports_provenance"] = False
            self.ops[-1]["attributes"] = {**self.ops[-1]["attributes"], "surgery_modified": True}
        return result


def checkpoints(summary):
    return {(op["op_type"], op["layer_idx"], op["block"]): op["outputs"][0]["tensor_id"]
            for op in summary["ops"] if op["op_type"] in {
                "embed_lookup", "residual.add_attn", "residual.add_mlp", "lm_head.proj"}
            or (op["block"] == "final_norm" and op["op_type"] == "rmsnorm.scale")}


def last_logits(summary):
    raw = next(op for op in summary["ops"] if op["op_type"] == "sampling.raw_probs")
    return raw["inputs"][0]["tensor_id"]


def compare(state, baseline, edited):
    before, left = baseline
    after, right = edited
    group = f"surgery_{uuid4().hex}"
    deltas = TensorVault(parent=left)
    after_points = checkpoints(after)
    layers = []
    for key, tensor_id in checkpoints(before).items():
        delta = deltas.delta(tensor_id, after_points[key], f"{group}:checkpoint_{len(layers)}", other_vault=right)
        layers.append({"op_type": key[0], "layer_idx": key[1], "block": key[2], **delta})
    first, second = last_logits(before), last_logits(after)
    delta = deltas.delta(first, second, f"{group}:last_logits", other_vault=right)
    logits = [torch.tensor(vault.array(key)) for vault, key in ((left, first), (right, second))]
    if not all(values.isfinite().all() for values in logits):
        raise ValueError("末词元的输出分数包含非有限值，无法比较")
    device = state.models.get(before["model_id"]).device
    probs = [values.to(device).softmax(-1).cpu() for values in logits]
    changes = probs[1].double() - probs[0].double()

    def token(index):
        return _candidate_token(state.tokenizer, index)

    def change(index):
        old, new = [values[index].item() for values in logits]
        return {"token_id": index, "display": token(index)["display"], "baseline_logit": old,
                "edited_logit": new, "logit_delta": new - old, "baseline_prob": probs[0][index].item(),
                "edited_prob": probs[1][index].item(), "prob_delta": changes[index].item()}

    def top(values):
        return [{**token(index), "token_id": index, "prob": values[index].item()}
                for index in values.argsort(descending=True, stable=True)[:10].tolist()]

    order = changes.argsort(descending=True, stable=True)
    increases = order[changes[order] > 0][:15]
    decreases = order[changes[order] < 0].flip([0])[:15]
    delta.update(top_increases=[change(index) for index in increases.tolist()],
                 top_decreases=[change(index) for index in decreases.tolist()])
    deltas.parent = None
    state.publish_vault(group, deltas)
    return {"baseline_trace_id": before["trace_id"], "edited_trace_id": after["trace_id"],
            "layer_diffs": layers, "logit_diff": delta, "baseline_top_tokens": top(probs[0]),
            "edited_top_tokens": top(probs[1])}


@torch.inference_mode()
def run_surgery(state, request):
    model = state.models.get(request.model_id)
    config = model.config
    for ablation in request.ablations:
        if (ablation.layer_idx >= config.num_hidden_layers
                or (ablation.kind == "head" and ablation.head_idx >= config.num_attention_heads)
                or (ablation.kind == "expert" and (not config.use_moe or ablation.expert_idx >= config.num_experts))):
            raise ValueError("消融目标不在模型的层、注意力头或专家范围内")
    tokens = state.tokenizer.tokenize(request.text, request.add_bos)["tokens"]
    ids = [token["id"] for token in tokens]
    args = (ids, tokens, request.sampling.model_dump(), request.text)
    if request.baseline_trace_id is not None:
        baseline = state.trace(request.baseline_trace_id)
        before = baseline[0]
        if (before["model_id"] != request.model_id or before["text"] != request.text
                or before["tokens"] != tokens or before.get("surgery_edited")):
            raise ValueError("基线追踪必须是相同模型与输入词元的未干预追踪")
    else:
        left = TensorVault(parent=state.parameters)
        baseline = InstrumentedMiniMind(model, left, request.model_id).run(*args), left
    right = TensorVault(parent=state.parameters)
    if request.weight_edits:
        model = deepcopy(model)
        weights = parameters(model)
        for edit in request.weight_edits:
            apply_edit(weights[edit.param_name], edit)
    recording = SurgeryRecording(model, right, request, state.tokenizer)
    if request.weight_edits:
        recording.model_id = recording.trace_id
        register_parameters(model, recording.trace_id, right)
    edited = recording.forward(*args)
    edited.update(model_id=request.model_id, surgery_edited=True)
    edited.update(state.models.weight_state(request.model_id))
    if request.baseline_trace_id is None:
        baseline[0].update(state.models.weight_state(request.model_id))
    if len(recording.hits) != len(request.activation_edits):
        raise ValueError("指定层中没有执行目标激活算子")
    result = compare(state, baseline, (edited, right))
    state.publish_trace(*baseline)
    state.publish_trace(edited, right)
    return {**result, "applied_edits_summary": {key: len(getattr(request, key)) for key in
                                               ("weight_edits", "activation_edits", "ablations")}}
