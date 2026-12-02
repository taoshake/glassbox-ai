from contextlib import ExitStack
from copy import deepcopy
from math import log10

import torch
from torch.nn import functional as functional

from .backward_tracer import inputs, model_lock
from .minimind_tracer import _candidate_token


def isolate(state, model_id):
    with model_lock(state, model_id):
        return deepcopy(state.models.get(model_id)).eval()


def capture(model, ids):
    values = {}

    def take(key, before=False):
        def hook(module, args, output):
            tensor = args[0] if before else output[0] if isinstance(output, tuple) else output
            values[key] = tensor.detach().clone()
        return hook

    with ExitStack() as stack:
        stack.enter_context(model.model.embed_tokens.register_forward_hook(take('embedding')))
        for index, layer in enumerate(model.model.layers):
            for name, module, before in [('heads', layer.self_attn.o_proj, True),
                                         ('post_attn', layer.post_attention_layernorm, True),
                                         ('mlp', layer.mlp, False), ('post_mlp', layer, False)]:
                stack.enter_context(module.register_forward_hook(take((index, name), before)))
        logits = model(ids).logits[0]
    return logits, values


def candidates(tokenizer, logits, count):
    probs = logits.softmax(-1)
    values, indices = logits.topk(min(count, logits.numel()))
    return [dict(id=index, display=_candidate_token(tokenizer, index)['display'], prob=prob, logit=value)
            for index, value, prob in zip(indices.tolist(), values.tolist(), probs[indices].tolist())]


@torch.no_grad()
def logit_lens(state, body):
    model = isolate(state, body.model_id)
    tokens, ids = inputs(state, model, body.text, body.add_bos)
    final, values = capture(model, ids)
    stages = [('embedding', values['embedding'])]
    for index in range(len(model.model.layers)):
        for stage in (('post_attn', 'post_mlp') if body.include_sublayers else ('post_mlp',)):
            stages.append((f'layer.{index}.{stage}', values[index, stage]))
    grid = []
    for _, residual in stages:
        logits = model.lm_head(model.model.norm(residual))[0]
        probs = logits.softmax(-1)
        entropy = -(probs * logits.log_softmax(-1)).sum(-1)
        final_probs = probs.gather(1, final.argmax(-1, keepdim=True)).flatten()
        grid.append([dict(top_tokens=candidates(state.tokenizer, row, body.top_k), entropy=uncertainty,
                          final_top1_prob=prob) for row, uncertainty, prob in zip(logits, entropy.tolist(), final_probs.tolist())])
    return dict(tokens=tokens, stages=[name for name, _ in stages], grid=grid)


def target_index(logits, requested):
    index = logits.argmax().item() if requested is None else requested
    if not 0 <= index < logits.numel():
        raise ValueError('目标词元编号超出模型词表')
    return index


@torch.no_grad()
def dla(state, body):
    model = isolate(state, body.model_id)
    tokens, ids = inputs(state, model, body.text, body.add_bos)
    if not -len(tokens) <= body.token_idx < len(tokens):
        raise ValueError('词元位置越界')
    logits, values = capture(model, ids)
    pos = body.token_idx
    target = target_index(logits[pos], body.target_token_id)
    layers = model.model.layers
    final = values[len(layers)-1, 'post_mlp'][0, pos]
    norm = model.model.norm
    direction = model.lm_head.weight[target] * norm.weight * (final.square().mean()+norm.eps).rsqrt()
    components = []

    def append(name, value, layer=None, head=None):
        components.append(dict(name=name, layer_idx=layer, head_idx=head, contribution=value.dot(direction).item()))

    append('embedding', values['embedding'][0, pos])
    for index, layer in enumerate(layers):
        width = layer.self_attn.head_dim
        for head, vector in enumerate(values[index, 'heads'][0, pos].split(width)):
            append('attention_head', layer.self_attn.o_proj.weight[:, head*width:(head+1)*width] @ vector, index, head)
        append('mlp', values[index, 'mlp'][0, pos], index)
    total = sum(item['contribution'] for item in components)
    actual = logits[pos, target].item()
    return dict(tokens=tokens, target_token=_candidate_token(state.tokenizer, target), actual_logit=actual,
                components=components, sum_of_components=total, reconstruction_error=abs(actual-total))


@torch.no_grad()
def activation_patching(state, body):
    model = isolate(state, body.model_id)
    clean_tokens, clean_ids = inputs(state, model, body.clean_text, body.add_bos)
    corrupted_tokens, corrupted_ids = inputs(state, model, body.corrupted_text, body.add_bos)
    if clean_ids.shape != corrupted_ids.shape:
        raise ValueError('修补需要两段文本的词元数量相同')
    clean, values = capture(model, clean_ids)
    corrupt = model(corrupted_ids).logits[0, -1]
    target = target_index(clean[-1], body.target_token_id)
    alternatives = corrupt.clone()
    alternatives[target] = -torch.inf
    foil = alternatives.argmax().item()

    def score(logits):
        return (logits[target] - logits[foil] if body.metric == 'logit_diff' else logits[target]).item()

    base = score(corrupt)

    def effect(handle):
        with handle:
            return score(model(corrupted_ids).logits[0, -1]) - base

    heads, mlps, residuals = [], [], []
    for index, layer in enumerate(model.model.layers):
        width = layer.self_attn.head_dim
        heads.append([])
        for head in range(layer.self_attn.n_local_heads):
            def patch_head(_, args):
                output = args[0].clone()
                cols = slice(head*width, (head+1)*width)
                output[..., cols] = values[index, 'heads'][..., cols]
                return (output,)
            heads[-1].append(effect(layer.self_attn.o_proj.register_forward_pre_hook(patch_head)))
        mlps.append(effect(layer.mlp.register_forward_hook(lambda *_: values[index, 'mlp'])))
        residuals.append([])
        for pos in range(len(clean_tokens)):
            def patch_position(_, args, result):
                output = result[0].clone()
                output[:, pos] = values[index, 'post_mlp'][:, pos]
                return output, result[1]
            residuals[-1].append(effect(layer.register_forward_hook(patch_position)))
    return dict(clean_tokens=clean_tokens, corrupted_tokens=corrupted_tokens, target_token=_candidate_token(state.tokenizer, target),
                contrast_token=_candidate_token(state.tokenizer, foil), contrast_token_id=foil, metric=body.metric,
                baseline_clean_score=score(clean[-1]), baseline_corrupted_score=base,
                head_effects=heads, mlp_effects=mlps, residual_effects=residuals)


def errors(reference, value):
    base, trial = reference.flatten().double(), value.flatten().double()
    difference = base - trial
    noise, signal = difference.norm().item(), base.norm().item()
    return dict(l2_error=noise, max_abs_error=difference.abs().max().item(),
                cosine_similarity=functional.cosine_similarity(base, trial, dim=0).item(),
                snr_db=20*log10(signal/noise) if noise and signal else None,
                snr_special=None if noise and signal else '+inf' if signal else '-inf' if noise else 'nan')


@torch.no_grad()
def precision_compare(state, body):
    model = isolate(state, body.model_id)
    tokens, ids = inputs(state, model, body.text, body.add_bos)
    reference, baseline = capture(model, ids)
    results = {}
    for precision in dict.fromkeys(body.precisions):
        trial = deepcopy(model)
        if precision == 'int8':
            for weight in trial.parameters():
                if weight.ndim == 2:
                    scale = weight.abs().amax(dim=1, keepdim=True)/127
                    quantized = (weight / torch.where(scale == 0, 1., scale)).round().clamp(-127, 127).to(torch.int8)
                    weight.copy_(quantized.float()*scale)
        else:
            trial.to(dtype={'bf16': torch.bfloat16, 'fp16': torch.float16}[precision])
        logits, values = capture(trial, ids)
        logits = logits.float()
        log_ref, log_trial = reference[-1].double().log_softmax(-1), logits[-1].double().log_softmax(-1)
        results[precision] = dict(layers=[dict(layer_idx=index, **errors(baseline[index, 'post_mlp'], values[index, 'post_mlp']))
                                          for index in range(len(model.model.layers))], logits=errors(reference, logits),
                                  kl_divergence=(log_ref.exp()*(log_ref-log_trial)).sum().item(),
                                  top1_match=logits[-1].argmax().item()==reference[-1].argmax().item(),
                                  top10=candidates(state.tokenizer, logits[-1], 10))
    return dict(tokens=tokens, baseline='fp32', baseline_top10=candidates(state.tokenizer, reference[-1], 10), results=results)
