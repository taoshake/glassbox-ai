from contextlib import ExitStack
from copy import deepcopy
from threading import RLock
from uuid import uuid4

import torch
from torch.nn import functional as functional

from .vault import TensorVault


def model_lock(state, model_id):
    return state.extension(f'wave1c.lock:{model_id}', RLock)


def inputs(state, model, text, add_bos=False):
    tokens = state.tokenizer.tokenize(text, add_bos, False)['tokens']
    ids = [token['id'] for token in tokens]
    if not ids or len(ids) > model.config.max_position_embeddings or max(ids) >= model.config.vocab_size:
        raise ValueError('词元序列为空、超出上下文长度或不在模型词表内')
    return tokens, torch.tensor([ids], device=model.device)


def traced_modules(model):
    yield 'model.embed_tokens', None, 'embed_tokens', model.model.embed_tokens
    for index, layer in enumerate(model.model.layers):
        for path, block in [('input_layernorm', 'input_ln'), ('self_attn', 'self_attn'),
                            ('post_attention_layernorm', 'post_ln'), ('mlp', 'mlp')]:
            yield f'model.layers.{index}.{path}', index, block, getattr(layer, path)
    yield 'model.norm', None, 'final_norm', model.model.norm
    yield 'lm_head', None, 'lm_head', model.lm_head


HIDDEN_AXES = ('batch', 'token', 'hidden')
LOGIT_AXES = ('batch', 'token', 'vocab')
TOKEN_AXES = ('batch', 'token')


def instrument(stack, module, path, block, record, save_forward):
    input_axes = TOKEN_AXES if block == 'embed_tokens' else HIDDEN_AXES
    output_axes = LOGIT_AXES if block == 'lm_head' else HIDDEN_AXES

    def before(_, args):
        record['forward_input'] = save_forward(f'{path}:input', args[0], input_axes,
                                               'input' if block == 'embed_tokens' else 'activation')
        if args[0].requires_grad:
            branch = args[0].clone()
            branch.retain_grad()
            record['input'] = branch
            return (branch, *args[1:])

    def after(_, args, output):
        value = output[0] if isinstance(output, tuple) else output
        # Capture here: MiniMind adds the residual to the attention result in place.
        record['forward_output'] = save_forward(f'{path}:output', value, output_axes,
                                                'logits' if block == 'lm_head' else 'activation')
        value.retain_grad()
        record['output'] = value
        return (value.clone(), *output[1:]) if isinstance(output, tuple) else value

    stack.enter_context(module.register_forward_pre_hook(before))
    stack.enter_context(module.register_forward_hook(after))


def run_backward(state, body):
    original = state.models.get(body.model_id)
    with model_lock(state, body.model_id):
        model = deepcopy(original).train()
        summary, vault = trace_step(state, model, body)
        if body.apply_update:
            state.parameters.freeze_parameter_snapshots(f'{body.model_id}:')
            original.load_state_dict(model.state_dict())
            state.models.record_update(body.model_id)
            state.parameters.invalidate_parameters(f'{body.model_id}:')
    state.publish_vault(summary['backward_id'], vault)
    return summary


def trace_step(state, model, body):
    tokens, ids = inputs(state, model, body.text, body.add_bos)
    if ids.size(1) < 2:
        raise ValueError('反向传播至少需要两个词元')
    owner = f'bwd_{uuid4().hex}'
    vault, tensors = TensorVault(), {}

    def save(name, value, role='gradient', axes=None):
        tensor_id = f'{owner}:{name}'
        if axes is None:
            axes = {0: [], 1: ['feature'], 2: ['row', 'column'], 3: ['batch', 'token', 'feature']}[value.ndim]
        vault.add(tensor_id, value, name, axes, role)
        tensors[tensor_id] = vault.meta(tensor_id)
        return tensor_id

    forward_refs = {}

    def save_forward(name, value, axes, role):
        # Adjacent modules often consume the previous module's exact output. Keep
        # the object and its mutation version so an updated value gets a new ref.
        key = (value, value._version, axes, role)
        if key not in forward_refs:
            forward_refs[key] = save(f'forward:{name}', value, role, axes)
        return forward_refs[key]

    model.zero_grad(set_to_none=True)
    modules = list(traced_modules(model))
    records = {path: {} for path, *_ in modules}
    with ExitStack() as stack:
        for path, _, block, module in modules:
            instrument(stack, module, path, block, records[path], save_forward)
        result = model(ids, labels=ids)
        losses = functional.cross_entropy(result.logits[0, :-1].detach(), ids[0, 1:], reduction='none')
        ce = result.loss
        total = ce + result.aux_loss
        total.backward()

    named = dict(model.named_parameters())
    canonical = {id(weight): name for name, weight in named.items()}
    raw = {name: dict(param_name=name, grad_tensor_id=save(f'raw:{name}', weight.grad),
                      grad_l2_norm=weight.grad.norm().item(), grad_max_abs=weight.grad.abs().max().item())
           for name, weight in named.items() if weight.requires_grad}
    ops = []

    def node(path, layer, block, label, grad_out, grad_in, params, formula, forward_in, forward_out):
        ops.append(dict(op_index=len(ops), op_id=path, name=label, layer_idx=layer, block=block,
                        formula_latex=formula, zh_explain=f'沿{label}回传损失梯度。',
                        grad_output_tensor_id=grad_out, grad_input_tensor_id=grad_in, param_grads=params,
                        forward_input_tensor_id=forward_in, forward_output_tensor_id=forward_out))

    logits_grad = save('loss:logits', result.logits.grad, axes=LOGIT_AXES)
    node('loss.cross_entropy', None, 'loss', '交叉熵 (Cross Entropy)', save('loss:seed', torch.ones_like(ce)),
         logits_grad, [], r'(p-y)/N', records['lm_head']['forward_output'], save('forward:cross_entropy', ce, 'activation'))
    labels = dict(mlp='前馈网络', self_attn='自注意力', input_ln='输入归一化', post_ln='注意力后归一化',
                  final_norm='最终归一化', lm_head='词表投影', embed_tokens='词嵌入')
    for path, layer, block, module in reversed(modules):
        record = records[path]
        node(path, layer, block, f'{labels[block]} ({block})',
             logits_grad if block == 'lm_head' else save(f'{path}:out', record['output'].grad, axes=HIDDEN_AXES),
             save(f'{path}:in', record['input'].grad, axes=HIDDEN_AXES) if 'input' in record else None,
             [raw[canonical[id(weight)]] for weight in module.parameters() if weight.requires_grad],
             r'\nabla_x L=J_f(x)^T\nabla_y L', record['forward_input'], record['forward_output'])

    before = torch.nn.utils.clip_grad_norm_(model.parameters(), body.grad_clip, error_if_nonfinite=True).item()
    after = torch.stack([weight.grad.norm() for weight in named.values() if weight.requires_grad]).norm().item()
    optimizer = torch.optim.AdamW(model.parameters(), lr=body.lr, betas=(body.beta1, body.beta2),
                                  eps=body.eps, weight_decay=body.weight_decay, foreach=False)
    old = {}
    for name, weight in named.items():
        if weight.requires_grad:
            old[name] = weight.detach().clone()
            optimizer.state[weight].update(step=torch.tensor(float(body.step_num - 1)),
                                           exp_avg=torch.zeros_like(weight), exp_avg_sq=torch.zeros_like(weight))
    optimizer.step()
    params = {}
    for name, previous in old.items():
        weight = named[name].detach()
        grad = named[name].grad
        moments = optimizer.state[named[name]]
        delta = weight - previous
        norm = previous.norm().item()
        update = delta.norm().item()
        params[name] = dict(param_name=name, shape=list(weight.shape), grad_norm=grad.norm().item(),
                            update_norm=update, update_to_weight_ratio=update / norm if norm else None)
        for key, value in [('w_old', previous), ('grad', grad), ('m', moments['exp_avg']),
                           ('v', moments['exp_avg_sq']), ('delta_w', delta), ('w_new', weight)]:
            params[name][key+'_tensor_id'] = save(f'{name}:{key}', value, 'gradient' if key == 'grad' else 'buffer')
    vault.adamw = (body, params)
    probabilities = result.logits[0, :-1].detach().softmax(-1).gather(1, ids[0, 1:, None]).flatten().tolist()
    return dict(backward_id=owner, model_id=body.model_id, text=body.text, tokens=tokens, ce_loss=ce.item(),
                aux_loss=result.aux_loss.item(), total_loss=total.item(),
                per_token_loss=[dict(target_token=token, target_prob=prob, nll_loss=loss) for token, prob, loss in
                                zip(tokens[1:], probabilities, losses.tolist())], backward_ops=ops,
                grad_global_norm_before_clip=before, grad_global_norm_after_clip=after,
                clip_coef=min(1., body.grad_clip/(before+1e-6)), adamw_params=list(params.values()), tensors=tensors), vault


def adamw_cell(vault, request):
    if not hasattr(vault, 'adamw'):
        raise KeyError('找不到反向追踪')
    options, params = vault.adamw
    param = params[request.param_name]
    if len(request.coord) != len(param['shape']) or any(not 0 <= index < size for index, size in zip(request.coord, param['shape'])):
        raise ValueError('参数坐标越界')
    cell = {key: float(vault.array(param[key+'_tensor_id'])[tuple(request.coord)])
            for key in ['w_old', 'grad', 'm', 'v', 'delta_w', 'w_new']}
    cell.update(options.model_dump(include={'lr', 'beta1', 'beta2', 'eps', 'weight_decay', 'step_num'}))
    cell['m_hat'] = cell['m'] / (1-options.beta1**options.step_num)
    cell['v_hat'] = cell['v'] / (1-options.beta2**options.step_num)
    cell['weight_decay_term'] = -options.lr * options.weight_decay * cell['w_old']
    cell['adam_step_term'] = -options.lr * cell['m_hat'] / (cell['v_hat']**0.5 + options.eps)
    cell['verification_error'] = abs(cell['w_old'] + cell['delta_w'] - cell['w_new'])
    cell['formula_substituted'] = '{w_old} + ({weight_decay_term}) + ({adam_step_term}) ≈ {w_new}'.format(**cell)
    return cell
