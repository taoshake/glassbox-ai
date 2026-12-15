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


def backward_lessons(config):
    """Formulas describe each hook's own input gradient, before clipping."""
    shared = '这里与词表投影共享权重，记录的参数梯度还包含另一条支路的贡献。' if config.tie_word_embeddings else ''
    mlp = ('前馈网络 (Feed-Forward)', r'g_X=J_{\mathrm{FFN}}(X)^\top g_Y',
           '输出梯度沿下投影回到逐项乘法。门控和上投影两条支路传回的梯度在同一输入上相加。')
    if config.use_moe:
        formula = r'g_X=J_{\mathrm{MoE}}(X)^\top g_Y'
        explanation = '按本次选中的专家回传梯度，在各词元的输入位置合并。'
        if config.router_aux_loss_coef > 0:
            formula += r'+\nabla_X L_{\mathrm{aux}}'
            explanation += '本层的路由辅助损失也会通过路由器给输入贡献梯度。'
        else:
            explanation += '这次未启用路由辅助损失。'
        mlp = ('混合专家前馈 (MoE)', formula, explanation)

    norm = (r'\begin{aligned}u&=\gamma\odot g_y,\quad r=(\mathrm{mean}(x^2)+\epsilon)^{-1/2}\\'
            r'g_x&=r\,u-\frac{r^3}{D}x(x^\top u)\end{aligned}')
    norm_rule = '每行的 D 个分量共用倍数 r，反传时还要计入每个分量对 r 的影响。'
    return {
        'loss': ('交叉熵 (Cross Entropy)', r'g_{ti}=\frac{p_{ti}-\mathbf{1}[i=y_t]}{N},\quad t<N',
                 '用位置 t 的概率减去正确答案标记，再除以预测位置数 N（词元数减一）。'
                 '候选 i 等于下一词元编号时标记为 1，其余为 0。最后一个位置没有下一个目标，分数梯度为 0。'),
        'lm_head': ('词表投影 (LM Head)', r'g_X=g_Y W,\quad g_W^{\mathrm{proj}}=g_Y^\top X',
                    '每行候选分数的梯度乘以词表权重，传回隐藏向量。各位置的输入还共同决定投影权重的梯度。' + shared),
        'final_norm': ('最终归一化 (RMSNorm)', norm, '把词表投影传来的梯度乘以逐维权重 γ。' + norm_rule),
        'mlp': mlp,
        'post_ln': ('前馈前归一化 (RMSNorm)', norm, '把前馈分支传来的梯度乘以逐维权重 γ。' + norm_rule),
        'self_attn': ('自注意力 (Self-Attention)', r'g_X=J_{\mathrm{attn}}(X)^\top g_Y',
                      '输出端的梯度经各个头传回查询、键和值。'
                      '把三个分支对同一输入的贡献相加，就得到注意力模块的输入梯度。'),
        'input_ln': ('注意力前归一化 (RMSNorm)', norm, '把注意力分支传来的梯度乘以逐维权重 γ。' + norm_rule),
        'embed_tokens': ('词嵌入 (Embedding)', r'g_{E_i}^{\mathrm{lookup}}=\sum_{t:\,i_t=i}g_{Y_t}',
                         '词元编号只负责选行。相同编号在各位置收到的梯度相加，得到查表支路对该行权重的贡献。' + shared),
    }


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

    lessons = backward_lessons(model.config)

    def node(path, layer, block, grad_out, grad_in, params, forward_in, forward_out):
        label, formula, explanation = lessons[block]
        ops.append(dict(op_index=len(ops), op_id=path, name=label, layer_idx=layer, block=block,
                        formula_latex=formula, zh_explain=explanation,
                        grad_output_tensor_id=grad_out, grad_input_tensor_id=grad_in, param_grads=params,
                        forward_input_tensor_id=forward_in, forward_output_tensor_id=forward_out))

    logits_grad = save('loss:logits', result.logits.grad, axes=LOGIT_AXES)
    node('loss.cross_entropy', None, 'loss', save('loss:seed', torch.ones_like(ce)),
         logits_grad, [], records['lm_head']['forward_output'], save('forward:cross_entropy', ce, 'activation'))
    for path, layer, block, module in reversed(modules):
        record = records[path]
        node(path, layer, block,
             logits_grad if block == 'lm_head' else save(f'{path}:out', record['output'].grad, axes=HIDDEN_AXES),
             save(f'{path}:in', record['input'].grad, axes=HIDDEN_AXES) if 'input' in record else None,
             [raw[canonical[id(weight)]] for weight in module.parameters() if weight.requires_grad],
             record['forward_input'], record['forward_output'])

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
