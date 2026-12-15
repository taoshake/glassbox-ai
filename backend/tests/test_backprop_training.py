from copy import deepcopy
from contextlib import ExitStack
from math import cos, pi

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient

from app.main import create_app
from app.tracer.backward_tracer import traced_modules


@pytest.fixture(params=['cpu'] + (['cuda'] if torch.cuda.is_available() else []))
def env(request):
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        app = create_app()
        with TestClient(app) as client:
            yield client, app.state.runtime, request.param
    finally:
        torch.set_num_threads(threads)


def ok(response):
    assert response.status_code == 200, response.text[:500]
    return response.json()


@pytest.mark.parametrize('apply', [False, True])
def test_backward_adamw(env, apply):
    client, state, device = env
    model_id = state.models.load('minimind-micro-moe' if apply else 'minimind-micro', device=device, vault=state.parameters)['model_id']
    original = state.models.get(model_id)
    reference = deepcopy(original).train()
    text = '我爱数学，数学很有趣'
    ids = torch.tensor([state.tokenizer.encode(text)], device=device)
    expected_forward = {}

    def capture(path):
        def hook(_, args, out):
            value = out[0] if isinstance(out, tuple) else out
            # In particular, freeze attention before the caller adds its residual.
            expected_forward[path] = args[0].detach().clone(), value.detach().clone()
        return hook

    with ExitStack() as hooks:
        for path, _, _, module in traced_modules(reference):
            hooks.enter_context(module.register_forward_hook(capture(path)))
        output = reference(ids, labels=ids)
    expected_forward['loss.cross_entropy'] = output.logits, output.loss
    (output.loss + output.aux_loss).backward()
    name = 'model.layers.0.mlp.gate.weight' if apply else 'model.layers.0.mlp.gate_proj.weight'
    expected = dict(reference.named_parameters())[name]
    raw = expected.grad.clone()
    torch.nn.utils.clip_grad_norm_(reference.parameters(), 0.25)
    old = {key: weight.clone() for key, weight in original.named_parameters()}
    parameter_id = f'{model_id}:param:{name}'
    state.parameters.meta(parameter_id)
    torch.optim.AdamW(reference.parameters(), lr=.001, foreach=False).step()
    if apply:
        # Do not read the historical embedding weights before writing the update.
        before_forward = ok(client.post('/api/traces/forward', json=dict(model_id=model_id, text=text)))
    result = ok(client.post('/api/traces/backward', json=dict(model_id=model_id, text=text, grad_clip=.25, apply_update=apply)))
    assert state.models.weight_state(model_id) == dict(weight_origin='random', training_steps=int(apply), trained_corpus=None)
    assert result['ce_loss'] == pytest.approx(output.loss.item())
    assert result['aux_loss'] == pytest.approx(output.aux_loss.item())
    assert sum(row['nll_loss'] for row in result['per_token_loss'])/len(result['per_token_loss']) == pytest.approx(output.loss.item())
    assert result['grad_global_norm_after_clip'] <= .25001
    ops = result['backward_ops']
    assert [op['block'] for op in ops[:7]] == ['loss', 'lm_head', 'final_norm', 'mlp', 'post_ln', 'self_attn', 'input_ln']
    vault = state.get_vault(result['backward_id'])
    assert ops[0]['forward_input_tensor_id'] == ops[1]['forward_output_tensor_id']
    assert result['tensors'][ops[-1]['forward_input_tensor_id']]['axis_names'] == ['batch', 'token']
    assert result['tensors'][ops[0]['forward_input_tensor_id']]['axis_names'] == ['batch', 'token', 'vocab']
    assert result['tensors'][ops[0]['forward_output_tensor_id']]['axis_names'] == []
    # Check the actual shifted loss and RMSNorm adjoint shown to learners.
    scores = vault.array(ops[0]['forward_input_tensor_id'])[0]
    expected_logits = torch.from_numpy(scores.copy()).softmax(-1)
    expected_logits[:-1] -= torch.nn.functional.one_hot(ids[0, 1:].cpu(), scores.shape[-1])
    expected_logits[-1].zero_()
    expected_logits /= ids.shape[-1] - 1
    np.testing.assert_allclose(vault.array(ops[0]['grad_input_tensor_id'])[0], expected_logits.numpy(),
                               rtol=1e-5, atol=1e-7)
    assert r'\mathbf{1}' in ops[0]['formula_latex']
    assert 'lookup' in ops[-1]['formula_latex']
    assert ('aux' in ops[3]['formula_latex']) == apply
    for op in ops:
        if op['block'] not in {'input_ln', 'post_ln', 'final_norm'}:
            continue
        assert 'r^3' in op['formula_latex']
        x = vault.array(op['forward_input_tensor_id'])
        u = vault.array(op['grad_output_tensor_id']) * old[op['op_id'] + '.weight'].detach().cpu().numpy()
        r = 1 / np.sqrt((x*x).mean(-1, keepdims=True) + original.config.rms_norm_eps)
        expected_input = r*u - r**3*x*(x*u).mean(-1, keepdims=True)
        np.testing.assert_allclose(vault.array(op['grad_input_tensor_id']), expected_input, rtol=2e-5, atol=5e-7)
    for op in ops:
        for slot, expected_tensor in zip(('forward_input_tensor_id', 'forward_output_tensor_id'), expected_forward[op['op_id']]):
            np.testing.assert_allclose(vault.array(op[slot]), expected_tensor.detach().cpu().numpy(), rtol=1e-6, atol=1e-7)
    # Real 3D activation is also available via the same browser-facing binary API.
    attention = next(op for op in ops if op['block'] == 'self_attn')
    response = client.get('/api/tensors/'+attention['forward_output_tensor_id']+'/slice', params={'fixed_axes': '0'})
    assert response.status_code == 200
    np.testing.assert_array_equal(np.frombuffer(response.content, '<f4'),
                                  vault.array(attention['forward_output_tensor_id']).flatten())
    ref = next(param for op in ops for param in op['param_grads'] if param['param_name'] == name)
    response = client.get('/api/tensors/'+ref['grad_tensor_id']+'/slice')
    assert response.status_code == 200
    np.testing.assert_allclose(np.frombuffer(response.content, '<f4'), raw.flatten().cpu().numpy(), atol=1e-6)
    cell_url = '/api/traces/backward/'+result['backward_id']+'/adamw-cell'
    cell = ok(client.post(cell_url, json=dict(param_name=name, coord=[0, 0])))
    assert cell['verification_error'] < 1e-6
    assert cell['w_new'] == pytest.approx(expected[0, 0].item(), abs=1e-7)
    assert cell['w_old']+cell['weight_decay_term']+cell['adam_step_term'] == pytest.approx(cell['w_new'], abs=1e-7)
    assert client.post(cell_url, json=dict(param_name=name, coord=[-1, 0])).status_code == 422
    updates = {row['param_name']: row for row in result['adamw_params']}
    for key, weight in original.named_parameters():
        torch.testing.assert_close(weight, dict(reference.named_parameters())[key] if apply else old[key], atol=1e-6 if apply else 0, rtol=0)
        if apply:
            recorded = state.get_vault(result['backward_id']).array(updates[key]['w_new_tensor_id'])
            np.testing.assert_array_equal(weight.detach().cpu().numpy(), recorded)
        assert weight.grad is None
    np.testing.assert_array_equal(state.parameters.array(parameter_id), dict(original.named_parameters())[name].detach().cpu().numpy())
    if apply:
        after_forward = ok(client.post('/api/traces/forward', json=dict(model_id=model_id, text=text)))
        assert after_forward['training_steps'] == 1
        assert ok(client.get('/api/traces/' + before_forward['trace_id']))['training_steps'] == 0
        token_id = ids[0, 0].item()
        embedding_name = 'model.embed_tokens.weight'
        old_value = old[embedding_name][token_id, 0].item()
        new_value = original.model.embed_tokens.weight[token_id, 0].item()
        assert old_value != new_value
        for trace, snapshot_value in ((before_forward, old_value), (after_forward, new_value)):
            op = next(item for item in trace['ops'] if item['op_type'] == 'embed_lookup')
            weight_id = op['params'][0]['tensor_id']
            response = client.get(f'/api/tensors/{weight_id}/slice', params=dict(
                row_start=token_id, row_end=token_id + 1, col_start=0, col_end=1))
            assert response.status_code == 200
            assert np.frombuffer(response.content, '<f4').item() == snapshot_value
            page = ok(client.post(f"/api/traces/{trace['trace_id']}/ops/{op['op_id']}/provenance",
                                  json=dict(output_coord=[0, 0])))
            assert page['output_value'] == page['reconstructed_sum'] == snapshot_value
            assert page['numerical_error'] == 0.


def test_live_training(env):
    client, state, device = env
    assert len(ok(client.get('/api/training/corpora'))) == 3
    created = ok(client.post('/api/training/sessions', json=dict(device=device, custom_text='春夏秋冬。', lr=.012,
                      batch_size=2, seq_len=8, total_steps=40, snapshot_interval=20)))
    path = '/api/training/sessions/'+created['session_id']
    assert client.post(path+'/step', json={'n': 201}).status_code == 422
    ok(client.post(path+'/step', json={'n': 39}))
    with client.websocket_connect('/api/ws/train/'+created['session_id']) as socket:
        ok(client.post(path+'/control', json={'action': 'start'}))
        events = [socket.receive_json() for _ in range(40)]
    result = ok(client.get(path))
    assert [event['loss'] for event in events] == result['losses']
    assert result['status'] == 'completed' and result['steps'] == list(range(1, 41))
    assert state.models.weight_state(result['model_id']) == dict(weight_origin='random', training_steps=40, trained_corpus='自定义语料')
    assert ok(client.post(path+'/control', json={'action': 'pause'}))['status'] == 'completed'
    assert ok(client.post(path+'/control', json={'action': 'stop'}))['status'] == 'completed'
    assert client.post(path+'/control', json={'action': 'start'}).status_code == 422
    models = {row['model_id']: row for row in ok(client.get('/api/models'))}
    assert '自定义语料' in models[result['model_id']]['name']
    assert models[result['model_id']]['trained_corpus'] == '自定义语料'
    trained_trace = ok(client.post('/api/traces/forward', json=dict(model_id=result['model_id'], text='春夏秋冬。')))
    assert trained_trace['training_steps'] == 40 and trained_trace['trained_corpus'] == '自定义语料'
    first = state.models.load(device=device, vault=state.parameters)
    second = state.models.load(device=device, vault=state.parameters)
    assert first['name'] != second['name'] and second['name'].endswith('#2')
    assert result['losses'][-1] < result['losses'][0] * .4
    assert result['lrs'] == pytest.approx([.012*(.1+.45*(1+cos(pi*step/40))) for step in result['steps']])
    assert all(row['tokens_per_sec'] > 0 and row['sample_text'] for row in events)
    assert [row['step'] for row in ok(client.get(path+'/snapshots'))] == [20, 40]
    weights = []
    for number in (20, 40):
        refs = ok(client.get(path+f'/snapshots/{number}'))['tensors']
        for key in ('model.layers.0.self_attn.q_proj.weight', 'attention'):
            response = client.get('/api/tensors/'+refs[key]['tensor_id']+'/slice', params={'fixed_axes': '0'} if key=='attention' else {})
            assert response.status_code == 200
            array = np.frombuffer(response.content, '<f4')
            if key == 'attention':
                np.testing.assert_allclose(array.reshape(9, 9).sum(1), 1., atol=1e-6)
            else:
                weights.append(array)
    assert not np.array_equal(*weights)
