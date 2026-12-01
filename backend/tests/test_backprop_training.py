from copy import deepcopy
from math import cos, pi

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient

from app.main import create_app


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
    output = reference(ids, labels=ids)
    (output.loss + output.aux_loss).backward()
    name = 'model.layers.0.mlp.gate.weight' if apply else 'model.layers.0.mlp.gate_proj.weight'
    expected = dict(reference.named_parameters())[name]
    raw = expected.grad.clone()
    torch.nn.utils.clip_grad_norm_(reference.parameters(), 0.25)
    old = {key: weight.clone() for key, weight in original.named_parameters()}
    parameter_id = f'{model_id}:param:{name}'
    state.parameters.meta(parameter_id)
    torch.optim.AdamW(reference.parameters(), lr=.001, foreach=False).step()
    result = ok(client.post('/api/traces/backward', json=dict(model_id=model_id, text=text, grad_clip=.25, apply_update=apply)))
    assert result['ce_loss'] == pytest.approx(output.loss.item())
    assert result['aux_loss'] == pytest.approx(output.aux_loss.item())
    assert sum(row['nll_loss'] for row in result['per_token_loss'])/len(result['per_token_loss']) == pytest.approx(output.loss.item())
    assert result['grad_global_norm_after_clip'] <= .25001
    ops = result['backward_ops']
    assert [op['block'] for op in ops[:7]] == ['loss', 'lm_head', 'final_norm', 'mlp', 'post_ln', 'self_attn', 'input_ln']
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
