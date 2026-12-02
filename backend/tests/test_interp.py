import math

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient

from app.main import create_app


@pytest.fixture(scope='module', params=['cpu'] + (['cuda'] if torch.cuda.is_available() else []))
def env(request):
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        app = create_app()
        with TestClient(app) as client:
            state = app.state.runtime
            model_id = state.models.load(device=request.param)['model_id']
            yield client, state, model_id
    finally:
        torch.set_num_threads(threads)


def run(env, path, **options):
    client, _, model_id = env
    response = client.post('/api/interp/'+path, json=dict(model_id=model_id, **options))
    assert response.status_code == 200, response.text
    return response.json()


def test_decoding_and_attribution(env):
    _, state, model_id = env
    text = '我爱数学'
    model = state.models.get(model_id)
    ids = torch.tensor([state.tokenizer.encode(text)], device=model.device)
    with torch.no_grad():
        logits = model(ids).logits[0]
    result = run(env, 'logit-lens', text=text)
    assert len(result['grid']) == 1+2*model.config.num_hidden_layers
    assert [cell['top_tokens'][0]['id'] for cell in result['grid'][-1]] == logits.argmax(-1).tolist()
    assert [cell['final_top1_prob'] for cell in result['grid'][-1]] == pytest.approx(logits.softmax(-1).amax(-1).tolist())
    for pos, target in [(-1, None), (0, 42)]:
        attribution = run(env, 'dla', text=text, token_idx=pos, target_token_id=target)
        target = logits[pos].argmax().item() if target is None else target
        assert attribution['actual_logit'] == pytest.approx(logits[pos, target].item())
        assert len(attribution['components']) == 1+model.config.num_hidden_layers*(1+model.config.num_attention_heads)
        assert abs(sum(item['contribution'] for item in attribution['components']) - logits[pos,target].item()) < 1e-3


@pytest.mark.parametrize('different', [False, True])
def test_causal_patch(env, different):
    _, state, model_id = env
    cfg = state.models.get(model_id).config
    result = run(env, 'activation-patching', clean_text='春夏', corrupted_text='冬夏' if different else '春夏')
    for key, shape in [('head_effects', (cfg.num_hidden_layers,cfg.num_attention_heads)), ('mlp_effects', (cfg.num_hidden_layers,)),
                       ('residual_effects', (cfg.num_hidden_layers,len(result['clean_tokens'])))]:
        effects = np.asarray(result[key])
        assert effects.shape == shape
        assert np.any(effects != 0) if different else np.all(effects == 0)
    assert result['contrast_token']['id'] == result['contrast_token_id']
    assert result['contrast_token']['display']
    assert result['residual_effects'][-1][-1] == pytest.approx(result['baseline_clean_score']-result['baseline_corrupted_score'], abs=1e-6)


def test_precision(env):
    result = run(env, 'precision-compare', text='我爱数学')
    assert set(result['results']) == {'fp16', 'bf16', 'int8'}
    for row in result['results'].values():
        assert row['kl_divergence'] >= 0 and len(row['top10']) == 10
        assert row['top1_match'] == (row['top10'][0]['id'] == result['baseline_top10'][0]['id'])
        for error in [*row['layers'], row['logits']]:
            assert 0 < error['max_abs_error'] <= error['l2_error']
            assert 0.9 < error['cosine_similarity'] <= 1.000001
            assert math.isfinite(error['snr_db'])
