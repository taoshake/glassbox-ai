import sys
from pathlib import Path
from tempfile import NamedTemporaryFile
from types import ModuleType

import numpy as np
import pytest
import torch
from safetensors.torch import save_file

from app.config import REFERENCE_DIR
from app.models.minimind_presets import config_dict, make_config, presets
from app.models.minimind_ref import MiniMindForCausalLM
from app.models.registry import ModelRegistry
from app.models.tokenizer_wrap import Tokenizer
from app.tracer.vault import TensorVault


DEVICES = [
    "cpu",
    pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="需要 CUDA 设备")),
]


@pytest.fixture(scope="module")
def oracle():
    # Compile the independent checked-in baseline without creating bytecode
    # under reference/. Transformers inspects the defining module at runtime.
    path = REFERENCE_DIR / "model_minimind.py"
    module = ModuleType("_glassbox_test_official_minimind")
    module.__file__ = str(path)
    sys.modules[module.__name__] = module
    try:
        exec(compile(path.read_bytes(), str(path), "exec"), module.__dict__)
        yield module
    finally:
        del sys.modules[module.__name__]


def reference_model(oracle, model, device):
    settings = config_dict(model.config)
    del settings["rope_scaling"]  # Derived by the reference from inference_rope_scaling.
    other = oracle.MiniMindForCausalLM(oracle.MiniMindConfig(**settings))
    other.load_state_dict(model.state_dict(), strict=True)
    return other.to(device)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize(("preset", "overrides"), [
    ("minimind-micro", {}),
    ("minimind-lab", {"tie_word_embeddings": False}),
    ("minimind-micro", {"inference_rope_scaling": True, "max_position_embeddings": 4096}),
    ("minimind-micro-moe", {"num_experts_per_tok": 1, "norm_topk_prob": True}),
    ("minimind-micro-moe", {"num_experts_per_tok": 1, "norm_topk_prob": False}),
    ("minimind-micro-moe", {"num_experts_per_tok": 2, "norm_topk_prob": True}),
    ("minimind-micro-moe", {"num_experts_per_tok": 2, "norm_topk_prob": False}),
], ids=["micro-gqa-tied", "lab-gqa-untied", "yarn", "moe-k1-norm",
        "moe-k1-raw", "moe-k2-norm", "moe-k2-raw"])
@torch.inference_mode()
def test_traced_logits_against_explicit_and_fused_reference(oracle, device, preset, overrides, record_property):
    from app.tracer.minimind_tracer import InstrumentedMiniMind

    registry = ModelRegistry()
    vault = TensorVault()
    summary = registry.load(preset, {"max_position_embeddings": 64, **overrides}, seed=173,
                            device=device, vault=vault)
    model_id = summary["model_id"]
    model = registry.get(model_id)
    assert (model.lm_head.weight is model.model.embed_tokens.weight) == model.config.tie_word_embeddings
    baseline = reference_model(oracle, model, device).eval()
    tokenizer = Tokenizer()
    tokens = tokenizer.tokenize("我爱数学，我爱你。")["tokens"]
    ids = [token["id"] for token in tokens]
    inputs = torch.tensor([ids], device=device)
    assert f"{model_id}:param:model.embed_tokens.weight" in vault
    trace = InstrumentedMiniMind(model, vault, model_id).run(
        ids, tokens, {"temperature": 0.91, "top_k": 13, "top_p": 0.7,
                      "repetition_penalty": 1.5, "do_sample": True, "seed": 22}, text="我爱数学，我爱你。")
    op = next(op for op in trace["ops"] if op["op_type"] == "lm_head.proj")
    traced = vault.array(op["outputs"][0]["tensor_id"])
    for flash in (False, True):
        for layer in baseline.model.layers:
            layer.self_attn.flash = flash
        expected = baseline(inputs).logits[0].cpu().numpy()
        assert traced.dtype == expected.dtype == np.float32
        max_error = float(np.abs(expected - traced).max())
        record_property("fused_max_abs_error" if flash else "explicit_max_abs_error", max_error)
        if flash:
            assert max_error < 1e-4
        else:
            np.testing.assert_array_equal(expected.view(np.uint32), traced.view(np.uint32))

    # Check all filters, their order and the seeded draw against generate().
    for layer in baseline.model.layers:
        layer.self_attn.flash = False
    with torch.random.fork_rng(devices=[torch.cuda.current_device()] if device == "cuda" else []):
        torch.random.default_generator.manual_seed(22)
        if device == "cuda":
            torch.cuda.manual_seed(22)
        generated = baseline.generate(inputs, max_new_tokens=1, temperature=0.91, top_k=13,
                                      top_p=0.7, repetition_penalty=1.5)
    assert trace["ops"][-1]["attributes"]["sampled_token_id"] == int(generated[0, -1])
    if model.config.inference_rope_scaling:
        unscaled, _ = oracle.precompute_freqs_cis(model.config.head_dim, end=4096)
        assert not torch.equal(unscaled[-1], model.model.freqs_cos[-1].cpu())


@pytest.mark.parametrize("device", DEVICES)
def test_kv_cache_auxiliary_loss_and_router_gradient(oracle, device):
    config = make_config("minimind-micro-moe", {"num_experts_per_tok": 1, "flash_attn": False,
                                                 "max_position_embeddings": 32})
    model = MiniMindForCausalLM(config).to(device)
    baseline = reference_model(oracle, model, device)
    ids = torch.tensor([[13, 27, 45, 63], [27, 8, 11, 24]], device=device)
    mask = torch.tensor([[1, 1, 1, 1], [0, 1, 1, 1]], device=device)
    with torch.no_grad():
        model.eval()
        prefix = model(ids[:, :2], attention_mask=mask[:, :2], use_cache=True)
        cached = model(ids[:, 2:], attention_mask=mask, past_key_values=prefix.past_key_values)
        expected = baseline.eval()(ids, attention_mask=mask).logits[:, 2:]
        assert (cached.logits - expected).abs().max().item() < 1e-4
    outputs = []
    grads = []
    for net in (model.train(), baseline.train()):
        result = net(ids, labels=ids)
        assert result.aux_loss.item() > 0
        result.loss.backward()  # Router gradient comes from the top-1 straight-through weight.
        outputs.append(result.aux_loss.detach())
        grad = net.model.layers[0].mlp.gate.weight.grad
        assert grad.abs().max().item() > 0
        grads.append(grad)
    torch.testing.assert_close(outputs[0], outputs[1], rtol=0, atol=1e-7)
    torch.testing.assert_close(grads[0], grads[1], rtol=0, atol=1e-6)


def test_all_preset_counts_match_actual_parameter_shapes(oracle):
    by_name = {row["preset"]: row for row in presets()}
    assert by_name["minimind-3"]["total_params"] == 63_912_192
    assert by_name["minimind-3-moe"]["total_params"] == 198_416_640
    assert by_name["minimind-3-moe"]["active_params"] == 63_936_768
    for row in by_name.values():
        config = {k: v for k, v in row["config"].items() if k != "rope_scaling"}
        # Verify the full 198M-parameter architecture without allocating its weights.
        with torch.device("meta"):
            model = oracle.MiniMindForCausalLM(oracle.MiniMindConfig(**config))
        total = sum(p.numel() for p in model.parameters())
        unused = 0
        if config["use_moe"]:
            for layer in model.model.layers:
                unused += sum(p.numel() for expert in layer.mlp.experts[config["num_experts_per_tok"]:]
                              for p in expert.parameters())
        assert total == row["total_params"] == sum(row["param_count_breakdown"].values())
        assert total - unused == row["active_params"]


@pytest.mark.parametrize("text", ["我爱数学", "Hello, 我爱 AI! 🧮🙂\n\r\n", "aaaa 🧑🏽‍💻",
                                  "", "<|im_start|>user\n<|buffer9|>"])
def test_lossless_tokenization_and_ranked_merge_replay(text):
    tokenizer = Tokenizer()
    if text == "我爱数学":
        assert tokenizer.encode(text) == [463, 2043, 2977]
    for bos in (False, True):
        result = tokenizer.tokenize(text, add_bos=bos, trace_merges=True)
        ids = tokenizer.encode(text, bos)
        assert ids == result["final_ids"] == [t["id"] for t in result["tokens"]]
        assert tokenizer.decode(ids[int(bos):]) == text
        raw = bytes(b for t in result["tokens"][int(bos):] for b in t["utf8_bytes"])
        assert raw == text.encode("utf-8")
        # Replay merges using their recorded byte positions, including repeated pairs.
        pieces = [{p["start_byte"] + i: s for i, s in enumerate(p["symbols"])} for p in result["pieces"]]
        for step in result["merges"]:
            piece = pieces[step["piece_index"]]
            left = step["start_byte"]
            assert piece[left] == step["left"]
            assert piece.pop(left + len(step["left"])) == step["right"]
            assert step["result"] == step["left"] + step["right"]
            piece[left] = step["result"]
        replayed = [tokenizer.backend.token_to_id(piece[i]) for piece in pieces for i in sorted(piece)]
        assert replayed == ids[int(bos):]


def test_checkpoint_loading_and_tied_parameter_views():
    registry = ModelRegistry()
    config = {"num_hidden_layers": 1, "max_position_embeddings": 8}
    first_id = registry.load(config_overrides=config, device="cpu")["model_id"]
    original = registry.get(first_id).state_dict()
    with NamedTemporaryFile(dir=Path(__file__).parent, suffix=".safetensors", delete_on_close=False) as tmp:
        tmp.close()
        save_file({name: value for name, value in original.items() if name != "lm_head.weight"}, tmp.name)
        second_id = registry.load(config_overrides=config, seed=91, device="cpu",
                                  checkpoint_path=tmp.name)["model_id"]
        with pytest.raises(ValueError):
            registry.load(config_overrides={**config, "hidden_size": 64}, device="cpu", checkpoint_path=tmp.name)
    assert registry.weight_state(second_id) == dict(weight_origin='checkpoint', training_steps=0, trained_corpus=None)
    for name, tensor in registry.get(second_id).state_dict().items():
        assert torch.equal(tensor, original[name])
    vault = TensorVault()
    rows = {row["param_name"]: row for row in registry.parameters(second_id, vault)}
    assert rows["lm_head.weight"]["tied_to"] == "model.embed_tokens.weight"
    assert np.shares_memory(vault.array(rows["lm_head.weight"]["tensor_id"]),
                            vault.array(rows["model.embed_tokens.weight"]["tensor_id"]))
    assert len(registry.list()) == 2
