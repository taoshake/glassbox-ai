"""Loaded MiniMind instances and named views of their state dictionaries."""

from pathlib import Path
from pickle import UnpicklingError
from threading import Lock
from uuid import uuid4

import torch
from safetensors import SafetensorError
from safetensors.torch import load_file

from ..config import resolve_device
from .minimind_presets import config_dict, make_config, parameter_counts
from .minimind_ref import MiniMindForCausalLM


_INITIALIZE = Lock()


def _axes(name: str) -> list[str]:
    if name.endswith(("embed_tokens.weight", "lm_head.weight")):
        return ["vocab", "hidden"]
    if name.endswith(("q_norm.weight", "k_norm.weight")):
        return ["head_dim"]
    if name.endswith("norm.weight"):
        return ["hidden"]
    if name.endswith("gate.weight"):
        return ["expert", "hidden"]
    if name.endswith(("up_proj.weight", "gate_proj.weight")):
        return ["intermediate", "hidden"]
    if name.endswith("down_proj.weight"):
        return ["hidden", "intermediate"]
    if name.endswith("o_proj.weight"):
        return ["hidden", "attention_feature"]
    return ["attention_feature", "hidden"]


def register_parameters(model, model_id: str, vault) -> None:
    for name, tensor in model.state_dict(keep_vars=True).items():
        vault.register_parameter(f"{model_id}:param:{name}", tensor, name, _axes(name))


def _load_weights(model, checkpoint_path):
    path = Path(checkpoint_path)
    if path.is_dir():
        path = next((path / name for name in ("model.safetensors", "pytorch_model.bin")
                     if (path / name).is_file()), path)
    if not path.is_file():
        raise ValueError("找不到指定的模型权重文件")
    try:
        if path.suffix == ".safetensors":
            state = load_file(str(path), device="cpu")
        else:
            state = torch.load(path, map_location="cpu", weights_only=True)
        if isinstance(state, dict) and "state_dict" in state:
            state = state["state_dict"]
        if not isinstance(state, dict):
            raise ValueError("权重文件必须包含模型参数字典")
        if model.config.tie_word_embeddings:
            embedding, head = "model.embed_tokens.weight", "lm_head.weight"
            # A safetensors checkpoint may store a tied weight only once.
            if embedding in state and head in state:
                if not torch.equal(state[embedding], state[head]):
                    raise ValueError("词嵌入和输出权重不一致，请核对共享权重配置")
            elif embedding in state:
                state[head] = state[embedding]
            elif head in state:
                state[embedding] = state[head]
        model.load_state_dict(state, strict=True)
    except ValueError:
        raise
    except (OSError, RuntimeError, TypeError, EOFError, UnpicklingError, SafetensorError) as error:
        raise ValueError("模型权重与配置不匹配，或文件无法读取") from error


class ModelRegistry:
    def __init__(self):
        self._models = {}
        self._lock = Lock()

    def load(self, preset="minimind-micro", config_overrides=None, seed=42,
             device="auto", checkpoint_path=None, name=None, *, vault=None):
        config = make_config(preset, config_overrides)
        target = resolve_device(device)
        # fork_rng snapshots CPU RNG. Seed only the CPU generator because all
        # parameters and rotary buffers are initialized on CPU before transfer.
        with _INITIALIZE, torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            model = MiniMindForCausalLM(config)
        if checkpoint_path is not None:
            _load_weights(model, checkpoint_path)
        model.to(device=target, dtype=torch.float32).eval()
        model_id = f"mdl_{uuid4().hex}"
        counts = parameter_counts(config)
        if counts["total_params"] != sum(p.numel() for p in model.parameters()):
            raise RuntimeError("预设参数量与模型的实际参数量不一致")
        base_name = name or f"{preset} (seed={seed})"
        summary = {"model_id": model_id, "name": base_name,
                   "preset": preset, "device": str(target), "seed": seed,
                   "weight_origin": "checkpoint" if checkpoint_path is not None else "random",
                   "training_steps": 0, "trained_corpus": None,
                   "config": config_dict(config), **counts}
        if vault is not None:
            register_parameters(model, model_id, vault)
        with self._lock:
            existing = {entry[1]["name"] for entry in self._models.values()}
            if base_name in existing:
                index = 2
                while f"{base_name} #{index}" in existing:
                    index += 1
                summary["name"] = f"{base_name} #{index}"
            self._models[model_id] = (model, summary)
        return dict(summary)

    def get(self, model_id):
        with self._lock:
            if model_id not in self._models:
                raise KeyError("找不到指定的模型实例")
            return self._models[model_id][0]

    def list(self):
        with self._lock:
            return [dict(summary) for _, summary in self._models.values()]

    def weight_state(self, model_id):
        with self._lock:
            summary = self._models[model_id][1]
            return {field: summary[field] for field in ("weight_origin", "training_steps", "trained_corpus")}

    def record_update(self, model_id, corpus_name: str | None = None):
        """Count only optimizer updates that reached this registered model."""
        with self._lock:
            summary = self._models[model_id][1]
            summary["training_steps"] += 1
            if corpus_name:
                summary["trained_corpus"] = corpus_name

    def register_parameters(self, model_id, vault):
        register_parameters(self.get(model_id), model_id, vault)

    def parameters(self, model_id, vault):
        model = self.get(model_id)
        register_parameters(model, model_id, vault)
        rows, original_names = [], {}
        for name, tensor in model.state_dict(keep_vars=True).items():
            tensor_id = f"{model_id}:param:{name}"
            ref = vault.meta(tensor_id, include_stats=False)
            parts = name.split(".")
            layer = int(parts[2]) if parts[:2] == ["model", "layers"] else None
            rows.append({**ref, "param_name": name, "numel": tensor.numel(),
                         "layer_idx": layer, "module_group": ".".join(parts[:-1]),
                         "tied_to": original_names.get(id(tensor))})
            original_names.setdefault(id(tensor), name)
        return rows
