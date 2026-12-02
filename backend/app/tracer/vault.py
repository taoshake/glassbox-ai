"""Float32 trace snapshots, shared parameter views and finite-only statistics."""

from dataclasses import dataclass, field
import math
from threading import RLock
from weakref import ref

import numpy as np
import torch

from .slicing import slice_array


def formatted_scalar(value):
    value = float(value)
    if math.isfinite(value):
        return {"value": value, "special": None}
    special = "nan" if math.isnan(value) else ("-inf" if value < 0 else "+inf")
    return {"value": None, "special": special}


def json_number(value):
    """标量数组中的有限元素为数字，非有限元素携带 IEEE 特殊值标记。"""
    scalar = formatted_scalar(value)
    return scalar if scalar["special"] else scalar["value"]


def _array(value):
    if isinstance(value, torch.Tensor):
        return value.detach().to("cpu", dtype=torch.float32).contiguous().numpy()
    return np.asarray(value, dtype="<f4", order="C")


def _coordinate(flat_index, shape):
    return [int(i) for i in np.unravel_index(flat_index, shape)]


def _largest(values, limit):
    """Indices in descending order, retaining at most limit entries."""
    if len(values) > limit:
        selected = np.argpartition(values, -limit)[-limit:]
        return selected[np.argsort(-values[selected], kind="stable")]
    return np.argsort(-values, kind="stable")


def _extremes(flat, shape, positive):
    ids = np.flatnonzero(np.isfinite(flat) & ((flat > 0) if positive else (flat < 0)))
    magnitude = np.abs(flat[ids])
    return [
        {"index": _coordinate(i, shape), "value": float(flat[i])}
        for i in ids[_largest(magnitude, 10)]
    ]


def tensor_stats(array):
    flat = array.reshape(-1)
    finite_mask = np.isfinite(flat)
    finite = flat if finite_mask.all() else flat[finite_mask]
    # Double precision also keeps moments of extreme but finite float32 values finite.
    values = finite.astype(np.float64)
    percentiles = [1, 5, 25, 50, 75, 95, 99]
    summary = {
        "numel": int(flat.size),
        "finite_count": int(values.size),
        "neg_inf_count": int(np.isneginf(flat).sum()),
        "pos_inf_count": int(np.isposinf(flat).sum()),
        "nan_count": int(np.isnan(flat).sum()),
        "min": None, "max": None, "mean": None, "std": None, "abs_max": None,
        "l1_norm": None, "l2_norm": None, "zero_ratio": None,
        "top_pos": _extremes(flat, array.shape, positive=True),
        "top_neg": _extremes(flat, array.shape, positive=False),
    }
    bounds = (0., 1.)
    quantiles = [None] * len(percentiles)
    if values.size:
        lo, hi = float(values.min()), float(values.max())
        # np.histogram's default +/- 0.5 expansion can round away at float32's limits.
        pad = max(abs(lo) * 1e-6, 0.5) if lo == hi else 0.
        bounds = (lo - pad, hi + pad)
        quantiles = np.percentile(values, percentiles).tolist()
        summary.update(
            min=lo, max=hi, mean=float(values.mean()), std=float(values.std()),
            abs_max=max(abs(lo), abs(hi)), l1_norm=float(np.abs(values).sum()),
            l2_norm=math.sqrt(np.einsum("i,i->", values, values)),
            zero_ratio=float(np.count_nonzero(values == 0) / values.size),
        )
    counts, edges = np.histogram(values, bins=64, range=bounds)
    summary["quantiles"] = dict(zip((f"p{p:02d}" for p in percentiles), quantiles))
    summary["histogram"] = {"bin_edges": edges.tolist(), "counts": counts.tolist()}
    return summary


@dataclass
class _Storage:
    tensor: torch.Tensor | None = None
    array: np.ndarray | None = None
    stats: dict | None = None
    snapshot: ref | None = None
    lock: RLock = field(default_factory=RLock)

    def materialize(self):
        with self.lock:
            if self.array is None:
                array = _array(self.tensor)
                # CPU numpy views would change during the next optimizer step.
                if self.tensor.device.type == "cpu":
                    array = array.copy()
                array.flags.writeable = False
                self.array = array
            return self.array


@dataclass
class _Entry:
    ref: dict
    storage: _Storage


class TensorVault:
    def __init__(self, parent=None):
        self.parent = parent
        self._entries = {}
        self._parameters = {}
        self._lock = RLock()

    def __contains__(self, tensor_id):
        return tensor_id in self._entries or (self.parent is not None and tensor_id in self.parent)

    def _register(self, tensor_id, name, axes, role, shape, storage):
        if len(shape) != len(axes):
            raise ValueError("轴名称数量必须与张量维数相符")
        ref = dict(tensor_id=tensor_id, name=name, axis_names=list(axes), role=role,
                   shape=list(shape), dtype="float32")
        self._entries[tensor_id] = _Entry(ref, storage)

    def add(self, tensor_id, tensor, name, axes, role="activation"):
        array = _array(tensor)
        # Freeze a CPU snapshot even when the caller subsequently mutates its tensor.
        # A device transfer already produced independently owned CPU storage.
        if not isinstance(tensor, torch.Tensor) or tensor.device.type == "cpu":
            array = array.copy()
        array.flags.writeable = False
        with self._lock:
            self._register(tensor_id, name, axes, role, array.shape, _Storage(array=array))
        return tensor_id

    def register_parameter(self, tensor_id, tensor, name, axes):
        with self._lock:
            if tensor_id in self:
                return tensor_id
            key = (tensor.device, tensor.dtype, tensor.data_ptr(), tuple(tensor.shape), tensor.stride())
            storage = self._parameters.setdefault(key, _Storage(tensor=tensor.detach()))
            self._register(tensor_id, name, axes, "parameter", tensor.shape, storage)
        return tensor_id

    def invalidate_parameters(self, prefix: str = "") -> None:
        """训练或原地权重更新后清空 CPU 副本与统计缓存，保证后续读取最新权重。"""
        with self._lock:
            for tid, entry in self._entries.items():
                if tid.startswith(prefix) and entry.storage.tensor is not None:
                    entry.storage.array = None
                    entry.storage.stats = None

    def _parameter_snapshot(self, tensor_id):
        with self._lock:
            if tensor_id not in self._entries:
                return self.parent._parameter_snapshot(tensor_id)
            entry = self._entries[tensor_id]
            live = entry.storage
            snapshot = live.snapshot() if live.snapshot else None
            if snapshot is None:
                snapshot = _Storage(tensor=live.tensor, array=live.array, stats=live.stats)
                live.snapshot = ref(snapshot)
            return entry.ref, snapshot

    def bind_parameter_snapshot(self, tensor_id, snapshot_id):
        if tensor_id == snapshot_id:
            return tensor_id  # An edited model already owns trace-local weights.
        metadata, snapshot = self._parameter_snapshot(tensor_id)
        with self._lock:
            self._entries[snapshot_id] = _Entry({**metadata, "tensor_id": snapshot_id}, snapshot)
        return snapshot_id

    def freeze_parameter_snapshots(self, prefix):
        """Detach weights used by retained traces before the live model is updated."""
        with self._lock:
            for tensor_id, entry in self._entries.items():
                live = entry.storage
                if tensor_id.startswith(prefix) and live.snapshot is not None:
                    snapshot = live.snapshot()
                    if snapshot is not None:
                        snapshot.materialize()
                        snapshot.tensor = None
                    live.snapshot = None

    def array(self, tensor_id):
        with self._lock:
            if tensor_id not in self._entries and self.parent is not None:
                return self.parent.array(tensor_id)
            return self._entries[tensor_id].storage.materialize()

    def meta(self, tensor_id, include_stats=True):
        with self._lock:
            if tensor_id not in self._entries and self.parent is not None:
                return self.parent.meta(tensor_id, include_stats=include_stats)
            entry = self._entries[tensor_id]
            if include_stats and entry.storage.stats is None:
                entry.storage.stats = tensor_stats(self.array(tensor_id))
            return {**entry.ref, "stats": entry.storage.stats}

    def slice(self, tensor_id, fixed_axes=None, row_start=None, row_end=None,
              col_start=None, col_end=None, downsample=1):
        return slice_array(self.array(tensor_id), fixed_axes or {}, row_start, row_end,
                           col_start, col_end, downsample)

    def delta(self, input_id, output_id, delta_id, *, other_vault=None):
        other = self if other_vault is None else other_vault
        metrics = dict.fromkeys(("input_tensor_id", "output_tensor_id", "delta_tensor_id",
                                 "l2_diff", "mean_abs_diff", "max_abs_diff",
                                 "cosine_similarity", "norm_ratio", "top_changed"))
        if input_id is None:
            return {"comparable": False, **metrics}
        before = self.array(input_id)
        after = other.array(output_id)
        if before.shape != after.shape:
            return {"comparable": False, **metrics}
        with np.errstate(invalid="ignore", over="ignore"):
            difference = after - before
        axes = other.meta(output_id, include_stats=False)["axis_names"]
        self.add(delta_id, difference, f"{output_id} − {input_id}", axes)
        metrics.update(input_tensor_id=input_id, output_tensor_id=output_id, delta_tensor_id=delta_id,
                       top_changed=[])
        flat = difference.reshape(-1)
        ids = np.flatnonzero(np.isfinite(flat))
        if ids.size:
            lhs = before.reshape(-1)[ids].astype(np.float64)
            rhs = after.reshape(-1)[ids].astype(np.float64)
            magnitude = np.abs(flat[ids]).astype(np.float64)
            a_norm = math.sqrt(np.einsum("i,i->", lhs, lhs))
            b_norm = math.sqrt(np.einsum("i,i->", rhs, rhs))
            metrics.update(l2_diff=math.sqrt(np.einsum("i,i->", magnitude, magnitude)),
                           mean_abs_diff=float(magnitude.mean()), max_abs_diff=float(magnitude.max()),
                           norm_ratio=b_norm / a_norm if a_norm else None)
            if a_norm and b_norm:
                cosine = float(np.einsum("i,i->", lhs, rhs) / (a_norm * b_norm))
                metrics["cosine_similarity"] = min(1., max(-1., cosine))
            for i in _largest(magnitude, 10):
                metrics["top_changed"].append(dict(index=_coordinate(ids[i], before.shape),
                                                   before=float(lhs[i]), after=float(rhs[i]),
                                                   delta=float(flat[ids[i]])))
        return {"comparable": True, **metrics}
