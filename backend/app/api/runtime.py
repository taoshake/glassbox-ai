from collections import OrderedDict
from threading import RLock
from uuid import uuid4

from fastapi import Request

from ..config import MAX_CACHED_TRACES
from ..models.registry import ModelRegistry
from ..models.tokenizer_wrap import Tokenizer
from ..tracer.vault import TensorVault


class Runtime:
    """每次发布完整的追踪。正在读取的请求仍持有自己的张量仓库引用。"""

    def __init__(self, capacity: int = MAX_CACHED_TRACES):
        self.models = ModelRegistry()
        self.parameters = TensorVault()
        self.tokenizer = Tokenizer()
        self._capacity = capacity
        self._traces = OrderedDict()
        self._diffs = OrderedDict()
        self._lock = RLock()

    def _publish(self, cache, key, entry):
        with self._lock:
            cache[key] = entry
            cache.move_to_end(key)
            if len(cache) > self._capacity:
                cache.popitem(last=False)

    def publish_trace(self, summary: dict, vault: TensorVault):
        self._publish(self._traces, summary["trace_id"], (summary, vault))

    @property
    def trace_count(self):
        with self._lock:
            return len(self._traces)

    def trace(self, trace_id: str):
        with self._lock:
            entry = self._traces[trace_id]
            self._traces.move_to_end(trace_id)
            return entry

    def vault_for(self, tensor_id: str) -> TensorVault:
        owner = tensor_id.partition(":")[0]
        with self._lock:
            if owner in self._traces:
                return self.trace(owner)[1]
            if tensor_id in self._diffs:
                self._diffs.move_to_end(tensor_id)
                return self._diffs[tensor_id]
        if tensor_id in self.parameters:
            return self.parameters
        raise KeyError(tensor_id)

    def diff(self, a: str, b: str):
        left, right = self.vault_for(a), self.vault_for(b)
        result = TensorVault(parent=left)
        delta_id = f"diff_{uuid4().hex}"
        summary = result.delta(a, b, delta_id, other_vault=right)
        if summary["comparable"]:
            # 保留结果本身，原始追踪仍可独立淘汰。
            result.parent = None
            self._publish(self._diffs, delta_id, result)
        return summary


def runtime(request: Request) -> Runtime:
    return request.app.state.runtime
