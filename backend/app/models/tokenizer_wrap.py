"""MiniMind ByteLevel BPE and a reversible, byte-addressed merge history."""

import heapq
import json
import re
from functools import lru_cache

from tokenizers import Tokenizer as BPETokenizer

from ..config import REFERENCE_DIR


def _byte_decoder() -> dict[str, int]:
    # ByteLevel leaves these printable Latin-1 bytes in place and maps the
    # remaining bytes, in increasing order, to code points starting at U+0100.
    printed = [*range(33, 127), *range(161, 173), *range(174, 256)]
    decoder = {chr(byte): byte for byte in printed}
    remaining = sorted(set(range(256)) - set(printed))
    decoder.update({chr(256 + i): byte for i, byte in enumerate(remaining)})
    return decoder


_BYTE_DECODER = _byte_decoder()


@lru_cache(maxsize=1)
def _assets():
    path = REFERENCE_DIR / "tokenizer.json"
    config = json.loads((REFERENCE_DIR / "tokenizer_config.json").read_text(encoding="utf-8"))
    data = json.loads(path.read_text(encoding="utf-8"))
    backend = BPETokenizer.from_file(str(path))
    added = {entry["content"] for entry in data["added_tokens"]}
    added_pattern = re.compile("(" + "|".join(re.escape(s) for s in sorted(added, key=len, reverse=True)) + ")")
    ranks = {tuple(pair): rank for rank, pair in enumerate(data["model"]["merges"])}
    return backend, ranks, added, added_pattern, backend.token_to_id(config["bos_token"])


class Tokenizer:
    def __init__(self):
        self.backend, self.ranks, self.added_tokens, self.added_pattern, self.bos_id = _assets()

    def encode(self, text: str, add_bos: bool = False) -> list[int]:
        ids = self.backend.encode(text, add_special_tokens=False).ids
        return [self.bos_id, *ids] if add_bos else ids

    def decode(self, ids: list[int]) -> str:
        return self.backend.decode(list(ids), skip_special_tokens=False)

    def describe(self, token_id: int) -> dict:
        token = self.backend.id_to_token(token_id)
        if token is None:
            raise ValueError(f"分词词表中没有编号为 {token_id} 的词元")
        raw = (token.encode("utf-8") if token in self.added_tokens
               else bytes(_BYTE_DECODER[ch] for ch in token))
        return {"id": token_id, "token": token, "display": raw.decode("utf-8", errors="backslashreplace"),
                "utf8_bytes": list(raw), "byte_length": len(raw)}

    def _merge_piece(self, piece: str, piece_index: int, byte_offset: int, steps: list) -> list[str]:
        symbols = list(piece)
        # Node indexes stay equal to original byte offsets. Only neighbors
        # of a merged node need new candidates; stale heap entries are ignored.
        n = len(symbols)
        prev = list(range(-1, n - 1))
        following = list(range(1, n + 1))
        candidates = []

        def consider(left):
            if left < 0 or following[left] >= n:
                return
            right = following[left]
            rank = self.ranks.get((symbols[left], symbols[right]))
            if rank is not None:
                heapq.heappush(candidates, (rank, left, right))

        for i in range(n - 1):
            consider(i)
        while candidates:
            rank, left, right = heapq.heappop(candidates)
            if following[left] != right or self.ranks.get((symbols[left], symbols[right])) != rank:
                continue
            a, b = symbols[left], symbols[right]
            merged = a + b
            steps.append({"piece_index": piece_index, "rank": rank,
                          "start_byte": byte_offset + left, "end_byte": byte_offset + following[right],
                          "left": a, "right": b, "result": merged,
                          "result_id": self.backend.token_to_id(merged)})
            symbols[left], symbols[right] = merged, ""
            after = following[right]
            following[left], following[right] = after, n
            if after < n:
                prev[after] = left
            consider(prev[left])
            consider(left)
        return [symbol for symbol in symbols if symbol]

    def trace_merges(self, text: str, add_bos: bool = False) -> dict:
        steps, pieces = [], []
        final_ids = [self.bos_id] if add_bos else []
        byte_offset = 0
        for segment in self.added_pattern.split(text):
            if not segment:
                continue
            if segment in self.added_tokens:
                final_ids.append(self.backend.token_to_id(segment))
                pieces.append({"symbols": [segment], "start_byte": byte_offset})
                byte_offset += len(segment.encode("utf-8"))
                continue
            for piece, _ in self.backend.pre_tokenizer.pre_tokenize_str(segment):
                initial = list(piece)
                merged = self._merge_piece(piece, len(pieces), byte_offset, steps)
                final_ids.extend(self.backend.token_to_id(symbol) for symbol in merged)
                pieces.append({"symbols": initial, "start_byte": byte_offset})
                byte_offset += len(initial)
        return {"pieces": pieces, "merges": steps, "final_ids": final_ids}

    def tokenize(self, text: str, add_bos: bool = False, trace_merges: bool = False) -> dict:
        ids = self.encode(text, add_bos)
        result = {"tokens": [self.describe(token_id) for token_id in ids], "merges": []}
        if trace_merges:
            history = self.trace_merges(text, add_bos)
            if history["final_ids"] != ids:
                raise RuntimeError("逐步 BPE 合并结果与词表分词结果不一致")
            result.update(history)
        return result
