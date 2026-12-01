from pathlib import Path

import torch


PROJECT_ROOT = Path(__file__).resolve().parents[2]
REFERENCE_DIR = PROJECT_ROOT / "reference" / "minimind"
SOURCE_FILE = "reference/minimind/model_minimind.py"
MAX_CACHED_TRACES = 8
MAX_SLICE_ELEMENTS = 2_097_152
VERSION = "0.1.0"

# 标量点积需要完整的 float32 尾数，包括卷积与 CUDA 矩阵乘法。
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    try:
        device = torch.device(name)
    except (ValueError, RuntimeError) as exc:
        raise ValueError("设备名称无效，请选择 cpu、cuda 或 auto") from exc
    if device.type == "cuda":
        if not torch.cuda.is_available() or (
            device.index is not None and device.index >= torch.cuda.device_count()
        ):
            raise ValueError("指定的 CUDA 设备不可用")
    elif device.type != "cpu" or device.index is not None:
        raise ValueError("请选择 cpu、cuda 或 auto")
    return device
