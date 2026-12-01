from collections.abc import Mapping, Sequence

import numpy as np

from ..config import MAX_SLICE_ELEMENTS


def _interval(start, end, extent, step):
    start = 0 if start is None else start
    end = extent if end is None else min(end, extent)
    if not 0 <= start <= end:
        raise ValueError("切片起止位置超出张量范围")
    return slice(start, end, step)


def slice_array(
    array: np.ndarray, fixed_axes: Mapping[int, int] | Sequence[int],
    row_start=None, row_end=None, col_start=None, col_end=None, downsample=1,
):
    """固定指定轴，返回其余轴的行主序小端 float32 切片及起始坐标。"""
    if downsample < 1:
        raise ValueError("降采样步长必须为正整数")
    fixed = fixed_axes if isinstance(fixed_axes, Mapping) else dict(enumerate(fixed_axes))
    index = [slice(None)] * array.ndim
    for axis, value in fixed.items():
        if not 0 <= axis < array.ndim or not 0 <= value < array.shape[axis]:
            raise ValueError("固定轴或坐标超出张量范围")
        index[axis] = value
    plane = array[tuple(index)]
    if plane.ndim not in (1, 2):
        raise ValueError("请固定适当数量的轴，使切片剩余一维或二维")
    if plane.ndim == 1 and (col_start is not None or col_end is not None):
        if row_start is not None or row_end is not None:
            raise ValueError("一维向量只需指定一组切片范围")
        row_start, row_end = col_start, col_end
    ranges = [_interval(row_start, row_end, plane.shape[0], downsample)]
    if plane.ndim == 2:
        ranges.append(_interval(col_start, col_end, plane.shape[1], downsample))
    selected = plane[tuple(ranges)]
    if selected.size > MAX_SLICE_ELEMENTS:
        raise ValueError(f"单次切片最多支持 {MAX_SLICE_ELEMENTS} 个元素，请分块读取")
    return np.ascontiguousarray(selected, dtype="<f4"), tuple(s.start for s in ranges)
