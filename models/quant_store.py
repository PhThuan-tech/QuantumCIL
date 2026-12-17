"""Lượng tử hoá thống kê lớp khi LƯU (quantize-dequantize): mô phỏng sai số của việc lưu fp16/int8, rồi dùng lại ở fp32.

mode: None (giữ fp32) | "fp16" | "int8" (đối xứng, MỘT hệ số tỉ lệ fp32 cho mỗi tensor).
Tensor vô hướng (numel<=1) giữ nguyên. Hàm thuần, không I/O.
"""
import torch

BYTES = {None: 4, "fp32": 4, "fp16": 2, "int8": 1}


def qdq(x, mode):
    if mode in (None, "fp32") or not torch.is_tensor(x) or x.numel() <= 1:
        return x
    xf = x.float()
    if mode == "fp16":
        return xf.half().float().to(x.dtype)
    if mode == "int8":
        s = xf.abs().max().clamp_min(1e-30) / 127.0
        return ((xf / s).round().clamp(-127, 127) * s).to(x.dtype)
    raise ValueError(mode)


def nbytes(numel, mode, n_tensors=0):
    """Số byte: numel * byte/float (+ 4 byte hệ số tỉ lệ mỗi tensor nếu int8)."""
    return numel * BYTES[mode] + (4 * n_tensors if mode == "int8" else 0)
