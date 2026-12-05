# -*- coding: utf-8 -*-
"""MX (microscaling) 动态分块伪量化的昇腾 NPU 适配。

背景
----
Model Optimizer 的 MXFP8 / MXFP4 敏感度分析（A5/A6 搜索空间 ``mxfp4,mxfp8``）在
eager 伪量化时调用 ``tensorrt::dynamic_block_quantize_op``。该算子只注册了
CPU / CUDA kernel，其中 MX 分支的真正实现是 CUDA 扩展
``modelopt_cuda_ext_mx.fused_amax_convert``。NPU 环境没有这个扩展：算子经 torch_npu
回退到 CPU kernel 后，在 ``get_cuda_ext_mx()`` 处抛出::

    RuntimeError: Skipping extension modelopt_cuda_ext_mx because CUDA is not available.

（INT8 搜索空间走的是 ``fake_tensor_quant`` 的纯 torch 路径，不受影响。）

方案
----
用纯 PyTorch 算子复刻 ``fused_amax_convert`` 的语义，并为 NPU 后端
（PrivateUse1，torch_npu 注册的 dispatch key 名为 ``"npu"``）注册
``tensorrt::dynamic_block_quantize_op`` 及其 ``.overload``（amax=None）的 kernel。
不修改 modelopt 源码：在 ``import torch_npu`` 之后、执行 MX 伪量化之前调用
:func:`register_npu_mx_dynamic_block_quantize` 即可（见 ``mo_sensitivity.py``）。

语义（与 modelopt/torch/kernels/quantization/gemm/tensor_quant_mx.{h,cu} 逐条对齐）
----------------------------------------------------------------------------------
1. 沿最后一维按 ``block_size`` 分块，不足一块的尾部按 0 处理（补 0 不影响块内 amax）。
2. ``block_amax = max(|x|)``。
3. E8M0 scale 采用 NVIDIA 算法
   ``unscale = 2 ** ceil(log2(amax / dmax))``（范围 [-127, 127]）；
   ``amax`` 为 0 / inf / nan 时 ``scale = unscale = 1``。
4. ``y = sign(x) * convert(|x| * scale) * unscale``，输出 dtype 与输入一致：
   - E4M3 / E5M2：round-to-nearest-even，饱和到 ±448 / ±57344（SATFINITE）；
   - E2M1 等查表格式：就近取整，边界值 ties-to-even（E3M0 为 ties-away-from-zero）；
   - INT8：round-half-even 后饱和到 ±127。
5. 非 E8M0 的 scale 格式（如 NVFP4 的 E4M3 二级 scale）走 ``compute_scale`` /
   ``compute_scale_with_global`` 的一般路径，同样复刻。
6. kernel 内部全部是 float32 运算（二级 scale 的中间量为 double），2 的幂由 IEEE
   位域直接构造，不做任何超越函数运算。

实现注意：PyTorch CPU 的 ``python标量 / 张量`` 走「乘以倒数」而非 IEEE 除法（差 1 ulp），
NPU 的 ``张量 / python标量`` 同样不是精确 IEEE 除法，``标量 * float64张量`` 会降为 float32；
所以本实现的除法一律写成张量相除，double 运算不使用 python 标量。

已知差异（均只影响本身已异常 / 可忽略的数据）：
- 含 NaN 的块：CUDA 的 ``fmaxf`` 会忽略 NaN，本实现按「amax 无效 -> scale=1」处理；
- 整块 ``|x| < dmax * 2**-127``（约 1e-36）：NPU 把 subnormal 的 ``2**-127`` flush 为 0，
  本实现输出 0，CUDA 输出 ~1e-38 量级的 subnormal。

注册时会用「逐行复刻 CUDA 源码的标量参考实现」（float32 除法用精确有理数舍入、FP8 用
纯 Python RNE，不依赖 torch / numpy 的数值原语）在 NPU 上做逐位一致性自检
（E4M3+E8M0、E2M1+E8M0），不一致则直接抛错，避免带病算出错误的敏感度分数。
设 ``EQ_MX_NPU_SELF_TEST=0`` 可跳过自检。

E8M0 scale 查表实现（默认）
--------------------------
MO 敏感度分析中每次伪量化的张量很小（单个权重 / 一层激活，32 元素一块），耗时由算子
下发次数主导：参考实现算一次 E8M0 scale 需要约 36 次算子下发（位域判断 + ``_pow2`` 构造）。
E8M0 scale 只取决于 ``ratio = amax / dmax`` 的 float32 位模式，因此改为一次查表::

    idx = ((ratio_bits >> 16) & 0x7FFF) + (ratio 低 16 位非零)   # = exp_field*128 + ceil(尾数)
    [scale, unscale] = LUT[:, idx]                               # LUT 形状 [2, 32769]

行号按 ``_e8m0_table_bits`` 中的规则由参考算法逐行生成（含非规格化、exp_field == 0xfe、
inf / nan 等全部特例）；scale 的位模式按 ``_pow2`` 的方式由 int32 位域构造（2**-127 为
非规格化）。查表实现与参考实现的输出逐位相同，注册自检时两者会在 NPU 上做交叉比对
（:func:`_cross_check_impls`）。环境变量 ``EQ_MX_NPU_IMPL=ref`` 可切回参考实现。
"""
import math
import os
from fractions import Fraction
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

from ..utils.logger import logger

__all__ = [
    "mx_dynamic_block_fake_quant",
    "register_npu_mx_dynamic_block_quantize",
]

OP_NAME = "tensorrt::dynamic_block_quantize_op"
OP_NAME_NONE_AMAX = "tensorrt::dynamic_block_quantize_op.overload"

# get_format_max()：各元素格式可表示的最大幅值
_FORMAT_MAX = {
    "E4M3": 448.0,
    "E5M2": 57344.0,
    "INT8": 127.0,
    "E2M1": 6.0,
    "E0M3": 7.0,
    "E3M0": 16.0,
    "E1M2": 3.5,
    "E3M2": 28.0,
    "E2M3": 7.5,
}
_FP8_DTYPE = {
    "E4M3": torch.float8_e4m3fn,
    "E5M2": torch.float8_e5m2,
}
# FP8 格式: (尾数位数, 指数偏置)
_FP8_PARAMS = {"E4M3": (3, 7), "E5M2": (2, 15)}
# scale 可用的格式：纯指数的 E8M0，以及可作二级 scale 的其它格式
_SCALE_FORMATS = set(_FORMAT_MAX) | {"E8M0"}

# 查表型格式: (表值, 边界, 是否 ties-to-even)，与 tensor_quant_mx.h 中的常量逐项一致
_TABLES: Dict[str, Tuple[List[float], List[float], bool]] = {
    "E2M1": (
        [0, 0.5, 1, 1.5, 2, 3, 4, 6],
        [0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5],
        True,
    ),
    "E1M2": (
        [0, 0.5, 1, 1.5, 2, 2.5, 3, 3.5],
        [0.25, 0.75, 1.25, 1.75, 2.25, 2.75, 3.25],
        True,
    ),
    "E0M3": (
        [0, 1, 2, 3, 4, 5, 6, 7],
        [0.5, 1.5, 2.5, 3.5, 4.5, 5.5, 6.5],
        True,
    ),
    "E3M0": (
        [0, 0.25, 0.5, 1, 2, 4, 8, 16],
        [0.125, 0.375, 0.75, 1.5, 3, 6, 12],
        False,
    ),
    "E3M2": (
        [
            0, 0.0625, 0.125, 0.1875, 0.25, 0.3125, 0.375, 0.4375,
            0.5, 0.625, 0.75, 0.875, 1, 1.25, 1.5, 1.75,
            2, 2.5, 3, 3.5, 4, 5, 6, 7,
            8, 10, 12, 14, 16, 20, 24, 28,
        ],
        [
            0.03125, 0.09375, 0.15625, 0.21875, 0.28125, 0.34375, 0.40625,
            0.46875, 0.5625, 0.6875, 0.8125, 0.9375, 1.125, 1.375, 1.625,
            1.875, 2.25, 2.75, 3.25, 3.75, 4.5, 5.5, 6.5, 7.5, 9, 11, 13,
            15, 18, 22, 26,
        ],
        True,
    ),
    "E2M3": (
        [
            0, 0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875,
            1, 1.125, 1.25, 1.375, 1.5, 1.625, 1.75, 1.875,
            2, 2.25, 2.5, 2.75, 3, 3.25, 3.5, 3.75,
            4, 4.5, 5, 5.5, 6, 6.5, 7, 7.5,
        ],
        [
            0.0625, 0.1875, 0.3125, 0.4375, 0.5625, 0.6875, 0.8125, 0.9375,
            1.0625, 1.1875, 1.3125, 1.4375, 1.5625, 1.6875, 1.8125, 1.9375,
            2.125, 2.375, 2.625, 2.875, 3.125, 3.375, 3.625, 3.875,
            4.25, 4.75, 5.25, 5.75, 6.25, 6.75, 7.25,
        ],
        True,
    ),
}

# (fmt, device) -> (values, 用于 bucketize 的边界)，按设备缓存常量表
_TABLE_CACHE: Dict[Tuple[str, torch.device], Tuple[torch.Tensor, torch.Tensor]] = {}


def _bounds_for_bucketize(bounds: List[float], ties_to_even: bool) -> torch.Tensor:
    """把 CUDA 的 ``round_to_even`` / ``round_away_from_zero`` 循环压缩成一次 bucketize。

    ``torch.bucketize(x, b)``（right=False）返回「严格小于 x 的边界个数」，即
    ``x < b[i]`` 落到 i，``b[i] < x < b[i+1]`` 落到 i+1；恰好等于边界 ``x == b[i]`` 时
    也落到 i。CUDA 的 tie 规则是：ties-to-even 格式 i 为奇数时向上取 values[i+1]、
    偶数时向下取 values[i]；ties-away-from-zero 格式一律向上取。
    把「需要向上取」的边界下调一个 ulp，等值比较就变成严格小于，下标即正确。
    """
    b = torch.tensor(bounds, dtype=torch.float32)
    if ties_to_even:
        perturb = torch.arange(b.numel()) % 2 == 1
    else:
        perturb = torch.ones_like(b, dtype=torch.bool)
    neg_inf = torch.full_like(b, float("-inf"))
    b[perturb] = torch.nextafter(b[perturb], neg_inf[perturb])
    return b


def _table_for(fmt: str, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    key = (fmt, device)
    tab = _TABLE_CACHE.get(key)
    if tab is None:
        values, bounds, ties_to_even = _TABLES[fmt]
        tab = (
            torch.tensor(values, dtype=torch.float32, device=device),
            _bounds_for_bucketize(bounds, ties_to_even).to(device),
        )
        _TABLE_CACHE[key] = tab
    return tab


def _convert_to_types(v: torch.Tensor, fmt: str) -> torch.Tensor:
    """float32 -> MX 元素格式 -> float32（对应 CUDA 的 ``convert_to_types``，带符号进、带符号出）。"""
    if fmt in _FP8_DTYPE:
        # __nv_fp8_e4m3 / __nv_fp8_e5m2 为 SATFINITE 转换：inf -> ±max，nan -> nan。
        # torch 的 fp8 cast 超出范围会变 nan，所以先 clamp 再转。
        vmax = _FORMAT_MAX[fmt]
        return v.clamp(-vmax, vmax).to(_FP8_DTYPE[fmt]).float()
    if fmt == "INT8":
        # CUDA: fminf(fmaxf(roundf(a), -127), 127)，nan -> -127
        w = torch.where(torch.isnan(v), v.new_tensor(-127.0), v)
        return w.round().clamp(-127.0, 127.0)
    values, bounds = _table_for(fmt, v.device)
    # CUDA 对 inf / nan 饱和为表内最大值（sign * values[n-1]，nan 时 sign 未置位 -> +max），
    # 这里把 nan 当作 +inf 处理，并从处理后的值取符号。
    w = torch.where(torch.isnan(v), v.new_tensor(float("inf")), v)
    idx = torch.bucketize(w.abs(), bounds)
    return values[idx] * torch.sign(w)


def _recip(x: torch.Tensor) -> torch.Tensor:
    """逐元素 1 / x（张量相除，保证 IEEE 正确舍入；见模块说明）。"""
    return torch.ones_like(x) / x


def _pow2(k: torch.Tensor) -> torch.Tensor:
    """2 ** k，k 为 int32 张量且位于 [-127, 127]：直接按 IEEE 位域构造，结果精确。

    k == -127 时 2**-127 是 subnormal（位域 0x00400000），个别后端会在后续乘法中 flush 为 0。
    """
    k = k.clamp(-127, 127)
    bits = ((k + 127) << 23) + ((k == -127).to(torch.int32) << 22)
    return bits.view(torch.float32)


def _e8m0_unscale_exponent(amax: torch.Tensor, dmax: float) -> torch.Tensor:
    """``ceil(log2(amax / dmax))``，逐位复刻 CUDA 的 ``compute_scale_e8m0_NV``。

    直接按 IEEE754 位域判断是否为精确的 2 的幂（避免 log2 的浮点误差）：
    尾数非 0 则指数 +1（向上取整）。调用方需保证 amax 有限且 >= 0。
    """
    ratio = amax / torch.full_like(amax, dmax)  # 与 CUDA 相同，先做一次 float32 除法
    bits = ratio.view(torch.int32)
    exp_field = (bits >> 23) & 0xFF
    sig_field = bits & 0x7FFFFF
    has_frac = sig_field > 0
    # 非规格化数且尾数字段 <= 0x400000（即 ratio <= 2**-127）按精确幂处理
    has_frac &= ~((exp_field == 0) & (sig_field <= 0x400000))
    e = exp_field - 127 + has_frac.to(torch.int32)
    # exp_field == 0xfe（ratio >= 2**127）时 CUDA 取 floor，等价于这里的上限 127
    return e.clamp_(-127, 127)


# ---------------------------------------------------------------------------
# E8M0 scale 查表实现
# ---------------------------------------------------------------------------
_IMPL = (os.environ.get("EQ_MX_NPU_IMPL") or "lut").strip().lower()
# 32768 行覆盖 exp_field ∈ [0, 0xfe]；第 32768 行是 exp_field == 0xff（inf / nan）区间的进位行
_E8M0_ROWS = 32769
# device -> [2, 32769] float32（行 0 = scale，行 1 = unscale）
_E8M0_LUT: Dict[torch.device, torch.Tensor] = {}
# device -> int32 常量（移位量 / 掩码）：python 标量每次调用都要在设备侧封装，常量张量更快
_INT_CONST: Dict[torch.device, Dict[str, torch.Tensor]] = {}


def _int_consts(device: torch.device) -> Dict[str, torch.Tensor]:
    c = _INT_CONST.get(device)
    if c is None:
        c = {
            "shift": torch.tensor(16, dtype=torch.int32, device=device),
            "mask_exp": torch.tensor(0x7FFF, dtype=torch.int32, device=device),
            "mask_low": torch.tensor(0xFFFF, dtype=torch.int32, device=device),
        }
        _INT_CONST[device] = c
    return c


def _e8m0_table_bits() -> np.ndarray:
    """E8M0 查表的 float32 位模式，形状 [2, 32769] 的 int32（行 0 = scale，行 1 = unscale）。

    行号 ``idx = ((ratio_bits >> 16) & 0x7FFF) + (ratio 低 16 位非零)``，即
    ``exp_field * 128 + ceil(尾数高 7 位 + 低位进位)``，取值 [0, 32768]；其中
    ``exp_field``、尾数的定义与 :func:`_e8m0_unscale_exponent` 相同。
    每一行的值都按参考算法（``_e8m0_unscale_exponent`` + ``invalid`` 处理）的规则给出：
    - ``exp_field == 0xff``（ratio 为 inf / nan，即 amax 为 inf / nan，含其进位行 32768）：
      scale = unscale = 1；
    - ``exp_field == 0xfe``：CUDA 取 floor；
    - ``exp_field == 0``（非规格化）：尾数字段 <= 0x400000（即 m <= 64）视为精确幂。
    ``amax == 0`` 时 ratio 为 0、落在行 0（参考实现对此改用 scale = unscale = 1），但全零块的
    元素只有 ±0，乘任何有限的 scale / unscale 结果仍是同符号的 0，因此输出不受影响。
    注意尾数进位会落到下一个 exp_field 的首行（ratio 恰为 2 的幂时二者等价）；
    ``exp_field == 0xfe`` 的进位行因此落入 ``0xff`` 区间，但该模式不可达：
    所有格式的 ``dmax >= 3.5``，``ratio <= fl_max / dmax < 2**127``。
    NPU 上 ``index_select`` 的下标越界不会报错（返回无效值），所以表格必须覆盖全部 32769 行。
    """
    e = np.zeros(_E8M0_ROWS, dtype=np.int64)
    for idx in range(_E8M0_ROWS):
        exp_field, m = idx >> 7, idx & 127
        if exp_field >= 0xFF:
            e[idx] = 0
        elif exp_field == 0xFE:
            e[idx] = 127
        elif exp_field == 0:
            e[idx] = -127 if m <= 64 else -126
        else:
            e[idx] = exp_field - 127 + (1 if m >= 1 else 0)

    def pow2_bits(k: np.ndarray) -> np.ndarray:  # 2**k 的 float32 位模式，k ∈ [-127, 127]
        return (((k + 127) << 23) + ((k == -127) << 22)).astype(np.int32)

    return np.stack([pow2_bits(-e), pow2_bits(e)], axis=0)


def _e8m0_lut(device: torch.device) -> torch.Tensor:
    lut = _E8M0_LUT.get(device)
    if lut is None:
        lut = torch.from_numpy(_e8m0_table_bits()).to(device).view(torch.float32)
        _E8M0_LUT[device] = lut
    return lut


def _e8m0_scale_lut(amax: torch.Tensor, dmax: float) -> Tuple[torch.Tensor, torch.Tensor]:
    """查表版 E8M0 scale，与参考实现（``_e8m0_unscale_exponent`` + ``invalid`` 处理）的输出逐位相同。"""
    ratio = amax / torch.full_like(amax, dmax)  # 与 CUDA 相同，先做一次 float32 除法（同形状张量，见模块说明）
    rb = ratio.view(torch.int32)
    c = _int_consts(amax.device)
    # 屏蔽符号位后 rb >> 16 = exp_field * 128 + 尾数高 7 位；低 16 位非零时进位（clamp 得 0 / 1）
    idx = ((rb >> c["shift"]) & c["mask_exp"]) + (rb & c["mask_low"]).clamp_(max=1)
    # [2, n] -> 行 0 / 行 1 分别是连续的 scale / unscale
    su = torch.index_select(_e8m0_lut(amax.device), 1, idx)
    return su[0], su[1]


def _scale_general(
    amax: torch.Tensor, fmt: str, scale_fmt: str
) -> Tuple[torch.Tensor, torch.Tensor]:
    """对应 CUDA ``compute_scale`` 的一般路径（非 E8M0 scale）：double 运算，转 float 后做格式转换。"""
    invalid = (amax == 0) | ~torch.isfinite(amax)
    safe = torch.where(invalid, torch.ones_like(amax), amax)
    # double scale = emax / amax; inv_scale = convert(1. / scale); scale = 1. / inv_scale
    # 注意: double 运算不使用 python 标量 (NPU 上 `标量 * float64张量` 会降为 float32, `张量 * 标量` 差 1 ulp)
    inv = _recip(torch.full_like(safe, _FORMAT_MAX[fmt], dtype=torch.float64) / safe.double()).float()
    inv = _convert_to_types(inv, scale_fmt)
    scale = _recip(inv.double()).float()
    one = torch.ones_like(scale)
    return torch.where(invalid, one, scale), torch.where(invalid, one, inv)


def _scale_with_global(
    local_amax: torch.Tensor,
    global_amax: torch.Tensor,
    fmt: str,
    scale_fmt: str,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """对应 CUDA ``compute_scale_with_global``（如 NVFP4 的二级 scale）。"""
    invalid = (local_amax == 0) | ~torch.isfinite(local_amax)
    invalid = invalid | (global_amax == 0) | ~torch.isfinite(global_amax)
    safe_local = torch.where(invalid, torch.ones_like(local_amax), local_amax)
    safe_global = torch.where(invalid, torch.ones_like(global_amax), global_amax)
    elem_max, scale_max = _FORMAT_MAX[fmt], _FORMAT_MAX[scale_fmt]
    # float local_unscale = local_amax / elem_format_max;
    local_unscale = safe_local / torch.full_like(safe_local, elem_max)
    # double two_level_scale = (double)scale_format_max * (elem_format_max / global_amax);
    div_g = torch.full_like(safe_global, elem_max) / safe_global
    two_level = torch.full_like(div_g, scale_max, dtype=torch.float64) * div_g.double()
    # double local_unscale_q = convert((float)(local_unscale * two_level_scale)) / two_level_scale;
    local_q = (
        _convert_to_types((local_unscale.double() * two_level).float(), scale_fmt).double()
        / two_level
    ).float()
    scale = _recip(local_q.double()).float()
    one = torch.ones_like(scale)
    return torch.where(invalid, one, scale), torch.where(invalid, one, local_q)


def _fake_quant_ref(
    x: torch.Tensor,
    block_size: int,
    fmt: str,
    scale_fmt: str = "E8M0",
    global_amax: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """参考实现：E8M0 scale 由位域运算 + ``_pow2`` 逐元素构造（设备无关，可在 CPU 上对照）。"""
    if x.numel() == 0:
        return torch.empty_like(x)
    if fmt not in _FORMAT_MAX or scale_fmt not in _SCALE_FORMATS:
        raise NotImplementedError(
            f"Unsupported element format {fmt} / scale format {scale_fmt} "
            f"for dynamic block quantization."
        )
    if block_size <= 0:
        raise ValueError(f"block_size must be positive, got {block_size}")

    in_dtype = x.dtype
    shape = x.shape
    cols = shape[-1]
    pad = (-cols) % block_size

    # CUDA kernel 先把元素 cast 成 float 再计算
    xf = x.reshape(-1, cols).to(torch.float32)
    if pad:
        xf = torch.nn.functional.pad(xf, (0, pad))
    blocks = xf.reshape(-1, block_size)
    block_amax = blocks.abs().amax(dim=1)

    g = None
    if torch.is_tensor(global_amax):
        g = global_amax.detach().to(torch.float32).reshape(-1)
        if x.dim() == 2 and g.numel() == x.size(0):
            # per-channel：每一行（x.size(-1) // block_size 个块）共用一个 global amax
            g = g.repeat_interleave(blocks.shape[0] // g.numel())
        else:
            g = g.amax().expand(blocks.shape[0])

    if scale_fmt == "E8M0":
        e = _e8m0_unscale_exponent(block_amax, _FORMAT_MAX[fmt])
        invalid = (block_amax == 0) | ~torch.isfinite(block_amax)
        e = torch.where(invalid, torch.zeros_like(e), e)
        scale, unscale = _pow2(-e), _pow2(e)
    else:
        scale, unscale = _scale_general(block_amax, fmt, scale_fmt)
        if g is not None and scale_fmt == "E4M3":
            # CUDA: compute_scale 仅在 scale_format == E4M3 且 global_amax > 0 时走二级 scale
            s2, u2 = _scale_with_global(block_amax, g, fmt, scale_fmt)
            use2 = g > 0
            scale = torch.where(use2, s2, scale)
            unscale = torch.where(use2, u2, unscale)

    # |x| * scale -> 格式转换 -> * unscale，符号由转换函数对称处理
    q = _convert_to_types(blocks * scale.unsqueeze(-1), fmt)
    y = q * unscale.unsqueeze(-1)
    if pad:
        y = y.reshape(-1, cols + pad)[:, :cols]
    return y.reshape(shape).to(in_dtype)


def _fake_quant_lut(
    x: torch.Tensor,
    block_size: int,
    fmt: str,
    scale_fmt: str = "E8M0",
    global_amax: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """查表实现：仅 E8M0 scale 改为查表，其余路径与参考实现完全相同。"""
    if scale_fmt != "E8M0":
        return _fake_quant_ref(x, block_size, fmt, scale_fmt, global_amax)
    if x.numel() == 0:
        return torch.empty_like(x)
    if fmt not in _FORMAT_MAX:
        raise NotImplementedError(
            f"Unsupported element format {fmt} / scale format {scale_fmt} "
            f"for dynamic block quantization."
        )
    if block_size <= 0:
        raise ValueError(f"block_size must be positive, got {block_size}")

    in_dtype = x.dtype
    shape = x.shape
    cols = shape[-1]
    pad = (-cols) % block_size

    # CUDA kernel 先把元素 cast 成 float 再计算
    xf = x.reshape(-1, cols).to(torch.float32)
    if pad:
        xf = torch.nn.functional.pad(xf, (0, pad))
    blocks = xf.reshape(-1, block_size)
    block_amax = blocks.abs().amax(dim=1)

    scale, unscale = _e8m0_scale_lut(block_amax, _FORMAT_MAX[fmt])

    # |x| * scale -> 格式转换 -> * unscale，符号由转换函数对称处理
    q = _convert_to_types(blocks * scale.unsqueeze(-1), fmt)
    y = q * unscale.unsqueeze(-1)
    if pad:
        y = y.reshape(-1, cols + pad)[:, :cols]
    return y.reshape(shape).to(in_dtype)


def mx_dynamic_block_fake_quant(
    x: torch.Tensor,
    block_size: int,
    fmt: str,
    scale_fmt: str = "E8M0",
    global_amax: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """``fused_amax_convert`` 的纯 PyTorch 实现（设备无关，可在 CPU 上跑同一份代码做对照）。

    Args:
        x: 任意形状的 float32 / float16 / bfloat16 张量，沿最后一维分块。
        block_size: 块大小（MX 为 32）。
        fmt: 元素格式名，如 "E4M3" / "E2M1"（见 modelopt ``mx_format_map``）。
        scale_fmt: scale 格式名，MX 为 "E8M0"。
        global_amax: 可选的全局 / per-channel amax（仅非 E8M0 scale 格式使用）。

    Returns:
        与 ``x`` 同形状、同 dtype 的伪量化结果。
    """
    if _IMPL == "ref":
        return _fake_quant_ref(x, block_size, fmt, scale_fmt, global_amax)
    return _fake_quant_lut(x, block_size, fmt, scale_fmt, global_amax)


# ---------------------------------------------------------------------------
# 标量参考实现：逐行复刻 tensor_quant_mx.{h,cu}，仅用于注册时的自检
# 数值原语全部自行实现（精确有理数舍入的 float32 除法、纯 Python 的 FP8 RNE），
# 不依赖 torch / numpy 的类型转换与除法实现。
# ---------------------------------------------------------------------------
def _f32(v: float) -> float:
    """把 Python float 舍入到最近的 float32（以 double 表示）。"""
    return float(np.float32(v))


def _ref_ddiv(a: float, b: float) -> float:
    """按 C 语义做 double 除法（除 0 得 ±inf / nan，不抛异常）。"""
    try:
        return a / b
    except ZeroDivisionError:
        if a == 0 or math.isnan(a):
            return math.nan
        return math.copysign(math.inf, a)


def _ref_div_f32(a: float, b: float) -> float:
    """IEEE-754 binary32 除法（round-to-nearest-even），精确有理数实现。"""
    q = Fraction(a) / Fraction(b)
    if q == 0:
        return math.copysign(0.0, q) if q else 0.0
    sign = -1.0 if q < 0 else 1.0
    q = abs(q)
    e = q.numerator.bit_length() - q.denominator.bit_length()
    if Fraction(2) ** e > q:
        e -= 1  # 此时 2**e <= q < 2**(e+1)
    e = max(e, -126)  # subnormal 范围用同一套舍入（指数域为 0）
    s = q / (Fraction(2) ** (e - 23))
    m = s.numerator // s.denominator
    rem = s - m
    if rem > Fraction(1, 2) or (rem == Fraction(1, 2) and (m & 1)):
        m += 1
    if m == 1 << 24:
        m >>= 1
        e += 1
    if e > 127:
        return sign * math.inf
    return sign * math.ldexp(float(m), e - 23)


def _ref_fp8(v: float, fmt: str) -> float:
    """float32 值 v（有限）-> E4M3 / E5M2（round-to-nearest-even，SATFINITE）-> float。"""
    mant_bits, bias = _FP8_PARAMS[fmt]
    emin, vmax = 1 - bias, _FORMAT_MAX[fmt]
    a = abs(v)
    if a >= vmax:
        return math.copysign(vmax, v)
    if a == 0.0:
        return math.copysign(0.0, v)
    _, e = math.frexp(a)  # a = m * 2**e, m in [0.5, 1)
    exp = e - 1
    if exp < emin:  # subnormal
        return math.copysign(round(a / math.ldexp(1.0, emin - mant_bits)) * math.ldexp(1.0, emin - mant_bits), v)
    r = round(a / math.ldexp(1.0, exp - mant_bits))
    if r == 1 << (mant_bits + 1):
        exp, r = exp + 1, 1 << mant_bits
    return math.copysign(math.ldexp(float(r), exp - mant_bits), v)


def _ref_convert_to_types(v: float, fmt: str) -> float:
    """标量版 ``convert_to_types``，v 为 float32 可精确表示的值。"""
    if fmt in _FP8_DTYPE:
        if math.isnan(v):
            return v
        if math.isinf(v):  # SATFINITE
            return math.copysign(_FORMAT_MAX[fmt], v)
        return _ref_fp8(v, fmt)
    if fmt == "INT8":
        if math.isnan(v) or v == -math.inf:
            return -127.0
        return float(min(max(float(round(v)), -127.0), 127.0))
    values, bounds, ties_to_even = _TABLES[fmt]
    n = len(values)
    sign = -1.0 if v < 0 else 1.0
    a = -v if v < 0 else v
    if math.isinf(a) or math.isnan(a):
        return sign * values[n - 1]
    for i in range(n - 1):
        if a < bounds[i]:
            return sign * values[i]
        if a == bounds[i]:
            up = (i % 2 == 1) if ties_to_even else True
            return sign * values[i + 1 if up else i]
    return sign * values[n - 1]


def _ref_is_bad(v: float) -> bool:
    return bool(v == 0 or math.isinf(v) or math.isnan(v))


def _ref_e8m0(amax: float, dmax: float) -> Tuple[float, float]:
    """标量版 ``compute_scale_e8m0_NV``，返回 (scale, unscale)。"""
    ratio = _ref_div_f32(amax, dmax)
    u = int(np.float32(ratio).view(np.uint32))
    exp_field, sig_field = (u >> 23) & 0xFF, u & 0x7FFFFF
    ceil_up = (
        sig_field > 0
        and exp_field != 0xFE
        and not (exp_field == 0 and sig_field <= 0x400000)
    )
    e = exp_field - 126 if ceil_up else exp_field - 127
    return math.ldexp(1.0, -e), math.ldexp(1.0, e)


def _ref_scale(
    amax: float, fmt: str, scale_fmt: str, global_amax: Optional[float]
) -> Tuple[float, float]:
    """标量版 ``compute_scale`` / ``compute_scale_with_global``，返回 (scale, unscale)。"""
    if scale_fmt == "E8M0":
        if _ref_is_bad(amax):
            return 1.0, 1.0
        return _ref_e8m0(amax, _FORMAT_MAX[fmt])
    if scale_fmt == "E4M3" and global_amax is not None and global_amax > 0:
        if _ref_is_bad(amax) or _ref_is_bad(global_amax):
            return 1.0, 1.0
        elem_max, scale_max = _FORMAT_MAX[fmt], _FORMAT_MAX[scale_fmt]
        local_unscale = _ref_div_f32(amax, elem_max)  # float
        two_level = scale_max * _ref_div_f32(elem_max, global_amax)  # double * float
        # (float)(local_unscale * two_level_scale) -> convert -> (double) / two_level_scale
        local_q = _f32(_f32(local_unscale) * two_level)
        local_q = _ref_ddiv(_ref_convert_to_types(local_q, scale_fmt), two_level)
        return _f32(_ref_ddiv(1.0, local_q)), _f32(local_q)
    if _ref_is_bad(amax):
        return 1.0, 1.0
    scale_d = _FORMAT_MAX[fmt] / amax  # double
    inv = _ref_convert_to_types(_f32(_ref_ddiv(1.0, scale_d)), scale_fmt)
    return _f32(_ref_ddiv(1.0, float(inv))), float(inv)


def _reference_fused_amax_convert(
    x: np.ndarray,
    block_size: int,
    fmt: str,
    scale_fmt: str = "E8M0",
    global_amax: Optional[np.ndarray] = None,
) -> np.ndarray:
    """逐元素复刻 ``amax_and_convert_kernel``（输入输出均为 float32 numpy 数组）。"""
    x = np.ascontiguousarray(x, dtype=np.float32)
    shape, cols = x.shape, x.shape[-1]
    m = x.reshape(-1, cols)
    out = np.zeros(m.shape, dtype=np.float32)
    g_flat = None if global_amax is None else np.ravel(global_amax).astype(np.float32)
    per_channel = g_flat is not None and len(shape) == 2 and g_flat.shape[0] == shape[0]
    for r in range(m.shape[0]):
        g = None if g_flat is None else float(g_flat[r] if per_channel else g_flat.max())
        for b0 in range(0, cols, block_size):
            n = min(block_size, cols - b0)
            amax = 0.0
            for j in range(n):
                amax = max(amax, abs(float(m[r, b0 + j])))
            scale, unscale = _ref_scale(amax, fmt, scale_fmt, g)
            for j in range(n):
                # kernel 内部全部是 float32 运算: xabs * scale -> convert -> * unscale -> sign *
                v = float(m[r, b0 + j])
                sign = -1.0 if v < 0 else 1.0  # CUDA 中 x == 0 时 sign 未初始化，结果仍为 0
                xabs = _ref_convert_to_types(_f32(abs(v) * scale), fmt)
                out[r, b0 + j] = np.float32(sign * _f32(xabs * unscale))
    return out.reshape(shape)


# ---------------------------------------------------------------------------
# 注册
# ---------------------------------------------------------------------------
def _build_kernel(mx_format_map: Dict):
    def _dynamic_block_quantize_npu(
        inputs: torch.Tensor,
        block_size: int,
        amax: Optional[torch.Tensor],
        num_bits,
        exponent_bits: int,
        scale_num_bits: int,
        scale_exponent_bits: int,
        trt_high_precision_dtype: Optional[str] = None,
        onnx_quantizer_type: Optional[str] = None,
    ) -> torch.Tensor:
        """参数解析与 modelopt ``_dynamic_block_quantize_impl`` 保持一致（eager 伪量化路径）。"""
        scale_bits = (scale_exponent_bits, scale_num_bits - scale_exponent_bits - 1)
        if exponent_bits != 0:
            num_bits = (exponent_bits, num_bits - exponent_bits - 1)
        if num_bits not in mx_format_map:
            raise NotImplementedError(
                f"Unsupported num_bits: {num_bits}, scale_bits: {scale_bits} "
                f"for dynamic block quantization."
            )
        assert scale_bits in mx_format_map, f"Scale bits should be in {mx_format_map.keys()}"
        fmt, scale_fmt = mx_format_map[num_bits], mx_format_map[scale_bits]
        # CUDA: 仅 2D 输入且 amax 元素数 == 行数时按 per-channel 使用 global amax
        if torch.is_tensor(amax) and amax.numel() > 1 and not (
            inputs.dim() == 2 and amax.numel() == inputs.size(0)
        ):
            amax = amax.amax()
        return mx_dynamic_block_fake_quant(inputs, block_size, fmt, scale_fmt, amax)

    return _dynamic_block_quantize_npu


def _has_private_use_kernel(op_name: str) -> bool:
    return torch._C._dispatch_has_kernel_for_dispatch_key(op_name, "PrivateUse1")


def _cross_check_impls(device: torch.device) -> None:
    """查表实现与参考实现在 NPU 上的逐位交叉比对（含 E8M0 的全部边界情形），不一致即抛错。

    两个实现的差别只在 E8M0 scale 的来源，后续算子完全相同，因此输出必须逐位一致
    （包括 ±0 的符号）。
    """
    inf = float("inf")
    g = torch.Generator(device="cpu").manual_seed(20261127)
    # 块 amax 的候选值：全部 2 的幂（含非规格化到 2**127）及其相邻浮点数；乘以各格式的
    # dmax 使 ratio 恰为 2 的幂；0 / inf / nan；对数均匀的随机幅值与随机非规格化数
    amps = []
    two = torch.pow(2.0, torch.arange(-149, 128, dtype=torch.float32))
    for t in (two, two * 448.0, two * 6.0, two * 57344.0, two * 3.5):
        for s in (t, -t):
            amps += [
                s,
                torch.nextafter(s, torch.full_like(s, inf)),
                torch.nextafter(s, torch.full_like(s, -inf)),
            ]
    amps.append(torch.tensor([0.0, -0.0, inf, -inf, float("nan")]))
    u = torch.rand(4096, generator=g)
    amps.append(torch.pow(2.0, torch.rand(4096, generator=g) * 275 - 149) * (0.5 + u))
    amps.append(torch.randint(1, 1 << 23, (4096,), generator=g).float() * two[0])
    amps.append(torch.randn(4096, generator=g).abs() + torch.randn(4096, generator=g))
    amps = torch.cat(amps).abs().reshape(-1, 1)
    # 每块 32 个元素：第 0 个为 amax 候选值，其余为 |v|/8 以内的随机值
    noise = torch.randn(amps.numel(), 31, generator=g) * 0.125
    x = torch.cat([amps, noise * amps], dim=1)
    cases = [("e8m0 boundaries", x)]
    big = torch.randn(1024, 2048, generator=g) * torch.pow(
        2.0, torch.randn(1024, 1, generator=g) * 30.0
    )
    cases.append(("wide random", big))
    cases.append(("partial block", x[:, :20]))
    formats = [("E4M3", "E8M0"), ("E2M1", "E8M0"), ("INT8", "E8M0")]
    failures = []
    for name, t in cases:
        for dtype in (torch.float32, torch.bfloat16, torch.float16):
            td = t.clamp(-60000.0, 60000.0).to(dtype).to(device)
            for fmt, sfmt in formats:
                if fmt == "INT8" and dtype != torch.float32:
                    continue
                ref = _fake_quant_ref(td, 32, fmt, sfmt).view(torch.int32 if dtype == torch.float32 else torch.int16)
                out = _fake_quant_lut(td, 32, fmt, sfmt).view(torch.int32 if dtype == torch.float32 else torch.int16)
                if not torch.equal(out, ref):
                    bad = int((out != ref).sum())
                    pos = (out != ref).nonzero()[:3].flatten().tolist()
                    failures.append(f"{name}/{dtype}/{fmt}+{sfmt}: {bad}/{out.numel()} mismatched, first at {pos}")
    if failures:
        raise RuntimeError(
            "NPU MX fake-quant LUT implementation differs from the reference implementation: "
            + "; ".join(failures)
        )


def _self_test(device: torch.device) -> None:
    """NPU 实现与标量参考实现（逐行复刻 CUDA kernel）的逐位一致性自检。"""
    inf = float("inf")
    g = torch.Generator(device="cpu").manual_seed(20261126)
    # 幅值跨度极大的随机数据（覆盖 E8M0 指数范围）；100 列 -> 每行末尾 4 个元素为不完整块
    wide = torch.randn(96, 100, generator=g, dtype=torch.float32) * torch.pow(
        2.0, torch.randn(96, 1, generator=g) * 20.0
    )
    wide = torch.cat([wide, torch.zeros(2, 100)], dim=0)
    # E2M1 的精确边界值及其左右相邻浮点数（每行 amax <= 6 -> scale = 1，边界值保持精确）
    base = torch.tensor([0.0, 0.25, 0.75, 1.0, 1.25, 1.75, 2.5, 3.5, 5.0])
    down = torch.cat([torch.nextafter(base, torch.full_like(base, -inf)), -torch.nextafter(base, torch.full_like(base, -inf))])
    up = torch.cat([torch.nextafter(base, torch.full_like(base, inf)), -torch.nextafter(base, torch.full_like(base, inf))])
    exact = torch.tensor([0.0, 0.25, 0.75, 1.0, 1.25, 1.75, 2.5, 3.5, 5.0, 6.0])
    exact = torch.cat([exact, -exact])
    ties = torch.stack([
        torch.cat([exact, torch.zeros(12)]),
        torch.cat([down, torch.zeros(14)]),
        torch.cat([up, torch.zeros(14)]),
    ])
    # E4M3 的舍入边界：块内 amax = 448 -> scale = 1，元素直接走 fp8 RNE（含 subnormal 与 ties-to-even）
    e4m3_mid = torch.tensor([
        2.0 ** -10, 2.0 ** -10 + 2.0 ** -19, 2.0 ** -9 - 2.0 ** -19, 2.0 ** -9,
        2.0 ** -6 - 2.0 ** -10, 2.0 ** -6, 1.0625, 1.0625 + 2.0 ** -12, 1.1875, 1.1875 + 2.0 ** -11,
        432.0, 432.0 - 2.0 ** -13, 432.0 + 2.0 ** -13, 447.96875, 448.0, 240.0, 240.03125,
    ])
    e4m3_mid = torch.cat([e4m3_mid, -e4m3_mid, torch.tensor([0.5, 0.25, 7.0, -0.0])])
    e4m3_mid = torch.cat([e4m3_mid, torch.zeros(32 - e4m3_mid.numel() % 32)])
    strict_formats = [("E4M3", "E8M0"), ("E2M1", "E8M0")]  # MXFP8 / MXFP4：逐位一致，不一致即抛错
    soft_formats = [("E2M1", "E4M3"), ("E4M3", "E4M3")]  # 一般路径：仅告警
    all_dtypes = (torch.float32, torch.bfloat16, torch.float16)
    # (名称, 输入, global amax, 待测格式, 待测 dtype)。参考实现是纯 Python 标量循环，
    # 非 E8M0 scale 的一般路径（当前搜索空间不使用）只在 float32 上做告警级比对。
    # 二级 scale（NVFP4 类）要求 global amax >= 各块 amax（真实场景为 per-channel / 全局最大值）
    gchan = wide[:16].reshape(4, 400).abs().amax(dim=1, keepdim=True) * 1.5
    cases = [
        ("wide-range + partial block", wide, None, strict_formats, all_dtypes),
        ("e2m1 exact ties", ties, None, strict_formats, all_dtypes),
        ("e4m3 rounding boundaries", e4m3_mid.reshape(1, -1), None, [("E4M3", "E8M0")], all_dtypes),
        ("3d tensor", torch.randn(2, 3, 64, generator=g) * 1e-3, None, strict_formats, all_dtypes),
        ("int8 e8m0", wide[:24], None, [("INT8", "E8M0")], (torch.float32,)),
        ("e4m3 scale per-channel", wide[:16].reshape(4, 400), gchan, soft_formats, (torch.float32,)),
        ("e4m3 scale scalar", wide[:16].reshape(4, 400), gchan.max().reshape(1), soft_formats, (torch.float32,)),
        ("e4m3 scale none", wide[:16].reshape(4, 400), None, soft_formats, (torch.float32,)),
    ]
    failures = []
    for name, x, gamax, formats, dtypes in cases:
        for dtype in dtypes:
            # float16 动态范围有限，先限幅避免溢出为 inf
            xd = x.clamp(-60000.0, 60000.0).to(dtype)
            ref_in = xd.float().numpy()
            g_ref = None if gamax is None else gamax.float().numpy()
            g_dev = None if gamax is None else gamax.to(device)
            for fmt, sfmt in formats:
                ref = torch.from_numpy(
                    _reference_fused_amax_convert(ref_in, 32, fmt, sfmt, g_ref)
                ).to(dtype).float()
                out = mx_dynamic_block_fake_quant(xd.to(device), 32, fmt, sfmt, g_dev)
                out = out.to(torch.float32).cpu()
                if not torch.equal(out, ref):
                    bad = int((out != ref).sum())
                    diff = float((out - ref).abs().max())
                    msg = f"{name}/{dtype}/{fmt}+{sfmt}: {bad}/{out.numel()} mismatched, max|diff|={diff:.3e}"
                    if formats is soft_formats:
                        logger.warning(f"[mx_quant_npu] self-test (non-E8M0 scale path) mismatch: {msg}")
                    else:
                        failures.append(msg)
    if failures:
        raise RuntimeError(
            "NPU MX fake-quant self-test failed (NPU result != CUDA-kernel reference): "
            + "; ".join(failures)
        )
    if _IMPL != "ref":
        _cross_check_impls(device)


def register_npu_mx_dynamic_block_quantize(
    device: Optional[torch.device] = None, self_test: Optional[bool] = None
) -> bool:
    """为 NPU 后端注册 MX 动态分块伪量化 kernel（幂等）。

    必须在 ``import torch_npu`` 之后调用（dispatch key ``"npu"`` 由 torch_npu 注册）。

    Args:
        device: 自检使用的 NPU 设备，默认当前设备。
        self_test: 是否在注册前做逐位一致性自检，默认开启，可用环境变量
            ``EQ_MX_NPU_SELF_TEST=0`` 关闭。

    Returns:
        本次调用是否新完成了注册（已注册时返回 False）。
    """
    if not (hasattr(torch, "npu") and torch.npu.is_available()):
        raise RuntimeError(
            "torch_npu is not available; import torch_npu before calling "
            "register_npu_mx_dynamic_block_quantize()."
        )
    from modelopt.torch.quantization import tensor_quant as _tq  # noqa: F401  (注册 tensorrt:: 算子)

    if _has_private_use_kernel(OP_NAME) and _has_private_use_kernel(OP_NAME_NONE_AMAX):
        return False

    kernel = _build_kernel(_tq.mx_format_map)
    if device is None:
        device = torch.device("npu", torch.npu.current_device())
    if self_test is None:
        self_test = os.environ.get("EQ_MX_NPU_SELF_TEST", "1") != "0"
    if self_test:
        _self_test(device)

    try:
        dispatch_key = "npu"
        torch.library.impl(OP_NAME, dispatch_key)(kernel)
    except RuntimeError:  # 个别 torch_npu 版本只认通用 key
        dispatch_key = "privateuseone"
        torch.library.impl(OP_NAME, dispatch_key)(kernel)
    torch.library.impl(OP_NAME_NONE_AMAX, dispatch_key)(kernel)
    logger.info(
        f"[mx_quant_npu] Registered {OP_NAME} / {OP_NAME_NONE_AMAX} kernel for "
        f"dispatch key '{dispatch_key}' (self_test={self_test})"
    )
    return True
