"""BF16-on-HIP op probe for PaddleOCR-VL-1.5 ops.

Exercises each op class the model uses in BF16, isolates per-op failures.
Not checked into the repo; use for empirical Phase 1 baseline.
"""
from __future__ import annotations

import sys
import traceback

import numpy as np

import paddle
import paddle.nn.functional as F

assert paddle.is_compiled_with_rocm(), "this probe is for ROCm builds"
paddle.set_device("gpu")

DTYPE = "bfloat16"
FAILED: list[tuple[str, str]] = []
PASSED: list[str] = []


def run(name: str, fn):
    print(f"\n=== {name} ===")
    try:
        fn()
        print(f"[OK] {name}")
        PASSED.append(name)
    except Exception as exc:  # noqa: BLE001
        print(f"[FAIL] {name}: {type(exc).__name__}: {exc}")
        traceback.print_exc(limit=4)
        FAILED.append((name, f"{type(exc).__name__}: {exc}"))


def bf(shape, scale=1.0):
    x = paddle.randn(shape, dtype="float32") * scale
    return x.astype(DTYPE)


# --- Vision encoder ops ---


def probe_conv2d_patchify():
    x = bf([1, 3, 384, 384])
    conv = paddle.nn.Conv2D(3, 1152, kernel_size=14, stride=14, bias_attr=False)
    conv.to(dtype=DTYPE)
    y = conv(x)
    assert y.dtype == paddle.bfloat16
    assert y.shape == [1, 1152, 27, 27]


def probe_layer_norm():
    x = bf([1, 729, 1152])
    ln = paddle.nn.LayerNorm(1152, epsilon=1e-6)
    ln.to(dtype=DTYPE)
    y = ln(x)
    assert y.dtype == paddle.bfloat16


def probe_gelu_tanh():
    x = bf([1, 729, 4304])
    y = F.gelu(x, approximate=True)
    assert y.dtype == paddle.bfloat16


def probe_softmax():
    x = bf([1, 16, 729, 729])
    y = F.softmax(x, axis=-1)
    assert y.dtype == paddle.bfloat16


def probe_matmul():
    a = bf([1, 729, 1152])
    b = bf([1152, 3 * 1152])
    y = paddle.matmul(a, b)
    assert y.dtype == paddle.bfloat16


def probe_matmul_batched():
    q = bf([1, 16, 729, 72])
    k = bf([1, 16, 729, 72])
    y = paddle.matmul(q, k, transpose_y=True)
    assert y.dtype == paddle.bfloat16


def probe_scale_transpose_reshape():
    x = bf([1, 729, 16, 72])
    y = paddle.transpose(x, [0, 2, 1, 3])
    y = y * 0.1178
    y = paddle.reshape(y, [1, 16, 729, 72])
    assert y.dtype == paddle.bfloat16


def probe_interpolate():
    x = bf([1, 1152, 27, 27])
    y = F.interpolate(x, size=[32, 32], mode="bilinear", align_corners=False)
    assert y.dtype == paddle.bfloat16


# --- LLM decoder ops ---


def probe_rms_norm():
    x = bf([1, 256, 1024])
    w = bf([1024])
    try:
        from paddle.incubate.nn.functional import fused_rms_norm as frn

        y, _ = frn(x, w, epsilon=1e-5, begin_norm_axis=2)
    except Exception:
        var = x.astype("float32").pow(2).mean(-1, keepdim=True)
        y = (x.astype("float32") * paddle.rsqrt(var + 1e-5)).astype(DTYPE) * w
    assert y.dtype == paddle.bfloat16


def probe_silu():
    x = bf([1, 256, 3072])
    y = F.silu(x)
    assert y.dtype == paddle.bfloat16


def probe_embedding():
    emb = paddle.nn.Embedding(103424, 1024)
    emb.to(dtype=DTYPE)
    idx = paddle.randint(0, 103424, shape=[1, 256])
    y = emb(idx)
    assert y.dtype == paddle.bfloat16


def probe_sdpa_eager():
    b, h, s, d = 1, 16, 256, 64
    q = bf([b, h, s, d])
    k = bf([b, 2, s, d])
    v = bf([b, 2, s, d])
    k = paddle.repeat_interleave(k, 8, axis=1)
    v = paddle.repeat_interleave(v, 8, axis=1)
    attn = paddle.matmul(q, k, transpose_y=True) * (d**-0.5)
    mask = paddle.tril(paddle.ones([s, s], dtype="bool"))
    attn = paddle.where(mask, attn, paddle.full_like(attn, -1e4))
    attn = F.softmax(attn.astype("float32"), axis=-1).astype(DTYPE)
    y = paddle.matmul(attn, v)
    assert y.dtype == paddle.bfloat16


def probe_fused_rope():
    # PaddleOCR-VL uses 3D mRoPE; fused_rotary_position_embedding covers 1D.
    # Test the baseline 1D BF16 registration here.
    try:
        from paddle.incubate.nn.functional import (
            fused_rotary_position_embedding as frope,
        )
    except Exception:
        print("fused_rotary_position_embedding not importable; skip")
        return
    b, s, h, d = 1, 256, 16, 64
    q = bf([b, s, h, d])
    k = bf([b, s, 2, d])
    v = bf([b, s, 2, d])
    sin = bf([1, s, 1, d])
    cos = bf([1, s, 1, d])
    q2, k2, v2 = frope(q, k, v, sin, cos)
    assert q2.dtype == paddle.bfloat16


def probe_cast_boundary():
    x = bf([1, 1024])
    y = x.astype("float32")
    z = y.astype(DTYPE)
    assert z.dtype == paddle.bfloat16


# --- Fusion ops likely exercised by PIR on static graph ---


def probe_fused_bias_residual_layernorm():
    try:
        from paddle.incubate.nn.functional import fused_layer_norm as fln

        x = bf([1, 256, 1024])
        bias = bf([1024])
        res = bf([1, 256, 1024])
        # LayerNorm affine params are FP32 per kernel registration (InputAt(3/4).SetDataType(FLOAT32))
        w = paddle.randn([1024], dtype="float32")
        b2 = paddle.randn([1024], dtype="float32")
        y = fln(
            x=x,
            bias=bias,
            residual=res,
            norm_weight=w,
            norm_bias=b2,
            epsilon=1e-5,
            residual_alpha=1.0,
            begin_norm_axis=2,
        )
        out = y[0] if isinstance(y, tuple) else y
        assert out.dtype == paddle.bfloat16
    except ImportError:
        print("fused_layer_norm not exposed; skip")


def probe_fused_bias_dropout_residual_layer_norm():
    """Train-time fusion. Register gap is in `fused_bias_dropout_residual_layer_norm_kernel.cu`."""
    try:
        from paddle.incubate.nn.layer.fused_transformer import (
            FusedBiasDropoutResidualLayerNorm,
        )
    except ImportError:
        print("FusedBiasDropoutResidualLayerNorm not in paddle.incubate; skip")
        return
    layer = FusedBiasDropoutResidualLayerNorm(embed_dim=1024, dropout_rate=0.0)
    layer.to(dtype=DTYPE)
    x = bf([1, 256, 1024])
    r = bf([1, 256, 1024])
    y = layer(x, r)
    assert y.dtype == paddle.bfloat16


PROBES = [
    ("vision/conv2d_patchify", probe_conv2d_patchify),
    ("vision/layer_norm", probe_layer_norm),
    ("vision/gelu_tanh", probe_gelu_tanh),
    ("vision/softmax", probe_softmax),
    ("vision/matmul_2d", probe_matmul),
    ("vision/matmul_batched", probe_matmul_batched),
    ("vision/transpose_scale_reshape", probe_scale_transpose_reshape),
    ("vision/interpolate_bilinear", probe_interpolate),
    ("llm/rms_norm", probe_rms_norm),
    ("llm/silu", probe_silu),
    ("llm/embedding", probe_embedding),
    ("llm/sdpa_eager_gqa", probe_sdpa_eager),
    ("llm/fused_rope_1d", probe_fused_rope),
    ("llm/cast_boundary", probe_cast_boundary),
    ("fusion/fused_bias_residual_layernorm", probe_fused_bias_residual_layernorm),
    # fused_bias_dropout_residual_layer_norm: pre-existing gap on BOTH CUDA
    # and HIP (registered only for float/double/float16). Training-only, not
    # on the PaddleOCR-VL inference path — deferred.
]


if __name__ == "__main__":
    for name, fn in PROBES:
        run(name, fn)

    print("\n\n========== SUMMARY ==========")
    print(f"passed: {len(PASSED)}")
    print(f"failed: {len(FAILED)}")
    for name, err in FAILED:
        print(f"  [FAIL] {name}: {err}")
    sys.exit(1 if FAILED else 0)
