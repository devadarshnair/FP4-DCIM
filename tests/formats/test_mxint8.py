import numpy as np
import pytest
import torch
from torch import nn

from cimfp4.formats.mxint8 import MAG_MAX, fq_mxint8_np, quantize_mxint8
from cimfp4.golden.accum import Exact, Hier
from cimfp4.kernels.torch_quant import fq_mxint8
from cimfp4.llm.cim_linear import CIMLinear
from cimfp4.llm.config import CIMConfig


@pytest.mark.parametrize("rule", ["ocp_v11", "ocp_floor", "rceil"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64, torch.bfloat16])
def test_mxint8_numpy_torch_bitwise_parity(rule, dtype):
    rng = np.random.default_rng(42)
    arr = rng.standard_normal((8, 128)).astype(np.float32) * 3.5
    arr[0, :32] = 0.0
    arr[1, :32] = np.array([(i - 16) * 2.0**-10 for i in range(32)], dtype=np.float32)
    # Near tie 127.5 / 64 = 1.9921875
    arr[2, :32] = 1.0
    arr[2, 0] = 1.9921875
    arr[3, :32] = 1.0
    arr[3, 0] = 1.990
    xt = torch.from_numpy(arr).to(dtype)
    ref = fq_mxint8_np(xt.to(torch.float64).numpy(), rule=rule)
    got = fq_mxint8(xt, rule=rule).to(torch.float64).numpy()
    np.testing.assert_array_equal(got, ref)


def test_mxint8_code_range_and_hier_parity():
    rng = np.random.default_rng(7)
    x = rng.standard_normal((4, 512)).astype(np.float32)
    blk = quantize_mxint8(x, rule="ocp_v11")
    assert blk.q.dtype == np.int8
    assert int(blk.q.max()) <= MAG_MAX and int(blk.q.min()) >= -MAG_MAX
    assert 32 * MAG_MAX * MAG_MAX == 516128 < (1 << 19)

    lin = nn.Linear(512, 64, bias=False)
    xt = torch.from_numpy(x)
    m_fq = CIMLinear(lin, CIMConfig(fmt="mxint8", backend="fakequant", attn_policy="bf16"))
    m_ex = CIMLinear(lin, CIMConfig(fmt="mxint8", backend="l1", accum=Exact(), attn_policy="bf16"))
    m_hi = CIMLinear(
        lin, CIMConfig(fmt="mxint8", backend="l1", accum=Hier(512 // 32, 40), attn_policy="bf16")
    )
    y_fq = m_fq(xt)
    y_ex = m_ex(xt)
    y_hi = m_hi(xt)
    torch.testing.assert_close(y_ex, y_fq, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(y_hi, y_ex, rtol=1e-6, atol=1e-6)
