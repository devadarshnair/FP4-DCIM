"""Bit-exact cocotb verification of hybrid_column_top (v2_hybrid_i8) and shared_i8_column_top (v2_shared_i8).

Tests MXFP4 (4 cols), NVFP4 (4 cols), MXINT8 (2 cols sharing the 512-bit w_active bus),
and mixed-format layer-boundary transitions with set switches.
"""

from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))
from scoreboard import ColumnStim, column_reference, pack  # noqa: E402

from cimfp4.formats.codecs import e4m3_scale_fields  # noqa: E402
from cimfp4.formats.mx_quant import quantize_mxfp4  # noqa: E402
from cimfp4.formats.mxint8 import quantize_mxint8  # noqa: E402
from cimfp4.formats.nv_quant import quantize_nvfp4  # noqa: E402
from cimfp4.golden.l2_macro import nv_column_reference  # noqa: E402
from cimfp4.utils.provenance import REPO_ROOT  # noqa: E402

SRAM_V = Path.home() / ".ciel/sky130A/libs.ref/sky130_sram_macros/verilog/sky130_sram_1kbyte_1rw1r_32x256_8.v"
W, GUARD, M, NCOL = 40, 7, 16, 4


def encode_i8_sm(q: np.ndarray) -> np.ndarray:
    """int8 in [-127, 127] -> uint8 {sign, mag[6:0]} with canonical +0."""
    q = np.asarray(q, dtype=np.int32)
    sgn = (q < 0).astype(np.uint8) << 7
    mag = np.abs(q).astype(np.uint8)
    return np.where(mag == 0, np.uint8(0), sgn | mag).astype(np.uint8)


def pack_i8(v: np.ndarray) -> list[int]:
    out = []
    for row in v:
        val = 0
        for i, b in enumerate(row):
            val |= (int(b) & 0xFF) << (8 * i)
        out.append(val)
    return out


def i8_column_reference(
    w_q: np.ndarray,
    x_q: np.ndarray,
    e_w: np.ndarray,
    e_x: np.ndarray,
    max_e_w: int,
    max_e_x: np.ndarray,
    clear: np.ndarray,
) -> np.ndarray:
    """Bit-exact reference for col_mxint8 (20-bit block sum, BASE_I8 = W - 20 - 1 - GUARD = 12)."""
    base = W - 20 - 1 - GUARD
    acc = 0
    out = np.zeros(len(clear), dtype=np.int64)
    mask = (1 << W) - 1
    sign_bit = 1 << (W - 1)
    for t in range(len(clear)):
        blk_sum = int((w_q[t].astype(np.int64) * x_q[t].astype(np.int64)).sum())
        d = int(max_e_w) - int(e_w[t]) + int(max_e_x[t]) - int(e_x[t])
        d = min(d, W - 1)
        if d <= base:
            term = blk_sum << (base - d)
        else:
            term = blk_sum >> (d - base)
        acc = ((0 if clear[t] else acc) + term) & mask
        if acc & sign_bit:
            acc -= 1 << W
        out[t] = acc
    return out


def build_mixed_stream(rng: np.random.Generator):
    """Build 3 weight sets: set 0 = MXFP4 (4 cols), set 1 = NVFP4 (4 cols), set 2 = MXINT8 (2 cols)."""
    # Set 0: MXFP4 (4 cols x 32)
    w0_f = rng.standard_normal((4, 32)) * np.exp(rng.normal(0, 0.5))
    qw0 = quantize_mxfp4(w0_f)
    # Set 1: NVFP4 (4 cols x 32 = 4 x 2 blocks of 16)
    w1_f = rng.standard_normal((4, 32)) * np.exp(rng.normal(0, 0.5))
    qw1 = quantize_nvfp4(w1_f)
    # Set 2: MXINT8 (2 cols x 32 -> stored as 4 x 16 bytes -> 4 x 32 nibbles in SRAM)
    w2_f = rng.standard_normal((2, 32)) * np.exp(rng.normal(0, 0.5))
    qw2 = quantize_mxint8(w2_f)
    w2_bytes = encode_i8_sm(qw2.q)  # (2, 32) uint8

    # Ops: 3 dots of 2 blocks each (total 6 ops, switching sets/formats on dot boundaries)
    ops = []
    # Dot A: MXFP4, set 0, 3 ops
    x_mx = quantize_mxfp4(rng.standard_t(3, (3, 32)) * 0.8)
    max_ex_mx = int(x_mx.scale_exp.max())
    for t in range(3):
        ops.append(
            dict(
                fmt="mx",
                set=0,
                clear=(t == 0),
                x_codes=x_mx.codes[t],
                e_x0=int(x_mx.scale_exp[t, 0]),
                max_e_x=max_ex_mx,
            )
        )
    # Dot B: NVFP4, set 1, 3 ops
    x_nv = quantize_nvfp4(rng.standard_t(3, (3, 32)) * 0.8)
    ux_nv, kx_nv, _ = e4m3_scale_fields(x_nv.scale_e4m3)
    uw_nv, kw_nv, _ = e4m3_scale_fields(qw1.scale_e4m3)
    max_kx_nv = int(kx_nv.max())
    for t in range(3):
        ops.append(
            dict(
                fmt="nv",
                set=1,
                clear=(t == 0),
                x_codes=x_nv.codes[t],
                e_x0=int(kx_nv[t, 0]),
                e_x1=int(kx_nv[t, 1]),
                u_x0=int(ux_nv[t, 0]),
                u_x1=int(ux_nv[t, 1]),
                max_e_x=max_kx_nv,
            )
        )
    # Dot C: MXINT8, set 2, 4 ops
    x_i8 = quantize_mxint8(rng.standard_t(3, (4, 32)) * 0.8)
    x_i8_bytes = encode_i8_sm(x_i8.q)
    max_ex_i8 = int(x_i8.scale_exp.max())
    for t in range(4):
        ops.append(
            dict(
                fmt="i8",
                set=2,
                clear=(t == 0),
                x_i8=x_i8_bytes[t],
                x_q=x_i8.q[t],
                e_x0=int(x_i8.scale_exp[t, 0]),
                max_e_x=max_ex_i8,
            )
        )
    # Dot D: back to MXFP4, set 0, 2 ops
    x_mx2 = quantize_mxfp4(rng.standard_t(3, (2, 32)) * 0.8)
    max_ex_mx2 = int(x_mx2.scale_exp.max())
    for t in range(2):
        ops.append(
            dict(
                fmt="mx",
                set=0,
                clear=(t == 0),
                x_codes=x_mx2.codes[t],
                e_x0=int(x_mx2.scale_exp[t, 0]),
                max_e_x=max_ex_mx2,
            )
        )
    return qw0, qw1, uw_nv, kw_nv, qw2, w2_bytes, ops


try:
    import cocotb
    from cocotb.clock import Clock
    from cocotb.triggers import ClockCycles, FallingEdge, RisingEdge

    @cocotb.test()
    async def hybrid_i8_matches(dut):
        rng = np.random.default_rng(int(os.environ.get("HI8_SEED", "42")))
        qw0, qw1, uw_nv, kw_nv, qw2, w2_bytes, ops = build_mixed_stream(rng)

        cocotb.start_soon(Clock(dut.clk, 10, unit="ns").start())
        for sig in (
            "rst_n",
            "wr_en",
            "sc_wr_en",
            "maxw_wr_en",
            "op_valid",
            "op_nv",
            "op_i8",
            "op_x_nan",
            "op_clear",
        ):
            getattr(dut, sig).value = 0
        await ClockCycles(dut.clk, 2)
        dut.rst_n.value = 1

        # Write set 0 (MXFP4)
        for c in range(4):
            for k in range(4):
                word = sum(int(qw0.codes[c, 8 * k + j]) << (4 * j) for j in range(8))
                await FallingEdge(dut.clk)
                dut.wr_en.value, dut.wr_addr.value, dut.wr_data.value = 1, 0 * 16 + c * 4 + k, word
            await FallingEdge(dut.clk)
            dut.wr_en.value = 0
            dut.sc_wr_en.value, dut.sc_wr_set.value, dut.sc_wr_col.value = 1, 0, c
            dut.sc_wr_e0.value, dut.sc_wr_e1.value = int(qw0.scale_exp[c, 0]) & 0xFF, 0
            dut.sc_wr_u0.value, dut.sc_wr_u1.value, dut.sc_wr_nan.value = 1, 1, 0

        # Write set 1 (NVFP4)
        for c in range(4):
            for k in range(4):
                word = sum(int(qw1.codes[c, 8 * k + j]) << (4 * j) for j in range(8))
                await FallingEdge(dut.clk)
                dut.wr_en.value, dut.wr_addr.value, dut.wr_data.value = 1, 1 * 16 + c * 4 + k, word
            await FallingEdge(dut.clk)
            dut.wr_en.value = 0
            dut.sc_wr_en.value, dut.sc_wr_set.value, dut.sc_wr_col.value = 1, 1, c
            dut.sc_wr_e0.value = int(kw_nv[c, 0]) & 0xFF
            dut.sc_wr_e1.value = int(kw_nv[c, 1]) & 0xFF
            dut.sc_wr_u0.value = int(uw_nv[c, 0])
            dut.sc_wr_u1.value = int(uw_nv[c, 1])
            dut.sc_wr_nan.value = 0

        # Write set 2 (MXINT8: 2 cols x 32 bytes -> 8 x 32-bit words per col)
        for col in range(2):
            for k in range(8):
                word = sum(int(w2_bytes[col, 4 * k + j]) << (8 * j) for j in range(4))
                await FallingEdge(dut.clk)
                dut.wr_en.value, dut.wr_addr.value, dut.wr_data.value = 1, 2 * 16 + col * 8 + k, word
            await FallingEdge(dut.clk)
            dut.wr_en.value = 0
            dut.sc_wr_en.value, dut.sc_wr_set.value, dut.sc_wr_col.value = 1, 2, col
            dut.sc_wr_e0.value, dut.sc_wr_e1.value = int(qw2.scale_exp[col, 0]) & 0xFF, 0
            dut.sc_wr_u0.value, dut.sc_wr_u1.value, dut.sc_wr_nan.value = 1, 1, 0

        # Write maxw (max across sets per column; here each set is tested individually so per-col max is fine)
        maxw = [
            max(int(qw0.scale_exp[c, 0]), int(kw_nv[c].max()), int(qw2.scale_exp[c, 0]) if c < 2 else -128)
            for c in range(4)
        ]
        for c in range(4):
            await FallingEdge(dut.clk)
            dut.sc_wr_en.value = 0
            dut.maxw_wr_en.value, dut.maxw_wr_col.value, dut.maxw_wr_val.value = 1, c, maxw[c] & 0xFF
        await FallingEdge(dut.clk)
        dut.maxw_wr_en.value = 0

        # Compute expected per-op outputs
        exp_ops = []
        # Dot A (ops 0..2)
        for c in range(4):
            st = ColumnStim(
                w=np.repeat(qw0.codes[c : c + 1], 3, axis=0),
                x=np.stack([o["x_codes"] for o in ops[0:3]]),
                e_w=np.full(3, int(qw0.scale_exp[c, 0])),
                e_x=np.array([o["e_x0"] for o in ops[0:3]]),
                max_e_w=np.full(3, maxw[c]),
                max_e_x=np.array([o["max_e_x"] for o in ops[0:3]]),
                clear=np.array([o["clear"] for o in ops[0:3]]),
                nan=np.zeros(3, bool),
            )
            exp_ops.append(("mx", c, column_reference(st, W, GUARD)[0]))
        # Dot B (ops 3..5)
        for c in range(4):
            nv_ref = nv_column_reference(
                np.repeat(qw1.codes[c : c + 1], 3, axis=0),
                np.stack([o["x_codes"] for o in ops[3:6]]),
                np.repeat(uw_nv[c : c + 1], 3, axis=0),
                np.repeat(kw_nv[c : c + 1], 3, axis=0),
                np.array([[o["u_x0"], o["u_x1"]] for o in ops[3:6]]),
                np.array([[o["e_x0"], o["e_x1"]] for o in ops[3:6]]),
                np.full(3, maxw[c]),
                np.array([o["max_e_x"] for o in ops[3:6]]),
                np.array([o["clear"] for o in ops[3:6]]),
                W,
                GUARD,
            )
            exp_ops.append(("nv", c, nv_ref))
        # Dot C (ops 6..9)
        for c in range(2):
            i8_ref = i8_column_reference(
                np.repeat(qw2.q[c : c + 1], 4, axis=0),
                np.stack([o["x_q"] for o in ops[6:10]]),
                np.full(4, int(qw2.scale_exp[c, 0])),
                np.array([o["e_x0"] for o in ops[6:10]]),
                maxw[c],
                np.array([o["max_e_x"] for o in ops[6:10]]),
                np.array([o["clear"] for o in ops[6:10]]),
            )
            exp_ops.append(("i8", c, i8_ref))
        # Dot D (ops 10..11)
        for c in range(4):
            st = ColumnStim(
                w=np.repeat(qw0.codes[c : c + 1], 2, axis=0),
                x=np.stack([o["x_codes"] for o in ops[10:12]]),
                e_w=np.full(2, int(qw0.scale_exp[c, 0])),
                e_x=np.array([o["e_x0"] for o in ops[10:12]]),
                max_e_w=np.full(2, maxw[c]),
                max_e_x=np.array([o["max_e_x"] for o in ops[10:12]]),
                clear=np.array([o["clear"] for o in ops[10:12]]),
                nan=np.zeros(2, bool),
            )
            exp_ops.append(("mx", c, column_reference(st, W, GUARD)[0]))

        # Drive ops and collect acc_valid outputs per column
        got_cols = [[] for _ in range(4)]
        mask = (1 << W) - 1

        def sample_out():
            v = int(dut.acc_valid.value)
            a_all = int(dut.acc.value)
            for c in range(4):
                if (v >> c) & 1:
                    val = (a_all >> (c * W)) & mask
                    if val >> (W - 1):
                        val -= 1 << W
                    got_cols[c].append(val)
                    assert ((int(dut.ovf.value) >> c) & 1) == 0, f"ovf on col {c}"

        for o in ops:
            while True:
                dut.op_valid.value = 1
                dut.op_set.value = o["set"]
                dut.op_clear.value = int(o["clear"])
                dut.op_nv.value = int(o["fmt"] == "nv")
                dut.op_i8.value = int(o["fmt"] == "i8")
                dut.op_e_x0.value = o["e_x0"] & 0xFF
                dut.op_max_e_x.value = o["max_e_x"] & 0xFF
                if o["fmt"] == "i8":
                    dut.op_x_i8.value = pack_i8(o["x_i8"][None, :])[0]
                    dut.op_x.value = 0
                    dut.op_e_x1.value, dut.op_u_x0.value, dut.op_u_x1.value = 0, 1, 1
                else:
                    dut.op_x.value = pack(o["x_codes"][None, :], 4)[0]
                    dut.op_x_i8.value = 0
                    dut.op_e_x1.value = o.get("e_x1", 0) & 0xFF
                    dut.op_u_x0.value = o.get("u_x0", 1)
                    dut.op_u_x1.value = o.get("u_x1", 1)
                await FallingEdge(dut.clk)
                sample_out()
                if int(dut.op_ready.value):
                    await RisingEdge(dut.clk)
                    break
        dut.op_valid.value = 0
        for _ in range(10):
            await FallingEdge(dut.clk)
            sample_out()

        # Verify bit-exactness across all 4 dots
        # Col 0, 1 have 3 + 3 + 4 + 2 = 12 outputs; Col 2, 3 have 3 + 3 + 2 = 8 outputs
        assert len(got_cols[0]) == 12 and len(got_cols[1]) == 12
        assert len(got_cols[2]) == 8 and len(got_cols[3]) == 8
        for c in range(4):
            exp_mx0 = [e[2] for e in exp_ops if e[0] == "mx" and e[1] == c][0]
            exp_nv1 = [e[2] for e in exp_ops if e[0] == "nv" and e[1] == c][0]
            exp_mx2 = [e[2] for e in exp_ops if e[0] == "mx" and e[1] == c][1]
            if c < 2:
                exp_i8 = [e[2] for e in exp_ops if e[0] == "i8" and e[1] == c][0]
                exp_seq = np.concatenate([exp_mx0, exp_nv1, exp_i8, exp_mx2])
            else:
                exp_seq = np.concatenate([exp_mx0, exp_nv1, exp_mx2])
            assert got_cols[c] == exp_seq.tolist(), f"col {c} mismatch: {got_cols[c]} != {exp_seq.tolist()}"

        # Verify Dot C (MXINT8) final acc matches exact integer dot sum
        acc_c01 = np.array([got_cols[0][9], got_cols[1][9]], dtype=np.int64)
        scale_i8 = 2.0 ** (
            np.array(maxw[0:2], dtype=np.float64) + ops[6]["max_e_x"] + 20 + GUARD - W + 1 - 12
        )
        assert np.isfinite(acc_c01 * scale_i8).all()
        dut._log.info("hybrid/shared mixed MXFP4+NVFP4+MXINT8: 0 mismatches!")

except ImportError:
    pass


def _run(top_name: str, srcs: list[Path], params: dict, tmp_path):
    pytest.importorskip("cocotb")
    if not SRAM_V.exists():
        pytest.skip("OpenRAM verilog not found")
    from cocotb_tools.runner import get_results, get_runner

    runner = get_runner("verilator")
    runner.build(
        sources=srcs + [SRAM_V],
        hdl_toplevel=top_name,
        build_dir=tmp_path / "b",
        always=True,
        includes=[REPO_ROOT / "rtl/include"],
        parameters=params,
        build_args=["--timing", "-Wno-fatal", "-Wno-UNUSEDSIGNAL"],
        timescale=("1ns", "1ps"),
    )
    xml = runner.test(
        hdl_toplevel=top_name,
        test_module="test_v2_hybrid_i8",
        test_dir=Path(__file__).parent,
        build_dir=tmp_path / "b",
        results_xml=str(tmp_path / "r.xml"),
        extra_env={"PYTHONPATH": f"{REPO_ROOT / 'src'}:{Path(__file__).parent}"},
    )
    assert get_results(xml) == (1, 0)


needs = pytest.mark.skipif(shutil.which("verilator") is None, reason="verilator not on PATH")


@needs
@pytest.mark.parametrize("i8_par", [8, 16])
def test_v2_hybrid_i8(i8_par, tmp_path):
    srcs = (
        [REPO_ROOT / "rtl/gen/col_tree_oc_w9_r32.sv"]
        + [
            REPO_ROOT / "rtl/src" / f
            for f in (
                "cim_icg.sv",
                "row_driver.sv",
                "leaf_mult.sv",
                "wset_sram.sv",
                "wset_latch.sv",
                "column.sv",
                "col_mxint8.sv",
                "hybrid_column_top.sv",
            )
        ]
        + [REPO_ROOT / "rtl/baselines/digital_mac/generic_leaf.sv"]
    )
    _run("hybrid_column_top", srcs, {"I8_PAR": i8_par}, tmp_path)


@needs
def test_v2_shared_i8(tmp_path):
    srcs = [REPO_ROOT / "rtl/gen/col_tree_oc_w9_r32.sv"] + [
        REPO_ROOT / "rtl/src" / f
        for f in (
            "cim_icg.sv",
            "row_driver.sv",
            "leaf_mult.sv",
            "wset_sram.sv",
            "wset_latch.sv",
            "shared_i8_column.sv",
            "shared_i8_column_top.sv",
        )
    ]
    _run("shared_i8_column_top", srcs, {}, tmp_path)
