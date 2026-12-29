from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np
import yaml

from cimfp4.formats.codecs import e4m3_scale_fields
from cimfp4.formats.mx_quant import quantize_mxfp4
from cimfp4.formats.mxint8 import quantize_mxint8
from cimfp4.formats.nv_quant import quantize_nvfp4
from cimfp4.utils.provenance import REPO_ROOT
from experiments.d4_hw_power_col import compute_energy_fj

CELLS_V = Path.home() / ".ciel/sky130A/libs.ref/sky130_fd_sc_hd/verilog"
SRAM_GLS = REPO_ROOT / "build/models/sky130_sram_1kbyte_1rw1r_32x256_8_gls.v"
SYNTH_DIR = REPO_ROOT / "build/synth_td_d4"
SRAM_YAML = REPO_ROOT / "docs/spec/sram_energy.yaml"
TB_DIR = REPO_ROOT / "build/power_d4/tile"


def encode_i8_sm(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, dtype=np.int32)
    sgn = (q < 0).astype(np.uint8) << 7
    mag = np.abs(q).astype(np.uint8)
    return np.where(mag == 0, np.uint8(0), sgn | mag).astype(np.uint8)


def run_one(design: str, fmt: str, has_nv_i8_ports: bool, n_ops: int = 128, reuse: int = 64) -> dict:
    rng = np.random.default_rng(123)
    n_sets = n_ops // reuse
    wd = TB_DIR / f"{design}_{fmt}"
    wd.mkdir(parents=True, exist_ok=True)
    vcd = wd / "dump.vcd"
    win_txt = wd / "win.txt"

    # Generate weights (n_sets x 4 cols x 32) and activations (n_ops x 32)
    w_words = []  # (set, word_idx, data)
    sc_writes = []  # (set, col, e0, e1, u0, u1)
    maxw_vals = [-128] * 4

    if fmt == "mxfp4":
        qw = quantize_mxfp4(rng.standard_normal((n_sets, 4, 32)) * 0.5)
        qx = quantize_mxfp4(rng.standard_t(3, (n_ops, 32)) * 0.5)
        for s in range(n_sets):
            for c in range(4):
                for k in range(4):
                    w = sum(int(qw.codes[s, c, 8 * k + j]) << (4 * j) for j in range(8))
                    w_words.append((s * 16 + c * 4 + k, w))
                e0 = int(qw.scale_exp[s, c, 0])
                maxw_vals[c] = max(maxw_vals[c], e0)
                sc_writes.append((s, c, e0 & 0xFF, 0, 1, 1))
        x_hex = [sum(int(qx.codes[t, r]) << (4 * r) for r in range(32)) for t in range(n_ops)]
        ex0 = [int(qx.scale_exp[t, 0]) & 0xFF for t in range(n_ops)]
        ex1 = [0] * n_ops
        ux0 = [1] * n_ops
        ux1 = [1] * n_ops
        max_ex = int(qx.scale_exp.max()) & 0xFF
        macs_per_op = 128
    elif fmt == "nvfp4":
        qw = quantize_nvfp4(rng.standard_normal((n_sets, 4, 32)) * 0.5)
        qx = quantize_nvfp4(rng.standard_t(3, (n_ops, 32)) * 0.5)
        uw, kw, _ = e4m3_scale_fields(qw.scale_e4m3)
        ux, kx, _ = e4m3_scale_fields(qx.scale_e4m3)
        for s in range(n_sets):
            for c in range(4):
                for k in range(4):
                    w = sum(int(qw.codes[s, c, 8 * k + j]) << (4 * j) for j in range(8))
                    w_words.append((s * 16 + c * 4 + k, w))
                e0, e1 = int(kw[s, c, 0]), int(kw[s, c, 1])
                maxw_vals[c] = max(maxw_vals[c], e0, e1)
                sc_writes.append((s, c, e0 & 0xFF, e1 & 0xFF, int(uw[s, c, 0]), int(uw[s, c, 1])))
        x_hex = [sum(int(qx.codes[t, r]) << (4 * r) for r in range(32)) for t in range(n_ops)]
        ex0 = [int(kx[t, 0]) & 0xFF for t in range(n_ops)]
        ex1 = [int(kx[t, 1]) & 0xFF for t in range(n_ops)]
        ux0 = [int(ux[t, 0]) for t in range(n_ops)]
        ux1 = [int(ux[t, 1]) for t in range(n_ops)]
        max_ex = int(kx.max()) & 0xFF
        macs_per_op = 128
    else:  # mxint8 (2 cols x 32 bytes)
        qw = quantize_mxint8(rng.standard_normal((n_sets, 2, 32)) * 0.5)
        qx = quantize_mxint8(rng.standard_t(3, (n_ops, 32)) * 0.5)
        wb = encode_i8_sm(qw.q)
        xb = encode_i8_sm(qx.q)
        for s in range(n_sets):
            for c in range(2):
                for k in range(8):
                    w = sum(int(wb[s, c, 4 * k + j]) << (8 * j) for j in range(4))
                    w_words.append((s * 16 + c * 8 + k, w))
                e0 = int(qw.scale_exp[s, c, 0])
                maxw_vals[c] = max(maxw_vals[c], e0)
                sc_writes.append((s, c, e0 & 0xFF, 0, 1, 1))
        x_hex = [sum(int(xb[t, r]) << (8 * r) for r in range(32)) for t in range(n_ops)]
        ex0 = [int(qx.scale_exp[t, 0]) & 0xFF for t in range(n_ops)]
        ex1 = [0] * n_ops
        ux0 = [1] * n_ops
        ux1 = [1] * n_ops
        max_ex = int(qx.scale_exp.max()) & 0xFF
        macs_per_op = 64

    stim_w = wd / "stim_w.txt"
    with stim_w.open("w") as f:
        for addr, val in w_words:
            f.write(f"{addr:x} {val:x}\n")
    stim_sc = wd / "stim_sc.txt"
    with stim_sc.open("w") as f:
        for s, c, e0, e1, u0, u1 in sc_writes:
            f.write(f"{s:x} {c:x} {e0:x} {e1:x} {u0:x} {u1:x}\n")
    stim_op = wd / "stim_op.txt"
    with stim_op.open("w") as f:
        for t in range(n_ops):
            s = t // reuse
            clr = 1 if (t % reuse == 0) else 0
            f.write(f"{s:x} {clr:x} {x_hex[t]:x} {ex0[t]:x} {ex1[t]:x} {ux0[t]:x} {ux1[t]:x} {max_ex:x}\n")

    top_mod = {
        "v2_sram_m16_sm": "column_top",
        "dpu": "dpu_column",
        "v2_hybrid_i8_p4": "hybrid_column_top",
        "v2_hybrid_i8_p8": "hybrid_column_top",
        "v2_hybrid_i8_p16": "hybrid_column_top",
        "v2_shared_i8": "shared_i8_column_top",
    }[design]

    if has_nv_i8_ports:
        dut_ports = f"""  reg op_nv = {1 if fmt == "nvfp4" else 0}, op_i8 = {1 if fmt == "mxint8" else 0};
  reg [127:0] op_x = 0;
  reg [255:0] op_x_i8 = 0;
  reg sc_wr_en = 0, sc_wr_nan = 0;
  reg [3:0] sc_wr_set = 0, sc_wr_u0 = 1, sc_wr_u1 = 1;
  reg [1:0] sc_wr_col = 0;
  reg [7:0] sc_wr_e0 = 0, sc_wr_e1 = 0, op_e_x0 = 0, op_e_x1 = 0;
  reg [3:0] op_u_x0 = 1, op_u_x1 = 1;
  {top_mod} dut (
    .clk(clk), .rst_n(rst_n), .wr_en(wr_en), .wr_addr(wr_addr), .wr_data(wr_data),
    .sc_wr_en(sc_wr_en), .sc_wr_set(sc_wr_set), .sc_wr_col(sc_wr_col),
    .sc_wr_e0(sc_wr_e0), .sc_wr_e1(sc_wr_e1), .sc_wr_u0(sc_wr_u0), .sc_wr_u1(sc_wr_u1), .sc_wr_nan(sc_wr_nan),
    .maxw_wr_en(maxw_wr_en), .maxw_wr_col(maxw_wr_col), .maxw_wr_val(maxw_wr_val),
    .op_valid(op_valid), .op_ready(op_ready), .op_nv(op_nv), .op_i8(op_i8),
    .op_x(op_x), .op_x_i8(op_x_i8), .op_e_x0(op_e_x0), .op_e_x1(op_e_x1), .op_max_e_x(op_max_e_x),
    .op_u_x0(op_u_x0), .op_u_x1(op_u_x1), .op_x_nan(op_x_nan), .op_set(op_set), .op_clear(op_clear),
    .acc(acc), .acc_valid(acc_valid), .nan_out(nan_out), .ovf(ovf), .set_switches(set_switches)
  );"""
        sc_assign = "sc_wr_en = 1; sc_wr_set = tmp_s; sc_wr_col = tmp_c; sc_wr_e0 = tmp_e0; sc_wr_e1 = tmp_e1; sc_wr_u0 = tmp_u0; sc_wr_u1 = tmp_u1;"
        sc_off = "sc_wr_en = 0;"
        op_assign = (
            "op_x_i8 = tmp_x; op_x = 0;" if fmt == "mxint8" else "op_x = tmp_x; op_x_i8 = 0;"
        ) + " op_e_x0 = tmp_ex0; op_e_x1 = tmp_ex1; op_u_x0 = tmp_ux0; op_u_x1 = tmp_ux1;"
    else:
        dut_ports = f"""  reg [127:0] op_x = 0;
  reg ew_wr_en = 0, ew_wr_nan = 0;
  reg [3:0] ew_wr_set = 0;
  reg [1:0] ew_wr_col = 0;
  reg [7:0] ew_wr_val = 0, op_e_x = 0;
  {top_mod} dut (
    .clk(clk), .rst_n(rst_n), .wr_en(wr_en), .wr_addr(wr_addr), .wr_data(wr_data),
    .ew_wr_en(ew_wr_en), .ew_wr_set(ew_wr_set), .ew_wr_col(ew_wr_col), .ew_wr_val(ew_wr_val), .ew_wr_nan(ew_wr_nan),
    .maxw_wr_en(maxw_wr_en), .maxw_wr_col(maxw_wr_col), .maxw_wr_val(maxw_wr_val),
    .op_valid(op_valid), .op_ready(op_ready), .op_x(op_x), .op_e_x(op_e_x), .op_max_e_x(op_max_e_x),
    .op_x_nan(op_x_nan), .op_set(op_set), .op_clear(op_clear),
    .acc(acc), .acc_valid(acc_valid), .nan_out(nan_out), .ovf(ovf), .set_switches(set_switches)
  );"""
        sc_assign = "ew_wr_en = 1; ew_wr_set = tmp_s; ew_wr_col = tmp_c; ew_wr_val = tmp_e0;"
        sc_off = "ew_wr_en = 0;"
        op_assign = "op_x = tmp_x; op_e_x = tmp_ex0;"

    tb_sv = wd / "tb.v"
    tb_sv.write_text(f"""`timescale 1ns/1ps
module tb;
  reg clk = 0, rst_n = 0, wr_en = 0, maxw_wr_en = 0, op_valid = 0, op_x_nan = 0, op_clear = 0;
  reg [7:0] wr_addr = 0, maxw_wr_val = 0, op_max_e_x = 0;
  reg [31:0] wr_data = 0;
  reg [1:0] maxw_wr_col = 0;
  reg [3:0] op_set = 0;
  wire op_ready;
  wire [159:0] acc;
  wire [3:0] acc_valid, nan_out, ovf;
  wire [31:0] set_switches;
  always #12.5 clk = ~clk;
{dut_ports}
  integer fw, fs, fo, fwin, i, rc, t0_ps, t1_ps;
  reg [7:0] tmp_addr; reg [31:0] tmp_data;
  reg [3:0] tmp_s, tmp_u0, tmp_u1, tmp_ux0, tmp_ux1;
  reg [1:0] tmp_c;
  reg [7:0] tmp_e0, tmp_e1, tmp_ex0, tmp_ex1, tmp_mex;
  reg [255:0] tmp_x;
  reg tmp_clr;
  initial begin
    $dumpfile("{vcd}");
    $dumpvars(0, dut);
    fw = $fopen("{stim_w}", "r");
    fs = $fopen("{stim_sc}", "r");
    fo = $fopen("{stim_op}", "r");
    #50; rst_n = 1;
    while (!$feof(fw)) begin
      rc = $fscanf(fw, "%h %h\\n", tmp_addr, tmp_data);
      if (rc == 2) begin
        @(negedge clk); wr_en = 1; wr_addr = tmp_addr; wr_data = tmp_data;
      end
    end
    @(negedge clk); wr_en = 0;
    while (!$feof(fs)) begin
      rc = $fscanf(fs, "%h %h %h %h %h %h\\n", tmp_s, tmp_c, tmp_e0, tmp_e1, tmp_u0, tmp_u1);
      if (rc == 6) begin
        @(negedge clk); {sc_assign}
      end
    end
    @(negedge clk); {sc_off}
    for (i = 0; i < 4; i = i + 1) begin
      @(negedge clk); maxw_wr_en = 1; maxw_wr_col = i[1:0];
      case (i)
        0: maxw_wr_val = {maxw_vals[0] & 0xFF};
        1: maxw_wr_val = {maxw_vals[1] & 0xFF};
        2: maxw_wr_val = {maxw_vals[2] & 0xFF};
        3: maxw_wr_val = {maxw_vals[3] & 0xFF};
      endcase
    end
    @(negedge clk); maxw_wr_en = 0;
    t0_ps = $time;
    for (i = 0; i < {n_ops}; i = i + 1) begin
      rc = $fscanf(fo, "%h %h %h %h %h %h %h %h\\n", tmp_s, tmp_clr, tmp_x, tmp_ex0, tmp_ex1, tmp_ux0, tmp_ux1, tmp_mex);
      @(negedge clk);
      op_valid = 1; op_set = tmp_s; op_clear = tmp_clr; op_max_e_x = tmp_mex;
      {op_assign}
      while (!op_ready) @(negedge clk);
      @(posedge clk);
    end
    @(negedge clk); op_valid = 0;
    repeat (6) @(posedge clk);
    t1_ps = $time;
    fwin = $fopen("{win_txt}", "w");
    $fwrite(fwin, "%0d %0d %0d\\n", t0_ps, t1_ps, set_switches);
    $fclose(fwin);
    $finish;
  end
endmodule
""")
    vvp = wd / "sim.vvp"
    subprocess.run(
        [
            "iverilog",
            "-g2012",
            "-DFUNCTIONAL",
            "-DUNIT_DELAY=#0",
            "-o",
            str(vvp),
            str(CELLS_V / "primitives.v"),
            str(CELLS_V / "sky130_fd_sc_hd.v"),
            str(SRAM_GLS),
            str(SYNTH_DIR / f"{design}_netlist.v"),
            str(tb_sv),
        ],
        check=True,
        capture_output=True,
    )
    subprocess.run(["vvp", str(vvp)], check=True, capture_output=True)

    t0_ps, t1_ps, sw = [int(x) for x in win_txt.read_text().strip().split()]
    t0_ns, t1_ns = float(t0_ps), float(t1_ps)
    e = compute_energy_fj(SYNTH_DIR / f"{design}_netlist.v", vcd, t0_ns, t1_ns)

    # Add nominal SRAM energy (idle cycles + set switches)
    sram_spec = yaml.safe_load(SRAM_YAML.read_text())["corners"]["nominal"]
    n_cycles = (t1_ns - t0_ns) / 25.0
    sram_fj = (n_cycles * sram_spec["e_idle_cycle_pj"] + sw * sram_spec["de_set_switch_per_macro_pj"]) * 1e3

    macs = n_ops * macs_per_op
    total_fj = e["logic_total_fj"] + sram_fj
    return {
        "design": design,
        "fmt": fmt,
        "cycles": round(n_cycles, 1),
        "cycles_per_op": round(n_cycles / n_ops, 2),
        "set_switches": sw,
        "logic_fj_per_mac": round(e["logic_total_fj"] / macs, 2),
        "clk_fj_per_mac": round(e["clk_fj"] / macs, 2),
        "sram_fj_per_mac": round(sram_fj / macs, 2),
        "total_fj_per_mac": round(total_fj / macs, 2),
        "tflops_per_w": round(2000.0 / (total_fj / macs), 3),
    }


def main():
    jobs = [
        ("v2_sram_m16_sm", "mxfp4", False),
        ("dpu", "mxfp4", False),
        ("v2_hybrid_i8_p8", "mxfp4", True),
        ("v2_hybrid_i8_p8", "nvfp4", True),
        ("v2_hybrid_i8_p8", "mxint8", True),
        ("v2_hybrid_i8_p16", "mxfp4", True),
        ("v2_hybrid_i8_p16", "nvfp4", True),
        ("v2_hybrid_i8_p16", "mxint8", True),
        ("v2_shared_i8", "mxfp4", True),
        ("v2_shared_i8", "nvfp4", True),
        ("v2_shared_i8", "mxint8", True),
    ]
    rows = []
    for d, fmt, has_nv in jobs:
        r = run_one(d, fmt, has_nv)
        rows.append(r)
        print(
            f"{d:18s} {fmt:7s} | logic {r['logic_fj_per_mac']:7.1f}  sram {r['sram_fj_per_mac']:6.1f}  total {r['total_fj_per_mac']:7.1f} fJ/MAC  ({r['tflops_per_w']:5.2f} TFLOPS/W)  cyc/op={r['cycles_per_op']}"
        )
    out_p = REPO_ROOT / "build/power_d4/tile_power.json"
    out_p.write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
