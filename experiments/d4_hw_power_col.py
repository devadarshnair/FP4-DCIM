from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

import numpy as np

from cimfp4.formats.codecs import e4m3_scale_fields
from cimfp4.formats.nv_quant import quantize_nvfp4
from cimfp4.power.liberty import load_cells
from cimfp4.utils.provenance import REPO_ROOT

CELLS_V = Path.home() / ".ciel/sky130A/libs.ref/sky130_fd_sc_hd/verilog"
SRAM_GLS = REPO_ROOT / "build/models/sky130_sram_1kbyte_1rw1r_32x256_8_gls.v"
SYNTH_DIR = REPO_ROOT / "build/synth_td_d4"
SRAM_YAML = REPO_ROOT / "docs/spec/sram_energy.yaml"

_INST_RE = re.compile(r"\b(sky130_fd_sc_hd__\w+)\s+(\S+)\s*\((.*?)\);", re.S)
_PIN_RE = re.compile(r"\.(\w+)\s*\(\s*([^)]+?)\s*\)")


def parse_netlist(netlist: Path):
    """Return (net_cap_pf, drivers, seq_clk_nets, total_leakage_nw)."""
    txt = netlist.read_text()
    insts = _INST_RE.findall(txt)
    cell_names = sorted({c for c, _, _ in insts})
    lib = load_cells(cell_names)

    net_cap_pf: dict[str, float] = {}
    drivers: list[tuple[str, str, str]] = []  # (cell_name, out_pin, net_name)
    seq_clks: list[tuple[str, str]] = []  # (cell_name, clk_net)
    leak_nw = 0.0

    for cname, _iname, body in insts:
        cell = lib[cname]
        leak_nw += cell.leakage
        for pin, net in _PIN_RE.findall(body):
            net = net.strip()
            if pin in cell.input_cap:
                net_cap_pf[net] = net_cap_pf.get(net, 0.0) + cell.input_cap[pin]
                if pin in ("CLK", "GATE"):
                    seq_clks.append((cname, net))
            elif pin in cell.internal:
                drivers.append((cname, pin, net))
    return lib, net_cap_pf, drivers, seq_clks, leak_nw


def count_vcd_toggles(vcd_path: Path, t0_ns: float, t1_ns: float) -> dict[str, int]:
    """Count scalar bit transitions in [t0_ns, t1_ns) keyed by normalized net name."""
    toggles: dict[str, int] = {}
    id_to_names: dict[str, list[str]] = {}
    state: dict[str, str] = {}
    in_scope = []
    started = False

    with vcd_path.open() as f:
        unit_ps = 1.0
        for line in f:
            if line.startswith("$timescale"):
                m = re.search(r"(\d+)\s*(fs|ps|ns)", line)
                if not m:
                    nxt = next(f)
                    m = re.search(r"(\d+)\s*(fs|ps|ns)", nxt)
                if m:
                    mul = {"fs": 1e-3, "ps": 1.0, "ns": 1e3}[m.group(2)]
                    unit_ps = int(m.group(1)) * mul
            elif line.startswith("$scope"):
                parts = line.split()
                if len(parts) >= 3:
                    in_scope.append(parts[2])
            elif line.startswith("$upscope"):
                if in_scope:
                    in_scope.pop()
            elif line.startswith("$var"):
                if in_scope and in_scope[-1] == "dut":  # top-level module nets only
                    parts = line.split()
                    # $var wire 4 ! acc [3:0] $end
                    width = int(parts[2])
                    vid = parts[3]
                    name = parts[4]
                    if width == 1:
                        id_to_names[vid] = [name]
                    else:
                        rng_m = re.search(r"\[(\d+):(\d+)\]", line)
                        if rng_m:
                            msb, lsb = int(rng_m.group(1)), int(rng_m.group(2))
                            step = -1 if msb >= lsb else 1
                            id_to_names[vid] = [f"{name}[{b}]" for b in range(msb, lsb + step, step)]
                        else:
                            id_to_names[vid] = [f"{name}[{b}]" for b in range(width - 1, -1, -1)]
            elif line.startswith("$enddefinitions"):
                break

        t0 = int(t0_ns * 1e3 / unit_ps)
        t1 = int(t1_ns * 1e3 / unit_ps)
        now = 0
        for line in f:
            if line.startswith("#"):
                now = int(line[1:])
                if now >= t1:
                    break
                if now >= t0:
                    started = True
                continue
            s = line.strip()
            if not s or s.startswith("$"):
                continue
            if s[0] in "bB":
                val, vid = s[1:].split()
                if vid not in id_to_names:
                    continue
                names = id_to_names[vid]
                val = val.rjust(len(names), "0" if val[0] in "01" else val[0])[-len(names) :]
                prev = state.get(vid)
                if started and prev is not None:
                    for n, pb, cb in zip(names, prev, val, strict=True):
                        if pb != cb and pb in "01" and cb in "01":
                            toggles[n] = toggles.get(n, 0) + 1
                state[vid] = val
            else:
                cb, vid = s[0], s[1:]
                if vid not in id_to_names:
                    continue
                prev = state.get(vid)
                if started and prev is not None and prev != cb and prev in "01" and cb in "01":
                    n = id_to_names[vid][0]
                    toggles[n] = toggles.get(n, 0) + 1
                state[vid] = cb
    return toggles


def compute_energy_fj(netlist: Path, vcd: Path, t0_ns: float, t1_ns: float) -> dict:
    lib, net_cap_pf, drivers, seq_clks, leak_nw = parse_netlist(netlist)
    toggles = count_vcd_toggles(vcd, t0_ns, t1_ns)

    dyn_fj = 0.0
    for cname, pin, net in drivers:
        t = toggles.get(net, 0)
        if t:
            load = net_cap_pf.get(net, 0.002)
            dyn_fj += t * lib[cname].toggle_energy_fj(out=pin, load=load)

    clk_fj = 0.0
    for cname, clk_net in seq_clks:
        t = toggles.get(clk_net, 0)
        if t:
            clk_fj += 0.5 * t * lib[cname].clock_energy_fj("CLK")

    leak_fj = leak_nw * (t1_ns - t0_ns) * 1e-3
    return {
        "dyn_fj": dyn_fj,
        "clk_fj": clk_fj,
        "leak_fj": leak_fj,
        "logic_total_fj": dyn_fj + clk_fj + leak_fj,
    }


def run_col_nv_ablation():
    """Compare col_nv_tc (SM_STAGE2=0) vs col_nv_sm (SM_STAGE2=1) in NVFP4 and MXFP4."""
    rng = np.random.default_rng(7)
    n_ops = 64
    qw_nv = quantize_nvfp4(rng.standard_normal((1, n_ops * 32)) * 0.5)
    qx_nv = quantize_nvfp4(rng.standard_t(3, (1, n_ops * 32)) * 0.5)
    uw, kw, _ = e4m3_scale_fields(qw_nv.scale_e4m3[0])
    ux, kx, _ = e4m3_scale_fields(qx_nv.scale_e4m3[0])

    # Build a self-contained SV testbench for Icarus GLS
    tb_dir = REPO_ROOT / "build/power_d4/col_ablation"
    tb_dir.mkdir(parents=True, exist_ok=True)

    vecs = []
    for t in range(n_ops):
        w_hex = sum(int(qw_nv.codes[0, 32 * t + r]) << (4 * r) for r in range(32))
        x_f = qx_nv.codes[0, 32 * t : 32 * (t + 1)]
        # row_driver outputs: xp (4b), xp3 (6b), xs (1b)
        xp_val, xp3_val, xs_val = 0, 0, 0
        # E2M1 table: mag*2 for code[2:0]: 0,1,2,3,4,6,8,12
        mag2 = [0, 1, 2, 3, 4, 6, 8, 12]
        for r, c in enumerate(x_f):
            m = mag2[int(c) & 7]
            xp_val |= m << (4 * r)
            xp3_val |= (3 * m) << (6 * r)
            xs_val |= ((int(c) >> 3) & 1) << r
        vecs.append(
            (
                w_hex,
                xp_val,
                xp3_val,
                xs_val,
                int(kw[2 * t]) & 0xFF,
                int(kw[2 * t + 1]) & 0xFF,
                int(kx[2 * t]) & 0xFF,
                int(kx[2 * t + 1]) & 0xFF,
                int(uw[2 * t]),
                int(uw[2 * t + 1]),
                int(ux[2 * t]),
                int(ux[2 * t + 1]),
                int(kw.max()) & 0xFF,
                int(kx.max()) & 0xFF,
                1 if (t % 4 == 0) else 0,
            )
        )

    stim_path = tb_dir / "stim.txt"
    with stim_path.open("w") as f:
        for v in vecs:
            f.write(" ".join(f"{x:x}" for x in v) + "\n")

    results = {}
    for design in ("col_nv_tc", "col_nv_sm"):
        for mode in ("nv", "mx"):
            wd = tb_dir / f"{design}_{mode}"
            wd.mkdir(parents=True, exist_ok=True)
            vcd = wd / "dump.vcd"
            tb_sv = wd / "tb.v"
            tb_sv.write_text(f"""`timescale 1ns/1ps
module tb;
  reg clk = 0, rst_n = 0, in_valid = 0, acc_clear = 0, nv_mode = {1 if mode == "nv" else 0}, nan_in = 0;
  reg [127:0] xp_bus = 0, w_bus = 0;
  reg [191:0] xp3_bus = 0;
  reg [31:0]  xs_bus = 0;
  reg [7:0]   e_w = 0, e_x = 0, e_w1 = 0, e_x1 = 0, max_e_w = 0, max_e_x = 0;
  reg [3:0]   u_w0 = 1, u_w1 = 1, u_x0 = 1, u_x1 = 1;
  wire [39:0] acc;
  wire acc_valid, nan_out, ovf;
  always #12.5 clk = ~clk;
  column dut (.*);
  integer fd, i, rc;
  initial begin
    $dumpfile("{vcd}");
    $dumpvars(0, dut);
    fd = $fopen("{stim_path}", "r");
    #50; rst_n = 1;
    for (i = 0; i < {n_ops}; i = i + 1) begin
      @(negedge clk);
      in_valid = 1;
      rc = $fscanf(fd, "%h %h %h %h %h %h %h %h %h %h %h %h %h %h %h\\n",
                   w_bus, xp_bus, xp3_bus, xs_bus, e_w, e_w1, e_x, e_x1,
                   u_w0, u_w1, u_x0, u_x1, max_e_w, max_e_x, acc_clear);
    end
    @(negedge clk); in_valid = 0;
    #100; $finish;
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
                    str(SYNTH_DIR / f"{design}_netlist.v"),
                    str(tb_sv),
                ],
                check=True,
                capture_output=True,
            )
            subprocess.run(["vvp", str(vvp)], check=True, capture_output=True)
            e = compute_energy_fj(SYNTH_DIR / f"{design}_netlist.v", vcd, 50.0, 50.0 + n_ops * 25.0)
            macs = n_ops * 32
            results[f"{design}_{mode}"] = {k: round(v / macs, 2) for k, v in e.items()}

    print(json.dumps(results, indent=2))
    out_p = REPO_ROOT / "build/power_d4/col_nv_ablation.json"
    out_p.write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    run_col_nv_ablation()
