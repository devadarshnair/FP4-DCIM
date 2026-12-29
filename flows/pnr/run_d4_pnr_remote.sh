#!/bin/bash
# Turnkey OpenLane2 2.3.10 Sky130A P&R signoff for v2_sram_m16_sm (D3 SM_STAGE2=1) and v2_hybrid_i8_p16 (D4).
# Run on a Linux VM with Docker + >=16 vCPU / >=32 GB RAM and ~/.ciel/sky130A populated:
#   CIM_REMOTE=1 bash flows/pnr/run_d4_pnr_remote.sh
set -euo pipefail
export CIM_REMOTE=1
R=$(cd "$(dirname "$0")/../.." && pwd)
cd "$R"

if [ ! -d "$R/build/pnr/pdkroot/sky130A" ]; then
  echo "ERROR: $R/build/pnr/pdkroot/sky130A not found. Run partner PDK shim setup first." >&2
  exit 1
fi

echo "=== 1/2: v2_sram_m16_sm (1200x1000 um, 14 ns, density 45%) ==="
DIEW=1200 DIEH=1000 DENS=45 CLK=14 bash flows/pnr/run_t31.sh v2_sram_m16_sm d3_sm_s1 a
DIEW=1200 DIEH=1000 DENS=45 CLK=14 bash flows/pnr/run_t31.sh v2_sram_m16_sm d3_sm_s1 b

echo "=== 2/2: v2_hybrid_i8_p16 (1400x1100 um, 14 ns, density 45%) ==="
DIEW=1400 DIEH=1100 DENS=45 CLK=14 bash flows/pnr/run_t31.sh v2_hybrid_i8_p16 d4_hyb_p16_s1 a
DIEW=1400 DIEH=1100 DENS=45 CLK=14 bash flows/pnr/run_t31.sh v2_hybrid_i8_p16 d4_hyb_p16_s1 b

echo "DONE: Check build/pnr/t31/{v2_sram_m16_sm,v2_hybrid_i8_p16}/runs/*/final/metrics.json"
