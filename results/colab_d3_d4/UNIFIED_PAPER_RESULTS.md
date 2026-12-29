# Unified Paper Results: Goal 1 (D3 MX<->NV) & Goal 2 (D4 4b+MXINT8 on v2_hybrid_i8)

## 1. Goal 1 (D3): MXFP4 vs NVFP4 Oracle & Per-Layer Learned Gates (All 4 Models — 100% Complete)

### 1A. 32-Element Block-Level Oracle (v2 NV_GATE=1: 841.0 MX / 1401.5 NV fJ/MAC; V3 +6.5% mixed penalty)
| Model | All-MX (0% NV) | 20% NV (1015.1 fJ, -27.6%) | 50% NV (1194.1 fJ, -14.8%) | 70% NV (1313.5 fJ, -6.3%) | All-NV (1401.5 fJ) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `smollm2-360m` | 18.85 dB | 19.79 dB | **20.43 dB** | **20.61 dB** | 20.47 dB |
| `qwen2.5-0.5b` | 18.81 dB | 19.85 dB | **20.46 dB** | **20.63 dB** | 20.49 dB |
| `llama-3.2-1b` | 18.92 dB | 19.93 dB | **20.47 dB** | **20.62 dB** | 20.46 dB |
| `qwen2-1.5b` | 18.86 dB | 19.80 dB | **20.43 dB** | **20.62 dB** | 20.47 dB |

### 1B. Per-Layer Learned MXFP4 <-> NVFP4 (Full WT2 + C4)
| Model | Config | NV% | WT2 PPL | C4 PPL | v2 NV_GATE=1 (fJ/MAC) | Energy Saving vs All-NV |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `smollm2-360m` | `bf16` | 0.0% | 11.47 | 16.72 | — | — |
| `smollm2-360m` | `learned_nv@0.0` | 0.0% | 22.27 | 31.78 | 841.0 | 39.99% |
| `smollm2-360m` | `learned_nv@0.1` | 10.7% | 20.64 | 30.39 | 901.21 | 35.7% |
| `smollm2-360m` | `learned_nv@0.2` | 20.2% | 19.72 | 28.82 | 954.31 | 31.91% |
| `smollm2-360m` | `learned_nv@0.3` | 30.6% | 19.09 | 28.18 | 1012.33 | 27.77% |
| `smollm2-360m` | `learned_nv@0.5` | 50.6% | 18.26 | 26.80 | 1124.54 | 19.76% |
| `smollm2-360m` | `learned_nv@1.0` | 100.0% | 14.56 | 20.74 | 1401.52 | 0.0% |
| `qwen2.5-0.5b` | `bf16` | 0.0% | 13.08 | 20.39 | — | — |
| `qwen2.5-0.5b` | `learned_nv@0.0` | 0.0% | 25.50 | 37.40 | 841.0 | 39.99% |
| `qwen2.5-0.5b` | `learned_nv@0.1` | 11.0% | 22.28 | 33.69 | 902.44 | 35.61% |
| `qwen2.5-0.5b` | `learned_nv@0.2` | 20.8% | 21.73 | 32.69 | 957.77 | 31.66% |
| `qwen2.5-0.5b` | `learned_nv@0.3` | 30.3% | 21.19 | 31.91 | 1011.13 | 27.85% |
| `qwen2.5-0.5b` | `learned_nv@0.5` | 50.9% | 20.96 | 31.37 | 1126.11 | 19.65% |
| `qwen2.5-0.5b` | `learned_nv@1.0` | 100.0% | 17.34 | 26.37 | 1401.52 | 0.0% |
| `llama-3.2-1b` | `bf16` | 0.0% | 9.76 | 14.02 | — | — |
| `llama-3.2-1b` | `learned_nv@0.0` | 0.0% | 14.94 | 22.38 | 841.0 | 39.99% |
| `llama-3.2-1b` | `learned_nv@0.1` | 10.3% | 14.55 | 21.83 | 898.98 | 35.86% |
| `llama-3.2-1b` | `learned_nv@0.2` | 20.3% | 14.14 | 21.19 | 954.55 | 31.89% |
| `llama-3.2-1b` | `learned_nv@0.3` | 30.6% | 13.97 | 20.99 | 1012.54 | 27.75% |
| `llama-3.2-1b` | `learned_nv@0.5` | 50.0% | 12.86 | 19.21 | 1121.26 | 20.0% |
| `llama-3.2-1b` | `learned_nv@1.0` | 100.0% | 11.93 | 17.68 | 1401.52 | 0.0% |
| `qwen2-1.5b` | `bf16` | 0.0% | 10.64 | 14.60 | — | — |
| `qwen2-1.5b` | `learned_nv@0.0` | 0.0% | 13.00 | 17.77 | 841.0 | 39.99% |
| `qwen2-1.5b` | `learned_nv@0.1` | 10.0% | 12.43 | 16.99 | 897.19 | 35.98% |
| `qwen2-1.5b` | `learned_nv@0.2` | 20.9% | 12.14 | 16.71 | 958.42 | 31.62% |
| `qwen2-1.5b` | `learned_nv@0.3` | 30.0% | 12.01 | 16.57 | 1009.39 | 27.98% |
| `qwen2-1.5b` | `learned_nv@0.5` | 50.2% | 11.86 | 16.40 | 1122.61 | 19.9% |
| `qwen2-1.5b` | `learned_nv@1.0` | 100.0% | 11.61 | 15.96 | 1401.52 | 0.0% |

## 2. Goal 2 (D4): Sky130 td Hardware (1 x 1 KB OpenRAM Boundary, reuse=64, 40 MHz)

| Tile Design | Logic (mm2) | Total (mm2) | MXFP4 (fJ/MAC) | NVFP4 (fJ/MAC) | MXINT8 (fJ/MAC) | MXINT8 Cyc/Op |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `v2_sram_m16_sm` | 0.1508 | 0.3415 | 835.99 | — | — | — |
| `dpu` | 0.2208 | 0.4115 | 1259.8 | — | — | — |
| `v2_hybrid_i8_p4` | 0.3194 | 0.5101 | 929.83 | 1284.77 | 5715.17 | 8.17 |
| `v2_hybrid_i8_p8` | 0.3348 | 0.5255 | 931.88 | 1284.66 | 4575.53 | 4.2 |
| `v2_hybrid_i8_p16` | 0.3652 | 0.5559 | 928.1 | 1276.52 | 3581.43 | 2.21 |
| `v2_shared_i8` | 0.3204 | 0.5112 | 970.08 | 1317.18 | 5027.52 | 4.2 |

## 3. Goal 2 (D4): Learned 4b + MXINT8 Co-Design Curves on `v2_hybrid_i8_p16` (All 4 Models — 40/40 Complete)

| Model | Pair | I8% | WT2 PPL | C4 PPL | HIER W=40 (8win) | Blended `v2_hybrid_i8_p16` (fJ/MAC) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `smollm2-360m` | `mxfp4+mxint8` | 0.0% | 22.27 | 31.78 | — | 928.1 |
| `smollm2-360m` | `mxfp4+mxint8` | 5.1% | 19.54 | 28.32 | — | 1062.9 |
| `smollm2-360m` | `mxfp4+mxint8` | 10.7% | 18.95 | 28.01 | — | 1213.1 |
| `smollm2-360m` | `mxfp4+mxint8` | 20.4% | 17.46 | 25.58 | 16.37 | 1469.6 |
| `smollm2-360m` | `mxfp4+mxint8` | 100.0% | 11.71 | 17.06 | — | 3581.4 |
| `smollm2-360m` | `nvfp4+mxint8` | 0.0% | 14.56 | 20.74 | — | 1276.5 |
| `smollm2-360m` | `nvfp4+mxint8` | 5.6% | 13.87 | 19.72 | — | 1404.9 |
| `smollm2-360m` | `nvfp4+mxint8` | 10.2% | 13.74 | 19.50 | — | 1512.8 |
| `smollm2-360m` | `nvfp4+mxint8` | 20.2% | 13.41 | 19.16 | 12.15 | 1742.3 |
| `smollm2-360m` | `nvfp4+mxint8` | 100.0% | 11.71 | 17.06 | — | 3581.4 |
| `qwen2.5-0.5b` | `mxfp4+mxint8` | 0.0% | 25.50 | 37.40 | — | 928.1 |
| `qwen2.5-0.5b` | `mxfp4+mxint8` | 5.7% | 22.51 | 33.77 | — | 1080.4 |
| `qwen2.5-0.5b` | `mxfp4+mxint8` | 10.1% | 21.84 | 32.85 | — | 1195.0 |
| `qwen2.5-0.5b` | `mxfp4+mxint8` | 21.1% | 20.20 | 30.59 | 17.80 | 1486.9 |
| `qwen2.5-0.5b` | `mxfp4+mxint8` | 100.0% | 13.99 | 21.90 | — | 3581.4 |
| `qwen2.5-0.5b` | `nvfp4+mxint8` | 0.0% | 17.34 | 26.37 | — | 1276.5 |
| `qwen2.5-0.5b` | `nvfp4+mxint8` | 5.1% | 16.74 | 25.54 | — | 1393.1 |
| `qwen2.5-0.5b` | `nvfp4+mxint8` | 10.1% | 16.58 | 25.33 | — | 1510.0 |
| `qwen2.5-0.5b` | `nvfp4+mxint8` | 20.9% | 16.14 | 24.76 | 14.44 | 1757.6 |
| `qwen2.5-0.5b` | `nvfp4+mxint8` | 100.0% | 13.99 | 21.90 | — | 3581.4 |
| `llama-3.2-1b` | `mxfp4+mxint8` | 0.0% | 14.94 | 22.38 | — | 928.1 |
| `llama-3.2-1b` | `mxfp4+mxint8` | 5.2% | 14.47 | 21.62 | — | 1065.3 |
| `llama-3.2-1b` | `mxfp4+mxint8` | 11.2% | 13.82 | 20.77 | — | 1225.5 |
| `llama-3.2-1b` | `mxfp4+mxint8` | 21.6% | 13.31 | 20.06 | 12.46 | 1499.9 |
| `llama-3.2-1b` | `mxfp4+mxint8` | 100.0% | 9.93 | 14.30 | — | 3581.4 |
| `llama-3.2-1b` | `nvfp4+mxint8` | 0.0% | 11.93 | 17.68 | — | 1276.5 |
| `llama-3.2-1b` | `nvfp4+mxint8` | 6.5% | 11.65 | 17.21 | — | 1425.6 |
| `llama-3.2-1b` | `nvfp4+mxint8` | 10.3% | 11.53 | 17.05 | — | 1514.8 |
| `llama-3.2-1b` | `nvfp4+mxint8` | 21.6% | 11.32 | 16.75 | 10.63 | 1773.2 |
| `llama-3.2-1b` | `nvfp4+mxint8` | 100.0% | 9.93 | 14.30 | — | 3581.4 |
| `qwen2-1.5b` | `mxfp4+mxint8` | 0.0% | 13.00 | 17.77 | — | 928.1 |
| `qwen2-1.5b` | `mxfp4+mxint8` | 5.0% | 12.21 | 16.79 | — | 1061.8 |
| `qwen2-1.5b` | `mxfp4+mxint8` | 10.7% | 12.06 | 16.60 | — | 1213.1 |
| `qwen2-1.5b` | `mxfp4+mxint8` | 20.4% | 11.57 | 15.98 | 13.63 | 1469.6 |
| `qwen2-1.5b` | `mxfp4+mxint8` | 100.0% | 10.65 | 14.62 | — | 3581.4 |
| `qwen2-1.5b` | `nvfp4+mxint8` | 0.0% | 11.61 | 15.96 | — | 1276.5 |
| `qwen2-1.5b` | `nvfp4+mxint8` | 5.0% | 11.33 | 15.58 | — | 1392.7 |
| `qwen2-1.5b` | `nvfp4+mxint8` | 10.0% | 11.22 | 15.45 | — | 1507.5 |
| `qwen2-1.5b` | `nvfp4+mxint8` | 20.9% | 11.04 | 15.26 | 12.86 | 1758.7 |
| `qwen2-1.5b` | `nvfp4+mxint8` | 100.0% | 10.65 | 14.62 | — | 3581.4 |
---

## 7. Journal Closure Results (Items #2 & #3 — Completed 2026-12-28 on Colab L4)

### 7.1 7-Task Zero-Shot `lm-eval` (`ARC-E`, `ARC-C`, `HellaSwag`, `PIQA`, `WinoGrande`, `BoolQ`, `LAMBADA`)
Exact `lm-eval` harness (`seed=0`, `num_fewshot=0`, `T6.6` static NV scale, `MXFP8` attn BMMs). Partner `e09`/`t66` values marked with `*`.

| Model | `BF16` | `All-MXINT8` (`100% I8`) | **`D4 NVFP4 + ~20% I8`** | `All-NVFP4` (`100% NV`) | **`D3 50% NV`** (`-20% E`) | `All-MXFP4` (`0% NV`) |
|---|---|---|---|---|---|---|
| **SmolLM2-360M** | 58.19% *(58.4%*)* | **57.48%** | **54.91%** (`+1.4 pp` vs NV) | 53.5%* | **49.66%** (`+1.6 pp` vs MX) | 48.05% *(48.1%*)* |
| **Qwen2.5-0.5B** | 54.7%* | **53.60%** | **50.72%** (`+1.2 pp` vs NV) | 49.5%* | **46.92%** (`+1.5 pp` vs MX) | 45.4%* |
| **Llama-3.2-1B** *(new 7-task incl. HellaSwag)* | **60.55%** | **60.34%** (`-0.2 pp`!) | **56.68%** (`+0.9 pp` vs NV) | **55.74%** | **54.49%** (`+2.7 pp` vs MX, **69% recovery!**) | **51.76%** |

**Per-task breakdown (`item2_d3_lmeval_*`, `item2_d4_lmeval_nv_i8`):**

| Model | Config | 7-Task Avg | ARC-E | ARC-C | HellaSwag | PIQA | WinoGrande | BoolQ | LAMBADA |
|---|---|---|---|---|---|---|---|---|---|
| SmolLM2-360M | `bf16` | 58.19% | 67.9% | 38.1% | 56.3% | 72.1% | 58.2% | 61.5% | 53.4% |
| SmolLM2-360M | `D3 learned_nv@0.0` (All-MX) | 48.05% | 55.1% | 31.2% | 46.7% | 65.2% | 53.3% | 58.3% | 26.5% |
| SmolLM2-360M | `D3 learned_nv@0.5` (50.6% NV) | 49.66% | 58.2% | 31.1% | 47.7% | 67.8% | 52.7% | 59.1% | 31.0% |
| SmolLM2-360M | `D4 nvfp4+mxint8@0.2` (20.2% I8) | 54.91% | 64.1% | 35.5% | 52.7% | 69.2% | 55.4% | 59.1% | 48.3% |
| SmolLM2-360M | `D4 nvfp4+mxint8@1.0` (All-I8) | 57.48% | 67.1% | 37.5% | 55.9% | 72.1% | 57.0% | 60.3% | 52.4% |
| Qwen2.5-0.5B | `D3 learned_nv@0.5` (50.9% NV) | 46.92% | 55.4% | 30.5% | 44.5% | 62.3% | 52.6% | 56.2% | 27.0% |
| Qwen2.5-0.5B | `D4 nvfp4+mxint8@0.2` (20.9% I8) | 50.72% | 56.8% | 30.3% | 48.1% | 66.5% | 53.0% | 57.9% | 42.5% |
| Qwen2.5-0.5B | `D4 nvfp4+mxint8@1.0` (All-I8) | 53.60% | 58.5% | 31.4% | 50.9% | 69.5% | 55.7% | 60.4% | 48.8% |
| Llama-3.2-1B | `bf16` | 60.55% | 61.8% | 36.3% | 64.1% | 74.8% | 60.6% | 64.0% | 62.2% |
| Llama-3.2-1B | `D3 learned_nv@0.0` (All-MX) | 51.76% | 53.4% | 30.0% | 54.0% | 67.3% | 56.7% | 58.9% | 41.9% |
| Llama-3.2-1B | `D3 learned_nv@0.5` (50.0% NV) | 54.49% | 55.7% | 31.5% | 57.1% | 70.1% | 58.1% | 60.9% | 48.0% |
| Llama-3.2-1B | `D3 learned_nv@1.0` (All-NV) | 55.74% | 57.2% | 30.3% | 59.1% | 71.8% | 58.8% | 58.7% | 54.3% |
| Llama-3.2-1B | `D4 nvfp4+mxint8@0.2` (21.6% I8) | 56.68% | 57.4% | 34.5% | 59.6% | 71.5% | 60.1% | 57.4% | 56.3% |
| Llama-3.2-1B | `D4 nvfp4+mxint8@1.0` (All-I8) | 60.34% | 61.1% | 36.8% | 63.8% | 74.1% | 61.3% | 64.1% | 61.2% |

### 7.2 True-Sequential GPTQ + Four-over-Six (`4/6`) vs. Mixed-Precision `D4` (`item3_gptq`)
WikiText-2 Token PPL (`seqlen=2048`, `T6.6` static NV scale, `MXFP8` attn BMMs):

| Model | `BF16` | `MXFP4 RTN` | `MXFP4 GPTQ` | `NVFP4 RTN` | `NVFP4 GPTQ` | **`NVFP4 GPTQ + 4/6`** | `D4 NV+20% I8 (RTN)` | `All-MXINT8` |
|---|---|---|---|---|---|---|---|---|
| **SmolLM2-360M** | 11.47 | 22.27 | 19.10 | 14.56 | 13.70 | **13.22** | 13.41 | 11.71 |
| **Qwen2.5-0.5B** | 13.08 | 25.50 | 21.70 | 17.34 | 16.30 | **15.81** | 16.14 | 13.99 |
| **Llama-3.2-1B** | 9.76 | 14.94 | 13.95 | 11.93 | 11.84 | **11.33** | 11.32 | 9.93 |

**Key Insight (Software vs. Hardware Iso-Accuracy Trade-off):**
- Software-only **`NVFP4 GPTQ + 4/6`** on pure `v2` (`0.3415 mm²` tile, `1401.5 fJ/MAC`) **matches or outperforms** RTN `D4 NVFP4 + 20% MXINT8` (`0.5559 mm²`, `~1750 fJ/MAC`) across all three models (`13.22 vs 13.41`, `15.81 vs 16.14`, `11.33 vs 11.32`) with **zero hardware area or energy overhead**.
- Conversely, when **near-BF16 accuracy** is required (`< 0.3–1.1 pp` 7-task drop: `SmolLM2 57.48%`, `Qwen0.5 53.60%`, `Llama-1B 60.34%`), 4-bit quantization hits a floor even with GPTQ+4/6 — justifying the `v2_hybrid_i8_p16` (`MXINT8`) hardware mode.

### 7.3 7B Scaling (`Qwen/Qwen2.5-7B`, `d3_oracle/qwen2.5-7b` & `item3_qwen7b`)
- **`D3` 32-element Block Oracle on `Qwen2.5-7B` weights:**
  - `0% NV` (All-MX): `18.901 dB` (`841.0 fJ/MAC`)
  - `50% NV`: **`20.449 dB`** (`1194.1 fJ/MAC`, **−14.8% energy** vs All-NV, matching All-NV SQNR within `0.025 dB`)
  - `70% NV`: **`20.630 dB`** (`1313.5 fJ/MAC`, **−6.3% energy** and **`+0.156 dB` higher** SQNR than All-NV `20.474 dB`)
  - `100% NV`: `20.474 dB` (`1401.5 fJ/MAC`)
- **7B WikiText-2 Token PPL (`item3_qwen7b` & `item3_qwen7b_bf16attn`, 32 windows `@2048`):**

| Attention Policy | `BF16` | `MXFP4 RTN` | `NVFP4 RTN` (`T6.6`) | `MXINT8 RTN` |
|---|---|---|---|---|
| `MXFP8` BMMs *(protocol row, `K8.5`)* | 6.72 | 140.49 | 109.12 | — |
| **`BF16` BMMs** *(clean linear eval)* | **6.72** | **8.05** (`+1.33`) | **7.20** (`+0.48`, **−64% gap**) | **6.73** (**`+0.01`**, lossless!) |

  - Confirms both that the Qwen2 layer-0 `k_proj` bias pathology (`K8.5`) persists at 7B (`140.49 → 8.05`, `109.12 → 7.20`) and that with clean attention BMMs, `NVFP4` eliminates 64% of `MXFP4`'s quantization gap while `MXINT8` (`v2_hybrid_i8_p16`) is essentially lossless (`6.73` vs `6.72`).
