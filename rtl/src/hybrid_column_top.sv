// 3-format hybrid column group (MXFP4 + NVFP4 + MXINT8) at the exact column_top SRAM boundary:
//   - 1 x sky130_sram_1kbyte_1rw1r_32x256_8 (512 bits/set):
//       FP4 mode (i8_mode=0): 4 columns x 32 rows x 4b  -> 4 x column (NV_GATE=1, SM_STAGE2=1)
//       I8  mode (i8_mode=1): 2 columns x 32 rows x 8b  -> 2 x col_mxint8 (I8_PAR=8 or 16)
//   - Inactive datapaths are clock-gated (cim_icg) and operand-isolated.
`include "cim_defs.vh"
module hybrid_column_top #(
  parameter int NCOL      = 4,
  parameter int M         = 16,
  parameter int GUARD     = 7,
  parameter int STORE     = `CIM_STORE_SRAM,
  parameter int NV_GATE   = 1,
  parameter int SM_STAGE2 = 1,
  parameter int I8_PAR    = 8
) (
  input  logic                      clk,
  input  logic                      rst_n,
  input  logic                      wr_en,
  input  logic [7:0]                wr_addr,
  input  logic [31:0]               wr_data,
  // per-(set, column) scale metadata
  input  logic                      sc_wr_en,
  input  logic [$clog2(M)-1:0]      sc_wr_set,
  input  logic [$clog2(NCOL)-1:0]   sc_wr_col,
  input  logic signed [7:0]         sc_wr_e0, sc_wr_e1,
  input  logic [3:0]                sc_wr_u0, sc_wr_u1,
  input  logic                      sc_wr_nan,
  input  logic                      maxw_wr_en,
  input  logic [$clog2(NCOL)-1:0]   maxw_wr_col,
  input  logic signed [7:0]         maxw_wr_val,
  // compute ops
  input  logic                      op_valid,
  output logic                      op_ready,
  input  logic                      op_nv,       // 0: MXFP4, 1: NVFP4 (ignored when op_i8=1)
  input  logic                      op_i8,       // 0: FP4,   1: MXINT8 (2 columns active)
  input  logic [`CIM_ROWS*4-1:0]    op_x,        // FP4 E2M1 codes
  input  logic [`CIM_ROWS*8-1:0]    op_x_i8,     // MXINT8 {sign, mag[6:0]} per row
  input  logic signed [7:0]         op_e_x0, op_e_x1, op_max_e_x,
  input  logic [3:0]                op_u_x0, op_u_x1,
  input  logic                      op_x_nan,
  input  logic [$clog2(M)-1:0]      op_set,
  input  logic                      op_clear,
  output logic [NCOL*`CIM_WINDOW_BITS-1:0] acc,
  output logic [NCOL-1:0]           acc_valid,
  output logic [NCOL-1:0]           nan_out,
  output logic [NCOL-1:0]           ovf,
  output logic [31:0]               set_switches
);
  localparam int ROWS = `CIM_ROWS;
  localparam int WB   = `CIM_WINDOW_BITS;
  localparam int NI8  = NCOL / 2;
  localparam int SCW  = 8 + 8 + 4 + 4 + 1;

  // Operand-isolated inputs
  logic [`CIM_ROWS*4-1:0] op_x_fp4_i;
  logic [`CIM_ROWS*8-1:0] op_x_i8_i;
  assign op_x_fp4_i = op_x    & {`CIM_ROWS*4{~op_i8}};
  assign op_x_i8_i  = op_x_i8 & {`CIM_ROWS*8{op_i8}};

  // Row drivers (FP4 only)
  logic [ROWS*4-1:0] xp_bus;
  logic [ROWS*6-1:0] xp3_bus;
  logic [ROWS-1:0]   xs_bus;
  for (genvar r = 0; r < ROWS; r++) begin : g_row
    row_driver u_rd (.x(op_x_fp4_i[4*r +: 4]), .xp(xp_bus[4*r +: 4]), .xp3(xp3_bus[6*r +: 6]), .xs(xs_bus[r]));
  end

  // Weight-set store (shared 512-bit w_active)
  logic                  load_req, busy;
  logic [$clog2(M)-1:0]  load_set;
  logic [NCOL*128-1:0]   w_active;
  if (STORE == `CIM_STORE_SRAM) begin : g_sram
    wset_sram #(.NCOL(NCOL), .M(M)) u_store (
      .clk, .rst_n, .wr_en(wr_en & ~busy), .wr_addr, .wr_data,
      .load_req, .load_set, .busy, .w_active);
  end else begin : g_latch
    wset_latch #(.NCOL(NCOL), .M(M)) u_store (
      .clk, .rst_n, .wr_en(wr_en & ~busy), .wr_addr, .wr_data,
      .load_req, .load_set, .busy, .w_active);
  end

  // Scale register files
  logic [M*NCOL*SCW-1:0] sc_rf;
  logic [NCOL*8-1:0]     maxw;
  logic clk_sc, clk_maxw;
  cim_icg u_icg_sc   (.clk(clk), .en(sc_wr_en),   .gclk(clk_sc));
  cim_icg u_icg_maxw (.clk(clk), .en(maxw_wr_en), .gclk(clk_maxw));
  always_ff @(posedge clk_sc) begin
    if (sc_wr_en)
      sc_rf[(int'(sc_wr_set)*NCOL + int'(sc_wr_col))*SCW +: SCW] <= {sc_wr_nan, sc_wr_u1, sc_wr_u0, sc_wr_e1, sc_wr_e0};
  end
  always_ff @(posedge clk_maxw) begin
    if (maxw_wr_en) maxw[int'(maxw_wr_col)*8 +: 8] <= maxw_wr_val;
  end

  // Multi-cycle I8 column handshake
  logic [NI8-1:0] i8_ready, i8_idle;
  logic           cur_valid, load_pending, need_switch, fire;
  logic [$clog2(M)-1:0] cur_set;
  assign need_switch = op_valid && (!cur_valid || op_set != cur_set);
  assign op_ready    = cur_valid && !busy && !load_pending && (op_set == cur_set) && (!op_i8 || (&i8_ready));
  assign fire        = op_valid && op_ready;
  assign load_req    = need_switch && !busy && !load_pending && (&i8_idle);
  assign load_set    = op_set;

  always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      cur_valid <= 1'b0; cur_set <= '0; load_pending <= 1'b0; set_switches <= '0;
    end else if (load_req) begin
      load_pending <= 1'b1; cur_set <= op_set; cur_valid <= 1'b0; set_switches <= set_switches + 1;
    end else if (load_pending && !busy) begin
      load_pending <= 1'b0; cur_valid <= 1'b1;
    end
  end

  // Shared x_i8 hold register for multi-step I8 ops (clock-gated)
  logic [`CIM_ROWS*8-1:0] x_i8_hold, x_i8_mux;
  logic clk_xhold;
  cim_icg u_icg_xhold (.clk(clk), .en(fire & op_i8), .gclk(clk_xhold));
  always_ff @(posedge clk_xhold or negedge rst_n) begin
    if (!rst_n) x_i8_hold <= '0;
    else if (fire && op_i8) x_i8_hold <= op_x_i8_i;
  end
  assign x_i8_mux = (&i8_idle) ? op_x_i8_i : x_i8_hold;

  // FP4 columns (clock-gated when op_i8=1 after pipeline + acc_valid drain)
  logic fp4_en, clk_fp4;
  logic [2:0] fp4_pend_q;
  always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) fp4_pend_q <= 3'b000;
    else        fp4_pend_q <= {fp4_pend_q[1:0], (fire & ~op_i8)};
  end
  assign fp4_en = (fire & ~op_i8) | (|fp4_pend_q);
  cim_icg u_icg_fp4 (.clk(clk), .en(fp4_en), .gclk(clk_fp4));

  logic [NCOL*WB-1:0] fp4_acc;
  logic [NCOL-1:0]    fp4_valid, fp4_nan, fp4_ovf;
  for (genvar c = 0; c < NCOL; c++) begin : g_fp4_col
    logic [SCW-1:0] sc;
    assign sc = sc_rf[(int'(cur_set)*NCOL + c)*SCW +: SCW];
    column #(.GUARD(GUARD), .LEAF(`CIM_LEAF_FP4), .NV_GATE(NV_GATE), .SM_STAGE2(SM_STAGE2)) u_col (
      .clk(clk_fp4), .rst_n,
      .in_valid(fire & ~op_i8), .acc_clear(op_clear),
      .xp_bus, .xp3_bus, .xs_bus,
      .w_bus(w_active[c*128 +: 128] & {128{~op_i8}}),
      .nv_mode(op_nv & ~op_i8),
      .e_w(sc[7:0]), .e_w1(sc[15:8]), .u_w0(sc[19:16]), .u_w1(sc[23:20]),
      .e_x(op_e_x0), .e_x1(op_e_x1), .u_x0(op_u_x0), .u_x1(op_u_x1),
      .max_e_w(maxw[c*8 +: 8]), .max_e_x(op_max_e_x),
      .nan_in(op_x_nan | sc[24]),
      .acc(fp4_acc[c*WB +: WB]), .acc_valid(fp4_valid[c]), .nan_out(fp4_nan[c]), .ovf(fp4_ovf[c]));
  end

  // MXINT8 columns (2 columns share the 512-bit w_active bus)
  logic [NI8*WB-1:0] i8_acc;
  logic [NI8-1:0]    i8_valid, i8_nan, i8_ovf;
  logic              i8_active, i8_pend_q;
  always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) i8_pend_q <= 1'b0;
    else        i8_pend_q <= ~(&i8_idle);
  end
  assign i8_active = op_i8 | ~(&i8_idle) | i8_pend_q;
  for (genvar k = 0; k < NI8; k++) begin : g_i8_col
    logic signed [7:0] ew_i8;
    logic              ewn_i8;
    assign ew_i8  = sc_rf[(int'(cur_set)*NCOL + k)*SCW +: 8];
    assign ewn_i8 = sc_rf[(int'(cur_set)*NCOL + k)*SCW + 24];
    col_mxint8 #(.W(WB), .GUARD(GUARD), .I8_PAR(I8_PAR)) u_i8 (
      .clk, .rst_n,
      .i8_mode(i8_active),
      .in_valid(fire & op_i8), .acc_clear(op_clear),
      .w_bus(w_active[k*256 +: 256] & {256{i8_active}}),
      .x_bus(x_i8_mux & {256{i8_active}}),
      .e_w(ew_i8), .e_x(op_e_x0),
      .max_e_w(maxw[k*8 +: 8]), .max_e_x(op_max_e_x),
      .nan_in(op_x_nan | ewn_i8),
      .col_ready(i8_ready[k]), .col_idle(i8_idle[k]),
      .acc(i8_acc[k*WB +: WB]), .acc_valid(i8_valid[k]), .nan_out(i8_nan[k]), .ovf(i8_ovf[k]));
  end

  // Output mux: columns 0..NI8-1 return i8_acc when i8_valid asserts, else fp4_acc
  for (genvar c = 0; c < NCOL; c++) begin : g_out
    if (c < NI8) begin : g_lo
      assign acc[c*WB +: WB] = i8_valid[c] ? i8_acc[c*WB +: WB] : fp4_acc[c*WB +: WB];
      assign acc_valid[c]    = i8_valid[c] | fp4_valid[c];
      assign nan_out[c]      = i8_valid[c] ? i8_nan[c] : fp4_nan[c];
      assign ovf[c]          = i8_valid[c] ? i8_ovf[c] : fp4_ovf[c];
    end else begin : g_hi
      assign acc[c*WB +: WB] = fp4_acc[c*WB +: WB];
      assign acc_valid[c]    = fp4_valid[c];
      assign nan_out[c]      = fp4_nan[c];
      assign ovf[c]          = fp4_ovf[c];
    end
  end
endmodule : hybrid_column_top
