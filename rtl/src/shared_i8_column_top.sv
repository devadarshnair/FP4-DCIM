// Controlled ablation: 4-column group using shared_i8_column (nibble-decomposed MXINT8 on v2 tree).
`include "cim_defs.vh"
module shared_i8_column_top #(
  parameter int NCOL      = 4,
  parameter int M         = 16,
  parameter int GUARD     = 7,
  parameter int STORE     = `CIM_STORE_SRAM,
  parameter int NV_GATE   = 1,
  parameter int SM_STAGE2 = 1
) (
  input  logic                      clk,
  input  logic                      rst_n,
  input  logic                      wr_en,
  input  logic [7:0]                wr_addr,
  input  logic [31:0]               wr_data,
  input  logic                      sc_wr_en,
  input  logic [$clog2(M)-1:0]      sc_wr_set,
  input  logic [$clog2(NCOL)-1:0]   sc_wr_col,
  input  logic signed [7:0]         sc_wr_e0, sc_wr_e1,
  input  logic [3:0]                sc_wr_u0, sc_wr_u1,
  input  logic                      sc_wr_nan,
  input  logic                      maxw_wr_en,
  input  logic [$clog2(NCOL)-1:0]   maxw_wr_col,
  input  logic signed [7:0]         maxw_wr_val,
  input  logic                      op_valid,
  output logic                      op_ready,
  input  logic                      op_nv,
  input  logic                      op_i8,
  input  logic [`CIM_ROWS*4-1:0]    op_x,
  input  logic [`CIM_ROWS*8-1:0]    op_x_i8,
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

  logic [`CIM_ROWS*4-1:0] op_x_fp4_i;
  logic [`CIM_ROWS*8-1:0] op_x_i8_i;
  assign op_x_fp4_i = op_x    & {`CIM_ROWS*4{~op_i8}};
  assign op_x_i8_i  = op_x_i8 & {`CIM_ROWS*8{op_i8}};

  logic [ROWS*4-1:0] xp_bus;
  logic [ROWS*6-1:0] xp3_bus;
  logic [ROWS-1:0]   xs_bus;
  for (genvar r = 0; r < ROWS; r++) begin : g_row
    row_driver u_rd (.x(op_x_fp4_i[4*r +: 4]), .xp(xp_bus[4*r +: 4]), .xp3(xp3_bus[6*r +: 6]), .xs(xs_bus[r]));
  end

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

  logic [NCOL-1:0] col_ready, col_idle;
  logic            cur_valid, load_pending, need_switch, fire;
  logic [$clog2(M)-1:0] cur_set;
  assign need_switch = op_valid && (!cur_valid || op_set != cur_set);
  assign op_ready    = cur_valid && !busy && !load_pending && (op_set == cur_set) && (&col_ready);
  assign fire        = op_valid && op_ready;
  assign load_req    = need_switch && !busy && !load_pending && (&col_idle);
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

  logic [`CIM_ROWS*8-1:0] x_i8_hold, x_i8_mux;
  logic clk_xhold;
  cim_icg u_icg_xhold (.clk(clk), .en(fire & op_i8), .gclk(clk_xhold));
  always_ff @(posedge clk_xhold or negedge rst_n) begin
    if (!rst_n) x_i8_hold <= '0;
    else if (fire && op_i8) x_i8_hold <= op_x_i8_i;
  end
  assign x_i8_mux = (&col_idle) ? op_x_i8_i : x_i8_hold;

  for (genvar c = 0; c < NCOL; c++) begin : g_col
    logic [SCW-1:0] sc;
    assign sc = sc_rf[(int'(cur_set)*NCOL + c)*SCW +: SCW];
    logic col_i8, col_fire;
    assign col_i8   = (c < NI8) ? op_i8 : 1'b0;
    assign col_fire = (c < NI8) ? fire  : (fire & ~op_i8);
    logic [`CIM_ROWS*8-1:0] wi8_c;
    if (c < NI8) begin : g_wi8
      assign wi8_c = w_active[c*256 +: 256] & {256{op_i8 | ~col_idle[c]}};
    end else begin : g_nowi8
      assign wi8_c = '0;
    end
    shared_i8_column #(.GUARD(GUARD), .NV_GATE(NV_GATE), .SM_STAGE2(SM_STAGE2)) u_col (
      .clk, .rst_n,
      .in_valid(col_fire), .acc_clear(op_clear),
      .nv_mode(op_nv & ~col_i8), .i8_mode(col_i8),
      .xp_bus, .xp3_bus, .xs_bus,
      .w_bus(w_active[c*128 +: 128] & {128{~col_i8}}),
      .w_i8_bus(wi8_c),
      .x_i8_bus((c < NI8) ? (x_i8_mux & {256{op_i8 | ~col_idle[c]}}) : {(`CIM_ROWS*8){1'b0}}),
      .e_w(sc[7:0]), .e_x(op_e_x0), .e_w1(sc[15:8]), .e_x1(op_e_x1),
      .u_w0(sc[19:16]), .u_w1(sc[23:20]), .u_x0(op_u_x0), .u_x1(op_u_x1),
      .max_e_w(maxw[c*8 +: 8]), .max_e_x(op_max_e_x),
      .nan_in(op_x_nan | sc[24]),
      .col_ready(col_ready[c]), .col_idle(col_idle[c]),
      .acc(acc[c*WB +: WB]), .acc_valid(acc_valid[c]), .nan_out(nan_out[c]), .ovf(ovf[c])
    );
  end
endmodule : shared_i8_column_top
