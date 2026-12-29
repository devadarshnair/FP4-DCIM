// Dedicated MXINT8 column (7-bit magnitude + sign, block=32, UE8M0 scale).
// Processes I8_PAR rows per cycle (STEPS = 32 / I8_PAR cycles per 32-element block),
// sums all 32 signed products into a 20-bit block sum, then aligns by BASE_I8 - d into the
// W=40 window accumulator (bit-exact with cimfp4.kernels.torch_accum.linear_l1 mxint8).
`include "cim_defs.vh"
module col_mxint8 #(
  parameter int W      = `CIM_WINDOW_BITS,
  parameter int GUARD  = 7,
  parameter int I8_PAR = 8
) (
  input  logic                      clk,
  input  logic                      rst_n,
  input  logic                      i8_mode,    // 1: MXINT8 active; 0: clock-gated
  input  logic                      in_valid,
  input  logic                      acc_clear,
  input  logic [`CIM_ROWS*8-1:0]    w_bus,      // 32 x {sign, mag[6:0]}
  input  logic [`CIM_ROWS*8-1:0]    x_bus,      // 32 x {sign, mag[6:0]}
  input  logic signed [7:0]         e_w,
  input  logic signed [7:0]         e_x,
  input  logic signed [7:0]         max_e_w,
  input  logic signed [7:0]         max_e_x,
  input  logic                      nan_in,
  output logic                      col_ready,
  output logic                      col_idle,
  output logic signed [W-1:0]       acc,
  output logic                      acc_valid,
  output logic                      nan_out,
  output logic                      ovf
);
  localparam int ROWS    = `CIM_ROWS;
  localparam int STEPS   = ROWS / I8_PAR;
  localparam int IB      = 20;                    // signed 20-bit block sum (max 32*127*127 = 516128 < 2^19)
  localparam int BASE_I8 = W - IB - 1 - GUARD;    // 40 - 20 - 1 - 7 = 12
  localparam int DMAX    = W - 1;

  logic clk_i8;
  cim_icg u_icg_i8 (.clk(clk), .en(i8_mode), .gclk(clk_i8));

  logic busy_q;
  logic [2:0] step_q;
  logic signed [IB-1:0] blk_sum_q;
  logic [5:0] d_q;
  logic clear_q, nan_q, dneg_q;

  assign col_ready = ~busy_q;
  assign col_idle  = ~busy_q;

  // Alignment distance for incoming op (captured at step 0)
  logic signed [9:0] d_raw;
  logic [5:0]        d_sat;
  assign d_raw = {{2{max_e_w[7]}}, max_e_w} - {{2{e_w[7]}}, e_w} + {{2{max_e_x[7]}}, max_e_x} - {{2{e_x[7]}}, e_x};
  assign d_sat = (d_raw > $signed(10'(DMAX))) ? 6'(DMAX) : d_raw[5:0];

  // Select I8_PAR lanes for current step (0 when idle, step_q when busy)
  logic [2:0] cur_step;
  assign cur_step = busy_q ? step_q : 3'd0;

  logic signed [IB-1:0] step_sum;
  always_comb begin
    step_sum = '0;
    for (int i = 0; i < I8_PAR; i++) begin
      int idx;
      logic [7:0] w_e, x_e;
      logic [13:0] pmag;
      logic psgn;
      idx  = int'(cur_step) * I8_PAR + i;
      w_e  = w_bus[idx*8 +: 8];
      x_e  = x_bus[idx*8 +: 8];
      pmag = 14'(w_e[6:0]) * 14'(x_e[6:0]);
      psgn = (w_e[7] ^ x_e[7]) & (|pmag);
      step_sum = step_sum + (psgn ? -$signed({{(IB-14){1'b0}}, pmag}) : $signed({{(IB-14){1'b0}}, pmag}));
    end
  end

  logic start_op, last_step;
  assign start_op  = i8_mode && !busy_q && in_valid;
  assign last_step = busy_q ? (step_q == 3'(STEPS - 1)) : (start_op && (STEPS == 1));

  logic signed [IB-1:0] blk_sum_final;
  assign blk_sum_final = busy_q ? (blk_sum_q + step_sum) : step_sum;

  logic [5:0] d_use;
  logic       clr_use, nan_use, dneg_use;
  assign d_use    = busy_q ? d_q    : d_sat;
  assign clr_use  = busy_q ? clear_q : acc_clear;
  assign nan_use  = busy_q ? nan_q   : nan_in;
  assign dneg_use = busy_q ? dneg_q  : d_raw[9];

  logic signed [W-1:0] blk_ext, term, acc_next;
  logic signed [W:0]   sum_wide;
  assign blk_ext = {{(W-IB){blk_sum_final[IB-1]}}, blk_sum_final};
  always_comb begin
    if (d_use <= 6'(BASE_I8)) term = blk_ext <<< (6'(BASE_I8) - d_use);
    else                      term = blk_ext >>> (d_use - 6'(BASE_I8));
  end
  assign sum_wide = (clr_use ? {(W+1){1'b0}} : {acc[W-1], acc}) + {term[W-1], term};
  assign acc_next = sum_wide[W-1:0];

  always_ff @(posedge clk_i8 or negedge rst_n) begin
    if (!rst_n) begin
      busy_q    <= 1'b0;
      step_q    <= '0;
      blk_sum_q <= '0;
      d_q       <= '0;
      clear_q   <= 1'b0;
      nan_q     <= 1'b0;
      dneg_q    <= 1'b0;
      acc       <= '0;
      acc_valid <= 1'b0;
      nan_out   <= 1'b0;
      ovf       <= 1'b0;
    end else begin
      acc_valid <= 1'b0;
      if (start_op && (STEPS > 1)) begin
        busy_q    <= 1'b1;
        step_q    <= 3'd1;
        blk_sum_q <= step_sum;
        d_q       <= d_sat;
        clear_q   <= acc_clear;
        nan_q     <= nan_in;
        dneg_q    <= d_raw[9];
      end else if (busy_q) begin
        if (last_step) begin
          busy_q <= 1'b0;
          step_q <= '0;
        end else begin
          step_q    <= step_q + 3'd1;
          blk_sum_q <= blk_sum_q + step_sum;
        end
      end
      if (last_step) begin
        acc       <= acc_next;
        acc_valid <= 1'b1;
        nan_out   <= (clr_use ? 1'b0 : nan_out) | nan_use;
        ovf       <= (clr_use ? 1'b0 : ovf) | (sum_wide[W] != sum_wide[W-1]) | dneg_use;
      end
    end
  end
endmodule : col_mxint8
