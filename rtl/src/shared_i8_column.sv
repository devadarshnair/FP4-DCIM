// Controlled ablation: shared-tree MXFP4 + NVFP4 + MXINT8 column.
// Reuses col_tree_oc_w9_r32 for MXINT8 via 4 nibble-decomposed passes (4 cycles per 32-el block).
`include "cim_defs.vh"
module shared_i8_column #(
  parameter int W         = `CIM_WINDOW_BITS,
  parameter int GUARD     = 7,
  parameter int NV_GATE   = 1,
  parameter int SM_STAGE2 = 1
) (
  input  logic                      clk,
  input  logic                      rst_n,
  input  logic                      in_valid,
  input  logic                      acc_clear,
  input  logic                      nv_mode,
  input  logic                      i8_mode,
  input  logic [`CIM_ROWS*4-1:0]    xp_bus,
  input  logic [`CIM_ROWS*6-1:0]    xp3_bus,
  input  logic [`CIM_ROWS-1:0]      xs_bus,
  input  logic [`CIM_ROWS*4-1:0]    w_bus,
  input  logic [`CIM_ROWS*8-1:0]    w_i8_bus,
  input  logic [`CIM_ROWS*8-1:0]    x_i8_bus,
  input  logic signed [7:0]         e_w, e_x, e_w1, e_x1,
  input  logic [3:0]                u_w0, u_w1, u_x0, u_x1,
  input  logic signed [7:0]         max_e_w, max_e_x,
  input  logic                      nan_in,
  output logic                      col_ready,
  output logic                      col_idle,
  output logic signed [W-1:0]       acc,
  output logic                      acc_valid,
  output logic                      nan_out,
  output logic                      ovf
);
  localparam int ROWS    = `CIM_ROWS;
  localparam int SB      = `CIM_MX_SUM_S_BITS;
  localparam int BASE    = W - SB - 1 - GUARD;
  localparam int NB      = `CIM_NV_TERM_BITS + 1;
  localparam int BASE_NV = W - NB - 1 - GUARD;
  localparam int IB      = 20;
  localparam int BASE_I8 = W - IB - 1 - GUARD;
  localparam int DMAX    = W - 1;

  logic       i8_busy_q;
  logic [1:0] i8_step_q;
  logic [1:0] i8_cur_step;
  logic       i8_active;
  assign col_ready   = ~i8_busy_q;
  assign col_idle    = ~i8_busy_q;
  assign i8_active   = i8_mode | i8_busy_q;
  assign i8_cur_step = i8_busy_q ? i8_step_q : 2'd0;

  // Stage 1 leaves: FP4 leaf_mult muxed with 4x4 nibble multiplier for MXINT8
  logic [ROWS*9-1:0] oc_bus;
  logic [ROWS-1:0]   s_bus;
  for (genvar r = 0; r < ROWS; r++) begin : g_leaf
    /* verilator lint_off UNUSEDSIGNAL */
    logic [7:0] fp4_mag;
    /* verilator lint_on UNUSEDSIGNAL */
    logic       fp4_s;
    logic [8:0] fp4_oc;
    leaf_mult u_leaf (
      .w(w_bus[4*r +: 4]), .xp(xp_bus[4*r +: 4]), .xp3(xp3_bus[6*r +: 6]), .xs(xs_bus[r]),
      .mag(fp4_mag), .s(fp4_s), .oc(fp4_oc)
    );
    logic [7:0] we, xe, nib_mag;
    logic [3:0] wn, xn;
    logic       nib_s;
    logic [8:0] nib_oc;
    assign we = w_i8_bus[8*r +: 8];
    assign xe = x_i8_bus[8*r +: 8];
    assign wn = i8_cur_step[1] ? {1'b0, we[6:4]} : we[3:0];
    assign xn = i8_cur_step[0] ? {1'b0, xe[6:4]} : xe[3:0];
    assign nib_mag = 8'(wn) * 8'(xn);
    assign nib_s   = (we[7] ^ xe[7]) & (|nib_mag);
    assign nib_oc  = nib_s ? ~{1'b0, nib_mag} : {1'b0, nib_mag};

    assign s_bus[r]          = i8_active ? nib_s  : fp4_s;
    assign oc_bus[9*r +: 9]  = i8_active ? nib_oc : fp4_oc;
  end

  logic [12:0]   h0_s, h0_c, h1_s, h1_c;
  logic [SB-1:0] m_s, m_c;
  col_tree_oc_w9_r32 u_tree (
    .in_bits(oc_bus), .s_bits(s_bus),
    .h0_s(h0_s), .h0_c(h0_c), .h1_s(h1_s), .h1_c(h1_c), .m_s(m_s), .m_c(m_c)
  );

  // Alignment & NV scale product
  logic signed [9:0] d_raw, d1_raw;
  logic [5:0]        d_sat, d1_sat;
  logic [7:0]        u0, u1;
  logic signed [7:0] mxw1, mxx1, ew1_i, ex1_i;
  logic [3:0]        uw0_i, uw1_i, ux0_i, ux1_i;
  logic              nv_eff;
  assign nv_eff = nv_mode & ~i8_active;
  assign mxw1   = (NV_GATE != 0) ? (max_e_w & {8{nv_eff}}) : max_e_w;
  assign mxx1   = (NV_GATE != 0) ? (max_e_x & {8{nv_eff}}) : max_e_x;
  assign ew1_i  = (NV_GATE != 0) ? (e_w1    & {8{nv_eff}}) : e_w1;
  assign ex1_i  = (NV_GATE != 0) ? (e_x1    & {8{nv_eff}}) : e_x1;
  assign uw0_i  = (NV_GATE != 0) ? (u_w0    & {4{nv_eff}}) : u_w0;
  assign uw1_i  = (NV_GATE != 0) ? (u_w1    & {4{nv_eff}}) : u_w1;
  assign ux0_i  = (NV_GATE != 0) ? (u_x0    & {4{nv_eff}}) : u_x0;
  assign ux1_i  = (NV_GATE != 0) ? (u_x1    & {4{nv_eff}}) : u_x1;
  assign d_raw  = {{2{max_e_w[7]}}, max_e_w} - {{2{e_w[7]}}, e_w} + {{2{max_e_x[7]}}, max_e_x} - {{2{e_x[7]}}, e_x};
  assign d1_raw = {{2{mxw1[7]}}, mxw1} - {{2{ew1_i[7]}}, ew1_i} + {{2{mxx1[7]}}, mxx1} - {{2{ex1_i[7]}}, ex1_i};
  assign d_sat  = (d_raw  > $signed(10'(DMAX))) ? 6'(DMAX) : d_raw[5:0];
  assign d1_sat = (d1_raw > $signed(10'(DMAX))) ? 6'(DMAX) : d1_raw[5:0];
  assign u0     = uw0_i * ux0_i;
  assign u1     = uw1_i * ux1_i;

  // Stage 1->2 pipeline registers
  logic [SB-1:0] r_s, r_c;
  logic [12:0]   r_h0s, r_h0c, r_h1s, r_h1c;
  logic [5:0]    r_d, r_d1;
  logic [7:0]    r_u0, r_u1;
  logic          r_valid, r_clear, i8_clear_q, r_nan, r_dneg, r_nv, r_i8;
  logic [1:0]    r_i8_step;

  always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      i8_busy_q <= 1'b0; i8_step_q <= 2'd0;
      r_s <= '0; r_c <= '0; r_d <= '0; r_valid <= 1'b0; r_clear <= 1'b0;
      i8_clear_q <= 1'b0; r_nan <= 1'b0; r_dneg <= 1'b0; r_nv <= 1'b0; r_i8 <= 1'b0; r_i8_step <= 2'd0;
    end else begin
      r_i8      <= i8_active;
      r_i8_step <= i8_cur_step;
      if (i8_mode && !i8_busy_q && in_valid) begin
        i8_busy_q <= 1'b1;
        i8_step_q <= 2'd1;
        r_valid   <= 1'b1;
        r_clear   <= acc_clear;
        i8_clear_q <= acc_clear;
        r_nan     <= nan_in;
        r_nv      <= 1'b0;
        r_d       <= d_sat;
        r_dneg    <= d_raw[9];
        r_s       <= m_s;
        r_c       <= m_c;
      end else if (i8_busy_q) begin
        r_valid   <= 1'b1;
        r_s       <= m_s;
        r_c       <= m_c;
        if (i8_step_q == 2'd3) begin
          i8_busy_q <= 1'b0;
          i8_step_q <= 2'd0;
        end else begin
          i8_step_q <= i8_step_q + 2'd1;
        end
      end else begin
        r_valid <= in_valid;
        r_clear <= acc_clear;
        r_nan   <= nan_in;
        r_nv    <= nv_mode;
        r_d     <= d_sat;
        r_dneg  <= d_raw[9] | (nv_mode & d1_raw[9]);
        if (!nv_mode) begin
          r_s <= m_s; r_c <= m_c;
        end
      end
    end
  end

  if (NV_GATE != 0) begin : g_nvff
    logic clk_nv;
    cim_icg u_icg_nv (.clk(clk), .en(nv_eff), .gclk(clk_nv));
    always_ff @(posedge clk_nv or negedge rst_n) begin
      if (!rst_n) begin
        r_d1 <= '0; r_u0 <= '0; r_u1 <= '0; r_h0s <= '0; r_h0c <= '0; r_h1s <= '0; r_h1c <= '0;
      end else begin
        r_h0s <= h0_s; r_h0c <= h0_c; r_h1s <= h1_s; r_h1c <= h1_c; r_u0 <= u0; r_u1 <= u1; r_d1 <= d1_sat;
      end
    end
  end else begin : g_nvff
    always_ff @(posedge clk or negedge rst_n) begin
      if (!rst_n) begin
        r_d1 <= '0; r_u0 <= '0; r_u1 <= '0; r_h0s <= '0; r_h0c <= '0; r_h1s <= '0; r_h1c <= '0;
      end else if (nv_eff) begin
        r_h0s <= h0_s; r_h0c <= h0_c; r_h1s <= h1_s; r_h1c <= h1_c; r_u0 <= u0; r_u1 <= u1; r_d1 <= d1_sat;
      end
    end
  end

  // Stage 2: shared 14-bit CPA -> either MX, NV, or 4-pass I8 accumulation
  logic [SB-1:0]       blk_u;
  logic signed [W-1:0] blk_ext, term, term_nv0, term_nv1, term_i8, acc_next;
  logic signed [W:0]   sum_wide;
  assign blk_u   = r_s + r_c;
  assign blk_ext = {{(W-SB){blk_u[SB-1]}}, blk_u};
  always_comb begin
    if (r_d <= 6'(BASE)) term = blk_ext <<< (6'(BASE) - r_d);
    else                 term = blk_ext >>> (r_d - 6'(BASE));
  end

  // I8 nibble combiner
  logic signed [IB-1:0] i8_sum_q, i8_shifted, i8_sum_next;
  always_comb begin
    logic signed [IB-1:0] ext14;
    ext14 = {{(IB-SB){blk_u[SB-1]}}, blk_u};
    case (r_i8_step)
      2'd0:    i8_shifted = ext14;
      2'd1:    i8_shifted = ext14 <<< 4;
      2'd2:    i8_shifted = ext14 <<< 4;
      default: i8_shifted = ext14 <<< 8;
    endcase
    i8_sum_next = (r_i8_step == 2'd0) ? i8_shifted : (i8_sum_q + i8_shifted);
  end
  logic signed [W-1:0] i8_ext;
  assign i8_ext = {{(W-IB){i8_sum_next[IB-1]}}, i8_sum_next};
  always_comb begin
    if (r_d <= 6'(BASE_I8)) term_i8 = i8_ext <<< (6'(BASE_I8) - r_d);
    else                    term_i8 = i8_ext >>> (r_d - 6'(BASE_I8));
  end

  // NV halves
  logic [12:0]          s0_u, s1_u;
  logic signed [NB-1:0] p0, p1;
  logic signed [W-1:0]  p0_ext, p1_ext;
  assign s0_u = r_h0s + r_h0c;
  assign s1_u = r_h1s + r_h1c;
  if (SM_STAGE2 != 0) begin : g_sm_stage2
    logic        s0_neg, s1_neg;
    logic [11:0] s0_mag, s1_mag;
    logic [19:0] p0_mag, p1_mag;
    assign s0_neg = s0_u[12];
    assign s1_neg = s1_u[12];
    assign s0_mag = s0_neg ? (12'd0 - s0_u[11:0]) : s0_u[11:0];
    assign s1_mag = s1_neg ? (12'd0 - s1_u[11:0]) : s1_u[11:0];
    assign p0_mag = 20'(s0_mag) * 20'(r_u0);
    assign p1_mag = 20'(s1_mag) * 20'(r_u1);
    assign p0     = s0_neg ? -$signed({1'b0, p0_mag}) : $signed({1'b0, p0_mag});
    assign p1     = s1_neg ? -$signed({1'b0, p1_mag}) : $signed({1'b0, p1_mag});
  end else begin : g_tc_stage2
    assign p0 = $signed(s0_u) * $signed({1'b0, r_u0});
    assign p1 = $signed(s1_u) * $signed({1'b0, r_u1});
  end
  assign p0_ext = {{(W-NB){p0[NB-1]}}, p0};
  assign p1_ext = {{(W-NB){p1[NB-1]}}, p1};
  always_comb begin
    if (r_d  <= 6'(BASE_NV)) term_nv0 = p0_ext <<< (6'(BASE_NV) - r_d);
    else                     term_nv0 = p0_ext >>> (r_d - 6'(BASE_NV));
    if (r_d1 <= 6'(BASE_NV)) term_nv1 = p1_ext <<< (6'(BASE_NV) - r_d1);
    else                     term_nv1 = p1_ext >>> (r_d1 - 6'(BASE_NV));
  end

  logic signed [W:0] add_term;
  assign add_term = r_i8 ? {term_i8[W-1], term_i8}
                  : r_nv ? ({term_nv0[W-1], term_nv0} + {term_nv1[W-1], term_nv1})
                         : {term[W-1], term};
  logic eff_clear;
  assign eff_clear = r_i8 ? i8_clear_q : r_clear;
  assign sum_wide = (eff_clear ? {(W+1){1'b0}} : {acc[W-1], acc}) + add_term;
  assign acc_next = sum_wide[W-1:0];

  logic out_fire;
  assign out_fire = r_valid && (!r_i8 || (r_i8_step == 2'd3));

  always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      i8_sum_q <= '0;
      acc <= '0; acc_valid <= 1'b0; nan_out <= 1'b0; ovf <= 1'b0;
    end else begin
      if (r_valid && r_i8 && (r_i8_step != 2'd3)) i8_sum_q <= i8_sum_next;
      acc_valid <= out_fire;
      if (out_fire) begin
        acc     <= acc_next;
        nan_out <= (r_clear ? 1'b0 : nan_out) | r_nan;
        ovf     <= (r_clear ? 1'b0 : ovf) | (sum_wide[W] != sum_wide[W-1]) | r_dneg;
      end
    end
  end
endmodule : shared_i8_column
