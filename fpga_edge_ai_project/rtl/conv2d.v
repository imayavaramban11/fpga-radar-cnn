// ============================================================
// Conv2D Engine - Sequential 3x3 Convolution with Padding
// ============================================================
// Performs 2D convolution with:
//   - 3x3 kernel, padding=1 (output same size as input)
//   - Per-layer weight/bias loaded from .mem file
//   - 32-bit accumulator for MAC
//   - Configurable right-shift for output scaling
//   - Optional ReLU on output
//   - Saturation arithmetic
//
// Memory interface:
//   - fm_rd_addr / fm_rd_data : combinational read from input FM
//   - fm_wr_addr / fm_wr_data / fm_wr_en : registered write to output FM
// ============================================================
module conv2d #(
    parameter IN_CH      = 1,
    parameter OUT_CH     = 8,
    parameter IN_SIZE    = 32,      // spatial dimension (square)
    parameter K          = 3,
    parameter PAD        = 1,
    parameter ACC_SHIFT  = 7,       // right-shift after accumulation
    parameter BIAS_SHIFT = 2,       // left-shift bias before adding
    parameter APPLY_RELU = 1,
    parameter NUM_WEIGHTS = 72,     // OUT_CH * IN_CH * K * K
    parameter NUM_BIAS    = 8,      // OUT_CH
    parameter MEM_SIZE    = 80,     // NUM_WEIGHTS + NUM_BIAS
    parameter WEIGHT_FILE = "conv1.mem"
)(
    input  wire        clk,
    input  wire        rst_n,
    input  wire        start,
    // Read port - input feature map (active module drives addr)
    output reg  [15:0] fm_rd_addr,
    input  wire signed [7:0] fm_rd_data,
    // Write port - output feature map
    output reg  [15:0] fm_wr_addr,
    output reg  signed [7:0] fm_wr_data,
    output reg         fm_wr_en,
    output reg         done
);

    // --- Weight & Bias Memory ---
    reg signed [7:0] mem [0:MEM_SIZE-1];
    initial $readmemh(WEIGHT_FILE, mem);

    // --- FSM States ---
    localparam S_IDLE  = 3'd0;
    localparam S_MAC   = 3'd1;
    localparam S_BIAS  = 3'd2;
    localparam S_WRITE = 3'd3;
    localparam S_DONE  = 3'd4;

    reg [2:0] state;

    // --- Loop Counters ---
    reg [7:0] oc;       // output channel
    reg [7:0] r, c;     // output row, col
    reg [7:0] ic;       // input channel
    reg [1:0] kr, kc;   // kernel row, col

    // --- Accumulator ---
    reg signed [31:0] acc;

    // --- Intermediate Wires ---
    wire signed [7:0] in_r_signed = r + kr - PAD;
    wire signed [7:0] in_c_signed = c + kc - PAD;
    wire        in_bounds = (in_r_signed >= 0) && (in_r_signed < IN_SIZE) &&
                            (in_c_signed >= 0) && (in_c_signed < IN_SIZE);

    // Weight address: oc * (IN_CH*K*K) + ic * (K*K) + kr * K + kc
    wire [15:0] w_addr = oc * (IN_CH * K * K) + ic * (K * K) + kr * K + kc;

    // Bias address: stored after weights in memory
    wire [15:0] b_addr = NUM_WEIGHTS + oc;

    // --- Output Saturation ---
    wire signed [31:0] shifted = acc >>> ACC_SHIFT;
    wire signed [7:0]  saturated = (shifted > 127)  ? 8'sd127 :
                                   (shifted < -128)  ? -8'sd128 :
                                   shifted[7:0];
    wire signed [7:0]  relu_out;
    relu u_relu (.data_in(saturated), .data_out(relu_out));

    // --- Combinational FM Read Address ---
    always @(*) begin
        if (state == S_MAC && in_bounds)
            fm_rd_addr = ic * (IN_SIZE * IN_SIZE) +
                         in_r_signed * IN_SIZE + in_c_signed;
        else
            fm_rd_addr = 16'd0;
    end

    // --- Main FSM ---
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state     <= S_IDLE;
            done      <= 0;
            fm_wr_en  <= 0;
            acc       <= 0;
            oc <= 0; r <= 0; c <= 0;
            ic <= 0; kr <= 0; kc <= 0;
        end else begin
            fm_wr_en <= 0;

            case (state)
                S_IDLE: begin
                    done <= 0;
                    if (start) begin
                        oc <= 0; r <= 0; c <= 0;
                        ic <= 0; kr <= 0; kc <= 0;
                        acc <= 0;
                        state <= S_MAC;
                    end
                end

                S_MAC: begin
                    // Multiply-Accumulate
                    if (in_bounds)
                        acc <= acc + mem[w_addr] * fm_rd_data;
                    // else: zero padding, accumulate nothing

                    // Advance inner-loop counters
                    if (kc < K - 1) begin
                        kc <= kc + 1;
                    end else begin
                        kc <= 0;
                        if (kr < K - 1) begin
                            kr <= kr + 1;
                        end else begin
                            kr <= 0;
                            if (ic < IN_CH - 1) begin
                                ic <= ic + 1;
                            end else begin
                                ic <= 0;
                                state <= S_BIAS; // all MACs done for this pixel
                            end
                        end
                    end
                end

                S_BIAS: begin
                    // Add bias (left-shifted to match accumulator scale)
                    acc <= acc + ({{24{mem[b_addr][7]}}, mem[b_addr]} <<< BIAS_SHIFT);
                    state <= S_WRITE;
                end

                S_WRITE: begin
                    // Write output: shift, saturate, optionally ReLU
                    fm_wr_addr <= oc * (IN_SIZE * IN_SIZE) + r * IN_SIZE + c;
                    fm_wr_data <= APPLY_RELU ? relu_out : saturated;
                    fm_wr_en   <= 1;

                    // Advance outer-loop counters
                    acc <= 0;
                    if (c < IN_SIZE - 1) begin
                        c <= c + 1;
                        state <= S_MAC;
                    end else begin
                        c <= 0;
                        if (r < IN_SIZE - 1) begin
                            r <= r + 1;
                            state <= S_MAC;
                        end else begin
                            r <= 0;
                            if (oc < OUT_CH - 1) begin
                                oc <= oc + 1;
                                state <= S_MAC;
                            end else begin
                                state <= S_DONE;
                            end
                        end
                    end
                end

                S_DONE: begin
                    done  <= 1;
                    state <= S_IDLE;
                end

                default: state <= S_IDLE;
            endcase
        end
    end

endmodule
