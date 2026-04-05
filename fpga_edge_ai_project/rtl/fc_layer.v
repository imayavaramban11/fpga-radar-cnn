// ============================================================
// Fully Connected Layer Engine - Sequential MAC
// ============================================================
// Performs: output[j] = ReLU( (sum_i weight[j][i] * input[i] + bias[j]) >> SHIFT )
//
// Weight/bias loaded from .mem file (weights first, then biases)
// 32-bit accumulator, configurable shift, optional ReLU
// ============================================================
module fc_layer #(
    parameter IN_SIZE     = 256,
    parameter OUT_SIZE    = 32,
    parameter ACC_SHIFT   = 8,
    parameter BIAS_SHIFT  = 3,
    parameter APPLY_RELU  = 1,
    parameter NUM_WEIGHTS = 8192,   // OUT_SIZE * IN_SIZE
    parameter NUM_BIAS    = 32,     // OUT_SIZE
    parameter MEM_SIZE    = 8224,   // NUM_WEIGHTS + NUM_BIAS
    parameter WEIGHT_FILE = "fc1.mem"
)(
    input  wire        clk,
    input  wire        rst_n,
    input  wire        start,
    // Read port - input vector
    output reg  [15:0] fm_rd_addr,
    input  wire signed [7:0] fm_rd_data,
    // Write port - output vector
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
    reg [7:0]  j;           // output neuron index
    reg [15:0] i;           // input index

    // --- Accumulator ---
    reg signed [31:0] acc;

    // --- Weight address: j * IN_SIZE + i ---
    wire [15:0] w_addr = j * IN_SIZE + i;
    wire [15:0] b_addr = NUM_WEIGHTS + j;

    // --- Output Saturation ---
    wire signed [31:0] shifted = acc >>> ACC_SHIFT;
    wire signed [7:0]  saturated = (shifted > 127)  ? 8'sd127 :
                                   (shifted < -128)  ? -8'sd128 :
                                   shifted[7:0];
    wire signed [7:0] relu_out;
    relu u_relu (.data_in(saturated), .data_out(relu_out));

    // --- Combinational FM read address ---
    always @(*) begin
        fm_rd_addr = (state == S_MAC) ? i : 16'd0;
    end

    // --- Main FSM ---
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state    <= S_IDLE;
            done     <= 0;
            fm_wr_en <= 0;
            acc      <= 0;
            j <= 0; i <= 0;
        end else begin
            fm_wr_en <= 0;

            case (state)
                S_IDLE: begin
                    done <= 0;
                    if (start) begin
                        j <= 0; i <= 0;
                        acc <= 0;
                        state <= S_MAC;
                    end
                end

                S_MAC: begin
                    acc <= acc + mem[w_addr] * fm_rd_data;

                    if (i < IN_SIZE - 1) begin
                        i <= i + 1;
                    end else begin
                        i <= 0;
                        state <= S_BIAS;
                    end
                end

                S_BIAS: begin
                    acc <= acc + ({{24{mem[b_addr][7]}}, mem[b_addr]} <<< BIAS_SHIFT);
                    state <= S_WRITE;
                end

                S_WRITE: begin
                    fm_wr_addr <= j;
                    fm_wr_data <= APPLY_RELU ? relu_out : saturated;
                    fm_wr_en   <= 1;
                    acc <= 0;

                    if (j < OUT_SIZE - 1) begin
                        j <= j + 1;
                        state <= S_MAC;
                    end else begin
                        state <= S_DONE;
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
