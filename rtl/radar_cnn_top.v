// ============================================================
// Radar CNN Top Module - Inference Accelerator
// ============================================================
// Architecture:
//   Conv1(1->8,3x3) + ReLU + MaxPool(2x2)   : 32x32x1  -> 16x16x8
//   Conv2(8->16,3x3) + ReLU + MaxPool(2x2)  : 16x16x8  -> 8x8x16
//   Conv3(16->16,3x3) + ReLU + MaxPool(2x2) : 8x8x16   -> 4x4x16
//   FC1(256->32) + ReLU                      : 256 -> 32
//   FC2(32->2)                               : 32  -> 2
//   Argmax                                   : class 0 or 1
//
// Control FSM:
//   IDLE -> LOAD -> CONV1 -> POOL1 -> CONV2 -> POOL2 ->
//   CONV3 -> POOL3 -> FC1 -> FC2 -> CLASSIFY -> DONE
// ============================================================
module radar_cnn_top (
    input  wire       clk,
    input  wire       rst_n,
    input  wire       start,
    input  wire       load_en,           // pulse to load one input byte
    input  wire signed [7:0] load_data,  // input byte
    output reg        done,
    output reg  [0:0] classification,    // 0 = Normal, 1 = Anomaly
    output reg  signed [7:0] score_0,    // FC2 output for class 0
    output reg  signed [7:0] score_1     // FC2 output for class 1
);

    // ==========================================================
    // Parameters
    // ==========================================================
    // Shift values control output scaling per layer.
    // These are tuned to keep activations in a reasonable 8-bit range.
    localparam CONV1_SHIFT = 3;     // tuned: 1ch*9macs, input [0,16]
    localparam CONV2_SHIFT = 8;     // tuned: 8ch*9macs
    localparam CONV3_SHIFT = 9;     // tuned: 16ch*9macs
    localparam FC1_SHIFT   = 8;     // tuned: 256 macs
    localparam FC2_SHIFT   = 3;     // tuned: 32 macs, no ReLU

    localparam CONV1_BSHIFT = 2;
    localparam CONV2_BSHIFT = 1;
    localparam CONV3_BSHIFT = 2;
    localparam FC1_BSHIFT   = 3;
    localparam FC2_BSHIFT   = 5;

    // ==========================================================
    // Top-Level FSM
    // ==========================================================
    localparam T_IDLE     = 4'd0;
    localparam T_LOAD     = 4'd1;
    localparam T_CONV1    = 4'd2;
    localparam T_POOL1    = 4'd3;
    localparam T_CONV2    = 4'd4;
    localparam T_POOL2    = 4'd5;
    localparam T_CONV3    = 4'd6;
    localparam T_POOL3    = 4'd7;
    localparam T_FC1      = 4'd8;
    localparam T_FC2      = 4'd9;
    localparam T_CLASSIFY = 4'd10;
    localparam T_DONE     = 4'd11;

    reg [3:0] top_state;

    // ==========================================================
    // Feature Map Memories (ping-pong buffers)
    // ==========================================================
    // buf_a: max 32*32*8 = 8192 entries for conv1 output
    // buf_b: max 16*16*16 = 4096 entries for conv2 output
    reg signed [7:0] input_mem [0:1023];      // 32x32 input
    reg signed [7:0] buf_a     [0:8191];      // larger buffer
    reg signed [7:0] buf_b     [0:4095];      // smaller buffer
    reg signed [7:0] fc_buf    [0:255];        // FC intermediate (max 256)
    reg signed [7:0] fc_out    [0:31];         // FC output

    reg [15:0] load_addr;   // address counter for input loading

    // ==========================================================
    // Sub-Module Signals
    // ==========================================================
    // --- Conv engines ---
    reg         conv_start;
    wire [15:0] conv_rd_addr;
    wire signed [7:0] conv_rd_data;
    wire [15:0] conv_wr_addr;
    wire signed [7:0] conv_wr_data;
    wire        conv_wr_en;
    wire        conv_done;

    // --- FC engines ---
    reg         fc_start;
    wire [15:0] fc_rd_addr;
    wire signed [7:0] fc_rd_data;
    wire [15:0] fc_wr_addr;
    wire signed [7:0] fc_wr_data;
    wire        fc_wr_en;
    wire        fc_done;

    // --- MaxPool ---
    reg  signed [7:0] pool_a, pool_b, pool_c, pool_d;
    wire signed [7:0] pool_max;

    maxpool2d u_pool (
        .a(pool_a), .b(pool_b), .c(pool_c), .d(pool_d),
        .max_val(pool_max)
    );

    // --- Pool FSM ---
    reg [2:0]  pool_phase;
    reg [7:0]  pool_ch, pool_r, pool_c_idx;
    reg [15:0] pool_channels, pool_in_size, pool_out_size;
    reg        pool_running, pool_done_r;

    // ==========================================================
    // Dynamic Sub-Module Instantiation (parameterized per layer)
    // ==========================================================
    // We reuse a SINGLE conv2d and SINGLE fc_layer by muxing
    // their parameters per layer. Since Verilog parameters are
    // compile-time, we instantiate one per unique configuration.

    // --- Conv1: 1->8, 32x32 ---
    wire [15:0] c1_rd_addr, c1_wr_addr;
    wire signed [7:0] c1_rd_data, c1_wr_data;
    wire c1_wr_en, c1_done;
    reg  c1_start;

    conv2d #(
        .IN_CH(1), .OUT_CH(8), .IN_SIZE(32), .K(3), .PAD(1),
        .ACC_SHIFT(CONV1_SHIFT), .BIAS_SHIFT(CONV1_BSHIFT), .APPLY_RELU(1),
        .NUM_WEIGHTS(72), .NUM_BIAS(8), .MEM_SIZE(80),
        .WEIGHT_FILE("tb/conv1.mem")
    ) u_conv1 (
        .clk(clk), .rst_n(rst_n), .start(c1_start),
        .fm_rd_addr(c1_rd_addr), .fm_rd_data(c1_rd_data),
        .fm_wr_addr(c1_wr_addr), .fm_wr_data(c1_wr_data),
        .fm_wr_en(c1_wr_en), .done(c1_done)
    );
    // Conv1 reads from input_mem, writes to buf_a
    assign c1_rd_data = input_mem[c1_rd_addr[9:0]];

    // --- Conv2: 8->16, 16x16 ---
    wire [15:0] c2_rd_addr, c2_wr_addr;
    wire signed [7:0] c2_rd_data, c2_wr_data;
    wire c2_wr_en, c2_done;
    reg  c2_start;

    conv2d #(
        .IN_CH(8), .OUT_CH(16), .IN_SIZE(16), .K(3), .PAD(1),
        .ACC_SHIFT(CONV2_SHIFT), .BIAS_SHIFT(CONV2_BSHIFT), .APPLY_RELU(1),
        .NUM_WEIGHTS(1152), .NUM_BIAS(16), .MEM_SIZE(1168),
        .WEIGHT_FILE("tb/conv2.mem")
    ) u_conv2 (
        .clk(clk), .rst_n(rst_n), .start(c2_start),
        .fm_rd_addr(c2_rd_addr), .fm_rd_data(c2_rd_data),
        .fm_wr_addr(c2_wr_addr), .fm_wr_data(c2_wr_data),
        .fm_wr_en(c2_wr_en), .done(c2_done)
    );
    // Conv2 reads from buf_b (after pool1), writes to buf_a
    assign c2_rd_data = buf_b[c2_rd_addr[11:0]];

    // --- Conv3: 16->16, 8x8 ---
    wire [15:0] c3_rd_addr, c3_wr_addr;
    wire signed [7:0] c3_rd_data, c3_wr_data;
    wire c3_wr_en, c3_done;
    reg  c3_start;

    conv2d #(
        .IN_CH(16), .OUT_CH(16), .IN_SIZE(8), .K(3), .PAD(1),
        .ACC_SHIFT(CONV3_SHIFT), .BIAS_SHIFT(CONV3_BSHIFT), .APPLY_RELU(1),
        .NUM_WEIGHTS(2304), .NUM_BIAS(16), .MEM_SIZE(2320),
        .WEIGHT_FILE("tb/conv3.mem")
    ) u_conv3 (
        .clk(clk), .rst_n(rst_n), .start(c3_start),
        .fm_rd_addr(c3_rd_addr), .fm_rd_data(c3_rd_data),
        .fm_wr_addr(c3_wr_addr), .fm_wr_data(c3_wr_data),
        .fm_wr_en(c3_wr_en), .done(c3_done)
    );
    // Conv3 reads from buf_b (after pool2), writes to buf_a
    assign c3_rd_data = buf_b[c3_rd_addr[11:0]];

    // --- FC1: 256->32 ---
    wire [15:0] f1_rd_addr, f1_wr_addr;
    wire signed [7:0] f1_rd_data, f1_wr_data;
    wire f1_wr_en, f1_done;
    reg  f1_start;

    fc_layer #(
        .IN_SIZE(256), .OUT_SIZE(32),
        .ACC_SHIFT(FC1_SHIFT), .BIAS_SHIFT(FC1_BSHIFT), .APPLY_RELU(1),
        .NUM_WEIGHTS(8192), .NUM_BIAS(32), .MEM_SIZE(8224),
        .WEIGHT_FILE("tb/fc1.mem")
    ) u_fc1 (
        .clk(clk), .rst_n(rst_n), .start(f1_start),
        .fm_rd_addr(f1_rd_addr), .fm_rd_data(f1_rd_data),
        .fm_wr_addr(f1_wr_addr), .fm_wr_data(f1_wr_data),
        .fm_wr_en(f1_wr_en), .done(f1_done)
    );
    // FC1 reads from buf_b (after pool3, 4x4x16=256), writes to fc_buf
    assign f1_rd_data = buf_b[f1_rd_addr[7:0]];

    // --- FC2: 32->2 ---
    wire [15:0] f2_rd_addr, f2_wr_addr;
    wire signed [7:0] f2_rd_data, f2_wr_data;
    wire f2_wr_en, f2_done;
    reg  f2_start;

    fc_layer #(
        .IN_SIZE(32), .OUT_SIZE(2),
        .ACC_SHIFT(FC2_SHIFT), .BIAS_SHIFT(FC2_BSHIFT), .APPLY_RELU(0),
        .NUM_WEIGHTS(64), .NUM_BIAS(2), .MEM_SIZE(66),
        .WEIGHT_FILE("tb/fc2.mem")
    ) u_fc2 (
        .clk(clk), .rst_n(rst_n), .start(f2_start),
        .fm_rd_addr(f2_rd_addr), .fm_rd_data(f2_rd_data),
        .fm_wr_addr(f2_wr_addr), .fm_wr_data(f2_wr_data),
        .fm_wr_en(f2_wr_en), .done(f2_done)
    );
    // FC2 reads from fc_buf, writes to fc_out
    assign f2_rd_data = fc_buf[f2_rd_addr[4:0]];

    // ==========================================================
    // Memory Write Logic (from sub-modules)
    // ==========================================================
    always @(posedge clk) begin
        // Conv1 writes to buf_a
        if (c1_wr_en) buf_a[c1_wr_addr[12:0]] <= c1_wr_data;
        // Conv2 writes to buf_a
        if (c2_wr_en) buf_a[c2_wr_addr[12:0]] <= c2_wr_data;
        // Conv3 writes to buf_a
        if (c3_wr_en) buf_a[c3_wr_addr[12:0]] <= c3_wr_data;
        // FC1 writes to fc_buf
        if (f1_wr_en) fc_buf[f1_wr_addr[4:0]] <= f1_wr_data;
        // FC2 writes to fc_out
        if (f2_wr_en) fc_out[f2_wr_addr[0]]   <= f2_wr_data;
    end

    // ==========================================================
    // MaxPool FSM (reused for pool1, pool2, pool3)
    // ==========================================================
    // Reads from buf_a, writes to buf_b
    // pool_phase: 0=read(0,0), 1=read(0,1), 2=read(1,0), 3=read(1,1)+compute, 4=write
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            pool_running <= 0;
            pool_done_r  <= 0;
            pool_phase   <= 0;
            pool_ch <= 0; pool_r <= 0; pool_c_idx <= 0;
        end else if (pool_running) begin
            pool_done_r <= 0;

            case (pool_phase)
                3'd0: begin
                    // Read pixel (2r, 2c)
                    pool_a <= buf_a[pool_ch * (pool_in_size * pool_in_size)
                              + (2*pool_r) * pool_in_size + (2*pool_c_idx)];
                    pool_phase <= 3'd1;
                end
                3'd1: begin
                    // Read pixel (2r, 2c+1)
                    pool_b <= buf_a[pool_ch * (pool_in_size * pool_in_size)
                              + (2*pool_r) * pool_in_size + (2*pool_c_idx+1)];
                    pool_phase <= 3'd2;
                end
                3'd2: begin
                    // Read pixel (2r+1, 2c)
                    pool_c <= buf_a[pool_ch * (pool_in_size * pool_in_size)
                              + (2*pool_r+1) * pool_in_size + (2*pool_c_idx)];
                    pool_phase <= 3'd3;
                end
                3'd3: begin
                    // Read pixel (2r+1, 2c+1)
                    pool_d <= buf_a[pool_ch * (pool_in_size * pool_in_size)
                              + (2*pool_r+1) * pool_in_size + (2*pool_c_idx+1)];
                    pool_phase <= 3'd4;
                end
                3'd4: begin
                    // Write max to buf_b
                    buf_b[pool_ch * (pool_out_size * pool_out_size)
                          + pool_r * pool_out_size + pool_c_idx] <= pool_max;

                    // Advance counters
                    if (pool_c_idx < pool_out_size - 1) begin
                        pool_c_idx <= pool_c_idx + 1;
                        pool_phase <= 3'd0;
                    end else begin
                        pool_c_idx <= 0;
                        if (pool_r < pool_out_size - 1) begin
                            pool_r <= pool_r + 1;
                            pool_phase <= 3'd0;
                        end else begin
                            pool_r <= 0;
                            if (pool_ch < pool_channels - 1) begin
                                pool_ch <= pool_ch + 1;
                                pool_phase <= 3'd0;
                            end else begin
                                pool_running <= 0;
                                pool_done_r  <= 1;
                            end
                        end
                    end
                end
                default: pool_phase <= 3'd0;
            endcase
        end else begin
            pool_done_r <= 0;
        end
    end

    // ==========================================================
    // Top-Level Control FSM
    // ==========================================================
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            top_state      <= T_IDLE;
            done           <= 0;
            classification <= 0;
            score_0        <= 0;
            score_1        <= 0;
            load_addr      <= 0;
            c1_start <= 0; c2_start <= 0; c3_start <= 0;
            f1_start <= 0; f2_start <= 0;
        end else begin
            // Default: deassert start pulses
            c1_start <= 0; c2_start <= 0; c3_start <= 0;
            f1_start <= 0; f2_start <= 0;

            case (top_state)
                T_IDLE: begin
                    done <= 0;
                    load_addr <= 0;
                    if (start) top_state <= T_LOAD;
                end

                T_LOAD: begin
                    // External controller loads input via load_en/load_data
                    if (load_en) begin
                        input_mem[load_addr] <= load_data;
                        load_addr <= load_addr + 1;
                        if (load_addr == 16'd1023) begin
                            top_state <= T_CONV1;
                            c1_start <= 1;
                        end
                    end
                end

                T_CONV1: begin
                    if (c1_done) begin
                        // Start Pool1: 8 channels, 32->16
                        pool_channels <= 8;
                        pool_in_size  <= 32;
                        pool_out_size <= 16;
                        pool_ch <= 0; pool_r <= 0; pool_c_idx <= 0;
                        pool_phase <= 0;
                        pool_running <= 1;
                        top_state <= T_POOL1;
                    end
                end

                T_POOL1: begin
                    if (pool_done_r) begin
                        c2_start <= 1;
                        top_state <= T_CONV2;
                    end
                end

                T_CONV2: begin
                    if (c2_done) begin
                        // Start Pool2: 16 channels, 16->8
                        pool_channels <= 16;
                        pool_in_size  <= 16;
                        pool_out_size <= 8;
                        pool_ch <= 0; pool_r <= 0; pool_c_idx <= 0;
                        pool_phase <= 0;
                        pool_running <= 1;
                        top_state <= T_POOL2;
                    end
                end

                T_POOL2: begin
                    if (pool_done_r) begin
                        c3_start <= 1;
                        top_state <= T_CONV3;
                    end
                end

                T_CONV3: begin
                    if (c3_done) begin
                        // Start Pool3: 16 channels, 8->4
                        pool_channels <= 16;
                        pool_in_size  <= 8;
                        pool_out_size <= 4;
                        pool_ch <= 0; pool_r <= 0; pool_c_idx <= 0;
                        pool_phase <= 0;
                        pool_running <= 1;
                        top_state <= T_POOL3;
                    end
                end

                T_POOL3: begin
                    if (pool_done_r) begin
                        f1_start <= 1;
                        top_state <= T_FC1;
                    end
                end

                T_FC1: begin
                    if (f1_done) begin
                        // Copy fc_buf[0:31] to fc_buf for fc2 read
                        // (fc1 wrote to fc_buf, fc2 reads from fc_buf - already correct)
                        f2_start <= 1;
                        top_state <= T_FC2;
                    end
                end

                T_FC2: begin
                    if (f2_done) begin
                        top_state <= T_CLASSIFY;
                    end
                end

                T_CLASSIFY: begin
                    score_0 <= fc_out[0];
                    score_1 <= fc_out[1];
                    classification <= (fc_out[1] > fc_out[0]) ? 1'b1 : 1'b0;
                    top_state <= T_DONE;
                end

                T_DONE: begin
                    done <= 1;
                    // Stay here until start goes low
                    if (!start) top_state <= T_IDLE;
                end

                default: top_state <= T_IDLE;
            endcase
        end
    end

endmodule
