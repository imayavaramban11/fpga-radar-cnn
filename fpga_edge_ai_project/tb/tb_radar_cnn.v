// ============================================================
// Testbench for Radar CNN Inference Accelerator
// ============================================================
// - Loads test_input.mem (32x32 Q4.4 spectrogram)
// - Feeds data to the CNN top module
// - Monitors layer-by-layer progress via FSM state
// - Waits for done signal with 1M cycle timeout
// - Prints classification + PASS/FAIL
// - Dumps VCD waveform
// - Terminates cleanly via $finish
// ============================================================
`timescale 1ns / 1ps

module tb_radar_cnn;

    // --- Clock & Reset ---
    reg clk;
    reg rst_n;

    // --- DUT Signals ---
    reg        start;
    reg        load_en;
    reg signed [7:0] load_data;
    wire       done;
    wire [0:0] classification;
    wire signed [7:0] score_0;
    wire signed [7:0] score_1;

    // --- Test Input Memory ---
    reg signed [7:0] test_input [0:1023];

    // --- Expected Result ---
    // From test_input.mem header: Label = 0 (Normal)
    localparam EXPECTED_LABEL = 0;

    // --- Clock Generation: 10ns period (100 MHz) ---
    initial clk = 0;
    always #5 clk = ~clk;

    // --- DUT Instantiation ---
    radar_cnn_top u_dut (
        .clk(clk),
        .rst_n(rst_n),
        .start(start),
        .load_en(load_en),
        .load_data(load_data),
        .done(done),
        .classification(classification),
        .score_0(score_0),
        .score_1(score_1)
    );

    // --- VCD Waveform Dump ---
    initial begin
        $dumpfile("radar_cnn_wave.vcd");
        $dumpvars(0, tb_radar_cnn);
    end

    // --- Load Test Input ---
    initial begin
        $readmemh("test_input.mem", test_input);
    end

    // --- Layer Progress Monitor ---
    // Track top-level FSM state changes for debug output
    reg [3:0] prev_state;
    always @(posedge clk) begin
        prev_state <= u_dut.top_state;
        if (u_dut.top_state !== prev_state) begin
            case (u_dut.top_state)
                4'd2:  $display("[%0t] >> CONV1 started", $time);
                4'd3:  $display("[%0t] >> CONV1 done, POOL1 started", $time);
                4'd4:  $display("[%0t] >> POOL1 done, CONV2 started", $time);
                4'd5:  $display("[%0t] >> CONV2 done, POOL2 started", $time);
                4'd6:  $display("[%0t] >> POOL2 done, CONV3 started", $time);
                4'd7:  $display("[%0t] >> CONV3 done, POOL3 started", $time);
                4'd8:  $display("[%0t] >> POOL3 done, FC1 started", $time);
                4'd9:  $display("[%0t] >> FC1 done, FC2 started", $time);
                4'd10: $display("[%0t] >> FC2 done, CLASSIFY", $time);
                4'd11: $display("[%0t] >> DONE", $time);
            endcase
        end
    end

    // --- Main Test Sequence ---
    integer i;
    integer cycle_count;

    initial begin
        // ---- Initialize ----
        rst_n     = 0;
        start     = 0;
        load_en   = 0;
        load_data = 0;

        $display("");
        $display("============================================================");
        $display("  RADAR CNN INFERENCE TESTBENCH");
        $display("============================================================");
        $display("  Expected label: %0d (%s)", EXPECTED_LABEL,
                 EXPECTED_LABEL == 0 ? "Normal" : "Anomaly");
        $display("------------------------------------------------------------");

        // ---- Reset (10 cycles) ----
        repeat(10) @(posedge clk);
        rst_n = 1;
        $display("[%0t] Reset released", $time);
        repeat(5) @(posedge clk);

        // ---- Start inference → enter LOAD state ----
        start = 1;
        @(posedge clk);
        $display("[%0t] Start asserted, entering LOAD state", $time);

        // ---- Load 1024 input pixels ----
        for (i = 0; i < 1024; i = i + 1) begin
            @(posedge clk);
            load_en   = 1;
            load_data = test_input[i];
        end
        @(posedge clk);
        load_en = 0;
        $display("[%0t] All 1024 pixels loaded. Inference running...", $time);

        // ---- Wait for done (timeout: 1,000,000 cycles) ----
        cycle_count = 0;
        while (!done && cycle_count < 1000000) begin
            @(posedge clk);
            cycle_count = cycle_count + 1;
        end

        // ---- Print Result ----
        $display("");
        if (done) begin
            $display("============================================================");
            $display("  INFERENCE COMPLETE");
            $display("============================================================");
            $display("  Total cycles:      %0d", cycle_count);
            $display("  Latency at 100MHz: %0d us", cycle_count / 100);
            $display("  Score[0] (Normal):  %0d", score_0);
            $display("  Score[1] (Anomaly): %0d", score_1);
            $display("  Classification:    %0d (%s)", classification,
                     classification == 0 ? "Normal" : "Anomaly");
            $display("  Expected:          %0d (%s)", EXPECTED_LABEL,
                     EXPECTED_LABEL == 0 ? "Normal" : "Anomaly");
            $display("------------------------------------------------------------");

            if (classification == EXPECTED_LABEL)
                $display("  >>> RESULT: *** PASS ***");
            else
                $display("  >>> RESULT: *** FAIL *** (got %0d, expected %0d)",
                         classification, EXPECTED_LABEL);

            $display("============================================================");
        end else begin
            $display("!!! ERROR: Inference TIMED OUT after %0d cycles!", cycle_count);
            $display("    Last FSM state: %0d", u_dut.top_state);
        end

        // ---- Clean shutdown ----
        repeat(10) @(posedge clk);
        start = 0;
        repeat(5) @(posedge clk);
        $display("");
        $display("Simulation finished at %0t", $time);
        $finish;   // <-- GUARANTEED TERMINATION
    end

    // ---- Backup watchdog: hard kill at 20ms sim time ----
    initial begin
        #20000000;   // 20ms = 2M cycles at 100MHz
        $display("!!! WATCHDOG: Hard timeout at %0t", $time);
        $finish;     // <-- GUARANTEED TERMINATION
    end

endmodule
