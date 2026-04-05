// ============================================================
// ReLU Activation Module
// If input < 0 -> output = 0, else output = input
// Combinational logic, no clock needed
// ============================================================
module relu (
    input  wire signed [7:0] data_in,
    output wire signed [7:0] data_out
);
    assign data_out = data_in[7] ? 8'sd0 : data_in;
endmodule
