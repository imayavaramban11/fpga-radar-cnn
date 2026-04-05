// ============================================================
// 2x2 Max Pooling Module
// Finds the maximum of 4 signed 8-bit values
// Combinational logic
// ============================================================
module maxpool2d (
    input  wire signed [7:0] a,
    input  wire signed [7:0] b,
    input  wire signed [7:0] c,
    input  wire signed [7:0] d,
    output wire signed [7:0] max_val
);
    wire signed [7:0] max_ab, max_cd;
    
    assign max_ab  = (a > b) ? a : b;
    assign max_cd  = (c > d) ? c : d;
    assign max_val = (max_ab > max_cd) ? max_ab : max_cd;
endmodule
