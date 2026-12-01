// nircast_ram_lut.v: asynchronous-read event-list memory.
//
// Used only with `event_lists=on`: each consumer core keeps a replica of every event
// list it walks. One synchronous write port (the producer's append) and one
// asynchronous read port, so the walker's entry is valid in the cycle its index is
// presented. Small and shallow (one word per producer row per history slot), so FPGA
// flows map it to distributed (LUT) RAM. No INIT_FILE: a list is only read below its
// count, which starts at 0.
//
// Verilog-2005: the caller supplies ADDR_WIDTH.
//
// Copied into every build that needs it. Like all nircast output, this file may be
// used, modified and redistributed without restriction (see nircast's LICENSE).

module nircast_ram_lut #(
    parameter WIDTH = 8,
    parameter DEPTH = 16,
    parameter ADDR_WIDTH = 4
) (
    input  wire                  clk,
    input  wire                  we,
    input  wire [ADDR_WIDTH-1:0] waddr,
    input  wire [WIDTH-1:0]      din,
    input  wire [ADDR_WIDTH-1:0] raddr,
    output wire [WIDTH-1:0]      dout
);

    reg [WIDTH-1:0] mem [0:DEPTH-1];

    always @(posedge clk) begin
        if (we) begin
            mem[waddr] <= din;
        end
    end

    assign dout = mem[raddr];

endmodule
