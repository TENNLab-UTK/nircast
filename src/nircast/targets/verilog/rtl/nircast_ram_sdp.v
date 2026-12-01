// nircast_ram_sdp.v: simple-dual-port memory wrapper.
//
// Holds a core's state: one write port and one independent read port, because the
// pipelined sequencer reads one neuron's state while writing back another's on the
// same cycle. Registered read, as in nircast_ram_sp.v.
//
// Verilog-2005: the caller supplies ADDR_WIDTH because $clog2 is not available.
//
// Copied into every build that needs it. Like all nircast output, this file may be
// used, modified and redistributed without restriction (see nircast's LICENSE).

module nircast_ram_sdp #(
    parameter WIDTH = 8,
    parameter DEPTH = 16,
    parameter ADDR_WIDTH = 4,
    parameter INIT_FILE = ""
) (
    input  wire                  clk,
    input  wire                  we,
    input  wire [ADDR_WIDTH-1:0] waddr,
    input  wire [WIDTH-1:0]      din,
    input  wire [ADDR_WIDTH-1:0] raddr,
    output reg  [WIDTH-1:0]      dout
);

    reg [WIDTH-1:0] mem [0:DEPTH-1];

    initial begin
        if (INIT_FILE != "") begin
            $readmemh(INIT_FILE, mem);
        end
    end

    always @(posedge clk) begin
        if (we) begin
            mem[waddr] <= din;
        end
        dout <= mem[raddr];
    end

endmodule
