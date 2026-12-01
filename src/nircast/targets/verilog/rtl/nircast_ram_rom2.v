// nircast_ram_rom2.v: dual-read ROM wrapper.
//
// One array with two registered read ports, loaded once from INIT_FILE. Used by the
// event-wide engine with `event_columns=2`, where two lanes each fetch a column per
// cycle. This is the true-dual-port block RAM template, so it uses the same RAM
// tiles as a single-port ROM.
//
// Verilog-2005: the caller supplies ADDR_WIDTH.
//
// Copied into every build that needs it. Like all nircast output, this file may be
// used, modified and redistributed without restriction (see nircast's LICENSE).

module nircast_ram_rom2 #(
    parameter WIDTH = 8,
    parameter DEPTH = 16,
    parameter ADDR_WIDTH = 4,
    parameter INIT_FILE = ""
) (
    input  wire                  clk,
    input  wire [ADDR_WIDTH-1:0] addr,
    output wire [WIDTH-1:0]      dout,
    input  wire [ADDR_WIDTH-1:0] addr2,
    output wire [WIDTH-1:0]      dout2
);

    reg [WIDTH-1:0] mem [0:DEPTH-1];
    reg [WIDTH-1:0] dout_r;
    reg [WIDTH-1:0] dout2_r;

    initial begin
        if (INIT_FILE != "") begin
            $readmemh(INIT_FILE, mem);
        end
    end

    always @(posedge clk) begin
        dout_r  <= mem[addr];
        dout2_r <= mem[addr2];
    end

    assign dout  = dout_r;
    assign dout2 = dout2_r;

endmodule
