// nircast_ram_sp.v: single-port memory wrapper.
//
// Generated designs reach block RAM only through this file and nircast_ram_sdp.v, so
// swapping this body for a vendor macro or an ASIC memory instance changes nothing
// else. Used read-only (`we` tied low) for weight and parameter memories, loaded once
// from INIT_FILE. The read is registered (one cycle), the template FPGA block RAM
// implements. PIPELINE=1 adds a second output register, which synthesis maps onto the
// block RAM's own output register (e.g. Xilinx DOA_REG); only pipelined weight reads
// use it.
//
// Verilog-2005: the caller supplies ADDR_WIDTH because $clog2 is not available.
//
// Copied into every build that needs it. Like all nircast output, this file may be
// used, modified and redistributed without restriction (see nircast's LICENSE).

module nircast_ram_sp #(
    parameter WIDTH = 8,
    parameter DEPTH = 16,
    parameter ADDR_WIDTH = 4,
    parameter INIT_FILE = "",
    parameter PIPELINE = 0
) (
    input  wire                  clk,
    input  wire                  we,
    input  wire [ADDR_WIDTH-1:0] addr,
    input  wire [WIDTH-1:0]      din,
    output wire [WIDTH-1:0]      dout
);

    reg [WIDTH-1:0] mem [0:DEPTH-1];
    reg [WIDTH-1:0] dout_r1;
    reg [WIDTH-1:0] dout_r2;

    initial begin
        if (INIT_FILE != "") begin
            $readmemh(INIT_FILE, mem);
        end
    end

    always @(posedge clk) begin
        if (we) begin
            mem[addr] <= din;
        end
        dout_r1 <= mem[addr];
        dout_r2 <= dout_r1;
    end

    assign dout = PIPELINE ? dout_r2 : dout_r1;

endmodule
