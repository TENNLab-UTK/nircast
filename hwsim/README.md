# hwsim: toolchain checks for the Verilog target

Checks that need a real EDA toolchain. They live outside `tests/` because the default
`pytest` run needs no toolchain at all; everything here is run explicitly:

```bash
uv run pytest hwsim/                       # every check whose tools are installed
uv run pytest hwsim/test_cores_verilator.py
```

## Toolchain

[`oss-cad-suite`](https://github.com/YosysHQ/oss-cad-suite-build) bundles Yosys, Icarus
Verilog, Verilator and `nextpnr` in one tarball that needs no `sudo`. Put it on `PATH`
before running anything here:

```bash
source <oss-cad-suite>/environment
```

Every helper finds its tool on `PATH` (`shutil.which`) and raises a clear error naming
the missing binary if it is not there.

**Vivado** (the vendor-tool synthesis checks) needs its own install on `PATH` and a real
Xilinx part number in `NIRCAST_VIVADO_PART` (there is no default):

```bash
source <vivado-install>/settings64.sh
export NIRCAST_VIVADO_PART=<a part from Vivado's get_parts, e.g. xc7a12ticsg325-1L>
```

The Vivado tests skip when Vivado is not installed.

## What is here

**Helpers**

- `yosys_check.py`, `iverilog_check.py`: syntax oracles. A printed module goes through
  Yosys (`read_verilog; proc; opt; hierarchy`) and Icarus Verilog; either reporting an
  error fails the check.
- `verilator_check.py`: `run_rtl(plan, build_dir, inputs, T=..., probe=...)` builds an
  emitted design's own `net_tb.v` testbench with `verilator --binary`, runs it, and
  returns outputs and probes in the same shape as `targets/verilog/interp.run`, so a test
  can compare RTL against the plan model directly. `verilog_reflow.py` re-flows lines
  that are too long for Verilator's preprocessor, on a copy of the sources.
- `yosys_synth_check.py`, `vivado_synth_check.py`: technology-mapping synthesis
  (`synth_ice40`/`synth_ecp5` under Yosys, and Vivado). Resource statistics are printed,
  never asserted on.
- `fuzz_event.py`, `fuzz_conv_lanes.py`: randomized differential checks (Python
  artifact == plan model == RTL) over random networks and every traversal strategy.
  Also runnable from the command line over a seed range.
- `shd_like_network.py`, `shd_like_equivalence.py`, `authored_event_check.py`,
  `event_list_step_cycles.py`: equivalence and cycle-count checks on SHD-shaped and
  authored networks.

**Tests** (`test_*.py`), grouped by what they check:

- Syntax: `test_yosys_syntax_selftest.py`, `test_spatial_syntax.py`,
  `test_cores_syntax.py`, `test_sparse_cores_syntax.py`, `test_conv_cores_syntax.py`,
  `test_conv_params_syntax.py`, `test_pool_output_syntax.py`,
  `test_promoted_pool_syntax.py`.
- RTL == plan model under Verilator, outputs and probed state at every timestep:
  `test_spatial_verilator.py`, `test_cores_verilator.py`, `test_sparse_cores_verilator.py`,
  `test_conv_cores_verilator.py`, `test_conv_params_verilator.py`,
  `test_pool_output_verilator.py`, `test_promoted_pool_verilator.py`, the event-driven
  family (`test_event_*_verilator.py`), and one test per specific feature or fixed bug
  (`test_*_verilator.py`). Most also check cycles per timestep against
  `structure.py::level_cycles`.
- Synthesis: `test_spatial_synthesis.py`, `test_cores_synthesis.py`,
  `test_sparse_cores_synthesis.py`, `test_conv_cores_synthesis.py` (Yosys) and the
  matching `*_vivado_synthesis.py` files.
- Real networks: `test_dvs_gesture_verilator.py` (slow; runs `nircast verify` on the
  real DVS Gesture network through Verilator).
