# nircast

nircast compiles spiking neural networks in [NIRX](https://github.com/TENNLab-UTK/nirx)
(and therefore [NIR](https://neuroir.org)) to:

- a standalone, numpy-only **Python artifact** in `float64`, fixed-point or integer
  arithmetic, and
- synthesizable **Verilog-2005**, either fully spatial or as time-multiplexed cores,
  with a bit-exact Python model of the hardware plan.

Neuron models are an input to the compiler, not an assumption of it: any primitive
written in the NIRX DSL compiles like a built-in one.

Both targets are under active development, and more are planned (for example, C for
microcontrollers). Each target compiles every network into hardware or code built for
that one network, specialized to its parameters, rather than a programmable
accelerator.

## Install

```bash
pip install "nircast @ git+https://github.com/TENNLab-UTK/nircast"
```

Requires Python 3.12 or newer. `nirx` is installed as a dependency.

## Use

```bash
nircast compile network.nirx -o build --target python --domain fixed  # numpy only; bit-exact with the RTL
nircast compile network.nirx -o build_v --target verilog --domain fixed \
    --arch cores --cores 4                    # RTL specialized to this network, on 4 shared neuron cores
nircast explain build_v                       # options, chosen strategies, resource estimate; no recompile
nircast record build --inputs inputs.npz -o activity.npz  # log inputs, outputs and spikes
nircast verify build_v --activity activity.npz            # replay that log on another build; report mismatches
```

Inputs are `{boundary: (T, n, B)}` arrays. `verify` here checks the Verilog plan model
against the Python run.

Or from Python:

```python
import nircast

net = nircast.compile("network.nirx", target="python", domain="fixed", out_dir="build")
```

`--semantics nir|spyx` picks the semantics set used to elaborate built-in NIR neurons
(see the [NIRX README](https://github.com/TENNLab-UTK/nirx#semantic-elaboration)). A
set registered with `nirx.semantics.register` can be used from Python through
`nircast.compile(..., semantics="name")`.

## Development

```bash
uv lock          # nirx is resolved from its git repository
uv sync
uv run pytest    # no EDA toolchain needed
uv run pytest hwsim/   # Yosys, Icarus Verilog, Verilator (and optionally Vivado); see hwsim/README.md
```

## License

BSD 3-Clause; see [LICENSE](LICENSE). Everything nircast generates, for any current or
future target, may be used without restriction: today that is generated Python,
Verilog, memory files, plan files, and the RTL support files copied into a build. See
the output exception at the end of [LICENSE](LICENSE).

## AI assistance

This project was developed with AI assistance. All code is reviewed and tested by the
maintainers.
