# Test corpus

Fixtures the test suite compiles and checks. There are two kinds.

**Python-authored primitives and networks** (`primitives/`, `networks/`, `closed_form.py`,
`__init__.py`) are built in code each time the tests run, never committed as files.
HDF5 is not byte-reproducible, so the builders are what is under version control.

**Committed fixtures** (`authored_networks/`, `real_networks/`) are `.nir`/`.nirx` files,
each next to an `<name>.activity.npz`: an `ActivityLog` that records the network's own
reference run (its inputs and outputs) in `float64`. `tests/test_authored_networks.py`
and `tests/test_real_networks.py` replay each log against a fresh `nircast.compile` of
the file with `nircast.verify`. A fixture that contains custom primitives is a `.nirx`
file; a fixture with only vanilla NIR nodes stays `.nir`, so any NIR reader can open it.

## Authored networks

Hand-authored dynamical systems, not trained classifiers. No training framework can
produce a benchmark network like these.

| Fixture | Neuron model | Network |
|---|---|---|
| `vogels_abbott_cuba` | `nir.CubaLIF` | Vogels-Abbott CUBA benchmark (Brette et al. 2007, Benchmark 2) in vanilla NIR: N = 2000 (1600 excitatory, 400 inhibitory), 2% connectivity, a one-timestep `nir.Delay` on the recurrent connection, a one-shot kick at t = 0 |
| `vogels_abbott_coba` | `nirx.coba_lif` | Vogels-Abbott COBA (Benchmark 1), same topology, with separate excitatory and inhibitory conductances and a refractory period, which no vanilla NIR neuron type can express |
| `neuron_models/lif` | `nir.LIF` | The `vogels_abbott_cuba` topology with the neuron model swapped |
| `neuron_models/if` | `nir.IF` | As above |
| `neuron_models/alif` | `nirx.alif` (τ_a 64, β 0.5) | As above |
| `neuron_models/izhikevich` | `nirx.izhikevich` (regular spiking) | As above; settles into synchronous bursting |
| `neuron_models/refractory_lif` | `nirx.refractory_lif` (5-step refractory period) | As above, with a smaller kick |
| `neuron_models/integer_lif` | `nirx.integer_lif` (native integer) | As above, integer weights; compiles with `frac_bits = 0` |

## Trained networks

Trained in a framework, exported to NIR, and recorded on held-out examples. Accuracy is
not the point: these check that a real exported network compiles and replays exactly.

| Fixture | Framework | Dataset | Network |
|---|---|---|---|
| `nmnist`, `nmnist_cuba`, `nmnist_if` | snnTorch | NMNIST | `Conv2d` → LIF/CuBaLIF/IF → `AvgPool2d` → `Flatten` → `Linear` → LIF/CuBaLIF/IF |
| `nmnist_spyx`, `nmnist_spyx_cuba`, `nmnist_spyx_if` | Spyx | NMNIST | `Conv2d` → LIF/CuBaLIF/IF → `SumPool2d` → `Flatten` → `Linear(2312, 10)` → LIF/CuBaLIF/IF (`spyx` semantics set) |
| `norse_nmnist`, `norse_nmnist_cuba`, `norse_nmnist_if` | Norse | NMNIST | `Linear` → LIF/CuBaLIF/IF (256) → `Linear` → LIF/CuBaLIF/IF (10) |
| `shd`, `shd_cuba`, `shd_if` | snnTorch | SHD | `Linear(700, 128)` → recurrent LIF/CuBaLIF/IF (128) → `Linear(128, 20)` → LIF/CuBaLIF/IF |
| `shd_spyx`, `shd_spyx_cuba`, `shd_spyx_if` | Spyx | SHD | As `shd`, `spyx` semantics set |
| `dvs_gesture`, `dvs_gesture_cuba` | snnTorch | DVS128 Gesture, 32×32 | `Conv2d` → LIF → `AvgPool2d` → `Conv2d` → LIF → `AvgPool2d` → `Flatten` → `Linear(2048, 11)` → LIF (CuBaLIF variant: every neuron layer) |
| `norse_dvs_gesture`, `norse_dvs_gesture_cuba`, `norse_dvs_gesture_if` | Norse | DVS128 Gesture, 32×32, flattened | `Linear(2048, 256)` → LIF/CuBaLIF/IF → `Linear(256, 11)` → LIF/CuBaLIF/IF |
| `snntorch_lif` | snnTorch | DVS-shaped, integer-typed input | Two convolution/pooling stages and LIF layers |

The snnTorch networks were built with `reset_mechanism="zero"` and their exported time
constants rescaled for the exporter's hard-coded `dt`. The Norse networks use
deliberately non-default `v_reset` values.
