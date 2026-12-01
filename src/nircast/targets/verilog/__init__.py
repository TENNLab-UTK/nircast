"""The Verilog target: a `PopulationGraph` to synthesizable Verilog-2005.

Two architectures (`arch`): `spatial` gives every neuron its own datapath and
evaluates a whole level in one cycle; `cores` serves each population with one or more
time-multiplexed cores that walk their neurons row by row, with weights and parameters
in on-chip memory.

`lower.py` builds a `VerilogPlan` (`plan.py`), `emit.py` renders it to RTL through
the typed AST in `rtl.py`, `interp.py` executes the plan bit-exactly against the
Python `domain='fixed'` artifact, and `resources.py` estimates its cost.
"""

from pathlib import Path

from nircast.diagnostics import NircastError
from nircast.ir.populations import PopulationGraph
from nircast.targets.base import CompileConfig, Option, register_target
from nircast.targets.verilog.capabilities import VERILOG_CAPABILITIES
from nircast.targets.verilog.emit import emit_artifact
from nircast.targets.verilog.lower import lower
from nircast.targets.verilog.plan import VerilogPlan
from nircast.targets.verilog.runner import make_runner

__all__ = ["VerilogTarget"]

#: The declared target options. `arch` is not called `mode` because
#: `CompileConfig.mode` already names the debug/release build mode.
#:
#: `cores` is free-form and repeatable: it carries both the global `--cores N` budget
#: and per-population `--cores pop=N` overrides, joined by the CLI into one string
#: (`"8"`, `"pop1=4,pop2=2"`, `"8,pop1=4"`) that `_parse_cores` parses.
_OPTIONS: tuple[Option, ...] = (
    Option(
        "arch",
        ("spatial", "cores"),
        "spatial",
        "hardware architecture: 'spatial' (one datapath per neuron) or 'cores' "
        "(time-multiplexed cores)",
    ),
    Option(
        "cores",
        (),
        "",
        "core budget and/or per-population overrides for arch='cores', e.g. "
        "'8' or 'pop1=4,pop2=2' or '8,pop1=4'",
        repeatable=True,
    ),
    Option(
        "overlap",
        ("off", "on"),
        "off",
        "cores only: pipeline timesteps across levels, so a step costs the slowest "
        "level instead of the sum; outputs arrive depth-1 steps late",
    ),
    Option(
        "event_lists",
        ("off", "on"),
        "off",
        "cores only: event-driven blocks walk lists of fired rows written by their "
        "source instead of searching the source bus every step",
    ),
    Option(
        "event_columns",
        ("1", "2"),
        "1",
        "needs event_lists=on: walk two active columns per cycle (even and odd rows) "
        "over a dual-read ROM",
    ),
    Option(
        "event_pipeline",
        ("off", "on", "deep"),
        "off",
        "needs event_lists=on: register the list walker's ROM address for timing (+1 "
        "cycle per engine phase); 'deep' also adds a lookahead walker and registers "
        "the list append and accumulator clear (+1 more cycle)",
    ),
    Option(
        "input_word",
        (),
        "0",
        "cores only: load each parallel input through a W-bit word port into a shadow "
        "register, so the host loads step t+1 while step t computes; 0 = off (one flat "
        "input pin)",
    ),
    Option(
        "conv_lanes",
        (),
        "1",
        "cores only: compute P output channels of a conv core per spatial position (P "
        "multiply-accumulate lanes); a positive integer or 'all'; 1 = off",
    ),
    Option(
        "spiking_history",
        ("shift-register", "memory", "auto"),
        "shift-register",
        "cores only: where 1-bit spiking populations keep their spike history: "
        "'shift-register' (flip-flops per neuron), 'memory' (a banked ring buffer, for "
        "populations no event block reads) or 'auto' (memory from 512 neurons up)",
    ),
    Option(
        "fire_first_prepass",
        ("always", "undelayed"),
        "always",
        "cores only: when a fire-first population that reads itself runs its "
        "output-only pre-pass (2n+1 cycles per core per step): 'always', or "
        "'undelayed' (skipped when every self-read goes through a delay)",
    ),
)


def _parse_conv_lanes(raw: str) -> int:
    """`target_options["conv_lanes"]`: a positive integer, or `all` (-> `0`)."""
    if raw == "all":
        return 0
    try:
        value = int(raw)
    except ValueError:
        value = 0
    if value < 1:
        raise NircastError(
            "unsupported-option",
            f"--conv-lanes must be a positive integer or 'all'; got {raw!r}",
        )
    return value


def _parse_input_word(raw: str) -> int:
    """`target_options["input_word"]`: a non-negative integer (`0` = off)."""
    try:
        value = int(raw)
    except ValueError:
        value = -1
    if value < 0:
        raise NircastError(
            "unsupported-option",
            f"--input-word must be a non-negative integer (0 = off); got {raw!r}",
        )
    return value


def _parse_cores(raw: str) -> tuple[int | None, dict[str, int]]:
    """Parse `target_options["cores"]` into `(budget, per-population overrides)`.

    A token with `=` sets a per-population override; a bare token sets the global
    budget. An empty string means nothing is set (`None`, `{}`).
    """
    cores: int | None = None
    overrides: dict[str, int] = {}
    for token in raw.split(","):
        token = token.strip()
        if not token:
            continue
        if "=" in token:
            population, _, value = token.partition("=")
            population = population.strip()
            try:
                overrides[population] = int(value.strip())
            except ValueError:
                raise NircastError(
                    "unsupported-option",
                    f"--cores override {token!r} must be POPULATION=N (N an "
                    f"integer)",
                ) from None
        else:
            try:
                cores = int(token)
            except ValueError:
                raise NircastError(
                    "unsupported-option",
                    f"--cores value {token!r} must be an integer or "
                    f"POPULATION=N",
                ) from None
    return cores, overrides


class VerilogTarget:
    """The registry entry for the Verilog target.

    There is no cost model or device profile yet, so `cost_model` is `None` and
    `calibrate()` refuses.
    """

    name = "verilog"
    capabilities = VERILOG_CAPABILITIES
    options = _OPTIONS
    cost_model: object | None = None

    def lower(
        self, graph: object, config: object, *, source: Path | None = None
    ) -> object:
        assert isinstance(graph, PopulationGraph)
        assert isinstance(config, CompileConfig)
        arch = config.target_options.get("arch", "spatial")
        cores, core_overrides = _parse_cores(config.target_options.get("cores", ""))
        return lower(
            graph, config, source=source,
            arch=arch, cores=cores, core_overrides=core_overrides,
            overlap=config.target_options.get("overlap", "off") == "on",
            event_lists=config.target_options.get("event_lists", "off") == "on",
            event_columns=int(config.target_options.get("event_columns", "1")),
            event_pipeline=config.target_options.get("event_pipeline", "off")
            in ("on", "deep"),
            event_pipeline_deep=config.target_options.get("event_pipeline", "off")
            == "deep",
            input_word=_parse_input_word(config.target_options.get("input_word", "0")),
            conv_lanes=_parse_conv_lanes(config.target_options.get("conv_lanes", "1")),
            spiking_history=config.target_options.get(
                "spiking_history", "shift-register"
            ),
            fire_first_prepass=config.target_options.get(
                "fire_first_prepass", "always"
            ),
        )

    def emit(self, plan: object, out_dir: Path) -> Path:
        assert isinstance(plan, VerilogPlan)
        return emit_artifact(plan, out_dir)

    def calibrate(self) -> None:
        raise NotImplementedError(
            "the verilog target has no device profile mechanism yet; nothing is "
            "measured by 'python'-style calibration"
        )

    #: Replays a build through the plan model (`nircast verify`).
    runner: object | None = staticmethod(make_runner)


register_target(VerilogTarget())
