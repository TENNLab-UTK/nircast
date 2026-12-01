"""The `nircast` command line.

Verbs: `compile` builds an artifact; `calibrate` measures and caches a target's kernel
constants; `explain` reports a build's strategy choices from `net.plan.json` without
recompiling; `record` runs a build and captures an activity log; `verify` replays a
log against a build and reports divergences.

Every `compile` flag maps one-to-one onto a `nircast.compile()` parameter.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import warnings
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from nirx.diagnostics import NirxError

from nircast.diagnostics import NircastError, NircastWarning
from nircast.targets import Target, get_target

__all__ = ["add_compile_arguments", "main"]

def _pin(value: str) -> tuple[str, str]:
    if "=" not in value:
        raise argparse.ArgumentTypeError(
            f"--pin takes DECISION=STRATEGY; got {value!r} "
            f"(try --pin p0=scalar or --pin b3=dense, or --pin '*=array')"
        )
    decision, strategy = value.split("=", 1)
    return decision.strip(), strategy.strip()


def add_compile_arguments(parser: argparse.ArgumentParser, target: Target) -> None:
    """Add every `compile` flag: the shared ones, then ``target``'s declared options.

    Separate from `_parser` so a parity check can enumerate the flags against
    `nircast.compile()`'s parameters. Option flags are target-specific, so for
    `--target python` a Verilog-only flag such as `--arch` is an ordinary argparse
    "unrecognized argument".
    """
    parser.add_argument("model", help="a .nir or .nirx file")
    parser.add_argument("-o", "--out-dir", default="build", help="where to write")
    parser.add_argument("--target", default="python")
    parser.add_argument("--domain", default="float64")
    parser.add_argument("--frac-bits", type=int, default=8)
    parser.add_argument("--max-width", type=int, default=32)
    parser.add_argument("--batch", type=int, default=1)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--debug", dest="mode", action="store_const", const="debug", default="debug"
    )
    mode.add_argument("--release", dest="mode", action="store_const", const="release")
    parser.add_argument("--probe", action="append", default=[], metavar="SPEC")
    parser.add_argument(
        "--objective", default="balanced", choices=("speed", "balanced", "memory")
    )
    parser.add_argument("--memory-cap", type=int, default=None, metavar="BYTES")
    parser.add_argument("--semantics", default="nir")
    parser.add_argument(
        "--pin",
        action="append",
        default=[],
        type=_pin,
        metavar="DECISION=STRATEGY",
        help="override one selector decision; repeatable, '*' sets a default",
    )
    parser.add_argument("--rng-chunk", type=int, default=256)
    parser.add_argument("--deterministic", action="store_true")
    parser.add_argument(
        "--max-statements",
        type=int,
        default=8_000,
        help="cap on emitted scalar statements per population",
    )
    parser.add_argument(
        "--cost-constants",
        type=Path,
        default=None,
        metavar="PATH",
        help="use these kernel constants instead of the shipped or cached ones",
    )
    parser.add_argument(
        "--profile",
        type=Path,
        default=None,
        metavar="PATH",
        help=(
            "an activity log written by nircast.record; required to pin any "
            "block to event-driven traversal"
        ),
    )
    parser.add_argument(
        "--no-calibration",
        dest="use_calibration",
        action="store_false",
        help="ignore any cached calibration for this machine",
    )
    parser.add_argument(
        "--no-implicit-delays", dest="implicit_delays", action="store_false"
    )
    parser.add_argument(
        "-W", dest="warnings", action="append", default=[], metavar="ACTION"
    )
    parser.add_argument("--quiet", action="store_true", help="suppress the explanation")

    for option in target.options:
        flag = f"--{option.name.replace('_', '-')}"
        if option.repeatable:
            # Free-form and repeatable: every occurrence is collected raw and joined
            # with `,` into the single string `target_options` carries.
            parser.add_argument(
                flag, dest=option.name, action="append", default=None,
                help=f"[{target.name}] {option.help} (repeatable)",
            )
        elif option.choices:
            parser.add_argument(
                flag, dest=option.name, choices=option.choices,
                default=option.default, help=f"[{target.name}] {option.help}",
            )
        else:
            parser.add_argument(
                flag, dest=option.name, default=option.default,
                help=f"[{target.name}] {option.help}",
            )



def _peek_target(argv: Sequence[str]) -> str:
    """Pre-parse `compile`'s argv for `--target` alone.

    The real parser's flags depend on the target. ``add_help=False`` leaves `-h` for
    the real parser.
    """
    peek = argparse.ArgumentParser(add_help=False)
    peek.add_argument("--target", default="python")
    known, _ = peek.parse_known_args(argv)
    return str(known.target)


def _run_compile(argv: Sequence[str]) -> int:
    """Entry point for `nircast compile`, whose flags depend on `--target`.

    `_peek_target` resolves the target first, then `add_compile_arguments` builds a
    parser with that target's declared options.
    """
    import nircast.compiler  # noqa: F401 - registers every target before one is resolved

    target_name = _peek_target(argv)
    try:
        target = get_target(target_name)
    except NirxError as failure:
        print(str(failure), file=sys.stderr)
        return 1

    parser = argparse.ArgumentParser(
        prog="nircast compile",
        description="Compile a trained spiking network into a standalone artifact.",
    )
    add_compile_arguments(parser, target)
    arguments = parser.parse_args(argv)

    for action in arguments.warnings:
        warnings.filterwarnings(action, category=NircastWarning)

    from nircast.compiler import compile as compile_network

    try:
        network = compile_network(
            arguments.model,
            target=arguments.target,
            domain=arguments.domain,
            frac_bits=arguments.frac_bits,
            max_width=arguments.max_width,
            batch=arguments.batch,
            mode=arguments.mode,
            probes=tuple(arguments.probe),
            objective=arguments.objective,
            memory_cap=arguments.memory_cap,
            semantics=arguments.semantics,
            strategy_overrides=dict(arguments.pin),
            rng_chunk=arguments.rng_chunk,
            deterministic=arguments.deterministic,
            max_statements=arguments.max_statements,
            cost_constants=arguments.cost_constants,
            use_calibration=arguments.use_calibration,
            out_dir=arguments.out_dir,
            profile=arguments.profile,
            implicit_delays=arguments.implicit_delays,
            target_options={
                option.name: (
                    ",".join(getattr(arguments, option.name))
                    if option.repeatable and getattr(arguments, option.name)
                    else option.default
                    if option.repeatable
                    else getattr(arguments, option.name)
                )
                for option in target.options
            },
        )
    except NirxError as failure:
        print(str(failure), file=sys.stderr)
        return 1

    if not arguments.quiet:
        print("\n".join(_explain_lines(target_name, network.plan)))
    print(f"wrote {network.artifact_path}")
    return 0


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="nircast",
        description="Compile a trained spiking network into a standalone artifact.",
    )
    verbs = parser.add_subparsers(dest="verb", required=True)

    # Placeholder so `nircast --help` lists the verb; `main()` routes `compile` to
    # `_run_compile`, which builds the real target-dependent parser.
    verbs.add_parser("compile", help="the main path", add_help=False)

    measure = verbs.add_parser("calibrate", help="measure and cache kernel constants")
    measure.add_argument("--target", default="python")
    measure.add_argument(
        "--quick",
        action="store_true",
        help="fewer iterations; noisier numbers (for tests, not for a real build)",
    )

    explain = verbs.add_parser(
        "explain", help="report a build's strategy choices without recompiling"
    )
    explain.add_argument("build_dir", help="a directory written by `nircast compile`")

    record = verbs.add_parser(
        "record", help="run a build on given inputs and capture an activity log"
    )
    record.add_argument("build_dir", help="a directory written by `nircast compile`")
    record.add_argument(
        "--inputs", required=True, type=Path, metavar="PATH",
        help="an .npz of {boundary_name: array}, each (T, n, B) by element count",
    )
    record.add_argument("--probe", action="append", default=[], metavar="SPEC")
    record.add_argument("--seed", type=int, default=None)
    record.add_argument(
        "-T", dest="timesteps", type=int, default=None,
        help="only needed if the build has no input boundaries",
    )
    record.add_argument("-o", "--out", required=True, type=Path, metavar="PATH")

    verify = verbs.add_parser(
        "verify", help="replay an activity log against a build and report divergences"
    )
    verify.add_argument("build_dir", help="a directory written by `nircast compile`")
    verify.add_argument("--activity", required=True, type=Path, metavar="PATH")
    verify.add_argument("--seed", type=int, default=None)
    verify.add_argument("--rtol", type=float, default=1e-5)
    verify.add_argument("--atol", type=float, default=1e-8)
    return parser


#: The `(report_from_json, render)` pair for each target's `explain` report.
#: `report_from_json` takes the parsed `net.plan.json`; `render` takes what it returns.
def _report_modules(target_name: str) -> tuple[Any, Any] | None:
    if target_name == "python":
        from nircast.targets.python.report import render as py_render
        from nircast.targets.python.report import report_from_json as py_from_json

        return py_from_json, py_render
    if target_name == "verilog":
        from nircast.targets.verilog.report import render as v_render
        from nircast.targets.verilog.report import report_from_json as v_from_json

        return v_from_json, v_render
    return None


def _explain_lines(target_name: str, plan: object) -> list[str]:
    """Render the `compile` report from the live `Plan` via `report_from_plan`."""
    if target_name == "python":
        from nircast.targets.python.report import render as py_render
        from nircast.targets.python.report import report_from_plan as py_from_plan

        return py_render(py_from_plan(plan))  # type: ignore[arg-type]
    if target_name == "verilog":
        from nircast.targets.verilog.report import render as v_render
        from nircast.targets.verilog.report import report_from_plan as v_from_plan

        return v_render(v_from_plan(plan))  # type: ignore[arg-type]
    return [f"(no explanation renderer for target {target_name!r})"]


def _explain_build(build_dir: Path) -> list[str]:
    """`nircast explain build/`: render `net.plan.json` without the compiler.

    Dispatches on the build's recorded ``target``. Each target's `report_from_json`
    reads only the fields it needs and is not a validator, so a malformed file raises a
    plain `KeyError`/`TypeError`.
    """
    path = build_dir / "net.plan.json"
    obj = json.loads(path.read_text())
    target_name = obj.get("target")
    modules = _report_modules(target_name) if isinstance(target_name, str) else None
    if modules is None:
        raise NircastError(
            "unsupported-option",
            f"nircast explain has no reporter for target {target_name!r}; {path} "
            f"names it",
        )
    report_from_json, render = modules
    report = report_from_json(obj)
    lines = list(_staleness_note(report.source))
    lines.extend(render(report))
    return lines


def _staleness_note(source: Any) -> list[str]:
    """Note a digest mismatch or unreachable source; a stale build is still readable.

    The recorded path is resolved relative to the directory `nircast compile` ran from,
    not the build directory.
    """
    if source.path is None:
        return []
    try:
        digest = hashlib.sha256(Path(source.path).read_bytes()).hexdigest()
    except OSError:
        return [f"note: source {source.path!r} could not be read; staleness unknown"]
    if digest != source.sha256:
        return [
            f"note: build/net.plan.json is stale — {source.path} has changed since "
            f"this build"
        ]
    return []


def main(argv: Sequence[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)

    # `compile`'s flags depend on `--target`, which `_parser()` cannot express.
    if argv[:1] == ["compile"]:
        return _run_compile(argv[1:])

    arguments = _parser().parse_args(argv)

    if arguments.verb == "explain":
        try:
            print("\n".join(_explain_build(Path(arguments.build_dir))))
        except FileNotFoundError as failure:
            print(f"error[missing-build]: {failure}", file=sys.stderr)
            return 1
        except NirxError as failure:
            print(str(failure), file=sys.stderr)
            return 1
        return 0

    if arguments.verb == "record":
        from nircast.activity import record as record_activity

        try:
            record_activity(
                arguments.build_dir,
                arguments.inputs,
                probe=arguments.probe,
                seed=arguments.seed,
                T=arguments.timesteps,
                out=arguments.out,
            )
        except NirxError as failure:
            print(str(failure), file=sys.stderr)
            return 1
        print(f"wrote {arguments.out}")
        return 0

    if arguments.verb == "verify":
        from nircast.activity import ActivityLog
        from nircast.activity import verify as verify_activity

        try:
            log = ActivityLog.load(arguments.activity)
            report = verify_activity(
                arguments.build_dir,
                log,
                seed=arguments.seed,
                rtol=arguments.rtol,
                atol=arguments.atol,
            )
        except NirxError as failure:
            print(str(failure), file=sys.stderr)
            return 1
        if report.ok:
            print("ok")
            return 0
        for divergence in report.divergences:
            print(
                f"diverges: {divergence.probe!r} at t={divergence.timestep}: "
                f"expected {divergence.expected.tolist()}, "
                f"got {divergence.actual.tolist()}",
                file=sys.stderr,
            )
        return 1

    if arguments.verb == "calibrate":
        # Driven through the target's `calibrate()` and `cost_model` slots, so any
        # target that measures constants gets this verb.
        try:
            target = get_target(arguments.target)
            target.calibrate()
        except NirxError as failure:
            print(str(failure), file=sys.stderr)
            return 1
        except NotImplementedError:
            print(
                f"error[unsupported-option]: target {arguments.target!r} declares no "
                f"calibration; calibration is a target capability, not a core one",
                file=sys.stderr,
            )
            return 2

        model = getattr(target, "cost_model", None)
        if callable(model):
            costs, provenance = model()
            print(f"measured on this machine; {provenance.source} at {provenance.note}")
            print(costs.to_json().rstrip())
        else:  # pragma: no cover - the only target with `calibrate` also has this
            print(f"calibrated target {arguments.target!r}")
        return 0

    raise AssertionError(f"unreachable verb {arguments.verb!r}")  # pragma: no cover


if __name__ == "__main__":  # pragma: no cover - the console script is the entry point
    raise SystemExit(main())
