"""A banked read selects the producer replica with a registered select.

`nircast_ram_sdp.dout` is registered: a reader consumes the word one cycle after issuing
the address, so the replica select must be registered too, or consecutive reads that
cross a producer boundary (a promoted pool over >= 2 cores feeding a layer over >= 2
cores) take the wrong replica. The behavioral check is
`hwsim/test_promoted_pool_verilator.py`; this structural check runs in the default
suite: one `owns_q` flip-flop per (reader, producer) replica, priced by the cost model.
"""

from __future__ import annotations

from nircast.targets.verilog.emit import render_modules
from nircast.targets.verilog.lower import lower as v_lower
from nircast.targets.verilog.resources import estimate_resources
from tests.test_verilog_lower import _config, _pool_matrix_lif_graph


def _pool_selects(top) -> list[str]:
    return [
        r.name for r in top.regs
        if r.name.endswith("_owns_q") and "_pool0_" in r.name
    ]


def _top(cores: int):
    graph = _pool_matrix_lif_graph(average=True, weight_seed=0, lif2_threshold=0.05)
    plan = v_lower(graph, _config(), arch="cores", cores=cores)
    return plan, render_modules(plan)["net_top"]


def test_every_banked_replica_has_a_registered_select():
    _, top = _top(5)  # pool over 2 chunks, the consumer over 2 cores: 2 x 2 replicas
    regs = _pool_selects(top)
    assert len(regs) == 4, regs
    assert len(set(regs)) == 4  # one per (reader, producer), none shared


def test_a_single_reader_still_registers_its_selects_and_the_cost_model_agrees():
    plan, top = _top(4)  # pool over 2 chunks, the consumer on 1 core
    regs = _pool_selects(top)
    assert len(regs) == 2, regs
    assert estimate_resources(plan).register_bits > 0
