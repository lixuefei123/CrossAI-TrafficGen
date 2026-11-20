from dataclasses import asdict
import os
from pathlib import Path
import subprocess

import pytest

from crossai_trafficgen.flow_dag import FlowDAG, FlowState
from crossai_trafficgen.simccl import build_allreduce_transactions
from crossai_trafficgen.transactions import Transaction


def tx(name, *parents, release=0):
    return Transaction(name, 0, 1, "q", 32, release, dependencies=parents)


def enqueue(_):
    return True


def complete(dag, name):
    return dag.receiver_completed(name, unique_received_bytes=32)


def test_chain_unblocks_only_on_receiver_completion():
    dag = FlowDAG([tx("c", "b"), tx("b", "a"), tx("a")])
    assert dag.ready(0) == ("a",)
    assert dag.children("a") == ("b",)
    assert dag.state("b") == FlowState.WAITING
    for parent, child in (("a", "b"), ("b", "c")):
        assert dag.submit(parent, 0, enqueue)
        assert dag.state(parent) == FlowState.IN_FLIGHT
        assert dag.ready(0) == ()
        assert complete(dag, parent) == (child,)
        assert dag.state(parent) == FlowState.COMPLETED
        assert dag.state(child) == FlowState.READY


def test_fan_in_waits_for_all_parents():
    dag = FlowDAG([tx("a"), tx("b"), tx("c", "a", "b")])
    assert dag.ready(0) == ("a", "b")
    dag.submit("a", 0, enqueue)
    dag.submit("b", 0, enqueue)
    assert complete(dag, "a") == ()
    assert dag.state("c") == FlowState.WAITING
    assert complete(dag, "b") == ("c",)


def test_fan_out_releases_all_children():
    dag = FlowDAG([tx("a"), tx("b", "a"), tx("c", "a")])
    dag.submit("a", 0, enqueue)
    assert complete(dag, "a") == ("b", "c")
    assert dag.ready(0) == ("b", "c")


def test_official_standalone_ring_rounds_and_submission(tmp_path):
    binary = os.environ.get("SIMCCL_STANDALONE")
    if not binary:
        pytest.skip("set SIMCCL_STANDALONE to the built official binary")
    subprocess.run(
        [str(Path(binary).resolve()), "--op", "AllReduce", "--size", "1048576",
         "--nRanks", "8", "--nNodes", "1", "--gpus_per_node", "8", "--gpu_type", "H20"],
        cwd=tmp_path, env={"SIMAI_DUMP_DETAILED_FLOWS": "1"}, check=True, capture_output=True,
    )
    csv = tmp_path / "ncclFlowModel_detailed_flows.csv"
    items = build_allreduce_transactions(csv, "ring-a")
    assert len(items) == 896
    assert len({item.qp_id for item in items}) == 64
    assert {item.metadata["chunk_count"] for item in items} == {14}
    assert {item.metadata["channel_id"] for item in items} == set(range(8))
    by_id = {item.transaction_id: item for item in items}
    for item in items:
        meta = item.metadata
        step = meta["ring_round"]
        assert step == meta["chunk_id"]
        assert item.size_bytes == 16384
        assert len(item.dependencies) == (step != 0)
        for parent_id in item.dependencies:
            parent = by_id[parent_id]
            assert parent.dst == item.src
            assert parent.metadata["channel_id"] == meta["channel_id"]
            assert parent.metadata["ring_round"] == step - 1
    dag = FlowDAG(items)
    assert len(dag.ready(0)) == 64
    root = dag.ready(0)[0]
    child, = dag.children(root)
    with pytest.raises(ValueError, match="not ready"):
        dag.submit(child, 0, enqueue)
    dag.submit(root, 0, enqueue)
    assert dag.state(child) == FlowState.WAITING
    assert dag.receiver_completed(root, unique_received_bytes=by_id[root].size_bytes) == (child,)
    assert dag.submit(child, 0, enqueue)
    dag = FlowDAG(items)
    completed = set()
    while ready := dag.ready(0):
        for key in ready:
            assert set(by_id[key].dependencies) <= completed
            assert dag.submit(key, 0, enqueue)
        for key in ready:
            dag.receiver_completed(key, unique_received_bytes=by_id[key].size_bytes)
            completed.add(key)
    assert completed == set(by_id)

    repeated = build_allreduce_transactions(csv, "ring-b")
    assert not set(by_id) & {item.transaction_id for item in repeated}
    assert [item.qp_id for item in items] == [item.qp_id for item in repeated]


def test_qp_submission_carries_no_graph_or_priority_fields():
    def observe(items):
        dag = FlowDAG(items)
        received = []
        def capture(group):
            received.append(asdict(group))
            return True

        assert dag.submit("head", 0, capture)
        return received
    empty_edges = observe([tx("head"), tx("later")])
    extra_edges = observe([tx("head"), tx("later", "head"), tx("tail", "later")])
    assert empty_edges == extra_edges == [
        {"transaction_id": "head", "qp_id": "q", "src": 0, "dst": 1, "size_bytes": 32},
    ]


@pytest.mark.parametrize("items, message", [
    ([tx("a", "b"), tx("b", "a")], "cycle"),
    ([tx("a", "missing")], "unknown dependency"),
    ([tx("a"), tx("a")], "duplicate transaction"),
])
def test_rejects_invalid_graph(items, message):
    with pytest.raises(ValueError, match=message):
        FlowDAG(items)


def test_duplicate_dependency_is_rejected():
    with pytest.raises(ValueError, match="duplicate dependency"):
        tx("b", "a", "a")


def test_premature_completion_duplicate_submission_and_retry():
    dag = FlowDAG([tx("a", release=12), tx("b", "a")])
    assert not dag.ready(11)
    with pytest.raises(ValueError, match="not ready"):
        dag.submit("a", 11, enqueue)
    with pytest.raises(ValueError, match="in-flight"):
        complete(dag, "a")
    assert not dag.submit("a", 12, lambda _: False)
    assert dag.ready(12) == ("a",)
    assert dag.submit("a", 12, enqueue)
    with pytest.raises(ValueError, match="not ready"):
        dag.submit("a", 12, enqueue)
    with pytest.raises(ValueError, match="full unique payload"):
        dag.receiver_completed("a", unique_received_bytes=31)
    assert dag.state("b") == FlowState.WAITING
    assert complete(dag, "a") == ("b",)
    with pytest.raises(ValueError, match="in-flight"):
        complete(dag, "a")


def test_enqueue_cannot_recursively_submit_and_can_retry():
    dag = FlowDAG([tx("a")])
    with pytest.raises(ValueError, match="reenter"):
        dag.submit("a", 0, lambda _: dag.submit("a", 0, enqueue))
    assert dag.state("a") == FlowState.READY
    assert dag.submit("a", 0, enqueue)


def test_tree_csv_preserves_multiple_parent_edges_and_rank_mapping(tmp_path):
    # Minimal Tree wire-format fixture for the importer. Standalone's default
    # single-op selector exercises Ring in the independent binary test above.
    path = tmp_path / "tree.csv"
    path.write_text(
        "collective,op,data_size,algorithm,protocol,channel_id,flow_id,src,dest,"
        "flow_size,chunk_id,chunk_count,conn_type,parent_flow_ids,prev_flow_ids\n"
        "TP_0_0_0_3_32,3,32,0,0,1,7,1,0,16,0,1,TREE_INIT,,0\n"
        "TP_0_0_0_3_32,3,32,0,0,1,8,2,0,16,0,1,TREE_INIT,,0\n"
        "TP_0_0_0_3_32,3,32,0,0,1,9,0,1,16,0,1,TREE_INIT,7;8,1;2\n",
        encoding="utf-8",
    )
    left, right, child = build_allreduce_transactions(path, "tree", rank_map={0: 9, 1: 10, 2: 11})
    assert child.dependencies == (left.transaction_id, right.transaction_id)
    assert (child.src, child.dst, child.metadata["dst_rank"]) == (9, 10, 1)
    assert child.metadata["prev_ranks"] == [1, 2]
    assert "ring_round" not in child.metadata
