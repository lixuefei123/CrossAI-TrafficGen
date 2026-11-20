"""T01–T14 acceptance cases plus negative/range/export integration checks."""

from dataclasses import replace
from decimal import Decimal
import json
from pathlib import Path
import subprocess
import sys

import pytest

from crossai_trafficgen.kv_blocks import DomainPrefixCache, make_blocks
from crossai_trafficgen.migration import MigrationTaskBuilder, TransactionBuilder
from crossai_trafficgen.migration_replay import MigrationConfig, generate_migrations, write_migration_bundle
from crossai_trafficgen.mooncake import KVModel, MooncakeRequest, read_config
from crossai_trafficgen.kv_cache import CacheConfig
from crossai_trafficgen.ns3_export import read_bundle, read_ns3_traffic, transaction_record, validate_migrations
from crossai_trafficgen.wr_slicer import slice_transaction, validate_wr_coverage

ROOT = Path(__file__).resolve().parents[1]
MODEL = KVModel("tiny", 1, 1, 1, 1)  # 2 bytes/token; full block = 1024 bytes


def blocks(request_id="r", tokens=2560, hashes=(1, 2, 3, 4, 5)):
    return make_blocks(MooncakeRequest(1, Decimal(0), tokens, 0, hashes), MODEL, request_id)


def warm(cache, *, tokens=1024, hashes=(1, 2), name="warm"):
    lookup = cache.lookup(name, "a", blocks(name, tokens, hashes))
    cache.admit_completed(lookup)
    cache.release(lookup)


def task_for(lookup, builder=None):
    return (builder or MigrationTaskBuilder()).build(lookup.request_id, lookup.source_domain,
                                                     lookup.destination_domain, lookup.miss_blocks, lookup=lookup)


def tx_for(task, *, builder=None, size=1536, max_sge=16):
    tx = (builder or TransactionBuilder()).build(task, src=0, dst=2, qp_id="q", release_time_ns=0)
    slice_transaction(tx, max_wr_bytes=size, max_sge=max_sge)
    return tx


def test_T01_all_hit_no_migration_task():
    cache = DomainPrefixCache("b", 10000)
    warm(cache, tokens=2560, hashes=(1,2,3,4,5))
    lookup = cache.lookup("r", "a", blocks())
    assert lookup.reusable_prefix_tokens == 2560 and not lookup.miss_blocks
    assert task_for(lookup) is None


def test_T02_all_miss_entire_payload():
    lookup = DomainPrefixCache("b", 10000).lookup("r", "a", blocks())
    task = task_for(lookup)
    assert task.total_migration_bytes == 5120
    assert task.miss_blocks == lookup.blocks


def test_T03_two_hit_three_miss():
    cache = DomainPrefixCache("b", 10000)
    warm(cache)
    lookup = cache.lookup("r", "a", blocks())
    task = task_for(lookup)
    assert [b.block_index for b in task.miss_blocks] == [2,3,4]
    assert lookup.reusable_prefix_tokens == 1024
    assert task.total_migration_bytes == 3072


def test_T04_many_miss_blocks_one_task():
    lookup = DomainPrefixCache("b", 0).lookup("r", "a", blocks())
    builder = MigrationTaskBuilder()
    task = task_for(lookup, builder)
    assert len(task.miss_blocks) == 5
    assert task_for(lookup, builder) is task


def test_T05_requests_cannot_merge():
    cache = DomainPrefixCache("b", 0)
    builder = MigrationTaskBuilder()
    tasks = [task_for(cache.lookup(name, "a", blocks(name)), builder) for name in ("r1", "r2")]
    assert tasks[0].migration_task_id != tasks[1].migration_task_id
    assert {t.request_id for t in tasks} == {"r1","r2"}


def test_T06_same_request_different_domains_cannot_merge():
    builder = MigrationTaskBuilder()
    tasks = [task_for(DomainPrefixCache(domain, 0).lookup("r", "a", blocks()), builder) for domain in ("b", "c")]
    assert tasks[0].migration_task_id != tasks[1].migration_task_id
    assert {t.destination_domain for t in tasks} == {"b","c"}


def test_T07_task_transaction_bijection():
    lookup = DomainPrefixCache("b", 0).lookup("r", "a", blocks())
    task = task_for(lookup)
    builder = TransactionBuilder()
    tx = tx_for(task, builder=builder)
    assert builder.build(task, src=0, dst=2, qp_id="q", release_time_ns=0) is tx
    assert len(validate_migrations([task], [tx], [lookup])) == 1
    with pytest.raises(ValueError, match="one task"):
        validate_migrations([task], [tx, tx], [lookup])
    with pytest.raises(ValueError, match="missing"):
        validate_migrations([task], [], [lookup])


def test_T08_multiple_wrs_preserve_one_transaction():
    task = task_for(DomainPrefixCache("b", 0).lookup("r", "a", blocks()))
    tx = tx_for(task)
    assert len(tx.wr_list) == 4
    assert {wr.transaction_id for wr in tx.wr_list} == {tx.transaction_id}
    assert sum(w.unique_payload_bytes for w in tx.wr_list) == tx.total_bytes == task.total_migration_bytes


def test_T09_cross_block_sges():
    task = task_for(DomainPrefixCache("b", 0).lookup("r", "a", blocks(tokens=1024)))
    tx = tx_for(task)
    first, second = tx.wr_list
    assert [(s.block_id, s.block_byte_offset, s.length_bytes) for s in first.sges] == [
        (task.miss_blocks[0].block_id, 0, 1024), (task.miss_blocks[1].block_id, 0, 512)]
    assert [(s.block_byte_offset, s.length_bytes) for s in second.sges] == [(512,512)]
    assert first.sges[1].block_token_start == 512 and first.sges[1].block_token_end == 1024
    validate_wr_coverage(tx)


def test_T10_wr_completion_decrements_unique_bytes_only():
    task = task_for(DomainPrefixCache("b", 0).lookup("r", "a", blocks()))
    tx = tx_for(task)
    wr = tx.wr_list[0]
    assert tx.remaining_bytes == 5120
    assert tx.complete_wr(wr.wr_id) == 1536
    assert tx.remaining_bytes == 3584
    assert tx.complete_wr(wr.wr_id) == 0  # duplicate/retransmitted completion
    assert tx.remaining_bytes == 3584
    validate_wr_coverage(tx)


def test_T11_all_wrs_complete_zero_remaining():
    tx = tx_for(task_for(DomainPrefixCache("b", 0).lookup("r", "a", blocks())))
    for wr in reversed(tx.wr_list):
        tx.complete_wr(wr.wr_id)
    assert tx.remaining_bytes == 0
    validate_wr_coverage(tx)


def test_T12_all_hit_no_empty_transaction():
    cache = DomainPrefixCache("b", 10000)
    warm(cache)
    lookup = cache.lookup("r", "a", blocks(tokens=1024))
    assert task_for(lookup) is None
    assert validate_migrations([], [], [lookup]) == []
    with pytest.raises(ValueError):
        TransactionBuilder().build(None, src=0, dst=2, qp_id="q", release_time_ns=0)


def test_T13_seen_hash_not_target_residency():
    resident, empty = DomainPrefixCache("b", 10000), DomainPrefixCache("c", 10000)
    warm(resident)
    lookup = empty.lookup("r", "a", blocks(tokens=1024))
    assert not lookup.hit_blocks and len(task_for(lookup).miss_blocks) == 2


def test_T14_eviction_then_reappearance_is_miss():
    cache = DomainPrefixCache("b", 1024)
    warm(cache, tokens=512, hashes=(1,))
    warm(cache, tokens=512, hashes=(99,), name="other")
    lookup = cache.lookup("r", "a", blocks(tokens=512))
    assert cache.evictions == 1
    assert task_for(lookup).total_migration_bytes == 1024


def test_resident_blocks_after_gap_are_not_transferred():
    cache = DomainPrefixCache("b", 3072)
    warm(cache, tokens=1536, hashes=(1,2,3))
    warm(cache, tokens=512, hashes=(99,), name="evict-first")
    lookup = cache.lookup("r", "a", blocks(tokens=1536))
    assert lookup.reusable_prefix_tokens == 0
    assert [b.block_index for b in lookup.hit_blocks] == [1,2]
    assert [b.block_index for b in task_for(lookup).miss_blocks] == [0]


def test_partial_tail_and_unhashed_blocks_not_dropped():
    cache = DomainPrefixCache("b", 10000)
    warm(cache)
    lookup = cache.lookup("r", "a", blocks(tokens=1027, hashes=(1,2,3)))
    task = task_for(lookup)
    assert len(task.miss_blocks) == 1
    assert (task.miss_blocks[0].token_start, task.miss_blocks[0].token_end) == (1024,1027)
    assert task.total_migration_bytes == 6 and task.miss_blocks[0].cache_key is None
    assert task_for(DomainPrefixCache("c", 0).lookup("x", "a", blocks("x", 513, ()))).total_migration_bytes == 1026
    with pytest.raises(ValueError, match="uint64"):
        blocks(tokens=1 << 64, hashes=())


def test_no_early_hit_and_pinned_capacity():
    cache = DomainPrefixCache("b", 1024)
    a = cache.lookup("a1", "a", blocks("a1",512))
    b = cache.lookup("a2", "a", blocks("a2",512))
    assert len(a.miss_blocks) == len(b.miss_blocks) == 1
    cache.admit_completed(a)
    other = cache.lookup("other", "a", blocks("other",512,(99,)))
    cache.admit_completed(other)
    assert cache.admission_failures == 1 and cache.evictions == 0
    assert cache.used_bytes == 1024
    cache.release(a)
    cache.release(b)
    cache.release(other)


def test_task_builder_rejects_hit_inclusion_and_miss_omission():
    cache = DomainPrefixCache("b", 10000)
    warm(cache)
    lookup = cache.lookup("r", "a", blocks())
    for wrong in (lookup.blocks, lookup.miss_blocks[:-1]):
        with pytest.raises(ValueError, match="exactly lookup misses"):
            MigrationTaskBuilder().build("r","a","b", wrong, lookup=lookup)


def test_overlap_partial_callbacks_credit_union():
    tx = tx_for(task_for(DomainPrefixCache("b",0).lookup("r","a",blocks(tokens=512))))
    wr = tx.wr_list[0]
    assert tx.complete_wr(wr.wr_id, offset=0,length=200) == 200
    assert tx.complete_wr(wr.wr_id, offset=100,length=300) == 200
    assert tx.complete_wr(wr.wr_id, offset=100,length=300) == 0
    assert tx.remaining_bytes == 624
    assert tx.complete_wr(wr.wr_id) == 624
    assert tx.remaining_bytes == 0
    validate_wr_coverage(tx)
    with pytest.raises(ValueError): tx.complete_wr(wr.wr_id,offset=1024,length=1)


@pytest.mark.parametrize("wr_bytes,max_sge", [(1,1),(7,2),(511,16),(1536,1),(1536,16),(10000,2)])
def test_slicing_preserves_every_block_range(wr_bytes,max_sge):
    task = task_for(DomainPrefixCache("b",0).lookup("r","a",blocks(tokens=1027)))
    tx = tx_for(task, size=wr_bytes, max_sge=max_sge)
    assert all(w.unique_payload_bytes <= wr_bytes and len(w.sges) <= max_sge for w in tx.wr_list)
    covered = {b.block_id: [] for b in task.miss_blocks}
    for wr in tx.wr_list:
        for sge in wr.sges:
            covered[sge.block_id].append((sge.block_byte_offset, sge.block_byte_offset+sge.length_bytes))
    for block in task.miss_blocks:
        intervals = sorted(covered[block.block_id])
        assert intervals[0][0] == 0 and intervals[-1][1] == block.size_bytes
        assert all(a[1] == b[0] for a,b in zip(intervals, intervals[1:]))


def replay_configs(fanout=()):
    config = replace(read_config(ROOT/"configs/mooncake.llama31-8b.example.json"),model=MODEL,
                     prefill_nodes=(0,), decode_nodes=(2,3), prefill_fixed_ns=0,prefill_ns_per_token=0)
    timing = CacheConfig(0,0,1000,8_000_000_000,0,1000)
    migration = MigrationConfig({"0":"a"},{"2":"b","3":"c"},{"b":10000,"c":10000},1536,16,fanout)
    return config,timing,migration


def test_replay_fanout_and_export_round_trip(tmp_path):
    config,timing,migration = replay_configs((2,3))
    result = generate_migrations(ROOT/"tests/fixtures/mooncake.reuse.synthetic.jsonl",config,timing,migration)
    output = tmp_path/"bundle"
    write_migration_bundle(output,result)
    tasks, txs, lookups = read_bundle(output)
    assert len(tasks) == len(txs) == 8
    assert len({t.migration_task_id for t in tasks}) == 8
    assert len({t.transaction_id for t in txs}) == 8
    assert result[5]["summary"]["full_kv_bytes_across_routes"] == 4609 * 2 * 2
    assert result[5]["summary"]["partial_tail_migration_bytes"] == 4
    assert all(tx.remaining_bytes == tx.total_bytes for tx in txs)
    assert (output/"ns3_traffic.jsonl").read_bytes() == (output/"transactions.jsonl").read_bytes()
    assert len(read_ns3_traffic(output/"ns3_traffic.jsonl")) == 8
    for task, tx in zip(tasks, txs):
        assert task.total_migration_bytes == sum(w.unique_payload_bytes for w in tx.wr_list)
    with pytest.raises(FileExistsError): write_migration_bundle(output,result)
    for tx in txs:
        for wr in reversed(tx.wr_list):
            assert tx.complete_wr(wr.wr_id) == wr.unique_payload_bytes
            assert tx.complete_wr(wr.wr_id) == 0
        assert tx.remaining_bytes == 0
    validate_migrations(tasks, txs, lookups)


def test_sge_across_noncontiguous_missing_blocks_skips_resident_block():
    cache = DomainPrefixCache("b", 2048)
    warm(cache, tokens=1024)
    warm(cache, tokens=512, hashes=(99,), name="evict-first")
    # Cache retains contextual block 1 after block 0 was evicted.
    lookup = cache.lookup("r","a",blocks(tokens=1536))
    task = task_for(lookup)
    assert [b.block_index for b in task.miss_blocks] == [0,2]
    tx = tx_for(task, size=2048)
    assert len(tx.wr_list) == 1
    assert [s.block_id for s in tx.wr_list[0].sges] == [b.block_id for b in task.miss_blocks]


def test_cross_request_and_duplicate_domain_tasks_rejected():
    cache = DomainPrefixCache("b",0)
    a = task_for(cache.lookup("a1","a",blocks("a1")))
    b = task_for(cache.lookup("a2","a",blocks("a2")))
    with pytest.raises(ValueError, match="one request"):
        replace(a, miss_blocks=b.miss_blocks)
    with pytest.raises(ValueError, match="duplicate migration"):
        validate_migrations([a,a],[tx_for(a)])


def test_partial_export_state_rejected():
    lookup = DomainPrefixCache("b",0).lookup("r","a",blocks(tokens=512))
    task = task_for(lookup)
    tx = tx_for(task)
    tx.complete_wr(tx.wr_list[0].wr_id,offset=0,length=1)
    with pytest.raises(ValueError, match="uncompleted"):
        validate_migrations([task],[tx],[lookup],initial=True)


def test_checked_in_v2_example_validates():
    tasks, txs, lookups = read_bundle(ROOT/"examples/migration-v2")
    assert len(tasks) == len(txs) == 4
    assert sum(len(tx.wr_list) for tx in txs) == 8
    assert len(lookups) == 4


@pytest.mark.parametrize("mutation", ["overlap", "hole", "hit", "sum", "missing_wr"])
def test_corrupt_sges_rejected(mutation):
    tx = tx_for(task_for(DomainPrefixCache("b",0).lookup("r","a",blocks(tokens=1024))))
    wr = tx.wr_list[0]
    sges = list(wr.sges)
    if mutation == "overlap": sges[1] = replace(sges[1],block_byte_offset=1)
    elif mutation == "hole": sges[0] = replace(sges[0],length_bytes=1023)
    elif mutation == "hit": sges[0] = replace(sges[0],block_id="not-a-miss")
    elif mutation == "sum": wr = replace(wr, unique_payload_bytes=wr.unique_payload_bytes+1)
    else:
        tx.wr_list = tx.wr_list[:-1]
        with pytest.raises(ValueError): validate_wr_coverage(tx)
        return
    tx.wr_list = (replace(wr,sges=tuple(sges)),) + tx.wr_list[1:]
    with pytest.raises(ValueError): validate_wr_coverage(tx)


def test_cli_initial_export_and_all_hit_suppression(tmp_path):
    trace = tmp_path/"trace.jsonl"
    request = {"timestamp":0,"input_length":512,"output_length":0,"hash_ids":[1]}
    trace.write_text(json.dumps(request)+"\n"+json.dumps({**request,"timestamp":1000})+"\n")
    config = tmp_path/"config.json"
    config.write_text(json.dumps({**json.loads((ROOT/"configs/mooncake.llama31-8b.example.json").read_text()),
                                  "prefill_nodes":[0],"decode_nodes":[2]}))
    output = tmp_path/"output"
    base = [sys.executable,"-m","crossai_trafficgen"]
    args = ["mooncake-migrate","--trace",str(trace),"--config",str(config),"--cache-config",str(ROOT/"configs/cache.reference.example.json"),
            "--migration-config",str(ROOT/"configs/migration.example.json"),"--output-dir",str(output)]
    result = subprocess.run(base+args,check=True,capture_output=True,text=True)
    summary = json.loads(result.stdout)
    assert summary["requests"] == 2 and summary["migration_tasks"] == summary["logical_transactions"] == 1
    assert summary["all_hit_routes"] == 1
    subprocess.run(base+["validate-migrations","--bundle-dir",str(output)],check=True,capture_output=True)
    exported = json.loads((output/"ns3_traffic.jsonl").read_text().splitlines()[0])
    assert exported["schema_version"] == 2 and exported["remaining_bytes"] == exported["total_bytes"]
    assert exported["wr_list"][0]["sges"][0]["block_token_end"] == 512
    again = subprocess.run(base+args,capture_output=True)
    assert again.returncode == 2


def test_example_regenerates_deterministically(tmp_path):
    from crossai_trafficgen.migration_replay import read_migration_config
    from crossai_trafficgen.kv_cache import read_cache_config
    result = generate_migrations(ROOT/"tests/fixtures/mooncake.reuse.synthetic.jsonl",
                                 read_config(ROOT/"configs/mooncake.llama31-8b.example.json"),
                                 read_cache_config(ROOT/"configs/cache.reference.example.json"),
                                 read_migration_config(ROOT/"configs/migration.example.json"))
    output = tmp_path/"regenerated"
    write_migration_bundle(output,result)
    for original in (ROOT/"examples/migration-v2").glob("*"):
        if original.is_file():
            assert original.read_bytes() == (output/original.name).read_bytes()


def test_bundle_rejects_misreported_manifest(tmp_path):
    config,timing,migration = replay_configs()
    output = tmp_path/"bundle"
    write_migration_bundle(output, generate_migrations(ROOT/"tests/fixtures/mooncake.reuse.synthetic.jsonl",config,timing,migration))
    path = output/"manifest.json"
    manifest = json.loads(path.read_text())
    manifest["summary"]["migration_tasks"] += 1
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="manifest totals"):
        read_bundle(output)
    manifest["summary"]["migration_tasks"] -= 1
    manifest["migration_config"]["max_wr_bytes"] = 1
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="WR/SGE limits"):
        read_bundle(output)


def test_invalid_domain_fanout_and_missing_mapping():
    config,timing,migration = replay_configs()
    with pytest.raises(ValueError, match="at most one"):
        replace(migration,fanout_destination_nodes=(2,2))
    with pytest.raises(ValueError, match="missing source"):
        generate_migrations(ROOT/"tests/fixtures/mooncake.reuse.synthetic.jsonl",config,timing,
                            replace(migration,source_domains={"1":"a"}))


def test_wr_sizing_cannot_change_tasks_transactions_or_cache_decisions():
    config,timing,migration = replay_configs()
    trace = ROOT/"tests/fixtures/mooncake.reuse.synthetic.jsonl"
    small = generate_migrations(trace,config,timing,replace(migration,max_wr_bytes=700,max_sge=1))
    large = generate_migrations(trace,config,timing,replace(migration,max_wr_bytes=4096,max_sge=16))
    assert small[0] == large[0]  # identical tasks, full miss-block descriptors and IDs
    assert small[2] == large[2]  # identical destination lookup decisions
    assert small[4] == large[4]  # identical route/cache completion timing
    assert [(tx.transaction_id,tx.migration_task_id,tx.total_bytes) for tx in small[1]] == [
        (tx.transaction_id,tx.migration_task_id,tx.total_bytes) for tx in large[1]]
    assert sum(len(tx.wr_list) for tx in small[1]) > sum(len(tx.wr_list) for tx in large[1])


def test_grouped_wr_accounting_at_dag_submission_boundary():
    from crossai_trafficgen.flow_dag import FlowDAG, FlowState
    from crossai_trafficgen.transactions import Transaction

    cache = DomainPrefixCache("b", 0)
    groups = {
        tx.transaction_id: tx
        for tx in (tx_for(task_for(cache.lookup(name, "a", blocks(name))), size=256)
                   for name in ("first", "second", "dependent"))
    }
    first, second, dependent = groups
    dag = FlowDAG(Transaction(key, tx.src, tx.dst, tx.qp_id, tx.total_bytes, 0,
                              dependencies=(first,) if key == dependent else ())
                  for key, tx in groups.items())
    admitted = []

    def enqueue(group):
        admitted.append(group)
        return True

    for key in dag.ready(0):
        dag.submit(key, 0, enqueue)
    assert [group.transaction_id for group in admitted] == [first, second]
    assert all(group.qp_id == "q" for group in admitted)
    # Model the consumer's logical FIFO view at the boundary.
    assert len(admitted[1:]) == 1
    head = groups[admitted[0].transaction_id]
    assert len(head.wr_list) > 1
    assert {wr.transaction_id for wr in head.wr_list} == {first}
    wr = head.wr_list[0]
    head.complete_wr(wr.wr_id)
    assert head.remaining_bytes == head.total_bytes - wr.unique_payload_bytes
    assert head.complete_wr(wr.wr_id) == 0
    assert dag.state(dependent) == FlowState.WAITING
    for wr in head.wr_list[1:]:
        head.complete_wr(wr.wr_id)
    assert head.remaining_bytes == 0
    assert dag.receiver_completed(first, unique_received_bytes=head.total_bytes) == (dependent,)
    assert dag.state(second) == FlowState.IN_FLIGHT
