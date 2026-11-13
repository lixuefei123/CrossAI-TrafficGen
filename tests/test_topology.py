from collections import Counter
from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path
import subprocess
import sys

import pytest

from crossai_trafficgen.kv_cache import read_cache_config
from crossai_trafficgen.migration_replay import generate_migrations, read_migration_config, write_migration_bundle
from crossai_trafficgen.mooncake import KVModel, read_config
from crossai_trafficgen.qp_pool import PersistentQPPools
from crossai_trafficgen.topology import (build_topology, read_topology_config, topology_config_from_dict,
                                        topology_from_record, validate_topology, validate_topology_bundle,
                                        validate_topology_traffic)

ROOT = Path(__file__).resolve().parents[1]
TOPOLOGY = ROOT / "configs/topology.dual-dc-128.json"
MIGRATION = ROOT / "configs/migration.dual-dc.example.json"
INFERENCE = ROOT / "configs/mooncake.llama31-8b.example.json"
TIMING = ROOT / "configs/cache.reference.example.json"


def setup(count=1, **overrides):
    cfg = replace(read_topology_config(TOPOLOGY), active_prefill_hosts=count, active_decode_hosts=count, **overrides)
    topology = build_topology(cfg)
    inference = topology.bind_inference_config(read_config(INFERENCE))
    # Small actual payload descriptors; no GPU or topology simulation needed.
    inference = replace(inference, model=KVModel("tiny", 1, 1, 1, 1), prefill_ns_per_token=0)
    return topology, inference, read_cache_config(TIMING), read_migration_config(MIGRATION, topology=topology)


def trace(path, count=20, repeated=False):
    path.write_text("".join(json.dumps({"timestamp": index * 1000, "input_length":512,
                                      "output_length":0,"hash_ids":[1 if repeated else index]}) + "\n"
                            for index in range(count)))
    return path


def test_exact_dual_dc_graph_and_every_link():
    topology = build_topology(read_topology_config(TOPOLOGY))
    assert validate_topology(topology) is topology
    assert len(topology.hosts) == 256 and len(topology.tors) == len(topology.spines) == 16
    ids = [h.host_id for h in topology.hosts] + [t.tor_id for t in topology.tors] + [s.spine_id for s in topology.spines]
    assert len(set(ids)) == 288
    for dc, start in (("DC1", 0), ("DC2", 128)):
        hosts = [h for h in topology.hosts if h.dc_id == dc]
        tors = [t for t in topology.tors if t.dc_id == dc]
        spines = [s for s in topology.spines if s.dc_id == dc]
        assert {h.host_id for h in hosts} == set(range(start,start+128))
        assert len(tors) == len(spines) == 8
        assert set(Counter(h.tor_id for h in hosts).values()) == {16}
        expected_spines = {s.spine_id for s in spines}
        for tor in tors:
            assert len(tor.host_ids) == 16
            assert set(tor.host_ids) == {h.host_id for h in hosts if h.tor_id == tor.tor_id}
            assert set(tor.spine_ids) == expected_spines and len(tor.spine_ids) == 8
        for host in hosts:
            assert set(host.spine_ids) == expected_spines
            assert host.tor_id == tors[(host.host_id-start)//16].tor_id
        for spine in spines:
            assert set(spine.tor_ids) == {t.tor_id for t in tors}
    assert topology.summary()["tor_spine_links"] == 128
    assert set(topology.active_prefill_host_ids).isdisjoint(topology.active_decode_host_ids)


@pytest.mark.parametrize("count", [1,8,16,31,128])
def test_active_counts_and_spread(count):
    topology, _, _, _ = setup(count)
    assert len(topology.active_prefill_host_ids) == len(topology.active_decode_host_ids) == count
    assert all(0 <= h < 128 for h in topology.active_prefill_host_ids)
    assert all(128 <= h < 256 for h in topology.active_decode_host_ids)
    counts = Counter(h//16 for h in topology.active_prefill_host_ids)
    assert max(counts.get(tor,0) for tor in range(8)) - min(counts.get(tor,0) for tor in range(8)) <= 1


@pytest.mark.parametrize("field,value", [("active_prefill_hosts",0),("active_decode_hosts",129),
                                         ("qps_per_pair",9),("qps_per_pair",1),("active_prefill_hosts",True),
                                         ("prefill_host_ids",(128,)),("decode_host_ids",(127,))])
def test_invalid_host_pools_and_qp_count(field,value):
    with pytest.raises(ValueError):
        replace(read_topology_config(TOPOLOGY), **{"active_prefill_hosts":1,"active_decode_hosts":1,field:value})


@pytest.mark.parametrize("field,value", [("host_count",127),("tor_count",7),("spine_count",9),
                                         ("hosts_per_tor",15),("host_start",1),("tor_start",0),("spine_start",256)])
def test_invalid_physical_profile(field,value):
    data = json.loads(TOPOLOGY.read_text())
    data["datacenters"][0][field] = value
    with pytest.raises(ValueError):
        topology_config_from_dict(data)


def test_graph_tampering_rejected():
    topology = build_topology(read_topology_config(TOPOLOGY))
    assert topology_from_record(topology.to_record()) == topology
    record = topology.to_record()
    record["tors"][0]["spine_ids"].pop()
    with pytest.raises(ValueError,match="graph"):
        topology_from_record(record)
    bad_host = replace(topology.hosts[0],dc_id="DC2")
    with pytest.raises(ValueError):
        validate_topology(replace(topology,hosts=(bad_host,)+topology.hosts[1:]))
    with pytest.raises(ValueError):
        validate_topology(replace(topology,hosts=(replace(topology.hosts[0],host_id=0.0),)+topology.hosts[1:]))


def test_lazy_eight_qp_pool_persistence_and_global_uniqueness():
    pools = PersistentQPPools(8)
    assert pools.records() == []
    assignments = [pools.assign(127,255) for _ in range(19)]
    assert assignments[:8] == [f"qp-127-255-{slot}" for slot in range(8)]
    assert assignments[8:16] == assignments[:8]
    assert len(set(assignments)) == 8
    assert len(pools.records()) == 1
    pools.assign(0,128)
    records = pools.records()
    assert len(records) == 2  # not 128*128 candidate pairs
    all_ids = [qp for pool in records for qp in pool["qp_ids"]]
    assert len(all_ids) == len(set(all_ids)) == 16
    assert all(len(pool["qp_ids"]) == 8 for pool in records)


def test_boundary_hosts_and_actual_pair_qp_cycle(tmp_path):
    topology, inference, timing, migration = setup(1,prefill_host_ids=(127,),decode_host_ids=(255,))
    result = generate_migrations(trace(tmp_path/"trace.jsonl"),inference,timing,migration,topology=topology)
    tasks,txs,_,requests,_,manifest,_ = result
    assert len(tasks) == len(txs) == len(requests) == 20
    assert {(tx.src,tx.dst) for tx in txs} == {(127,255)}
    assert len({tx.qp_id for tx in txs}) == 8
    assert len({tx.transaction_id for tx in txs}) == len({t.migration_task_id for t in tasks}) == 20
    assert all(tx.source_domain=="DC1" and tx.destination_domain=="DC2" for tx in txs)
    assert len(manifest["qp_pools"]) == 1 and len(manifest["qp_pools"][0]["qp_ids"]) == 8
    output = tmp_path/"bundle"
    write_migration_bundle(output,result)
    report = validate_topology_bundle(output)
    assert report["actual_directed_pairs"] == 1 and report["allocated_persistent_qps"] == 8


@pytest.mark.parametrize("policy", ["round_robin","uniform_random","prefix_affinity","least_prefill_finish"])
def test_each_placement_policy_respects_dc_and_active_hosts(tmp_path,policy):
    topology,inference,timing,migration = setup(16)
    inference = replace(inference,placement_policy=policy,placement_seed=17)
    tasks,txs,_,_,_,manifest,_ = generate_migrations(trace(tmp_path/"trace.jsonl",80),inference,timing,migration,topology=topology)
    validate_topology_traffic(topology,txs,manifest["qp_pools"])
    assert all(tx.src in topology.active_prefill_host_ids and tx.dst in topology.active_decode_host_ids for tx in txs)
    assert {t.request_id for t in tasks} == {f"request-{i:08d}" for i in range(1,81)}


def test_all_hit_routes_do_not_allocate_new_qp_pairs(tmp_path):
    topology,inference,timing,migration = setup(16)
    result = generate_migrations(trace(tmp_path/"trace.jsonl",2,repeated=True),inference,timing,migration,topology=topology)
    assert result[5]["summary"]["all_hit_routes"] == 1
    assert len(result[5]["qp_pools"]) == len(result[1]) == 1
    assert len(result[4]) == 2  # second route has no network transaction or QP pool


def test_reject_wrong_dc_config_and_transaction(tmp_path):
    topology,inference,timing,migration = setup()
    with pytest.raises(ValueError,match="host pools"):
        generate_migrations(tmp_path/"not-read",replace(inference,prefill_nodes=(128,),decode_nodes=(0,)),timing,migration,topology=topology)
    with pytest.raises(ValueError,match="qps_per_pair"):
        generate_migrations(tmp_path/"not-read",replace(inference,qps_per_pair=9),timing,migration,topology=topology)
    with pytest.raises(ValueError,match="enabled DC2"):
        generate_migrations(tmp_path/"not-read",inference,timing,replace(migration,fanout_destination_nodes=(129,)),topology=topology)
    txs = generate_migrations(trace(tmp_path/"trace.jsonl",2),inference,timing,migration,topology=topology)[1]
    pools = PersistentQPPools(8)
    for tx in txs: pools.assign(tx.src,tx.dst)
    with pytest.raises(ValueError,match="DC1"):
        validate_topology_traffic(topology,[replace(txs[0],src=1)],pools.records())
    with pytest.raises(ValueError,match="QP"):
        validate_topology_traffic(topology,[replace(txs[0],qp_id="qp-1-128-0")],pools.records())


def test_extra_ninth_or_unused_qp_pool_rejected(tmp_path):
    topology,inference,timing,migration = setup(2)
    result = generate_migrations(trace(tmp_path/"trace.jsonl",2),inference,timing,migration,topology=topology)
    txs,pools = result[1],deepcopy(result[5]["qp_pools"])
    pools[0]["qp_ids"].append("ninth")
    with pytest.raises(ValueError,match="exactly 8"):
        validate_topology_traffic(topology,txs,pools)
    pools = deepcopy(result[5]["qp_pools"])
    pools.append({"src":0,"dst":144,"qp_ids":[f"qp-0-144-{i}" for i in range(8)],"assigned_transactions":1})
    with pytest.raises(ValueError,match="actually communicating"):
        validate_topology_traffic(topology,txs,pools)


def test_cli_topology_count_overrides_and_unchanged_transaction_format(tmp_path):
    output = tmp_path/"dual"
    args = [sys.executable,"-m","crossai_trafficgen","mooncake-migrate", "--trace",str(ROOT/"tests/fixtures/mooncake.reuse.synthetic.jsonl"),
            "--config",str(INFERENCE),"--cache-config",str(TIMING),"--migration-config",str(MIGRATION),"--topology-config",str(TOPOLOGY),
            "--prefill-host-count","4","--decode-host-count","8","--output-dir",str(output)]
    subprocess.run(args,check=True,capture_output=True)
    report = validate_topology_bundle(output)
    assert report["active_prefill_hosts"] == 4 and report["active_decode_hosts"] == 8
    record = json.loads((output/"transactions.jsonl").read_text().splitlines()[0])
    old = json.loads((ROOT/"examples/migration-v2/transactions.jsonl").read_text().splitlines()[0])
    assert set(record) == set(old) and record["schema_version"] == old["schema_version"] == 2
    subprocess.run([sys.executable,"-m","crossai_trafficgen","validate-migrations","--bundle-dir",str(output)],check=True,capture_output=True)
    subprocess.run([sys.executable,"-m","crossai_trafficgen","validate-topology","--config",str(TOPOLOGY)],check=True,capture_output=True)
    # Sidecar mutation must not be ignored by generator-side validation.
    path = output/"qp_pools.json"
    pools = json.loads(path.read_text())
    pools[0]["qp_ids"][0] = "qp-wrong-pair"
    path.write_text(json.dumps(pools))
    with pytest.raises(ValueError,match="sidecars"):
        validate_topology_bundle(output)


def test_domain_mapping_conflict_not_silently_accepted():
    topology,_,_,_ = setup()
    with pytest.raises(ValueError,match="conflicts"):
        read_migration_config(ROOT/"configs/migration.example.json",topology=topology)
