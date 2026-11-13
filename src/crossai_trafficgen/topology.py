"""Generator-side dual-DC host/ToR/spine mapping; no network/adapter code."""

from dataclasses import asdict, dataclass, replace
import json
from pathlib import Path

from .mooncake import _integer
from .transactions import MAX_NODE_ID, _reject_constant, _unique_object

PROFILE = "dual_dc_128_spine_leaf_v1"


@dataclass(frozen=True)
class DataCenterSpec:
    dc_id: str
    host_start: int
    host_count: int
    tor_start: int
    tor_count: int
    spine_start: int
    spine_count: int
    hosts_per_tor: int

    def __post_init__(self):
        if self.dc_id not in ("DC1", "DC2"):
            raise ValueError("DC ID must be DC1 or DC2")
        for name in self.__dataclass_fields__:
            if name != "dc_id":
                _integer(name, getattr(self, name))
        if (self.host_start, self.host_count, self.tor_count, self.spine_count, self.hosts_per_tor) != (
            0 if self.dc_id == "DC1" else 128, 128, 8, 8, 16):
            raise ValueError("profile requires fixed DC host ranges, 128 hosts, 8 ToRs, 8 spines and 16 hosts/ToR")
        if min(self.tor_start, self.spine_start) < 256 or max(self.tor_start + 7, self.spine_start + 7) > MAX_NODE_ID:
            raise ValueError("switch IDs must be uint32 and disjoint from hosts 0..255")


@dataclass(frozen=True)
class TopologyConfig:
    profile: str
    datacenters: tuple[DataCenterSpec, ...]
    active_prefill_hosts: int
    active_decode_hosts: int
    selection_policy: str
    qps_per_pair: int
    prefill_host_ids: tuple[int, ...] | None = None
    decode_host_ids: tuple[int, ...] | None = None

    def __post_init__(self):
        if self.profile != PROFILE:
            raise ValueError("unsupported topology profile")
        if not isinstance(self.datacenters, tuple) or tuple(dc.dc_id for dc in self.datacenters) != ("DC1", "DC2"):
            raise ValueError("profile requires DC1 and DC2 in canonical order")
        used = set(range(256))
        for dc in self.datacenters:
            dc.__post_init__()
            for start, count in ((dc.tor_start, dc.tor_count), (dc.spine_start, dc.spine_count)):
                ids = set(range(start, start + count))
                if used & ids:
                    raise ValueError("host, ToR and spine IDs must be globally disjoint")
                used.update(ids)
        if self.selection_policy not in ("spread_tors", "first_n"):
            raise ValueError("selection_policy must be spread_tors or first_n")
        _integer("qps_per_pair", self.qps_per_pair, 1)
        if self.qps_per_pair != 8:
            raise ValueError("dual-DC profile requires 8 persistent QPs per actual directed pair")
        for role, lower in (("prefill", 0), ("decode", 128)):
            count = getattr(self, f"active_{role}_hosts")
            _integer(f"active_{role}_hosts", count, 1)
            if count > 128:
                raise ValueError("active host counts must be between 1 and 128")
            ids = getattr(self, f"{role}_host_ids")
            if ids is not None:
                if not isinstance(ids, tuple) or len(ids) != count:
                    raise ValueError("explicit host IDs must match the active count")
                for node in ids:
                    _integer(f"{role} host", node)
                    if not lower <= node < lower + 128:
                        raise ValueError(f"{role} host mapped to the wrong DC")
                if len(set(ids)) != len(ids):
                    raise ValueError("active host IDs must be unique")


def topology_config_from_dict(data):
    required = set(TopologyConfig.__dataclass_fields__) - {"prefill_host_ids", "decode_host_ids"}
    if not isinstance(data, dict) or set(data) - set(TopologyConfig.__dataclass_fields__) or required - set(data):
        raise ValueError("missing or unknown topology configuration fields")
    data = dict(data)
    if not isinstance(data["datacenters"], list):
        raise ValueError("datacenters must be an array")
    specs = []
    for dc in data["datacenters"]:
        if not isinstance(dc, dict) or set(dc) != set(DataCenterSpec.__dataclass_fields__):
            raise ValueError("invalid data-center specification fields")
        specs.append(DataCenterSpec(**dc))
    data["datacenters"] = tuple(sorted(specs, key=lambda dc: dc.dc_id))
    for role in ("prefill", "decode"):
        name = f"{role}_host_ids"
        if data.get(name) is not None:
            if not isinstance(data[name], list):
                raise ValueError("explicit host IDs must be arrays or null")
            data[name] = tuple(data[name])
    return TopologyConfig(**data)


def read_topology_config(path):
    data = json.loads(Path(path).read_text(encoding="utf-8"), parse_constant=_reject_constant, object_pairs_hook=_unique_object)
    return topology_config_from_dict(data)


@dataclass(frozen=True)
class HostMapping:
    dc_id: str
    host_id: int
    tor_id: int
    spine_ids: tuple[int, ...]  # reachable through ToR, not direct host links


@dataclass(frozen=True)
class ToRMapping:
    dc_id: str
    tor_id: int
    host_ids: tuple[int, ...]
    spine_ids: tuple[int, ...]


@dataclass(frozen=True)
class SpineMapping:
    dc_id: str
    spine_id: int
    tor_ids: tuple[int, ...]


@dataclass(frozen=True)
class DualDCTopology:
    config: TopologyConfig
    hosts: tuple[HostMapping, ...]
    tors: tuple[ToRMapping, ...]
    spines: tuple[SpineMapping, ...]
    active_prefill_host_ids: tuple[int, ...]
    active_decode_host_ids: tuple[int, ...]

    def domain_maps(self):
        return ({str(h.host_id): h.dc_id for h in self.hosts if h.dc_id == "DC1"},
                {str(h.host_id): h.dc_id for h in self.hosts if h.dc_id == "DC2"})

    def bind_inference_config(self, config):
        """Explicit --topology-config owns endpoints/QPs; keep model/timing/policy."""
        return replace(config, prefill_nodes=self.active_prefill_host_ids,
                       decode_nodes=self.active_decode_host_ids, qps_per_pair=8)

    def validate_generator_config(self, config, migration_config):
        validate_topology(self)
        if config.prefill_nodes != self.active_prefill_host_ids or config.decode_nodes != self.active_decode_host_ids:
            raise ValueError("inference host pools disagree with active DC1/DC2 topology pools")
        if config.qps_per_pair != 8:
            raise ValueError("topology requires qps_per_pair=8")
        expected_src, expected_dst = self.domain_maps()
        for actual, expected in ((migration_config.source_domains, expected_src), (migration_config.destination_domains, expected_dst)):
            if any(expected.get(node) != domain for node, domain in actual.items()):
                raise ValueError("migration domain maps disagree with host DC assignment")
        if any(node not in config.decode_nodes for node in migration_config.fanout_destination_nodes):
            raise ValueError("fanout destination must be an enabled DC2 host")

    def summary(self):
        return {"profile": self.config.profile, "datacenters": 2, "hosts": len(self.hosts),
                "tors": len(self.tors), "spines": len(self.spines),
                "host_tor_links": len(self.hosts), "tor_spine_links": sum(len(t.spine_ids) for t in self.tors),
                "active_prefill_hosts": len(self.active_prefill_host_ids),
                "active_decode_hosts": len(self.active_decode_host_ids), "qps_per_actual_pair": 8}

    def to_record(self):
        # JSON-compatible arrays also make exact sidecar comparison unambiguous.
        return json.loads(json.dumps({"schema_version": 1, "config": asdict(self.config),
                                     "hosts": [asdict(h) for h in self.hosts],
                                     "tors": [asdict(t) for t in self.tors],
                                     "spines": [asdict(s) for s in self.spines],
                                     "active_prefill_host_ids": self.active_prefill_host_ids,
                                     "active_decode_host_ids": self.active_decode_host_ids,
                                     "summary": self.summary(),
                                     "spine_ids_meaning": "reachable_via_attached_tor",
                                     "inter_dc_links": "configured_externally_in_existing_adapter"}, sort_keys=True))


def build_topology(config):
    config.__post_init__()
    hosts, tors, spines = [], [], []
    for dc in config.datacenters:
        spine_ids = tuple(range(dc.spine_start, dc.spine_start + 8))
        tor_ids = tuple(range(dc.tor_start, dc.tor_start + 8))
        for index, tor_id in enumerate(tor_ids):
            host_ids = tuple(range(dc.host_start + index * 16, dc.host_start + (index + 1) * 16))
            tors.append(ToRMapping(dc.dc_id, tor_id, host_ids, spine_ids))
            hosts.extend(HostMapping(dc.dc_id, host_id, tor_id, spine_ids) for host_id in host_ids)
        spines.extend(SpineMapping(dc.dc_id, spine_id, tor_ids) for spine_id in spine_ids)
    def selected(role, start):
        explicit = getattr(config, f"{role}_host_ids")
        count = getattr(config, f"active_{role}_hosts")
        if explicit is not None:
            return explicit
        if config.selection_policy == "first_n":
            return tuple(range(start, start + count))
        return tuple(start + tor * 16 + offset for offset in range(16) for tor in range(8))[:count]
    return DualDCTopology(config, tuple(hosts), tuple(tors), tuple(spines), selected("prefill", 0), selected("decode", 128))


def validate_topology(topology):
    expected = build_topology(topology.config)
    if (topology != expected or json.dumps(topology.to_record(), sort_keys=True, allow_nan=False)
            != json.dumps(expected.to_record(), sort_keys=True, allow_nan=False)):
        raise ValueError("host/ToR/spine adjacency or active pools violate the topology profile")
    return topology


def topology_from_record(record):
    if not isinstance(record, dict) or not isinstance(record.get("config"), dict):
        raise ValueError("invalid topology record")
    topology = build_topology(topology_config_from_dict(record["config"]))
    # Compare canonical JSON too: bools/floats must not masquerade as integer IDs.
    if json.dumps(record, sort_keys=True, allow_nan=False) != json.dumps(topology.to_record(), sort_keys=True, allow_nan=False):
        raise ValueError("serialized topology graph differs from its validated profile")
    return topology


def validate_topology_traffic(topology, transactions, pool_records):
    validate_topology(topology)
    transactions = list(transactions)
    src_pool, dst_pool = set(topology.active_prefill_host_ids), set(topology.active_decode_host_ids)
    pools, all_ids = {}, set()
    for pool in pool_records:
        if not isinstance(pool, dict) or set(pool) != {"src", "dst", "qp_ids", "assigned_transactions"}:
            raise ValueError("invalid persistent QP pool record")
        src, dst = pool["src"], pool["dst"]
        _integer("QP src", src)
        _integer("QP dst", dst)
        _integer("assigned_transactions", pool["assigned_transactions"], 1)
        pair = (src, dst)
        if src not in src_pool or dst not in dst_pool or pair in pools:
            raise ValueError("QP pool bound to wrong/duplicate directed DC pair")
        expected_ids = [f"qp-{src}-{dst}-{slot}" for slot in range(8)]
        if pool["qp_ids"] != expected_ids or all_ids.intersection(expected_ids):
            raise ValueError("QP IDs must be unique, correctly bound and exactly 8 per actual pair")
        pools[pair] = pool
        all_ids.update(expected_ids)
    counts = {}
    for tx in transactions:
        _integer("transaction src", tx.src)
        _integer("transaction dst", tx.dst)
        if tx.src not in src_pool or tx.dst not in dst_pool or tx.source_domain != "DC1" or tx.destination_domain != "DC2":
            raise ValueError("transaction must use active DC1 Prefill -> active DC2 Decode hosts")
        pair = (tx.src, tx.dst)
        if pair not in pools or tx.qp_id not in pools[pair]["qp_ids"]:
            raise ValueError("transaction QP is missing or bound to another directed pair")
        counts[pair] = counts.get(pair, 0) + 1
    if set(counts) != set(pools) or any(counts[pair] != pool["assigned_transactions"] for pair, pool in pools.items()):
        raise ValueError("QP pools must describe only actually communicating transaction pairs")
    return {**topology.summary(), "actual_directed_pairs": len(pools), "allocated_persistent_qps": len(all_ids),
            "used_qps": len({tx.qp_id for tx in transactions}), "transactions": len(transactions)}


def validate_topology_bundle(directory, transactions=None):
    """Optional generator metadata validation; existing adapter is untouched."""
    directory = Path(directory)
    def read(name):
        return json.loads((directory / name).read_text(encoding="utf-8"),
                          parse_constant=_reject_constant, object_pairs_hook=_unique_object)
    manifest = read("manifest.json")
    if "topology" not in manifest:
        if "qp_pools" in manifest or (directory / "topology.json").exists() or (directory / "qp_pools.json").exists():
            raise ValueError("incomplete topology metadata")
        return None
    topology = topology_from_record(manifest["topology"])
    sidecar_topology, sidecar_pools = read("topology.json"), read("qp_pools.json")
    topology_from_record(sidecar_topology)
    def canonical(value):
        return json.dumps(value, sort_keys=True, allow_nan=False)
    if canonical(sidecar_topology) != canonical(manifest["topology"]) or canonical(sidecar_pools) != canonical(manifest.get("qp_pools")):
        raise ValueError("topology/QP sidecars disagree with generator manifest")
    inference = manifest.get("inference_config", {})
    if not isinstance(inference, dict):
        raise ValueError("manifest inference configuration must be an object")
    if (canonical(inference.get("prefill_nodes")) != canonical(list(topology.active_prefill_host_ids))
            or canonical(inference.get("decode_nodes")) != canonical(list(topology.active_decode_host_ids))
            or type(inference.get("qps_per_pair")) is not int or inference["qps_per_pair"] != 8):
        raise ValueError("manifest inference pools/QPs disagree with topology")
    for name, expected, required in zip(("source_domains", "destination_domains"), topology.domain_maps(),
                                        (topology.active_prefill_host_ids, topology.active_decode_host_ids)):
        actual = manifest.get("migration_config", {}).get(name)
        if (not isinstance(actual, dict) or not {str(n) for n in required} <= set(actual)
                or any(expected.get(node) != domain for node, domain in actual.items())):
            raise ValueError("manifest domain maps disagree with topology")
    if transactions is None:
        from .ns3_export import read_bundle
        _, transactions, _ = read_bundle(directory)
    report = validate_topology_traffic(topology, transactions, manifest["qp_pools"])
    if canonical(manifest.get("topology_validation")) != canonical(report):
        raise ValueError("manifest topology/QP statistics disagree with actual transactions")
    return report
