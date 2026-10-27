"""Causal request placement: no future arrivals or cache contents are inspected."""

import hashlib

POLICIES = ("round_robin", "uniform_random", "prefix_affinity", "least_prefill_finish")


def choose_nodes(request, index, config, available, arrival, rng):
    if config.placement_policy == "uniform_random":
        return rng.choice(config.prefill_nodes), rng.choice(config.decode_nodes)
    if config.placement_policy == "prefix_affinity":
        count = config.affinity_blocks
        if min(len(request.hash_ids), request.input_length // 512) >= count:
            identity = "prefix:" + ",".join(str(value) for value in request.hash_ids[:count])
        else:
            identity = f"request:{request.source_line}"
        def select(nodes, role):
            key = f"{config.placement_seed}:{role}:{identity}".encode("ascii")
            return nodes[int.from_bytes(hashlib.sha256(key).digest(), "big") % len(nodes)]
        return select(config.prefill_nodes, "prefill"), select(config.decode_nodes, "decode")
    if config.placement_policy == "least_prefill_finish":
        # Queued work from earlier assignments is known at request arrival.
        # Service for this request is identical on homogeneous candidate nodes.
        src = min(config.prefill_nodes, key=lambda node: (max(arrival, available[node]), config.prefill_nodes.index(node)))
        return src, config.decode_nodes[index % len(config.decode_nodes)]
    return config.prefill_nodes[index % len(config.prefill_nodes)], config.decode_nodes[index % len(config.decode_nodes)]
