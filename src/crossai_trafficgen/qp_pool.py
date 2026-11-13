"""Generator-side lazy registration of persistent QP identities, not RDMA state."""

from .mooncake import _integer
from .transactions import MAX_NODE_ID


class PersistentQPPools:
    def __init__(self, qps_per_pair):
        _integer("qps_per_pair", qps_per_pair, 1)
        self.qps_per_pair = qps_per_pair
        self._pools = {}
        self._assigned = {}

    def assign(self, src, dst):
        for node in (src, dst):
            _integer("QP host ID", node)
            if node > MAX_NODE_ID:
                raise ValueError("QP host ID exceeds uint32")
        if src == dst:
            raise ValueError("directed QP endpoints must differ")
        pair = (src, dst)
        if pair not in self._pools:
            self._pools[pair] = tuple(f"qp-{src}-{dst}-{slot}" for slot in range(self.qps_per_pair))
            self._assigned[pair] = 0
        qp_id = self._pools[pair][self._assigned[pair] % self.qps_per_pair]
        self._assigned[pair] += 1
        return qp_id

    def records(self):
        return [{"src": src, "dst": dst, "qp_ids": list(ids), "assigned_transactions": self._assigned[(src, dst)]}
                for (src, dst), ids in sorted(self._pools.items())]
