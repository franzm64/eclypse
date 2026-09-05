"""
Application builders for the UC2-Calendar experiment.
"""
from eclypse.builders.application import get_sock_shop

# CPU (cores) and RAM (GB) requirements per SockShop service, sourced from the
# built-in SockShop node_requirements dict.  Kept here as a plain lookup so we
# can stamp only these two resources without activating edge-latency/bandwidth
# requirements (which cause validation failures in multi-hop topologies).
_CPU_REQ = {
    "FrontendService":  2,
    "UserService":      1,
    "CatalogService":   1,
    "OrderService":     2,
    "CartService":      2,
    "PaymentService":   1,
    "ShippingService":  2,
}
_RAM_REQ = {
    "FrontendService":  1.5,
    "UserService":      0.75,
    "CatalogService":   1.0,
    "OrderService":     3.0,
    "CartService":      1.5,
    "PaymentService":   0.75,
    "ShippingService":  1.5,
}


def get_replicated_sock_shop(n_replicas: int = 2, seed: int = 42,
                              include_assets: bool = False):
    """
    SockShop with FrontendService replicated n_replicas times.

    Each replica (FrontendService_0, FrontendService_1, …) is placed
    independently by the placement strategy and inherits all edges of
    the original FrontendService.  The user_delay metric picks the
    replica with the shortest path from each edge node.

    include_assets=True stamps cpu, ram, and a minimum availability threshold on
    each service so that:
      - Placement strategies face genuine resource constraints (cpu/ram).
      - Dead nodes (availability=0) are automatically excluded from placement
        because they fail the availability≥0.01 check.
    Only node-level requirements are set — edge latency/bandwidth requirements
    are intentionally omitted to avoid multi-hop path validation failures.
    Must be paired with constrained=True in get_calendar_infrastructure().
    """
    app = get_sock_shop(seed=seed)   # include_default_assets stays False

    in_peers  = [u for u, v in app.edges() if v == "FrontendService"]
    out_peers = [v for u, v in app.edges() if u == "FrontendService"]

    if include_assets:
        for svc in list(app.nodes()):
            base = svc.rsplit("_", 1)[0] if "_" in svc else svc
            if base in _CPU_REQ:
                app.nodes[svc]["cpu"]          = _CPU_REQ[base]
                app.nodes[svc]["ram"]          = _RAM_REQ[base]
                app.nodes[svc]["availability"] = 0.01  # exclude dead nodes

    for i in range(n_replicas):
        name = f"FrontendService_{i}"
        app.add_node(name)
        if include_assets:
            app.nodes[name]["cpu"]          = _CPU_REQ["FrontendService"]
            app.nodes[name]["ram"]          = _RAM_REQ["FrontendService"]
            app.nodes[name]["availability"] = 0.01
        for u in in_peers:
            app.add_edge(u, name)
        for v in out_peers:
            app.add_edge(name, v)

    app.remove_node("FrontendService")
    return app
