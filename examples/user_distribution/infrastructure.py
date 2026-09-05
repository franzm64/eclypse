import networkx as nx

from .metric import user_count_asset
from .update_policy import (
    LatencyUpdatePolicy,
    UserDistributionPolicy,
    kill_policy,
)
from .calendar_policy import CalendarLoadPolicy

from eclypse.builders.infrastructure import get_hierarchical
from eclypse.graph.assets.defaults import cpu as cpu_asset, ram as ram_asset
from eclypse.graph.assets.space import Uniform


# Capable node assets for resource-constrained experiments.
# cpu ∈ [2,8] cores, ram ∈ [3,8] GB — every node can host any SockShop service,
# including OrderService (cpu=2, ram=3.0), the most demanding one.
_CONSTRAINED_NODE_ASSETS = {
    "cpu": cpu_asset(lower_bound=0, upper_bound=8,
                     init_fn_or_value=Uniform(2.0, 8.0)),
    "ram": ram_asset(lower_bound=0, upper_bound=8,
                     init_fn_or_value=Uniform(3.0, 8.0)),
}


def _build_hierarchical(seed: int, load_policy, kill_probability: float = 0.1,
                         revive_mu: float | None = None,
                         revive_sigma: float | None = None,
                         constrained: bool = False):
    node_assets = {"user_count": user_count_asset()}
    if constrained:
        node_assets.update(_CONSTRAINED_NODE_ASSETS)

    i = get_hierarchical(
        node_assets=node_assets,
        infrastructure_id="get_hierarchical",
        n=187,
        update_policies=[
            kill_policy(kill_probability=kill_probability,
                        revive_mu=revive_mu,
                        revive_sigma=revive_sigma),
            LatencyUpdatePolicy(kill_probability=kill_probability),
            load_policy,
        ],
        include_default_assets=True,
        resource_init="max",
        symmetric=True,
        seed=seed,
    )
    mapping = {old: new for new, old in enumerate(i.nodes())}
    return nx.relabel_nodes(i, mapping, copy=False)


def get_infrastructure(seed: int):
    return _build_hierarchical(seed, UserDistributionPolicy())


def get_calendar_infrastructure(seed: int, load_seed: int = 0,
                                kill_probability: float = 0.02,
                                revive_mu: float | None = None,
                                revive_sigma: float | None = None,
                                constrained: bool = False):
    """Same 187-node hierarchical infrastructure but driven by CalendarLoadPolicy.

    Steady-state fraction dead ≈ kill_probability / (kill_probability + revive_mu).
    Defaults (no revive_mu/sigma): legacy fixed revival at kill/2  (~67 % dead).

    For realistic government uptime (~5 % dead):
        kill_probability=0.005, revive_mu=0.10, revive_sigma=0.02

    constrained=True  → capable cpu/ram bounds (cpu 2–8 cores, ram 3–8 GB) so that
                        every node can host any SockShop service but placement
                        decisions still matter (not all services fit on one node).
    """
    return _build_hierarchical(seed, CalendarLoadPolicy(seed=load_seed),
                               kill_probability=kill_probability,
                               revive_mu=revive_mu,
                               revive_sigma=revive_sigma,
                               constrained=constrained)
