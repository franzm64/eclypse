from __future__ import annotations

import math
import os
from typing import (
    TYPE_CHECKING,
    Any,
    Dict,
)

import psutil

from eclypse.graph.assets import Additive
from eclypse.report.metrics import metric
from eclypse.report.metrics.defaults import SimulationTime
from .calendar_policy import (
    TICKS_PER_DAY,
    DAYS_PER_MONTH,
    HOLIDAY_DAYS,
)

if TYPE_CHECKING:
    from eclypse.graph import (
        Application,
        Infrastructure,
    )
    from eclypse.placement import Placement

# Node asset for the infrastructure


def user_count_asset(
    lower_bound: float = 0.0,
    upper_bound: float = float("inf"),
    init_value: int = 0,
) -> Additive:
    return Additive(lower_bound, upper_bound, init_value, functional=False)


# Metrics for the simulation


@metric.node(name="user_count")
def user_count_metric(_: str, resources: Dict[str, Any], __, ___, ____) -> float:
    return resources.get("user_count", 0)


@metric.node(name="user_delay")
def user_delay(
    node: str,
    resources: Dict[str, Any],
    placements: Dict[str, Placement],
    infr: Infrastructure,
    __,
) -> float:

    placement = placements.get("SockShop")

    if placement is None or placement.is_partial:
        return float("inf")

    # Support both single FrontendService and replicas (FrontendService_0, …)
    frontend_nodes = []
    for svc in placement.mapping:
        if svc == "FrontendService" or svc.startswith("FrontendService_"):
            frontend_nodes.append(placement.service_placement(svc))

    if not frontend_nodes:
        return float("inf")

    user_count = resources.get("user_count", 0)
    load_term  = user_count * math.log(1 + user_count)

    best = float("inf")
    for fn in frontend_nodes:
        lat = infr.path_resources(node, fn)["latency"]
        if lat is not None:
            best = min(best, lat + load_term)
    return best


@metric.application(name="used_nodes")
def used_nodes(_: Application, placement: Placement, __: Infrastructure) -> Application:
    return len(set(placement.mapping.values()))


@metric.simulation(name="cpu_usage", activates_on=["enact", "stop"])
class CPUMonitor:

    def __init__(self):
        self.process = psutil.Process(os.getpid())

    def __call__(self, event):
        return self.process.cpu_percent(interval=0.1)


@metric.simulation(name="memory_usage", activates_on=["enact", "stop"])
class MemoryMonitor:

    def __init__(self):
        self.process = psutil.Process(os.getpid())

    def __call__(self, event):
        memory_usage = self.process.memory_info().rss
        return memory_usage / (1024 * 1024)  # Convert to MB


@metric.simulation(name="tick_phase", activates_on=["enact", "stop"])
class TickPhaseMetric:
    """Records the calendar phase label at each tick for later analysis."""

    _PHASE_MAP = {13: "pre_deadline", 14: "pre_deadline",
                  15: "deadline",
                  16: "post_deadline", 17: "post_deadline"}

    def __init__(self):
        self._tick = 0

    def __call__(self, event):
        day = (self._tick // TICKS_PER_DAY) % DAYS_PER_MONTH + 1
        if day in HOLIDAY_DAYS:
            phase = "holiday"
        else:
            phase = self._PHASE_MAP.get(day, "normal")
        self._tick += 1
        return phase


def get_metrics():
    return [
        user_count_metric,
        user_delay,
        CPUMonitor(),
        MemoryMonitor(),
        SimulationTime(),
    ]


def get_calendar_metrics():
    """Metrics for the calendar-load experiment — includes tick_phase."""
    return [
        user_count_metric,
        user_delay,
        CPUMonitor(),
        MemoryMonitor(),
        SimulationTime(),
        TickPhaseMetric(),
    ]
