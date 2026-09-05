"""
CalendarLoadPolicy — drop-in replacement for UserDistributionPolicy.

Models a monthly usage cycle driven by an administrative deadline on day 15
(e.g. compulsory data submission) and periodic public holidays / weekends.

Time constants
--------------
TICKS_PER_DAY  : simulation ticks representing one calendar day
DAYS_PER_MONTH : synthetic month length
HOLIDAY_DAYS   : set of day-of-month indices (1-based) with low traffic
"""
import random
from pathlib import Path

import pandas as pd

from eclypse.graph import AssetGraph

TICKS_PER_DAY  = 10
DAYS_PER_MONTH = 30
TICKS_PER_MONTH = TICKS_PER_DAY * DAYS_PER_MONTH   # 300 ticks = 1 month

# Day-of-month (1-based) with public-holiday / weekend-equivalent low load.
# Chosen as every 7th day starting from day 1, plus the last day of month.
HOLIDAY_DAYS = {1, 8, 15 - 7, 22, 29}  # {1, 8, 22, 29}  (day 8 = 2nd week)
# Note: day 15 is the deadline — it overrides the holiday logic below even if
# it were in this set, but it is not.
HOLIDAY_DAYS = {1, 8, 22, 29}

# Per-day-of-month base load factors (day 15 = submission deadline peak).
_DAY_FACTOR = {
    13: 1.5,   # pre-deadline ramp start
    14: 3.0,   # pre-deadline ramp end
    15: 5.0,   # deadline peak
    16: 2.5,   # post-deadline drain
    17: 1.2,   # returning to baseline
}
_HOLIDAY_FACTOR  = 0.15
_BASELINE_FACTOR = 1.0
_NOISE_FRACTION  = 0.08   # Gaussian noise as fraction of the base level


def load_factor(day_of_month: int, rng: random.Random) -> float:
    """Return the load multiplier for *day_of_month* (1-indexed, 1..DAYS_PER_MONTH)."""
    if day_of_month in HOLIDAY_DAYS:
        base = _HOLIDAY_FACTOR
    else:
        base = _DAY_FACTOR.get(day_of_month, _BASELINE_FACTOR)
    noise = rng.gauss(0, _NOISE_FRACTION * base)
    return max(0.0, base + noise)


class CalendarLoadPolicy:
    """
    Drives per-node user_count with a synthetic monthly calendar pattern.

    The spatial distribution of users across nodes is taken from the first
    tick of the existing dataset.parquet baseline (same as UserDistributionPolicy)
    and held constant; only the overall load level varies with the calendar.
    """

    def __init__(self, seed: int = 0):
        self._rng      = random.Random(seed)
        self._tick     = 0
        self._baseline: dict = {}   # node_id → baseline user_count

    def _init_baseline(self):
        parquet = Path(__file__).parent / "dataset.parquet"
        df = pd.read_parquet(parquet)
        df = df[df["time"] == df["time"].min()].copy()
        df = df.astype({"node_id": int, "user_count": int})
        self._baseline = dict(zip(df["node_id"], df["user_count"]))

    def __call__(self, graph: AssetGraph):
        if not self._baseline:
            self._init_baseline()

        day_of_month = (self._tick // TICKS_PER_DAY) % DAYS_PER_MONTH + 1
        factor = load_factor(day_of_month, self._rng)

        for node_id, base_count in self._baseline.items():
            if node_id in graph.nodes:
                graph.nodes[node_id]["user_count"] = max(0, int(base_count * factor))

        self._tick += 1
