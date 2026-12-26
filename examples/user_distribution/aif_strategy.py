"""
Active Inference placement strategy for ECLYPSE.

Hidden-state factors
--------------------
  0  Calendar phase : holiday(0) normal(1) pre_deadline(2) deadline(3)
                      post_deadline(4)
  1  Infra health   : healthy(0) degraded(1) critical(2)
  2  Demand level   : low(0)     medium(1)   high(2)

Actions (applied to the controllable factor, factor 1)
-------------------------------------------------------
  0  pack    – BestFit-like: fewer, more-loaded nodes
  1  spread  – random FirstFit: distribute across many nodes
  2  balance – user-count-aware: place near high-load nodes

Expected Free Energy is minimised at each tick to choose the action.
The C-matrix encodes a strong preference for infrastructure health.
efe="full" (default) uses the standard EFE with expected information gain;
efe="p2" reproduces the simplified form behind the P2 report results.
"""
from __future__ import annotations

import random as rnd
from typing import TYPE_CHECKING

import numpy as np

from eclypse.placement.strategies.strategy import PlacementStrategy
from .calendar_policy import (
    TICKS_PER_DAY,
    DAYS_PER_MONTH,
    HOLIDAY_DAYS,
)

if TYPE_CHECKING:
    from eclypse.graph import Application, Infrastructure
    from eclypse.placement import Placement, PlacementView

# ── phase encoding ────────────────────────────────────────────────────────────
_PHASE_DAY_MAP = {13: 2, 14: 2, 15: 3, 16: 4, 17: 4}


def _tick_to_phase(tick: int) -> int:
    day = (tick // TICKS_PER_DAY) % DAYS_PER_MONTH + 1
    if day in HOLIDAY_DAYS:
        return 0
    return _PHASE_DAY_MAP.get(day, 1)


# ── AIF model dimensions ──────────────────────────────────────────────────────
N_PHASE  = 5
N_HEALTH = 3
N_DEMAND = 3
N_ACT    = 3
_EPS     = 0.05  # observation / transition noise


# ── model matrices ─────────────────────────────────────────────────────────────

def _diag(n: int, eps: float = _EPS) -> np.ndarray:
    """Near-identity n×n matrix (columns sum to 1)."""
    return (1 - eps) * np.eye(n) + (eps / n) * np.ones((n, n))


def _make_A() -> list[np.ndarray]:
    """Likelihood P(obs_m | s_0, s_1, s_2) for each modality m."""
    ap = _diag(N_PHASE)
    ah = _diag(N_HEALTH)
    ad = _diag(N_DEMAND)

    # A[0]: phase obs, shape (N_PHASE, N_PHASE, N_HEALTH, N_DEMAND)
    A0 = np.zeros((N_PHASE, N_PHASE, N_HEALTH, N_DEMAND))
    for h in range(N_HEALTH):
        for d in range(N_DEMAND):
            A0[:, :, h, d] = ap

    # A[1]: health obs, shape (N_HEALTH, N_PHASE, N_HEALTH, N_DEMAND)
    A1 = np.zeros((N_HEALTH, N_PHASE, N_HEALTH, N_DEMAND))
    for p in range(N_PHASE):
        for d in range(N_DEMAND):
            A1[:, p, :, d] = ah

    # A[2]: demand obs, shape (N_DEMAND, N_PHASE, N_HEALTH, N_DEMAND)
    A2 = np.zeros((N_DEMAND, N_PHASE, N_HEALTH, N_DEMAND))
    for p in range(N_PHASE):
        for h in range(N_HEALTH):
            A2[:, p, h, :] = ad

    return [A0, A1, A2]


def _make_B() -> list[np.ndarray]:
    """Transition P(s'_f | s_f, a).  B[f][next, curr, action]."""
    # Uncontrollable factors: 1 action slot, near-identity
    def _uncontrolled(n: int) -> np.ndarray:
        B = np.zeros((n, n, 1))
        B[:, :, 0] = _diag(n)
        return B

    B0 = _uncontrolled(N_PHASE)
    B2 = _uncontrolled(N_DEMAND)

    # Health factor: 3 action-dependent transition matrices (columns sum to 1)
    B1 = np.zeros((N_HEALTH, N_HEALTH, N_ACT))

    # action 0: pack — centralised, most fragile
    B1[:, :, 0] = np.array([
        [0.80, 0.10, 0.00],
        [0.15, 0.75, 0.05],
        [0.05, 0.15, 0.95],
    ])
    # action 1: spread — distributed, most resilient
    B1[:, :, 1] = np.array([
        [0.95, 0.20, 0.05],
        [0.04, 0.75, 0.10],
        [0.01, 0.05, 0.85],
    ])
    # action 2: balance — intermediate
    B1[:, :, 2] = np.array([
        [0.88, 0.15, 0.02],
        [0.09, 0.77, 0.08],
        [0.03, 0.08, 0.90],
    ])

    return [B0, B1, B2]


def _make_C() -> list[np.ndarray]:
    """Log preferences over observations (higher = more preferred)."""
    return [
        np.zeros(N_PHASE),                  # phase: no preference (uncontrollable)
        np.array([2.0,  0.0, -4.0]),        # health: strongly prefer healthy
        np.array([0.5,  0.0, -0.5]),        # demand: mild preference for low
    ]


def _make_D() -> list[np.ndarray]:
    """Initial prior beliefs over hidden states."""
    return [
        np.ones(N_PHASE)  / N_PHASE,        # phase: uniform
        np.array([0.90, 0.08, 0.02]),        # health: mostly healthy at start
        np.ones(N_DEMAND) / N_DEMAND,        # demand: uniform
    ]


# ── placement sub-routines ────────────────────────────────────────────────────

def _pack(infrastructure, application, placement_view) -> dict[str, str]:
    """BestFit: pack onto most-loaded feasible nodes."""
    mapping: dict[str, str] = {}
    nodes = list(placement_view.residual.nodes(data=True))
    rnd.shuffle(nodes)
    for service, sattr in application.nodes(data=True):
        best_node, best_nattr, best_idx = None, None, None
        for idx, (node, nattr) in enumerate(nodes):
            if infrastructure.node_assets.satisfies(nattr, sattr):
                if best_node is None or infrastructure.node_assets.satisfies(
                    placement_view.residual.nodes[best_node], nattr
                ):
                    best_node, best_nattr, best_idx = node, nattr, idx
        if best_node is None:
            continue
        mapping[service] = best_node
        nodes[best_idx] = (
            best_node,
            infrastructure.node_assets.consume(best_nattr, sattr),
        )
    return mapping


def _spread(infrastructure, application, placement_view) -> dict[str, str]:
    """Random FirstFit: distribute services across nodes."""
    mapping: dict[str, str] = {}
    nodes = list(placement_view.residual.nodes(data=True))
    rnd.shuffle(nodes)
    for service, sattr in application.nodes(data=True):
        for idx, (node, nattr) in enumerate(nodes):
            if infrastructure.node_assets.satisfies(nattr, sattr):
                mapping[service] = node
                nodes[idx] = (
                    node,
                    infrastructure.node_assets.consume(nattr, sattr),
                )
                break
    return mapping


def _balance(infrastructure, application, placement_view) -> dict[str, str]:
    """User-count-aware: place services near high-load nodes."""
    mapping: dict[str, str] = {}
    nodes = list(placement_view.residual.nodes(data=True))
    nodes.sort(key=lambda nd: nd[1].get("user_count", 0), reverse=True)
    for service, sattr in application.nodes(data=True):
        for idx, (node, nattr) in enumerate(nodes):
            if infrastructure.node_assets.satisfies(nattr, sattr):
                mapping[service] = node
                nodes[idx] = (
                    node,
                    infrastructure.node_assets.consume(nattr, sattr),
                )
                break
    return mapping


_SUB_STRATEGIES = [_pack, _spread, _balance]
_ACTION_NAMES   = ["pack", "spread", "balance"]


# ── pure-numpy AIF engine (no pymdp dependency) ───────────────────────────────

class _NumpyAIF:
    """Minimal Active Inference agent implemented in numpy.

    Implements 1-step policy inference over 3 hidden-state factors
    (phase, health, demand) with 3 actions (pack/spread/balance).
    """

    def __init__(self, A, B, C, D, efe: str = "full",
                 epistemic_weight: float = 1.0):
        if efe not in ("full", "p2"):
            raise ValueError(f"efe must be 'full' or 'p2', not {efe!r}")
        self.A = A
        self.B = B
        self.C = C
        self._efe = efe
        self._w_epi = epistemic_weight
        # Extract 2-D slices once (A matrices are separable by design)
        self._ap = A[0][:, :, 0, 0]   # (N_PHASE,  N_PHASE)
        self._ah = A[1][:, 0, :, 0]   # (N_HEALTH, N_HEALTH)
        self._ad = A[2][:, 0, 0, :]   # (N_DEMAND, N_DEMAND)
        # Entropy of each likelihood column, H[P(o|s)] for every state s
        self._hA = [self._col_entropy(a) for a in (self._ap, self._ah, self._ad)]
        # Running beliefs (start from priors)
        self.qs = [d.copy() for d in D]
        self._n_actions = B[1].shape[2]   # 3
        self._q_pi = np.ones(self._n_actions) / self._n_actions

    @staticmethod
    def _softmax(x):
        e = np.exp(x - x.max())
        return e / e.sum()

    @staticmethod
    def _entropy(p, eps=1e-16):
        return float(-np.sum(p * np.log(p + eps)))

    @staticmethod
    def _col_entropy(m, eps=1e-16):
        return -np.sum(m * np.log(m + eps), axis=0)

    @staticmethod
    def _normalize(v):
        s = v.sum()
        return v / s if s > 1e-12 else np.ones_like(v) / len(v)

    def infer_states(self, obs):
        """Update beliefs using likelihood of each observation."""
        self.qs[0] = self._normalize(self.qs[0] * self._ap[obs[0], :])
        self.qs[1] = self._normalize(self.qs[1] * self._ah[obs[1], :])
        self.qs[2] = self._normalize(self.qs[2] * self._ad[obs[2], :])

    def infer_policies(self):
        """Compute Expected Free Energy for each action.

        efe="full" (standard form):
            G(a) = -pragmatic - w * (H[Q(o|a)] - E_Q(s|a)[H[P(o|s)]])
            The bracket is the expected information gain; it is subtracted
            because G is minimised and information gain is desirable.
        efe="p2" (the form used for the P2 report results, kept only to
        reproduce them):
            G(a) = -pragmatic + 0.1 * H[Q(o|a)]
            This penalises uncertain outcomes instead of seeking information.
        Pragmatic uses C instead of ln softmax(C); the difference is a
        constant that is the same for every action.
        """
        EFE = np.zeros(self._n_actions)
        for a in range(self._n_actions):
            # Predicted next states
            qs_p = self.B[0][:, :, 0] @ self.qs[0]
            qs_h = self.B[1][:, :, a] @ self.qs[1]
            qs_d = self.B[2][:, :, 0] @ self.qs[2]

            # Predicted observations
            qo_p = self._ap @ qs_p
            qo_h = self._ah @ qs_h
            qo_d = self._ad @ qs_d

            # Pragmatic value (alignment with preferences C)
            pragmatic = (
                self.C[0] @ qo_p +
                self.C[1] @ qo_h +
                self.C[2] @ qo_d
            )
            # Entropy of the predicted observations, H[Q(o|a)]
            h_obs = sum(self._entropy(q) for q in (qo_p, qo_h, qo_d))

            if self._efe == "p2":
                EFE[a] = -pragmatic + 0.1 * h_obs
                continue

            # Ambiguity: expected sensor noise, E_Q(s|a)[H[P(o|s)]]
            ambiguity = sum(
                q @ h for q, h in zip((qs_p, qs_h, qs_d), self._hA)
            )
            info_gain = h_obs - ambiguity
            EFE[a] = -pragmatic - self._w_epi * info_gain

        self._q_pi = self._softmax(-EFE)

    def sample_action(self):
        """Sample action; advance state belief with B transition."""
        action = int(np.random.choice(self._n_actions, p=self._q_pi))
        # Advance beliefs via transition model
        self.qs[0] = self.B[0][:, :, 0]      @ self.qs[0]
        self.qs[1] = self.B[1][:, :, action]  @ self.qs[1]
        self.qs[2] = self.B[2][:, :, 0]      @ self.qs[2]
        return np.array([action])


# ── AIF placement strategy ────────────────────────────────────────────────────

class AIFStrategy(PlacementStrategy):
    """Active Inference placement strategy.

    Maintains beliefs over three hidden-state factors (calendar phase,
    infrastructure health, demand level) and selects pack/spread/balance
    by minimising Expected Free Energy each tick.
    """

    # Tells PlacementManager to re-invoke place() every tick (not only after
    # a validation reset).  Without this, SockShop's empty {} requirements
    # mean placement is never re-triggered by ECLYPSE's validator.
    adaptive = True

    _HEALTH_THRESHOLDS = (0.15, 0.35)  # dead-node fraction thresholds
    _DEMAND_THRESHOLDS = (300, 1500)   # mean user_count thresholds

    def __init__(self, seed: int = 0, verbose: bool = False,
                 efe: str = "full", epistemic_weight: float = 1.0):
        """efe="full" uses the standard Expected Free Energy.
        efe="p2" reproduces the simplified form used for the P2 report
        (numpy backend only; pymdp always computes the standard form).
        """
        self._verbose = verbose
        self._efe = efe
        self._epistemic_weight = epistemic_weight
        self._tick = 0
        self._total_nodes: int | None = None
        self._action_log: list[int] = []

        # Lazy-initialised pymdp agent (avoids import at module level so
        # the module loads even if inferactively-pymdp is not yet installed)
        self._agent = None

    def _init_agent(self):
        try:
            if self._efe == "p2":
                # P2 ran on the numpy engine; pymdp cannot reproduce it.
                raise ImportError
            from pymdp.agent import Agent as PymdpAgent
            self._agent = PymdpAgent(
                A=_make_A(),
                B=_make_B(),
                C=_make_C(),
                D=_make_D(),
                control_fac_idx=[1],
            )
            if self._verbose:
                print("AIF: using inferactively-pymdp backend")
        except ImportError:
            self._agent = _NumpyAIF(
                A=_make_A(), B=_make_B(), C=_make_C(), D=_make_D(),
                efe=self._efe, epistemic_weight=self._epistemic_weight,
            )
            if self._verbose:
                print("AIF: using built-in numpy backend")

    # ── observation discretisers ──────────────────────────────────────────────

    def _obs_health(self, n_alive: int) -> int:
        dead_frac = 1.0 - n_alive / self._total_nodes
        if dead_frac < self._HEALTH_THRESHOLDS[0]:
            return 0
        if dead_frac < self._HEALTH_THRESHOLDS[1]:
            return 1
        return 2

    def _obs_demand(self, infrastructure) -> int:
        counts = [d.get("user_count", 0) for _, d in infrastructure.nodes(data=True)]
        mean_uc = float(np.mean(counts)) if counts else 0.0
        if mean_uc < self._DEMAND_THRESHOLDS[0]:
            return 0
        if mean_uc < self._DEMAND_THRESHOLDS[1]:
            return 1
        return 2

    # ── main method ───────────────────────────────────────────────────────────

    def place(
        self,
        infrastructure: Infrastructure,
        application: Application,
        placements: dict[str, Placement],
        placement_view: PlacementView,
    ) -> dict[str, str]:
        if not self.is_feasible(infrastructure, application):
            return {}

        if self._agent is None:
            self._init_agent()

        alive_nodes = list(infrastructure.nodes())
        n_alive = len(alive_nodes)

        if self._total_nodes is None:
            self._total_nodes = n_alive

        obs = [
            _tick_to_phase(self._tick),
            self._obs_health(n_alive),
            self._obs_demand(infrastructure),
        ]

        self._agent.infer_states(obs)
        self._agent.infer_policies()
        action = int(self._agent.sample_action()[0])
        self._action_log.append(action)

        if self._verbose:
            print(
                f"  tick={self._tick:4d}  obs={obs}  "
                f"action={_ACTION_NAMES[action]}"
            )

        self._tick += 1
        return _SUB_STRATEGIES[action](infrastructure, application, placement_view)

    @property
    def action_counts(self) -> dict[str, int]:
        """Summary of how many times each sub-strategy was selected."""
        return {
            name: self._action_log.count(i)
            for i, name in enumerate(_ACTION_NAMES)
        }
