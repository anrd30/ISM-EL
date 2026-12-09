"""Tail-penalized (worst-belief-sample) objective variant of RiskAwareRuleBased.

Local-compute addition (task "p99-penalized MDP objective variant"): augments
the rule's progress-value selector so it weighs the single worst (highest
predicted-latency) belief sample more heavily, as a tractable proxy for a
p99/CVaR-style tail objective -- the belief carries only a handful of
weighted scenarios per step (see baselines/policies.py _Throttle._belief), not
enough points for a literal 99th-percentile estimate, so this is reported
honestly as a worst-sample proxy rather than a true empirical p99.
"""
from __future__ import annotations
import numpy as np
from baselines.policies import RiskAwareRuleBased, Observation, _ACTIONS, N_ACTIONS, _TIE_TOLERANCE
from baselines.evaluate import compare, summarise
from sim.config import SimConfig


class TailPenalizedRuleBased(RiskAwareRuleBased):
    """Same risk floor as RiskAwareRuleBased; selection adds a worst-sample tail penalty.

    score_tail(alloc) = (1 - tail_weight) * E_w[cost] + tail_weight * cost(worst sample) - progress_value * E_w[delivered]
    where "worst sample" is the belief sample with the highest predicted latency at this allocation,
    and cost(x) = alpha*degradation(x) + gamma*violation(x) (same per-sample cost as the base rule).
    """

    def __init__(self, *args, tail_weight: float = 0.5, **kwargs):
        super().__init__(*args, **kwargs)
        self.tail_weight = tail_weight

    def _tail_score(self, samples: np.ndarray, weights: np.ndarray, alloc_mbps: float, progress_value: float) -> float:
        lr = self.latency_rule
        reward = self.config.reward
        latency = lr.predicted_latency_ms(samples, alloc_mbps)
        target = self.config.latency_target_ms
        degradation = np.maximum(0.0, (latency - target) / target)
        violation = (latency > lr.limit_ms).astype(np.float64)
        per_sample_cost = reward.alpha * degradation + reward.gamma * violation
        mean_cost = float(weights @ per_sample_cost)
        worst_cost = float(np.max(per_sample_cost))
        blended = (1.0 - self.tail_weight) * mean_cost + self.tail_weight * worst_cost
        progress = float(weights @ lr.delivered_mbps(samples, alloc_mbps))
        return blended - progress_value * progress

    def _select(self, samples: np.ndarray, weights: np.ndarray, lowest_index: int) -> int:
        if self.selection != "progress_value":
            return super()._select(samples, weights, lowest_index)
        best_index, best_score = lowest_index, float("inf")
        for i in range(lowest_index, N_ACTIONS):
            v = self._tail_score(samples, weights, _ACTIONS[i], self.progress_value)
            if v < best_score - _TIE_TOLERANCE:
                best_score, best_index = v, i
        return best_index


if __name__ == "__main__":
    import pandas as pd
    pd.set_option("display.width", 200)
    cfg = SimConfig()
    static = RiskAwareRuleBased(cfg, name="static_rule")
    tail = TailPenalizedRuleBased(cfg, name="tail_penalized", tail_weight=0.5)
    seeds = list(range(20))
    profiles = ["diurnal", "bursty", "peak", "idle"]
    df = compare([static, tail], profiles=profiles, seeds=seeds, config=cfg)
    summ = summarise(df)
    print(summ[['profile','policy','completion_h','lat_deg_mean','lat_deg_p95','viol_frac','lat_budget_met','reward','reward_sem']].to_string())
