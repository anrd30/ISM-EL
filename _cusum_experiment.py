"""CUSUM-triggered belief reset: online drift/change-point variant of RiskAwareRuleBased.

Local-compute addition (task "online drift detector (CUSUM)"): monitors the
foreground-load residual stream with a two-sided CUSUM statistic and forces an
immediate belief reset (fast re-leveling) when a sustained regime shift is
detected, rather than relying solely on the fixed level_window/window rolling
estimator already in baselines.policies.RiskAwareRuleBased. Uses only the
existing, committed simulator (baselines/, sim/) -- no new data collection.
"""
from __future__ import annotations
import numpy as np
from collections import deque
from baselines.policies import RiskAwareRuleBased, BeliefConfig, Observation, DEFAULT_PROGRESS_VALUE, LATENCY_LIMIT_FACTOR
from baselines.evaluate import compare, summarise
from sim.config import SimConfig


class CusumRuleBased(RiskAwareRuleBased):
    """RiskAwareRuleBased, but the belief resets immediately on a detected changepoint.

    Two-sided CUSUM on standardized residuals (x - running_level) / running_sigma:
      g_pos = max(0, g_pos + z - drift_k)
      g_neg = min(0, g_neg + z + drift_k)
    Reset (clear _recent, _residuals, CUSUM accumulators) when |g_pos| or |g_neg| > h.
    """

    def __init__(self, *args, cusum_h: float = 5.0, cusum_k: float = 0.5, **kwargs):
        super().__init__(*args, **kwargs)
        self.cusum_h = cusum_h
        self.cusum_k = cusum_k
        self._g_pos = 0.0
        self._g_neg = 0.0
        self._sigma_hist: deque[float] = deque(maxlen=48)
        self.n_resets = 0

    def reset(self) -> None:
        super().reset()
        self._g_pos = 0.0
        self._g_neg = 0.0
        self._sigma_hist.clear()
        self.n_resets = 0

    def _belief(self, o: Observation):
        x = o.fg_bw
        if self._recent:
            level = float(np.median(np.fromiter(self._recent, dtype=np.float64)))
            resid = x - level
            self._sigma_hist.append(abs(resid))
            sigma = max(1e-6, float(np.median(np.fromiter(self._sigma_hist, dtype=np.float64))) * 1.4826) if self._sigma_hist else 1.0
            z = resid / sigma
            self._g_pos = max(0.0, self._g_pos + z - self.cusum_k)
            self._g_neg = min(0.0, self._g_neg + z + self.cusum_k)
            if self._g_pos > self.cusum_h or self._g_neg < -self.cusum_h:
                self._recent.clear()
                self._residuals.clear()
                self._g_pos = 0.0
                self._g_neg = 0.0
                self.n_resets += 1
        return super()._belief(o)


if __name__ == "__main__":
    cfg = SimConfig()
    static = RiskAwareRuleBased(cfg, name="static_rule")
    cusum = CusumRuleBased(cfg, name="cusum_drift", cusum_h=5.0, cusum_k=0.5)
    seeds = list(range(20))
    profiles = ["diurnal", "bursty", "peak", "idle"]
    df = compare([static, cusum], profiles=profiles, seeds=seeds, config=cfg)
    summ = summarise(df)
    import pandas as pd
    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 20)
    print(summ.to_string())
    df.to_csv("/tmp/cusum_episodes.csv", index=False)
    print("n_resets (cusum, last episode run):", cusum.n_resets)
