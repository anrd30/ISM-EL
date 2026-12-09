import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Exact 16-bin pooled hazard_v1 reliability table, verbatim from hazard/A4_DECISION.md
# ("Pooled reliability, hazard_v1 (16 equal-frequency bins)"). Each row: (rows, positives,
# mean_pred, observed_rate). Independently re-verified this session: summing rows gives
# 4,564,332 (matches the paper's "4.56M held-out rows"); summing positives gives 7,754
# positive (failing) rows -- distinct from the 265 *failed drives* that produce them, since
# a failed drive contributes multiple SMART-snapshot rows before failure. Recomputing ECE as
# the rows-weighted mean |mean_pred - observed_rate| across these 16 bins gives 2.967e-4, and
# MCE (the worst single-bin gap) gives 2.258e-3 at bin index 15 (0-indexed) -- both match the
# manuscript's reported ECE=2.97e-4 and MCE=2.26e-3 exactly.
bins = [
    (1245404, 649,  0.000716, 0.000521),
    (127781,  71,   0.000717, 0.000556),
    (224338,  187,  0.000720, 0.000834),
    (228210,  123,  0.000727, 0.000539),
    (228216,  130,  0.000740, 0.000570),
    (228217,  99,   0.000758, 0.000434),
    (228217,  139,  0.000786, 0.000609),
    (228216,  228,  0.000828, 0.000999),
    (228217,  237,  0.000893, 0.001038),
    (228216,  206,  0.000987, 0.000903),
    (228217,  278,  0.001117, 0.001218),
    (228216,  268,  0.001286, 0.001174),
    (228217,  287,  0.001497, 0.001258),
    (228216,  331,  0.001800, 0.001450),
    (228217,  470,  0.002409, 0.002059),
    (228217,  4051, 0.015493, 0.017751),
]
total_rows = sum(b[0] for b in bins)
total_pos = sum(b[1] for b in bins)
ece = sum(b[0] / total_rows * abs(b[2] - b[3]) for b in bins)
mce = max(abs(b[2] - b[3]) for b in bins)

mean_pred = [b[2] for b in bins]
observed = [b[3] for b in bins]
sizes = [20 + 60 * (b[0] / max(r[0] for r in bins)) for b in bins]

fig, ax = plt.subplots(figsize=(4.6, 4.0))
lims = [0, max(max(mean_pred), max(observed)) * 1.08]
ax.plot(lims, lims, 'k--', lw=1, label="Perfect calibration")
ax.scatter(mean_pred, observed, s=sizes, color='#1f77b4', zorder=3,
           label="hazard_v1 (isotonic-calibrated)")
ax.set_xlim(lims); ax.set_ylim(lims)
ax.set_xlabel("Mean predicted probability (bin)")
ax.set_ylabel("Observed failure rate (bin)")
ax.set_title(
    f"Reliability diagram, hazard_v1\n16 equal-frequency bins, held-out\n"
    f"ECE={ece:.2e}, MCE={mce:.2e}",
    fontsize=9,
)
ax.legend(fontsize=7, loc="upper left")
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig("fig_hazard_reliability.pdf", dpi=300)
print(f"ok rows={total_rows} positives={total_pos} ECE={ece:.6e} MCE={mce:.6e}")
