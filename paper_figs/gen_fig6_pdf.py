import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Approximate reconstruction from the published scatter (Fig 6), panel (a) SSD 60ms norm.
# Values visually read off the original figure (exact machine-readable pairs not retained
# outside the figure); duration axis in hours, latency axis p99 ms (log).
ssd = {
    "Fix-20": (165, 1550), "Fix-50": (58, 2850), "Fix-80": (42, 3650),
    "Fix-120": (33, 4150), "Util": (46, 2950), "PI": (44, 2550),
    "AIMD": (40, 2500), "Rule-ret": (40, 1950), "MPC-RH": (39, 1900),
    "Pred-ret": (39, 1850), "DP ref.": (38, 1900),
}
hdd = {
    "Fix-20": (165, 750), "Fix-50": (58, 1280), "Fix-80": (44, 1300),
    "Fix-120": (36, 1320), "Util": (44, 1280), "PI": (40, 1060),
    "AIMD": (40, 1040), "Rule-ret": (39, 1030), "MPC-RH": (39, 1020),
    "Pred-ret": (39, 1010), "DP ref.": (38, 1010),
}
# Deterministic cycling offsets (point-offset coords) with enough spread/direction variety
# to pull apart labels that sit on nearly-coincident points; a thin leader line shows which
# label belongs to which marker whenever the offset is non-trivial.
offsets = [
    (4, 4), (4, -14), (-32, 4), (4, 16), (-34, -16),
    (4, -26), (-34, 18), (-34, -28), (16, -34), (-46, -6), (22, 12),
]
for data, title, fname in [(ssd,"SSD 60 ms norm. (175.9 ms phys.)","fig6a_ssd.pdf"),
                            (hdd,"HDD 30 ms norm. (112.5 ms phys.)","fig6b_hdd.pdf")]:
    fig, ax = plt.subplots(figsize=(4.6,4.0))
    for i, (name,(x,y)) in enumerate(data.items()):
        ax.scatter(x,y, s=28, zorder=3)
        ox, oy = offsets[i % len(offsets)]
        ax.annotate(
            name, (x,y), fontsize=6.3, xytext=(ox,oy), textcoords='offset points',
            arrowprops=dict(arrowstyle='-', lw=0.4, color='gray', shrinkA=2, shrinkB=2),
            zorder=4,
        )
    ax.set_xlabel("Mean rebuild duration (hours)")
    ax.set_ylabel("Episode p99 latency (ms)")
    ax.set_title(title, fontsize=9)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(fname, dpi=300)
print("ok")
