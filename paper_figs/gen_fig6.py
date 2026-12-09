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
for data, title, fname in [(ssd,"SSD 60 ms norm. (175.9 ms phys.)","fig6a_ssd.png"),
                            (hdd,"HDD 30 ms norm. (112.5 ms phys.)","fig6b_hdd.png")]:
    fig, ax = plt.subplots(figsize=(4.2,3.6))
    for name,(x,y) in data.items():
        ax.scatter(x,y, s=28)
        ax.annotate(name, (x,y), fontsize=6, xytext=(3,3), textcoords='offset points')
    ax.set_xlabel("Mean rebuild duration (hours)")
    ax.set_ylabel("Empisode p99 latency (ms)")
    ax.set_title(title, fontsize=9)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(fname, dpi=150)
print("ok")
