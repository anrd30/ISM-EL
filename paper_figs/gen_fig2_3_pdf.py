import csv, collections
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

def load(path):
    return list(csv.DictReader(open(path)))

def fig_grid(csv_path, out_path, title, xlabel="Pinned rebuild rate (MB/s)", fg_rates=None):
    rows = load(csv_path)
    by_fg_rate = collections.defaultdict(lambda: collections.defaultdict(list))
    baseline = []
    for r in rows:
        lat = float(r['lat_mean_ms'])
        rk = float(r['rebuild_kbs'])
        fg = float(r['fg_target_mbps']) if 'fg_target_mbps' in r else None
        if r['cell'] == '0':
            baseline.append(lat)
        else:
            by_fg_rate[fg][rk].append(lat)
    fig, ax = plt.subplots(figsize=(5,4))
    colors = ['#1f77b4','#2ca02c','#d62728','#9467bd','#8c564b']
    fgs = sorted(by_fg_rate.keys())
    if fg_rates:
        fgs = [f for f in fgs if f in fg_rates]
    for i, fg in enumerate(fgs):
        d = by_fg_rate[fg]
        rates = sorted(d.keys())
        rates_mbps = [r/1000.0 for r in rates]  # rebuild_kbs (KB/s) -> MB/s to match the x-axis label
        meds = [np.median(d[r]) for r in rates]
        ax.plot(rates_mbps, meds, marker='o', label=f"{fg:.0f} MB/s fg", color=colors[i%len(colors)])
    if baseline:
        ax.axhline(np.median(baseline), ls='--', color='gray', label=f"frozen ({np.median(baseline):.1f} ms)")
    ax.set_yscale('log')
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Mean latency per 30s window (ms)")
    ax.set_title(title)
    ax.legend(fontsize=7)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    print("wrote", out_path)

fig_grid("../azure_hdd_results/hdd_rep1_grid.csv", "fig3_hdd.pdf", "RAID-6 over 8 HDDs")
fig_grid("../azure_ssd_trace_results/ssd_trace1_grid.csv", "fig2_ssd.pdf", "RAID-6 over 8 SSDs")
