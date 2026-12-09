import csv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

rows = list(csv.DictReader(open("../azure_ssd_trace_results/ssd_trace1_grid.csv")))
target_rates = [2000.0, 8000.0, 12000.0]
labels = {2000.0:"2 MB/s", 8000.0:"8 MB/s", 12000.0:"12 MB/s"}
fig, ax = plt.subplots(figsize=(4.2,3.2))
colors={2000.0:'#1f77b4', 8000.0:'#d62728', 12000.0:'#2ca02c'}
for rk in target_rates:
    sub = [r for r in rows if float(r['rebuild_kbs'])==rk and r['pass']=='1']
    sub_sorted = sorted(sub, key=lambda r: int(r['win']))[:8]
    lat = [float(r['lat_mean_ms']) for r in sub_sorted]
    ax.plot(range(1,len(lat)+1), lat, marker='o', label=labels[rk], color=colors[rk])
ax.set_yscale('log')
ax.set_xlabel("Consecutive 30 s window")
ax.set_ylabel("Mean latency (ms)")
ax.set_title("Consecutive 30 s windows (SSD, pass 1)")
ax.legend(fontsize=8)
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig("fig3_windows.pdf", dpi=300)
print("ok")
