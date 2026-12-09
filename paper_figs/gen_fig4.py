import csv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

rows = list(csv.DictReader(open("../azure_p30_results/matched_controls_v5.csv")))
conds = ["frozen","smooth_matched","burst_matched","md_2","md_adaptive"]
labels = ["Frozen\n0 MB/s","Smooth\nnon-md v5","Pulse\nnon-md v5","md 2\npinned","md\nadap."]
colors = ['#999999','#8fd18f','#4a924a','#6baed6','#d6604d']
meds = []
for c in conds:
    vals = [float(r['lat_mean_ms']) for r in rows if r['cond']==c]
    meds.append(np.median(vals) if vals else 0)

fig, ax = plt.subplots(figsize=(4.4,3.4))
bars = ax.bar(labels, meds, color=colors)
for b,v in zip(bars, meds):
    ax.text(b.get_x()+b.get_width()/2, v+0.5, f"{v:.1f}", ha='center', fontsize=8)
ax.set_ylabel("Median 30 s mean latency (ms)")
ax.set_title("Bandwidth-matched causal isolation (E10)")
fig.tight_layout()
fig.savefig("fig4a_controls.png", dpi=150)

rows2 = list(csv.DictReader(open("../azure_p30_results/burn_and_recovery_v5.csv")))
order = {"burn_10m":0, "post_5m_idle":1, "post_15m_idle":2}
rows2.sort(key=lambda r: (order[r['phase']], int(r['win'])))
lat = [float(r['lat_mean_ms']) for r in rows2]
fig2, ax2 = plt.subplots(figsize=(5.2,3.4))
ax2.plot(range(1,len(lat)+1), lat, marker='o', color='#1f3d7a', label="P30 burn mean latency")
# mark idle gaps
burn_n = sum(1 for r in rows2 if r['phase']=='burn_10m')
ax2.axvspan(burn_n+0.5, burn_n+1.5+sum(1 for r in rows2 if r['phase']=='post_5m_idle')-1, color='gray', alpha=0.15, label="5 min idle")
ax2.set_xlabel("Window since burn start")
ax2.set_ylabel("Foreground mean latency (ms)")
ax2.set_title("P30 burn & persistent idle probes")
ax2.legend(fontsize=7)
fig2.tight_layout()
fig2.savefig("fig4b_burn.png", dpi=150)
print("ok", len(rows2))
