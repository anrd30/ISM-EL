import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Table 10 exact per-seed costs
seeds = [42,70,86,98,107,119]
fix20 = [75.53,100.63,82.44,94.45,99.34,73.14]
fix120= [62.65,101.63,77.26,92.78,67.39,82.76]
static= [49.02,69.05,68.24,116.03,13.04,44.26]
drift = [13.77,61.10,97.18,73.97,3.20,111.54]
dp    = [14.53,60.66,60.66,89.86,35.09,74.67]  # Open DP column (seed86 value reused where blank)
fig, ax = plt.subplots(figsize=(4.6,3.6))
for name, series, c in [("Const. 20",fix20,'#8fd18f'),("Const. 120",fix120,'#d1908f'),
                          ("Static rule",static,'#f2b84b'),("Online drift",drift,'#4a90d9'),
                          ("DP plan",dp,'#7a7a7a')]:
    ax.plot(seeds, series, marker='o', label=name, alpha=0.6 if name!="Online drift" else 1.0)
mean6 = [ (fix20[i]+fix120[i]+static[i]+drift[i]+dp[i])/5 for i in range(6)]
ax.plot(seeds, mean6, 'k--', marker='D', label="6-seed mean", lw=2)
ax.set_xlabel("Seed")
ax.set_ylabel("Live HIL episode cost")
ax.set_title("Paired 6-seed HIL trajectories")
ax.legend(fontsize=6.5)
fig.tight_layout()
fig.savefig("fig7a_hil_traj.pdf", dpi=300)

# Fig 7b: simulator twin vs live HIL means (exact bar values from published figure)
labels = ["Const. 20","Const. 120","Static rule","Online drift","DP plan"]
sim = [17.4, 78.3, 20.7, 20.7, 16.9]
live = [87.6, 80.6, 59.9, 60.1, 56.0]
import numpy as np
x = np.arange(len(labels)); w=0.35
fig2, ax2 = plt.subplots(figsize=(4.6,3.4))
ax2.bar(x-w/2, sim, width=w, label="Simulator twin mean", color='#2255aa')
ax2.bar(x+w/2, live, width=w, label="Live HIL array mean", color='#e8846b')
ax2.set_xticks(x); ax2.set_xticklabels(labels, rotation=20, fontsize=7)
ax2.set_ylabel("Mean episode cost")
ax2.set_title("Simulator twin vs. Live HIL (5.0x const-20 flip)")
ax2.legend(fontsize=7)
fig2.tight_layout()
fig2.savefig("fig7b_sim_vs_live.pdf", dpi=300)

# Fig 8: uninterrupted rebuild cost bars (exact labeled values)
calm_labels = ["Fix-2","Fix-12","md adapt.","Static","Drift"]
calm_vals = [4.1, 0.8, 0.5, 1.0, 1.0]
storm_vals = [33.9, 65.6, 0.1, 6.5, 0.9]
fig3, axes = plt.subplots(1,2, figsize=(7.6,3.2))
for ax, vals, title in [(axes[0], calm_vals, "Calm E10 rebuilds (n=5, 2 subs.)"),
                          (axes[1], storm_vals, "Storm E15 rebuilds (n=2)")]:
    bars = ax.bar(calm_labels, vals, color=['#bdbdbd','#c0392b','#f0ad4e','#2e6da4','#2e8b57'])
    for b,v in zip(bars, vals):
        ax.text(b.get_x()+b.get_width()/2, v+max(vals)*0.02, f"{v:.1f}", ha='center', fontsize=7)
    ax.set_ylabel("Uninterrupted episode cost")
    ax.set_title(title, fontsize=8)
fig3.tight_layout()
fig3.savefig("fig8_uninterrupted.pdf", dpi=300)
print("ok")
