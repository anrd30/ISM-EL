import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Table 5 exact values
rates = [2,4,8,12]
e10 = {
    "E10 Korea (s1)":      [65.3, 93.7, 186.1, 311.3],
    "E10 E.Asia 1 (s1)":   [20.7, 25.4, 65.0, 133.8],
    "E10 Malaysia (s1)":   [19.5, 21.8, 66.4, 115.2],
    "E10 E.Asia 2 (s2)":   [15.7, 23.6, 84.3, 101.1],
    "E15 4+2 India":       [3.4, 3.3, 6.7, 6.1],
    "E15 6+2 India":       [3.7, 3.5, 6.1, 5.9],
}
markers = ['o','s','^','v','P','X']
fig, ax = plt.subplots(figsize=(4.6,3.6))
for (name, vals), m in zip(e10.items(), markers):
    ax.plot(rates, vals, marker=m, label=name, ms=5)
ax.set_yscale('log')
ax.set_xlabel("Pinned rebuild rate (MB/s)")
ax.set_ylabel("Median 30 s latency (ms, log)")
ax.set_title("4-region E10 replication & E15 tier")
ax.legend(fontsize=6.5, loc='upper left')
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig("fig5a_regions.png", dpi=150)

# HDD step-up replication bar chart
rates_hdd = ["Frozen","2","4","8","12"]
primary = [7.6, 37.2, 66.6, 143.0, 254.5]
repl = [6.5, 16.1, 20.3, 90.1, 102.9]
x = range(len(rates_hdd))
w = 0.35
fig2, ax2 = plt.subplots(figsize=(4.6,3.4))
ax2.bar([i-w/2 for i in x], primary, width=w, label="HDD Primary (sub.1, 4 passes)", color='#2255aa')
ax2.bar([i+w/2 for i in x], repl, width=w, label="HDD Rep. (sub.2, 2 passes)", color='#e8846b')
for i,(p,r) in enumerate(zip(primary,repl)):
    ax2.text(i-w/2, p+3, f"{p:.0f}", ha='center', fontsize=7)
    ax2.text(i+w/2, r+3, f"{r:.0f}", ha='center', fontsize=7)
ax2.set_xticks(list(x)); ax2.set_xticklabels(rates_hdd)
ax2.set_ylabel("Median 30 s latency (ms)")
ax2.set_xlabel("Pinned rebuild rate (MB/s)")
ax2.set_title("Two-subscription HDD step-up replication")
ax2.legend(fontsize=7)
fig2.tight_layout()
fig2.savefig("fig5b_hdd.png", dpi=150)
print("ok")
