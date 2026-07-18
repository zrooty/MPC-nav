"""Plot combined trajectory from SITL CSVs. Usage: python scripts/plot_trajectory_comparison.py <log_dir>"""
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from pathlib import Path

DIR = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("logs/auto_eval_20260622-123544 windless(0)")
TITLE = sys.argv[2] if len(sys.argv) > 2 else "Trajectory comparison (windless)"
R = 180  # m — from report.md

CONTROLLERS = [("l1", "L1", "C0", "o"), ("pid", "PID", "C1", "s"), ("blend", "MPC", "C2", "^")]

fig, ax = plt.subplots(figsize=(7, 7))

# reference circle
theta = np.linspace(0, 2 * np.pi, 360)
ax.plot(R * np.sin(theta), R * np.cos(theta), "k--", lw=1, label="Reference (R=180 m)")
ax.plot(0, 0, "k+", ms=8)

for key, label, color, marker in CONTROLLERS:
    csv = DIR / f"{key}.csv"
    if not csv.exists():
        continue
    df = pd.read_csv(csv).tail(1500)
    ax.plot(df["E"], df["N"], lw=0.8, color=color, label=label, alpha=0.85,
            marker=marker, markersize=3, markevery=50)

ax.set_aspect("equal")
ax.set_xlabel("East [m]")
ax.set_ylabel("North [m]")
ax.set_title(TITLE)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=4, fontsize=8)
ax.grid(True, lw=0.3)

out = DIR / "comparison_trajectory.png"
fig.savefig(out, dpi=150, bbox_inches="tight")
print(f"Saved: {out}")
plt.show()
