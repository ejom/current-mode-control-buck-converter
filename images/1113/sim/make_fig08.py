"""Figures 08 + 09: switching-frequency sweep at several duty cycles (exact steady state).

Run from images/1113/sim:  python make_fig08.py      (no ngspice needed)
"""

import os
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

import analytic as an

OUT = os.environ.get("FIG_OUT", str(Path(__file__).resolve().parent.parent))
SURF, INK, INK2, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#8a8984", "#e4e3df"
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
QUIET_BG, LOUD_BG = "#d9f2e8", "#fde3d8"

mpl.rcParams.update({
    "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK2, "xtick.color": INK2,
    "ytick.color": INK2, "text.color": INK, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False,
    "font.size": 10.5, "axes.titlesize": 11.5, "axes.titleweight": "bold",
    "axes.titlelocation": "left", "legend.frameon": False, "lines.linewidth": 2,
    "mathtext.fontset": "dejavusans",
})

F_RES = 16.98e6
# (D, label, why it is interesting)
CASES = [
    (0.25, "D = 0.25  (same as 0.75)", "2·D = 0.5 → 2nd harmonic at full strength;  4·D = 1 → 4th cancels"),
    (1 / 3, "D = 1/3  (same as 2/3)", "3·D = 1 → 3rd harmonic cancels, so the 5.66 MHz spike disappears"),
    (0.4, "D = 0.4  (same as 0.6)", "5·D = 2 → 5th harmonic cancels, so the 3.40 MHz spike disappears"),
    (0.5, "D = 0.5", "every even harmonic cancels → 8.49 MHz and 4.24 MHz go quiet"),
    (0.512, "D = 0.512  (paper)", "just off 0.5: even harmonics come back a little"),
]
HITS = [(2, "2f$_s$"), (3, "3f$_s$"), (4, "4f$_s$"), (5, "5f$_s$")]  # f_s = 16.98 MHz / k
SPOT = [2e6, F_RES / 5, F_RES / 4, F_RES / 3, 7.96e6, F_RES / 2]
PAPER = 7.96e6


def save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    fig.savefig(f"{OUT}/{name}", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("saved", name)


def fig08():
    f = np.linspace(2e6, 10e6, 6001)
    fig, axs = plt.subplots(len(CASES), 1, figsize=(11, 17), sharex=True,
                            gridspec_kw={"hspace": 0.42})
    for ax, (D, lab, why) in zip(axs, CASES):
        rl, ru, rf = an.ripple(f, D=D), an.ripple(f, D=D, model="lumped"), an.ripple(f, D=D, filt=True)
        rl = np.maximum(rl, 1e-3)
        for k, _ in HITS:
            ax.axvline(F_RES / k / 1e6, color=GRID, lw=1.2, ls="--", zorder=0)
        ax.semilogy(f / 1e6, rl * 1e3, color=BLUE, lw=1.3, label="distributed (6 m line)")
        ax.semilogy(f / 1e6, ru * 1e3, color=ORANGE, lw=2, label="lumped (discrete L, R$_L$)")
        ax.semilogy(f / 1e6, rf * 1e3, color=AQUA, lw=2, label="line + L$_{in}\\parallel$R$_p$")
        # spot values at the resonance-hit frequencies + 7.96 MHz
        for fs in (F_RES / 5, F_RES / 4, F_RES / 3, PAPER, F_RES / 2):
            v = an.ripple(fs, D=D)[0] * 1e3
            quiet = v < 400 and fs != PAPER
            mk = "D" if fs == PAPER else "o"
            ax.plot(fs / 1e6, max(v, 3), mk, ms=8, mfc=AQUA if quiet else SURF, mec=INK, mew=1.4, zorder=5)
            txt = "≈ 0 mA" if v < 1 else (f"{v/1e3:.1f} A" if v >= 1000 else f"{v:.0f} mA")
            ax.annotate(txt, (fs / 1e6, max(v, 3)), xytext=(0, 9), textcoords="offset points",
                        ha="center", fontsize=8.5, fontweight="bold", color=INK)
        i = rl.argmax()
        ax.set_title(f"{lab}:  {why}", fontsize=10.5)
        ax.text(0.005, 0.04, f"worst {rl[i]:.1f} A at {f[i]/1e6:.2f} MHz  ·  with filter ≤ {rf.max()*1e3:.0f} mA",
                transform=ax.transAxes, ha="left", fontsize=8.5, color=INK2)
        ax.set_ylim(2, 6e4)
        ax.set_ylabel("RMS ripple in mA")
    for k, lab in HITS:
        axs[0].text(F_RES / k / 1e6, 1.18, f"{lab} hits\n{ {2: '8.49', 3: '5.66', 4: '4.24', 5: '3.40'}[k] }", ha="center",
                    transform=axs[0].get_xaxis_transform(), fontsize=8.5, color=INK2)
    axs[0].legend(loc="upper left", ncol=3, bbox_to_anchor=(0, 1.55), fontsize=9.5)
    axs[-1].set_xlim(2, 10)
    axs[-1].set_xlabel("switching frequency f$_s$ in MHz")
    fig.suptitle("Switching-frequency sweep at five duty cycles: D decides which resonance spikes exist",
                 x=0.0, ha="left", fontsize=14, fontweight="bold", y=0.955)
    fig.text(0.0, 0.06,
             "Dashed lines: f$_s$ = 16.98 MHz / k, where harmonic k lands on the line's series resonance. Harmonic k has strength "
             "$\\propto$ |sin(πkD)|/k, so it cancels when k·D is a whole number.\nAqua dots = a resonance-hit frequency that D makes quiet (< 400 mA). Diamond = 7.96 MHz (paper). "
             "D and 1 − D give identical ripple. Exact periodic steady state, ideal switch, R = 10 Ω, no skin effect.",
             fontsize=8.5, color=MUTED, va="top")
    save(fig, "08_fs_sweep_at_several_duty_cycles.png")


def fig09():
    cols = ["2 MHz", "3.40 MHz\n(5f$_s$ hit)", "4.24 MHz\n(4f$_s$ hit)", "5.66 MHz\n(3f$_s$ hit)", "7.96 MHz\n(paper)",
            "8.49 MHz\n(2f$_s$ hit)", "worst, line\n2–10 MHz", "worst, line +\nL$_{in}\\parallel$R$_p$"]
    f = np.linspace(2e6, 10e6, 8001)
    rows, colors = [], []
    for D, lab, _ in CASES:
        vals = [an.ripple(fs, D=D)[0] * 1e3 for fs in SPOT]
        rl, rf = an.ripple(f, D=D), an.ripple(f, D=D, filt=True)
        i = rl.argmax()
        cells = [("≈ 0" if v < 1 else f"{v:,.0f}") for v in vals]
        cells += [f"{rl[i]*1e3:,.0f}\n@ {f[i]/1e6:.2f} MHz", f"{rf.max()*1e3:,.0f}"]
        rows.append([lab.replace("  ", "\n")] + cells)
        hit = [False, True, True, True, False, True]
        colors.append([SURF] + [(QUIET_BG if v < 400 else LOUD_BG if v > 2000 else SURF) if h
                                else (LOUD_BG if v > 2000 else SURF)
                                for h, v in zip(hit, vals)] + [LOUD_BG, QUIET_BG])
    fig = plt.figure(figsize=(15, 4.3))
    ax = fig.add_axes([0, 0.08, 1, 0.74])
    ax.axis("off")
    t = ax.table(cellText=rows, colLabels=["duty cycle"] + cols, loc="upper center",
                 cellLoc="center", cellColours=colors, colWidths=[0.13] + [0.109] * 8)
    t.auto_set_font_size(False)
    t.set_fontsize(10)
    t.scale(1, 2.6)
    for (r, c), cell in t.get_celld().items():
        cell.set_edgecolor(GRID)
        if r == 0:
            cell.set_facecolor("#eeede9")
            cell.set_text_props(weight="bold")
        if r == len(rows):
            cell.set_text_props(weight="bold")
    fig.text(0.0, 0.98, "RMS input-current ripple in mA at key switching frequencies, for each duty cycle",
             fontsize=13.5, fontweight="bold")
    fig.text(0.0, 0.905, "Green = a resonance-hit frequency that this D makes quiet (k·D whole → harmonic k cancels).   "
             "Orange = over 2 A.   Bold row = paper's operating point.", fontsize=9.5, color=INK2)
    fig.text(0.0, 0.0, "Exact periodic steady state of the distributed model (Eq. 20), ideal switch with 1 ns edges, "
             "R$_{sw}$ = 25 mΩ, R = 10 Ω. D and 1 − D give identical ripple.", fontsize=8.5, color=MUTED)
    save(fig, "09_fs_sweep_duty_cycle_table.png")


if __name__ == "__main__":
    fig08()
    fig09()
