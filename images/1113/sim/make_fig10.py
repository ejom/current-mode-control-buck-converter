"""Figure 10: input element comparison - line only vs line + L_in vs line + L_in || R_p.

Run from images/1113/sim:  python make_fig10.py      (no ngspice needed)
"""

import os
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

import analytic as an
import spice as sp

OUT = os.environ.get("FIG_OUT", str(Path(__file__).resolve().parent.parent))
SURF, INK, INK2, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#8a8984", "#e4e3df"
BLUE, YELLOW, AQUA = "#2a78d6", "#eda100", "#1baf7a"
D = 0.512
F_RES = 16.98e6

mpl.rcParams.update({
    "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK2, "xtick.color": INK2,
    "ytick.color": INK2, "text.color": INK, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False,
    "font.size": 10.5, "axes.titlesize": 11.5, "axes.titleweight": "bold",
    "axes.titlelocation": "left", "legend.frameon": False, "lines.linewidth": 2,
    "mathtext.fontset": "dejavusans",
})


def z_filter(s, kind):
    if kind == "none":
        return 0 * s
    if kind == "L":
        return s * sp.L_IN
    return s * sp.L_IN * sp.R_P / (sp.R_P + s * sp.L_IN)  # L || R


def z_seen(f, kind):
    """Impedance the switch sees: R_sw + input element + line input impedance."""
    s = 2j * np.pi * np.asarray(f)
    return sp.R_SW + z_filter(s, kind) + an.z_line(s)


def ripple(f, kind, K=60):
    f = np.atleast_1d(f)
    k = np.arange(1, K + 1)
    s = 2j * np.pi * np.outer(f, k)
    a = 2 * np.abs(np.sin(np.pi * k * D)) / (np.pi * k) * np.abs(np.sinc(np.outer(f, k) * sp.T_EDGE))
    I = sp.E * a / np.abs(sp.R_SW + z_filter(s, kind) + an.z_line(s))
    return np.sqrt(np.sum(I**2, axis=1) / 2)


CASES = [("none", BLUE, "line only"),
         ("L", YELLOW, "line + L$_{in}$ = 0.5 µH only"),
         ("LR", AQUA, "line + L$_{in}$ = 0.5 µH $\\parallel$ R$_p$ = 47 Ω")]


def main():
    fig, axs = plt.subplots(2, 1, figsize=(11, 11), gridspec_kw={"hspace": 0.5})

    # (a) impedance seen by the switch
    ax = axs[0]
    f = np.linspace(1e6, 60e6, 30001)
    for kind, c, lab in CASES:
        ax.semilogy(f / 1e6, np.abs(z_seen(f, kind)), color=c, lw=1.8, label=lab)
    # annotate first dips
    for kind, c, _ in CASES[:2]:
        z = np.abs(z_seen(f, kind))
        sel = (f > 8e6) & (f < 20e6)
        i = np.argmin(np.where(sel, z, np.inf))
        ax.annotate(f"{f[i]/1e6:.1f} MHz\n|Z| = {z[i]:.2f} Ω", (f[i] / 1e6, z[i]),
                    xytext=(f[i] / 1e6 + (2.0 if kind == "none" else -2.0), 0.05),
                    ha="left" if kind == "none" else "right", fontsize=9, color=INK2,
                    arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8))
    zr = np.abs(z_seen(F_RES, "LR"))
    ax.annotate(f"at 16.98 MHz: |Z| ≈ {zr:.0f} Ω", (F_RES / 1e6, zr), xytext=(22, 300),
                fontsize=9, color=INK2, arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8))
    ax.set(xlim=(1, 60), ylim=(0.02, 3e3), xlabel="frequency in MHz", ylabel="|Z| seen by the switch in Ω (log)",
           title="(a) Impedance the switch sees: dips = series resonances, where current can spike")
    ax.legend(loc="upper right", fontsize=9.5)
    ax.text(0.0, -0.2, "L$_{in}$ alone moves the dips lower in frequency but they stay just as deep "
            "(no added resistance).\nR$_p$ fills them in: at the resonance the inductor blocks, so current is forced "
            "through 47 Ω.", transform=ax.transAxes, fontsize=9, color=INK2, va="top")

    # (b) ripple vs fs
    ax = axs[1]
    fs = np.linspace(2e6, 10e6, 6001)
    for kind, c, lab in CASES:
        r = ripple(fs, kind) * 1e3
        i = r.argmax()
        ax.semilogy(fs / 1e6, r, color=c, lw=1.4 if kind != "LR" else 2.2,
                    label=f"{lab}  ·  worst {r[i]/1e3:.1f} A @ {fs[i]/1e6:.2f} MHz" if r[i] > 1e3
                    else f"{lab}  ·  worst {r[i]:.0f} mA")
    for x, lab in ((7.96, "7.96 MHz\n(paper)"), (8.49, "8.49 MHz")):
        ax.axvline(x, color=MUTED, lw=1, ls="--", zorder=0)
    for kind, c, _ in CASES:
        for x in (7.96e6, 8.49e6):
            v = ripple(x, kind)[0] * 1e3
            ax.plot(x / 1e6, v, "o", ms=8, mfc=c, mec=INK, mew=1.2, zorder=5)
            ax.annotate(f"{v:,.0f}", (x / 1e6, v), xytext=(-8 if x < 8.2e6 else 8, 0),
                        textcoords="offset points", ha="right" if x < 8.2e6 else "left",
                        va="center", fontsize=8.5, fontweight="bold")
    ax.set(xlim=(2, 10), ylim=(2, 3e4), xlabel="switching frequency f$_s$ in MHz",
           ylabel="RMS input-current ripple in mA (log)",
           title=f"(b) Resulting ripple vs. switching frequency (D = {D})")
    ax.legend(loc="upper left", fontsize=9.5, ncol=1)
    fig.suptitle("Input element comparison: an inductor alone moves the resonances, the parallel resistor removes them",
                 x=0.0, ha="left", fontsize=13.5, fontweight="bold", y=0.96)
    fig.text(0.0, 0.035, "Exact frequency-domain model (paper Eq. 20 line), ideal switch with 1 ns edges, R$_{sw}$ = 25 mΩ, "
             "R = 10 Ω, C$_{ext}$ = 1 µF. Dot labels in mA at 7.96 and 8.49 MHz. No skin effect, so real resonance "
             "peaks are lower.", fontsize=8.5, color=MUTED)
    os.makedirs(OUT, exist_ok=True)
    fig.savefig(f"{OUT}/10_input_element_L_vs_L_parallel_R.png", dpi=200, bbox_inches="tight")
    print("saved 10_input_element_L_vs_L_parallel_R.png")
    for kind, _, lab in CASES:
        r = ripple(fs, kind)
        print(kind, f"worst {r.max()*1e3:.0f} mA @ {fs[r.argmax()]/1e6:.2f}",
              [round(ripple(x, kind)[0] * 1e3) for x in (2e6, 7.96e6, 8.49e6)])


if __name__ == "__main__":
    main()
