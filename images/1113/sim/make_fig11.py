"""Figure 11: start-up, first microsecond and steady state for
line only vs line + L_in vs line + L_in || R_p  (D = 0.512).

Run from images/1113/sim (needs ngspice on PATH, ~3 min):  python make_fig11.py
"""

import os
import pickle
from multiprocessing import Pool
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

import analytic as an
import spice as sp

OUT = os.environ.get("FIG_OUT", str(Path(__file__).resolve().parent.parent))
CACHE = Path(__file__).resolve().parent / "runs_fig11.pkl"
SURF, INK, INK2, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#8a8984", "#e4e3df"
BLUE, YELLOW, AQUA = "#2a78d6", "#eda100", "#1baf7a"
D, FS = 0.512, 2e6
us = 1e6

mpl.rcParams.update({
    "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK2, "xtick.color": INK2,
    "ytick.color": INK2, "text.color": INK, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False,
    "font.size": 10.5, "axes.titlesize": 11.5, "axes.titleweight": "bold",
    "axes.titlelocation": "left", "legend.frameon": False, "lines.linewidth": 2,
    "mathtext.fontset": "dejavusans",
})

CASES = [("none", BLUE, "line only"),
         ("L", YELLOW, "line + L$_{in}$ = 0.5 µH only"),
         ("LR", AQUA, "line + L$_{in} \\parallel$ R$_p$ (0.5 µH $\\parallel$ 47 Ω)")]
FILT = {"none": False, "L": "L", "LR": True}


def z_filter(s, kind):
    if kind == "none":
        return 0 * s
    if kind == "L":
        return s * sp.L_IN
    return s * sp.L_IN * sp.R_P / (sp.R_P + s * sp.L_IN)


def steady(t, fs, kind, K=None):
    """Exact periodic steady-state input current with any input element."""
    K = K or int(min(4000, 2.0e9 / fs))
    k = np.arange(1, K + 1)
    w = 2 * np.pi * fs
    s = 1j * w * k
    Dk = (1 - np.exp(-2j * np.pi * k * D)) / (2j * np.pi * k)
    Dk = Dk * np.sinc(k * fs * sp.T_EDGE) * np.exp(-1j * w * k * sp.T_EDGE / 2)
    Y0, _ = an._plant(s, "line", False)           # 1 / (R_sw + Z_line)
    Ik = sp.E * Dk / (1 / Y0 + z_filter(s, kind))
    i_dc = sp.E * D / (sp.R_SW + sp.R_LUMP + sp.R_LOAD)
    return i_dc + 2 * np.real(np.exp(1j * np.outer(t, w * k)) @ Ik)


def work(kind):
    sp.N_SEC = 200
    return kind, sp.run(model="line", D=D, fs=FS, filt=FILT[kind], maxstep=0.2e-9)


def get_runs():
    if CACHE.exists():
        return pickle.load(open(CACHE, "rb"))
    with Pool(2) as p:
        res = dict(p.map(work, [c[0] for c in CASES]))
    pickle.dump(res, open(CACHE, "wb"))
    return res


def worst_L_only():
    """Switching frequency where L-only is worst (3rd harmonic on its shifted resonance)."""
    f = np.linspace(4.2e6, 4.6e6, 4001)
    k = np.arange(1, 61)
    s = 2j * np.pi * np.outer(f, k)
    a = 2 * np.abs(np.sin(np.pi * k * D)) / (np.pi * k)
    Y0, _ = an._plant(s, "line", False)
    I = sp.E * a / np.abs(1 / Y0 + z_filter(s, "L"))
    r = np.sqrt(np.sum(I**2, axis=1) / 2)
    return f[r.argmax()]


def main():
    R = get_runs()
    fig, axs = plt.subplots(4, 1, figsize=(10.5, 17.5), gridspec_kw={"hspace": 0.78})

    ax = axs[0]
    for kind, c, lab in CASES:
        r = R[kind]
        m = sp.steady_metrics(r, FS, n_periods=8)
        ax.plot(r["t"] * us, r["v"], color=c, lw={"none": 2.2, "L": 3.4, "LR": 1.4}[kind],
                ls="--" if kind == "LR" else "-", label=f"{lab}  →  {m['Vavg']:.2f} V")
    ax.set(xlim=(0, 60), xlabel="time t in µs", ylabel="output voltage $v_{out}$ in V",
           title="(a) Start-up of $v_{out}$: L$_{in}$ adds 0.5 µH in series, so the ringing slows slightly\n"
                 "      (L only and L$\\parallel$R overlap: at 134 kHz, L$_{in}$ shorts out R$_p$)")
    ax.legend(loc="lower right", fontsize=9.5)

    ax = axs[1]
    for kind, c, lab in CASES:
        r = R[kind]
        ax.plot(r["t"] * us, r["i"], color=c, lw=1.5, label=lab)
    tau = sp.LEN * np.sqrt(sp.LP * sp.CP)
    for k in range(1, 17):
        ax.axvline(2 * k * tau * us, color=GRID, lw=1, zorder=0)
    z0 = np.sqrt(sp.LP / sp.CP)
    ax.text(0.99, 0.04, f"first step:  line only E/Z$_0$ = {12/z0:.2f} A   ·   "
            f"L$\\parallel$R  E/(R$_p$+Z$_0$) = {12/(sp.R_P+z0):.2f} A   ·   L only: none (L blocks the edge)\n"
            f"vertical lines: every 2τ = {2*tau*1e9:.0f} ns", transform=ax.transAxes,
            ha="right", fontsize=8.5, color=INK2)
    ax.set(xlim=(0, 1.0), ylim=(-0.3, 4.5), xlabel="time t in µs", ylabel="input current $i(0,t)$ in A",
           title="(b) First microsecond: L$_{in}$ smooths the steps; R$_p$ also damps the ringing on each step")
    ax.legend(loc="upper left", fontsize=9.5)

    for ax, fs, why in ((axs[2], FS, "2 MHz (LTspice open loop)"),
                        (axs[3], worst_L_only(), None)):
        T = 1 / fs
        n = 2 if fs == FS else 3
        t = np.linspace(0, n * T, 4000)
        for k in range(n):
            ax.axvspan(k, k + D, color="#f0f0ec", zorder=0)
        for kind, c, lab in CASES:
            i = steady(t, fs, kind)
            ax.plot(t / T, i, color=c, lw=1.5 if kind != "LR" else 2.2,
                    label=f"{lab}  ·  RMS ripple {i.std()*1e3:,.0f} mA")
        if fs == FS:
            r = R["none"]
            sel = r["t"] >= r["t"][-1] - 2 * T
            ax.plot((r["t"][sel] - (r["t"][-1] - 2 * T)) / T, r["i"][sel], color=INK, lw=0.9,
                    ls=(0, (3, 2)), label="line only, ngspice (check)")
        ax.axhline(0, color=MUTED, lw=1)
        ax.set_xlim(0, n)
        ax.set_xlabel("time in PWM periods  t / T   (shaded = switch on)")
        ax.set_ylabel("input current $i(0,t)$ in A")
        ax.legend(loc="upper left", bbox_to_anchor=(0, -0.2), ncol=2, fontsize=9)
        if why:
            ax.set_title(f"(c) Steady state at f$_s$ = {why}: both input elements remove the ~17 MHz ringing")
        else:
            ax.set_title(f"(d) Steady state at f$_s$ = {fs/1e6:.2f} MHz: 3·f$_s$ = {3*fs/1e6:.1f} MHz lands on "
                         "the L-only resonance, so L alone rings hard")
    fig.suptitle("Line only vs. L$_{in}$ only vs. L$_{in} \\parallel$ R$_p$  ·  open loop, D = 0.512, R = 10 Ω",
                 x=0.0, ha="left", fontsize=13.5, fontweight="bold", y=0.925)
    axs[-1].text(0.0, -0.52, "(a), (b) and the dashed trace in (c): ngspice transient, line as 200 RLC sections. "
             "Solid traces in (c), (d): exact periodic steady state (paper Eq. 20 line).\nIdeal synchronous switch "
             "(E = 12 V, 1 ns edges, R$_{sw}$ = 25 mΩ).", fontsize=8.5, color=MUTED, transform=axs[-1].transAxes, va="top")
    os.makedirs(OUT, exist_ok=True)
    fig.savefig(f"{OUT}/11_input_element_startup_and_steady_state.png", dpi=200, bbox_inches="tight")
    print("saved 11_input_element_startup_and_steady_state.png")
    for kind, _, _ in CASES:
        m = sp.steady_metrics(R[kind], FS, n_periods=8)
        print(kind, f"Vavg {m['Vavg']:.3f} Vmax {R[kind]['v'].max():.2f} spice ripple {m['Irms_ripple']*1e3:.0f}")


if __name__ == "__main__":
    main()
