"""Shared plotting style for the three MONET papers (sn-jnl, two-column, Computer Modern).

Usage in a figure script:
    import sys; sys.path.insert(0, str(ROOT / 'shared'))
    from paperstyle import apply, COL, TEXT, C, finish
    apply()
    fig, ax = plt.subplots(figsize=(COL, 1.9))
    ...
    finish(fig, out_pdf)          # tight bbox, vector PDF, embedded CM Type-1 fonts

Rules: figures are drawn at their final printed width (COL or TEXT) and never rescaled in LaTeX
(\\includegraphics without width scaling, or width=\\linewidth that equals the drawn width), so
8 pt in the script is 8 pt on the page, matching the paper's caption/footnote size.
"""
import matplotlib
matplotlib.use("pdf")
import matplotlib.pyplot as plt

PT = 1 / 72.27                  # TeX point in inches
COL = 216.24 * PT               # sn-jnl iicol \columnwidth  (~3.0 in, 76 mm)
TEXT = 455.24 * PT              # sn-jnl \textwidth           (~6.3 in, 160 mm)

# Okabe-Ito colour-blind-safe palette, shared with the TikZ Figure 1 (fig1-style.tex).
C = dict(
    blue="#0072B2",      # client / data / proposed-method primary series
    vermil="#D55E00",    # risk, attacker, cost, failing cells
    green="#009E73",     # method / passing cells
    orange="#E69F00",    # selected / highlighted alternative
    sky="#56B4E9",       # secondary series
    purple="#CC79A7",    # tertiary series
    gray="#6E6E6E",      # controls, baselines, references
    light="#D9D9D9",     # grid, de-emphasised context
    black="#000000",
)
CYCLE = [C["blue"], C["vermil"], C["green"], C["orange"], C["sky"], C["purple"], C["gray"]]


def apply():
    plt.rcParams.update({
        "text.usetex": True,
        "text.latex.preamble": r"\usepackage{amsmath}\usepackage{amssymb}",
        "font.family": "serif",
        "font.size": 8,
        "axes.titlesize": 8,
        "axes.labelsize": 8,
        "legend.fontsize": 7,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "axes.linewidth": 0.5,
        "axes.edgecolor": "#333333",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": C["light"],
        "grid.linewidth": 0.4,
        "axes.axisbelow": True,
        "axes.prop_cycle": matplotlib.cycler(color=CYCLE),
        "lines.linewidth": 1.0,
        "lines.markersize": 3,
        "patch.linewidth": 0.5,
        "xtick.major.width": 0.5,
        "ytick.major.width": 0.5,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "legend.frameon": False,
        "legend.handlelength": 1.4,
        "legend.borderaxespad": 0.2,
        "axes.titlepad": 3,
        "axes.labelpad": 2,
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "pdf.fonttype": 42,
    })


def panel_label(ax, s, x=-0.02, y=1.02):
    """Bold (a)/(b) label at the top-left of a panel, in the paper's font."""
    ax.text(x, y, rf"\textbf{{({s})}}", transform=ax.transAxes, ha="right", va="bottom", fontsize=8)


def finish(fig, path, **kw):
    fig.savefig(path, bbox_inches="tight", pad_inches=0.01, **kw)
    plt.close(fig)
