# MONET 2027: paper format and how to draw its figures

Checked 24 December 2026. **Target:** *Mobile Networks and Applications* (Springer, journal 11036), collection
"Trustworthy and Efficient Time-Series Intelligence at the Mobile Edge", deadline **31 March 2027**.

Springer's site was down (HTTP 503) that day, so the journal rules below come from search-engine extracts of the
[official guidelines](https://link.springer.com/journal/11036/submission-guidelines), not from the full page. Reread that
page before submitting. Not confirmed: reference style, single or double blind review, titles inside figures.

## 1. Paper format

| Item | Rule | CER draft of 12 Dec |
|---|---|---|
| Length | 8-12 pages, never more than 12 | 12: a new figure must replace something |
| Abstract | 150-250 words | about 210, ok |
| Keywords | 4-6 | 6, ok |
| Template | Springer Nature LaTeX, `\documentclass[pdflatex,iicol,sn-mathphys-num]{sn-jnl}` | ok |
| Page | A4, text 160 x 216 mm, two 76 mm columns, 8 mm gap, 10 pt body, 8 pt captions (measured) | |
| Author contributions, competing interests | Typed into the submission site; only that version is published | still "pending" |
| Sources | Editable files needed at every round; Springer's LaTeX FAQ wants one flat folder | uses subfolders |

## 2. Figure rules

| Rule from MONET | What to do | CER draft |
|---|---|---|
| Lettering 8-12 pt at final size | `\lab` (8 pt) for everything | 5-7 pt in places |
| Helvetica or Arial suggested | Helvetica is the kit's default (section 5) | Computer Modern |
| Lettering contrast at least 4.5:1 | Black text on colours. White passes only on blue `#0072B2` and gray `#6E6E6E` | white on green is 3.4:1 |
| Never rely on colour alone | Label every bar or line directly | ok |
| Lines at least 0.3 pt | 0.4 pt grid, 0.5 pt axes, 0.9 pt or more for data | ok |
| Parts are (a), (b), lowercase | `\panel{x,y}{a}{title}` | ok |
| Caption: bold "Fig. 1", no full stop at the end, no mention of colour | The class sets the bold; drop the last full stop | all three end with one |
| Vector art, fonts embedded, files named `Fig1`, RGB | Standalone PDF for pdflatex. EPS is the preferred vector format; export below | names differ |
| Bitmaps: line art 1200 dpi, photos 300 dpi | Avoid bitmaps for plots | ok |
| Generative-AI images: generally not allowed by Springer Nature | Draw with code | ok |

The guidelines give 84 mm and 174 mm as widths for large journals. This template's column is 76 mm and its text is 160 mm.
Draw at 76 or 160 so nothing is rescaled.

## 3. Efficient way to draw

**Python computes, LaTeX draws, the script checks.** This is the pattern of the DIA paper's figures.

1. Write the one sentence the figure must prove. If a table proves it better, use a table.
2. Choose the width: one column (76 mm) by default, 160 mm only for an overview or two panels.
3. Data figure: a small Python script reads the result CSVs, asserts nothing is missing, writes `data/figN-*`.
4. Draw in `FigN.tex`, starting from the closest example here.
5. Run `./build.sh`, then look at the PDF at 100 % zoom. The script cannot see labels that overlap inside the figure.
6. `\includegraphics{FigN}` with **no width option**, so 8 pt stays 8 pt.

| Figure | Tool |
|---|---|
| Overview, pipeline, timeline | TikZ: `Fig1.tex` here, or `JSA-AEiC 2027/DIA-reproduction/manuscript/figs/fig_arch.tex` for boxes and a timeline |
| Bars, dots, lines from CSVs | pgfplots: `Fig3.tex`. Needs only TeX Live and Python |
| Many series, log or broken axes, statistics | matplotlib with the project's `shared/paperstyle.py`, after the two changes in section 5 |

Traps already met:
- Inside `sn-jnl`, `\footnotesize` is 7 pt and `\scriptsize` is 9 pt (`VISUAL_STYLE.md` says 8). Use `\lab`, and draw in a
  standalone file, never inline.
- A fixed `use as bounding box` hides clipped text. Set a minimum size instead; overflow then fails the width check.
- The draft redefines `figure` as full width. Use `columnfigure` for one column.

## 4. What makes it a good figure

- One message per panel, and the highlight colour only on the contribution. In Fig. 1 that is the single blue box.
- One colour per thing across the whole paper: blue proposed, green observed-only, orange mixture, purple teacher,
  vermilion risk, gray baseline.
- Labels on the marks instead of a legend. Show every seed, plus the mean.
- Say in the plot which direction is better, and put the unit on the axis.
- Height about 40-55 mm: the 12-page limit makes vertical space the real cost.

## 5. Lettering font: Helvetica

Decided 24 December 2026: figures use Helvetica, as MONET suggests. This overrides the "same font as the paper" rule in the
project's `VISUAL_STYLE.md`. Body text and captions stay in the template's font. All figures of the paper must match, so the
draft's three Computer Modern figures need converting before submission. `./build.sh --serif` still builds the old look.

For matplotlib, change `shared/paperstyle.py` like this (not run yet, matplotlib is not installed on this machine):
- `"font.family": "sans-serif"`, and add `\usepackage{helvet}\renewcommand{\familydefault}{\sfdefault}\usepackage{sansmath}\sansmath`
  to `text.latex.preamble`.
- Raise the 7 pt ticks and legend to 8.

## 6. Files

- `monetfig.tex`: shared sizes, colours, styles. `build.sh`: builds and checks every `Fig*.tex`.
- `Fig1.tex`, `Fig3.tex`: redrawn examples of the draft's Figures 1 and 3. The draft itself is unchanged.
- `icons/`: IBM Carbon pictograms (Apache-2.0). Credit them in the caption or acknowledgements.

EPS export, if the portal asks for it: `gs -dSAFER -dBATCH -dNOPAUSE -sDEVICE=eps2write -o Fig3.eps Fig3.pdf`
