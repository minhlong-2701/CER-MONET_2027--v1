#!/bin/bash
# Build every Fig*.tex and check it against the MONET artwork rules.  ./build.sh [--serif]
# Lettering is Helvetica. --serif: the paper's Computer Modern, written to Fig*-serif.pdf.
set -euo pipefail
cd "$(dirname "$0")"
sfx=""; def=""
[[ "${1:-}" == "--serif" ]] && { sfx="-serif"; def='\def\figserif{1}'; }
python3 fig3_data.py
tmp=$(mktemp -d); trap 'rm -rf "$tmp"' EXIT
one() {
  local f=$1 job=$1$sfx
  pdflatex -interaction=nonstopmode -halt-on-error -output-directory "$tmp" -jobname "$job" "$def\\input{$f}" > "$tmp/$job.out" 2>&1 \
    || { grep -A4 '^!' "$tmp/$job.out"; return 1; }
  cp "$tmp/$job.pdf" .
  local info w
  info=$(gs -q -dSAFER -dNODISPLAY -dNOPAUSE -dBATCH -dPDFINFO "$job.pdf" 2>&1)
  w=$(sed -nE 's/.*MediaBox: \[0 0 ([0-9.]+) ([0-9.]+)\].*/\1 \2/p' <<< "$info" | awk '{printf "%.1f x %.1f", $1*25.4/72, $2*25.4/72}')
  echo "$job: $w mm"
  # MONET: figure width = one column (76 mm) or full text (160 mm) here; fonts embedded
  awk '{exit !(($1>75.7&&$1<76.3)||($1>159.7&&$1<160.3))}' <<< "$w" || { echo "  FAIL width is neither 76 nor 160 mm: something sticks out"; return 1; }
  if grep -E 'Type3|Not embedded|NOT embedded' <<< "$info"; then echo "  FAIL font"; return 1; fi
  # MONET: lettering 8-12 pt. Sizes are only ever set through \lab/\labb.
  if grep -nE '\\(tiny|scriptsize|footnotesize|small|resizebox|scalebox)' "$f.tex"; then echo "  FAIL size command, use \\lab"; return 1; fi
}
pids=(); for f in Fig[0-9]*.tex; do one "${f%.tex}" & pids+=($!); done
rc=0; for p in "${pids[@]}"; do wait "$p" || rc=1; done; exit $rc
