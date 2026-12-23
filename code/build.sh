#!/bin/sh
# Compile the paper with its saved figures. Only main.pdf is written back.
set -eu
cd "$(dirname "$0")/.."
root=$PWD
tmp=$(mktemp -d "${TMPDIR:-/tmp}/kinetic-build.XXXXXXXX")
trap 'rm -rf "$tmp"' EXIT
mkdir "$tmp/figures"
cp main.tex bibtex.bib "$tmp/"
cp figures/iterations_*.pdf "$tmp/figures/"
(
    cd "$tmp"
    pdflatex -interaction=nonstopmode -halt-on-error main.tex
    bibtex main
    pdflatex -interaction=nonstopmode -halt-on-error main.tex
    pdflatex -interaction=nonstopmode -halt-on-error main.tex
    pdflatex -interaction=nonstopmode -halt-on-error main.tex
) > "$tmp/build.log" 2>&1 || { tail -60 "$tmp/build.log"; exit 1; }
if grep -Ei 'undefined references|undefined citations|Citation .* undefined|Reference .* undefined|multiply defined|Label.*may have changed|Overfull|^!' "$tmp/main.log"; then
    exit 1
fi
cp "$tmp/main.pdf" "$root/main.pdf"
echo "Built $root/main.pdf"
