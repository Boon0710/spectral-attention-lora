#!/bin/sh
# Build a report folder (default: this folder) with the lecturer's template locally,
# because Overleaf's free plan times out on it. Uses the official TeX Live image
# (pdfLaTeX + biber via latexmk, the same engines Overleaf uses).
#   sh build.sh [folder]      -> <folder>/main.pdf, log in <folder>/build/main.log
set -eu
here=$(cd "$(dirname "$0")" && pwd)
dir=$(cd "${1:-$here}" && pwd)
image=texlive/texlive:latest
docker run --rm -v "$dir":/work -w /work "$image" \
  latexmk -pdf -interaction=nonstopmode -halt-on-error -outdir=build main.tex
cp "$dir/build/main.pdf" "$dir/main.pdf"
docker run --rm "$image" sh -c 'pdflatex --version | head -1; biber --version'
