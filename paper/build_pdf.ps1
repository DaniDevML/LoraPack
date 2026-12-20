# Builds paper.pdf from paper.tex.
# Needs one of: Tectonic (https://tectonic-typesetting.github.io), or a TeX distribution with pdflatex
# (TeX Live / MiKTeX). Requires the IEEEtran class, TikZ and pgfplots, which both provide.
# Usage (PowerShell):  .\paper\build_pdf.ps1
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
Push-Location $here
try {
  if (Get-Command tectonic -ErrorAction SilentlyContinue) {
    tectonic -X compile paper.tex
  } elseif (Get-Command pdflatex -ErrorAction SilentlyContinue) {
    pdflatex -interaction=nonstopmode paper.tex
    pdflatex -interaction=nonstopmode paper.tex   # second pass resolves references
  } else {
    throw 'Neither tectonic nor pdflatex was found on PATH.'
  }
} finally { Pop-Location }
