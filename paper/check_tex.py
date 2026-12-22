#!/usr/bin/env python3
"""Fail if paper.tex or the generated fragments contain control characters other than newline and tab
(a carriage return is fine only as part of a CRLF line ending).

A stray carriage return is what a mangled backslash-r in "\\ref" looks like ("Section ef{sec:setup}" in the PDF);
this catches it before the PDF is built.
    python paper/check_tex.py
"""
import glob, os, re, sys

here = os.path.dirname(os.path.abspath(__file__))
bad = 0
for p in [os.path.join(here, "paper.tex")] + sorted(glob.glob(os.path.join(here, "generated", "*.tex"))):
    b = open(p, "rb").read()
    for m in re.finditer(rb"[\x00-\x08\x0b\x0c\x0e-\x1f]|\r(?!\n)", b):
        line = b.count(b"\n", 0, m.start()) + 1
        print(f"{os.path.basename(p)}:{line}: control character {b[m.start()]:#04x} near {b[max(0, m.start() - 30):m.start() + 20]!r}")
        bad += 1
sys.exit(1 if bad else 0)
