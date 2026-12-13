# Four-wave mixing and coherent couplers

Working repository for a combined paper on elliptic complex-envelope solutions, normal forms and the projection from degenerate four-wave mixing to coherent couplers.

## Layout

- `code/notebooks/`: the author's hand-made symbolic notebooks, with their symbolic assertion checks, plotting code and shared elliptic-function helpers.
- `code/ai_numerical_checks/`: AI-generated additional numerical checks of the notebook results.
- `josa-b-latex/`: the manuscript, supplement, bibliography databases, publisher template and figure assets; the sole working LaTeX directory.

The manuscript entry point is `josa-b-latex/fwm-and-coupler.tex`, accompanied by `josa-b-latex/supplement.tex`. The paper develops the FWM complex envelopes and their Baker–Akhiezer factors, then applies that analytic structure to the FWM normal form and the coherent-coupler projection. The supplement contains the FS determinant representations, Kronecker/theta formulas, detailed spectral calculations, parameter definitions and additional numerical material. Build both PDFs together so their cross-references resolve.

All 11 of the author's Jupyter notebooks, including the exploratory FWM notes notebook, are in `code/notebooks/`, and all figures are made from them. See `code/README.md` for provenance, historical paths and validation commands.

The repository reference for the combined work is [HeskethGD/fwm-and-coupler-paper](https://github.com/HeskethGD/fwm-and-coupler-paper).

## Python checks

Use Python 3.13 and install the existing dependencies from `requirements.txt`. The root `.venv` is the working environment; no environment from either archived paper is needed.

```sh
python3.13 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python code/ai_numerical_checks/audit_initial.py
.venv/bin/python code/ai_numerical_checks/audit_final.py
.venv/bin/python code/ai_numerical_checks/audit_cubic.py
.venv/bin/python code/ai_numerical_checks/audit_coupler.py
.venv/bin/python code/ai_numerical_checks/projection_numeric_check.py
MPLCONFIGDIR=/tmp/fwm-coupler-matplotlib .venv/bin/python code/ai_numerical_checks/audit_numeric_notebook.py
MPLCONFIGDIR=/tmp/fwm-coupler-matplotlib .venv/bin/python code/ai_numerical_checks/parameter_sweep.py
```

The parameter sweep takes about 20 minutes; add `--quick` for a short run that does not write the results file.

The notebook audit executes selected cells in memory without rewriting the notebook. Interactive use of the notebooks additionally needs IPython and a Jupyter front end in the chosen environment.

## LaTeX

Build from `josa-b-latex/` with a TeX installation containing `latexmk`, `pdflatex`, BibTeX and biber:

```sh
cd josa-b-latex
make
```

See `josa-b-latex/README.md` for figure paths and the current manuscript status.

## Licence

This repository is released under CC0 1.0, except `code/notebooks/weierstrass_modified.py`, which is derived from [pyweierstrass](https://github.com/stla/pyweierstrass) by Stéphane Laurent and licensed under GPL-3.0-only (see `code/notebooks/LICENSE-GPL-3.0.txt`). Details are in `LICENSE`.
