# Calculations and validation

This directory combines the calculation files from the two original papers. It has two parts:

- `notebooks/`: the author's hand-made Jupyter notebooks. They contain the symbolic derivations of every result in the paper, the symbolic assertion checks made along the way, and the plotting code for all figures. They are supported by the helpers `weierstrass_modified.py` and `wpk.py`.
- `ai_numerical_checks/`: AI-generated scripts providing additional numerical checks of the notebook results. They include high-precision residual checks and comparisons with direct numerical integration.

The archived source directories are not runtime dependencies and must not be edited.

## Notebooks

The notebooks include their saved outputs and manual calculations.

| Source | Notebook |
| --- | --- |
| FWM code | `Four Wave Mixing Case.ipynb` |
| FWM code | `The canonical coordinates of FWM.ipynb` |
| FWM code | `Numeric plots for four-wave mixing.ipynb` |
| FWM notes | `Mobius transforms and invariance.ipynb` |
| Coupler code | `The Coherent Coupler system of Jensen.ipynb` |
| Coupler code | `The general 2 mode case of the coherent coupler.ipynb` |
| Coupler code | `Numeric plots for the coherent coupler.ipynb` |
| Coupler code | `Degenerate FWM to coherent coupler transform check.ipynb` |
| Coupler code | `The projection from degenerate FWM to the coherent coupler.ipynb` |
| Coupler code | `The connection between a 2-mode coupler and a 2-mode multimode system.ipynb` |
| Coupler code | `The connection between a 2-mode coupler and a polarisation system.ipynb` |

`source-manifest.json` records original paths, destination paths and copy-time SHA-256 hashes of the notebooks and code. Shared `weierstrass_modified.py`, `wpk.py`, `__init__.py` and `requirements.txt` were identical between the two papers and are included once. The manifest contains both source records for shared files.

`weierstrass_modified.py` is derived from [pyweierstrass](https://github.com/stla/pyweierstrass) by Stéphane Laurent, with adjustments made by G. Hesketh in 2024. It evaluates the Weierstrass functions through Jacobi theta functions from mpmath. Unlike the rest of the repository (CC0 1.0), it is licensed under GPL-3.0-only; the licence text is in `notebooks/LICENSE-GPL-3.0.txt`.

### Interactive use

Launch notebooks with `notebooks/` as the working directory so the local helper imports resolve.

`Numeric plots for the coherent coupler.ipynb` writes Fig. 2 to `josa-b-latex/plots/coupler/`. The FWM notebook's `../latex/plots/` export paths are not working destinations; use the command below for the FWM figures.

The exploratory `Mobius transforms and invariance.ipynb` retains a historical `numerical_evaluation.weierstrass_modified` import. That package is not provided here; its direct counterpart is the local `weierstrass_modified.py`. No import shim or notebook edit has been introduced. This exploratory notebook is preserved as calculation history and is not part of the current audited execution path.

Not every historical notebook runs from a fresh kernel. Use the numerical checks below for reproducible runs.

## AI-generated numerical checks

Run from the repository root using `.venv/bin/python`; the commands are also listed in the root README. The scripts import the helpers from `notebooks/` and read notebook cells without rewriting them.

| Script | Checks |
| --- | --- |
| `audit_initial.py` | FS identity and Wronskian/Lamé checks for the FWM envelopes. |
| `audit_final.py` | Exact symbolic checks of the transformations; all eight normal-form envelopes at 60-digit precision. |
| `audit_cubic.py` | Cubic-case envelopes with nonzero $\Lambda_{1,j}$ for both $b_2$ signs, against the mode equations, DOP853 and the notebook evaluator. |
| `audit_coupler.py` | Coupler envelopes, the ratio projection, matched invariants, and lifted Wronskians and potentials. |
| `audit_numeric_notebook.py` | Executes the numerical notebook's examples in memory; `--figures` regenerates the two FWM figures. |
| `projection_numeric_check.py` | Independent integration of the degenerate-FWM and gauged-coupler systems, compared through the ratio map. |
| `check_real_integrability.py` | Review point M3: on the physical slice the integrals are real, in involution for the restricted real symplectic form, independent, with compact level sets; the notebook's physical coefficients lie on that slice. |
| `check_normal_form_chart.py` | Review point M6: the hat, bar and tilde Hamiltonians; the reciprocal gauge reproduces the hat system but is not symplectic; on physical paths two roots are never reached, so the normalisation is finite along the whole path. |
| `check_coupler_lift.py` | Review point M8: the S9.2 lift for random complex couplers and every root, checked at 30 digits; rank and scaling symmetry of the matching conditions. |
| `check_singular_curves.py` | Review point M4: on singular curves (double or triple root of the quartic), the envelope formulas with the elementary forms of $\wp$, $\zeta$, $\sigma$ solve the mode equations, including a physical separatrix and a physical periodic case; which constants can diverge; convergence of the elliptic constants and envelopes as the singular curve is approached; the normal form on the same curves (mapped trajectories against the parameter-free envelopes, Baker–Akhiezer, Wronskian, Lamé and Abel relations, physical charts). |
| `check_quasiperiodicity.py` | Review point M5: quasiperiodicity multipliers of the Baker–Akhiezer function; on physical trajectories, the constant unimodular per-period multipliers $M_j$ of the envelopes (Supplement S8.1), against the envelope evaluator and direct integration, for every root choice of $\lambda_1$. |
| `fwm_high_precision.py` | Extended-precision (default 40-digit) evaluation of the general FWM envelope solution from the manuscript's formulas, with checks of the normalisation constant and of the mode-equation residual. |
| `parameter_sweep.py` | Seeded random sweep: physical and complex FWM (40-digit envelopes from `fwm_high_precision.py`, and for comparison the numerical notebook's own double-precision evaluator), physical asymmetric couplers, the projection, and near-degenerate elliptic curves, against direct integration. Writes `parameter_sweep_results.json` and `parameter_sweep_results.md`. |

`projection_numeric_check.py` independently integrates the six-component degenerate-FWM system and the four-component gauged coupler, then compares the projected source fields with the target fields at 501 points over `0 <= z <= 8`. It uses the manuscript's asymmetric physical-coupler initial data, verifies initial invariant matching at 70 digits, and repeats the double-precision integration with tighter tolerances. It prints the matching constants, initial states, errors, invariant drifts and library versions as JSON, without evaluating elliptic envelopes or importing the other checks. The tight-run maximum absolute difference is approximately `1.6e-12`, compared with `6.2e-11` at looser tolerances. This is a discrepancy between two independently integrated solutions, not a bound on either integration's error.

To regenerate the FWM figures without changing notebook files:

```sh
MPLCONFIGDIR=/tmp/fwm-coupler-matplotlib .venv/bin/python code/ai_numerical_checks/audit_numeric_notebook.py --figures
```

The FWM runner writes its original figure filenames to `josa-b-latex/plots/`.
