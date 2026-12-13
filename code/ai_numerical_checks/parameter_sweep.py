"""Randomised parameter sweep of the analytic reconstructions against direct integration.

Run from the repository root:
    .venv/bin/python code/ai_numerical_checks/parameter_sweep.py [--quick | --report-only]

Groups (all seeded, so the sweep is reproducible):
  fwm_physical  Random fibre parameters. The FWM numerical notebook's physical setup
                and DOP853 integration are executed in memory (cell 43 with its
                constants replaced). The envelope solution is evaluated at 40 digits
                by fwm_high_precision.FWMSolution and, for comparison, by the
                notebook's own double-precision evaluator.
  fwm_complex   Random complex initial data and coefficients for the complexified
                system, integrated by the same notebook cells as case 1 and evaluated
                in the same two ways.
  coupler       Random physical asymmetric couplers; the coupler envelope
                reconstruction (audit_coupler.make_solution) against DOP853.
  projection    The same couplers; degenerate FWM and gauged coupler integrated
                independently and compared through the ratio map
                (projection_numeric_check).
  near_degenerate
                (a) the manuscript's asymmetric coupler with its input fields scaled
                from weak to strong power, where the normalised discriminant tends to
                zero at both ends; (b) the symmetric coupler approaching its critical
                power, where the discriminant changes sign.

For each FWM case the 40-digit solution is also checked against the manuscript's
normalisation (C_j D_j = W_j sigma(z1)^2/sigma(nu_j)^2) and by its residual in the
mode equations at two points.

Two diagnostics then locate the error where accuracy drops: the physical FWM case
with the largest notebook-evaluator error (integration spread over tolerances and
step sizes, and sensitivity of both solutions to a 1e-15 input change), and the
symmetric coupler close to critical power (equation residual of the elliptic
solution and DOP853 spread between tolerances).

The normalised discriminant is |g2^3-27 g3^2|/(|g2|^3+27|g3|^2); it vanishes for a
singular curve. Per-case results are written to parameter_sweep_results.json and a
summary to parameter_sweep_results.md next to this script (--report-only rebuilds
the summary from the JSON); aggregates are printed. The notebooks are not modified.
"""
import contextlib
import io
import json
import math
import os
import sys
import time
from pathlib import Path

import mpmath
import numpy as np
import scipy
import sympy
from mpmath import mp
from scipy.integrate import solve_ivp

from fwm_high_precision import FWMSolution

HERE = Path(__file__).resolve().parent
NOTEBOOK_DIR = HERE.parent / 'notebooks'
NOTEBOOK = NOTEBOOK_DIR / 'Numeric plots for four-wave mixing.ipynb'
SEED = 20261209
# The notebook's physical example passes tolerances tuned to that case to its
# double-precision pre-checks of the inverted elliptic data (cells 47-49). The
# sweep effectively disables them (tolerance 1) so that every case reaches the
# decisive comparison with direct integration; an inaccurate inversion, as on
# nearly singular curves, then shows up in the final error.
PRECHECK_TOLERANCES = dict(wp=1.0, wpp=1.0, unity=1.0, ratio=1.0)
DISCRIMINANT_SPLIT = 1e-4
HIGH_PRECISION_DPS = 40
NOTEBOOK_DPS = 15  # mpmath's default, as in the notebook


def normalised_discriminant(g2, g3):
    g2, g3 = complex(g2), complex(g3)
    return abs(g2**3 - 27 * g3**2) / (abs(g2)**3 + 27 * abs(g3)**2)


def summarise(cases):
    ok = [case for case in cases if case['status'] == 'ok']
    errors = np.array([case['error'] for case in ok])
    failures = {}
    for case in cases:
        if case['status'] != 'ok':
            failures[case['status']] = failures.get(case['status'], 0) + 1
    summary = dict(attempted=len(cases), succeeded=len(ok), failures=failures)
    if len(ok):
        summary.update(median_error=float(np.median(errors)), max_error=float(np.max(errors)))
    for key in ['notebook_error', 'ode_residual', 'normalisation_error']:
        values = [case[key] for case in ok if key in case]
        if values:
            summary[f'median_{key}'], summary[f'max_{key}'] = float(np.median(values)), float(np.max(values))
    discriminants = [case['normalised_discriminant'] for case in ok if 'normalised_discriminant' in case]
    if discriminants:
        summary['min_normalised_discriminant'] = float(min(discriminants))
        for label, keep in [('above', lambda x: x >= DISCRIMINANT_SPLIT), ('below', lambda x: x < DISCRIMINANT_SPLIT)]:
            subset = [case for case in ok if keep(case['normalised_discriminant'])]
            if subset:
                split = dict(count=len(subset))
                for key in ['error', 'notebook_error']:
                    if key in subset[0]:
                        values = [case[key] for case in subset]
                        split[f'median_{key}'], split[f'max_{key}'] = float(np.median(values)), float(np.max(values))
                summary[f'{label}_{DISCRIMINANT_SPLIT:g}'] = split
    return summary


# ---------------------------------------------------------------- FWM notebook

class Notebook:
    """Executes cells of the FWM numerical notebook in one namespace, without rewriting it."""

    def __init__(self):
        os.chdir(NOTEBOOK_DIR)
        os.environ.setdefault('MPLBACKEND', 'Agg')
        sys.path.insert(0, str(NOTEBOOK_DIR))
        self.cells = json.loads(NOTEBOOK.read_text())['cells']
        self.ns = {'__name__': '__sweep__'}
        for index in [1, 2, *range(4, 23), 40, 41]:
            self.run(index)

    def source(self, index):
        lines = ''.join(self.cells[index]['source']).splitlines()
        return '\n'.join(line for line in lines
                         if not line.lstrip().startswith('%')
                         and not line.startswith('from IPython.')
                         and not line.startswith('InteractiveShell.'))

    def run(self, index, replacements=()):
        source = self.source(index)
        for old, new in replacements:
            assert old in source, f'cell {index}: {old!r} not found'
            source = source.replace(old, new)
        with contextlib.redirect_stdout(io.StringIO()):
            exec(compile(source, f'{NOTEBOOK.name}:cell-{index}', 'exec'), self.ns)

    def high_precision(self, prefix, z):
        """Evaluate the notebook case's initial data and coefficients with FWMSolution on the grid z."""
        ns = self.ns
        u, v, mu, a = ns['u'], ns['v'], ns['mu'], ns['a']
        initial, coefficients = dict(ns[f'{prefix}_u_v_0_init_vals']), dict(ns[f'{prefix}_a_params'])
        with mp.workdps(HIGH_PRECISION_DPS):
            solution = FWMSolution([complex(initial[u(0, mu[j])]) for j in range(1, 5)],
                                   [complex(initial[v(0, mu[j])]) for j in range(1, 5)],
                                   [complex(coefficients[a[j]]) for j in range(1, 5)],
                                   [[complex(coefficients[a[j, k]]) for k in range(1, 5)] for j in range(1, 5)])
            fields = np.array([[complex(x) for x in row] for row in solution.evaluate(z)]).T
            checks = dict(normalised_discriminant=solution.normalised_discriminant,
                          normalisation_error=float(solution.normalisation_error),
                          ode_residual=solution.ode_residual([z[1], z[len(z) // 2]]))
        return fields, checks


def fwm_physical_case(notebook, params):
    offsets = [-1.0, 1.0, -params['q'], params['q']]
    replacements_43 = [
        ('omega_spacing = 2*np.pi*100e9', f"omega_spacing = 2*np.pi*{params['spacing_hz']!r}"),
        ('np.array([-1.0, 1.0, -3.0, 3.0])', f'np.array({offsets!r})'),
        ('beta2_dispersion = -30e-27', f"beta2_dispersion = {params['beta2_s2_per_m']!r}"),
        ('effective_area = 10e-12', f"effective_area = {params['area_m2']!r}"),
        ('P_freq_inits = np.array([1.0, 8.5, 0.4, 0.01])', f"P_freq_inits = np.array({params['powers_w']!r})"),
        ('phi_freq_inits = np.array([0.023, 0.65, 0.62, 1.95])', f"phi_freq_inits = np.array({params['phases']!r})"),
    ]
    with mp.workdps(NOTEBOOK_DPS):
        notebook.run(43, replacements_43)
        notebook.run(46)
        notebook.run(47, [('_wp_tolerance = 1e-5', f"_wp_tolerance = {PRECHECK_TOLERANCES['wp']!r}"),
                          ('_wpp_tolerance = 1e-4', f"_wpp_tolerance = {PRECHECK_TOLERANCES['wpp']!r}")])
        notebook.run(48, [('unity_check_tolerance=1e-9', f"unity_check_tolerance={PRECHECK_TOLERANCES['unity']!r}")])
        notebook.run(49, [('ratio_test_tolerance=1e-10', f"ratio_test_tolerance={PRECHECK_TOLERANCES['ratio']!r}")])
        notebook.run(50, [('case2_n_points_z = 1000', f"case2_n_points_z = {params['points']}")])
        for index in [51, 52, 53, 54]:
            notebook.run(index)
    ns = notebook.ns
    assert ns['case2_A_solution'].success
    notebook_analytic = np.array(ns['case2_As_ana'] + ns['case2_Acs_ana'])
    numeric = ns['case2_A_solution'].y
    scale = float(np.max(np.abs(numeric)))
    # The notebook's map from u, v to the physical fields (cell 53), applied to the 40-digit envelopes.
    uv, checks = notebook.high_precision('case2', ns['case2_z_eval'])
    carrier = ns['case2_inverse_carrier']
    analytic = (uv[ns['case2_physical_indices']] * np.array(ns['case2_u_v_norms_to_A'])[:, None]
                * np.concatenate([carrier, np.conj(carrier)]))
    return dict(error=float(np.max(np.abs(analytic - numeric))) / scale,
                notebook_error=float(np.max(np.abs(notebook_analytic - numeric))) / scale,
                field_scale=scale, length_m=float(ns['case2_z_end']), **checks)


def fwm_complex_case(notebook, params):
    ns = notebook.ns
    u, v, mu, a = ns['u'], ns['v'], ns['mu'], ns['a']
    ns['case1_u_v_0_init_vals'] = ([(u(0, mu[j + 1]), params['u0'][j]) for j in range(4)]
                                   + [(v(0, mu[j + 1]), params['v0'][j]) for j in range(4)])
    ns['case1_a_params'] = ([(a[j + 1], params['a'][j]) for j in range(4)]
                            + [(a[j + 1, k + 1], params['a_jk'][j][k]) for j in range(4) for k in range(4)])
    with mp.workdps(NOTEBOOK_DPS):
        for index in [26, 27, 29, 30, 31, 32, 33]:
            notebook.run(index)
    assert ns['case1_solution'].success
    notebook_analytic = np.concatenate([ns['case1_kron_sol_mpmath']['u_j_evals'], ns['case1_kron_sol_mpmath']['v_j_evals']])
    numeric = ns['case1_sol_scipy']
    scale = max(1.0, float(np.max(np.abs(numeric))))
    analytic, checks = notebook.high_precision('case1', ns['case1_z_eval'])
    return dict(error=float(np.max(np.abs(analytic - numeric))) / scale,
                notebook_error=float(np.max(np.abs(notebook_analytic - numeric))) / scale,
                field_scale=scale, length=float(ns['case1_z_end']), **checks)


def random_fwm_physical(rng):
    return dict(spacing_hz=float(rng.uniform(25e9, 200e9)),
                q=float(rng.uniform(1.5, 4.0)),
                beta2_s2_per_m=float(rng.choice([-1, 1]) * rng.uniform(5e-27, 60e-27)),
                area_m2=float(np.exp(rng.uniform(np.log(5e-12), np.log(80e-12)))),
                powers_w=[float(p) for p in np.exp(rng.uniform(np.log(0.01), np.log(10.0), 4))],
                phases=[float(p) for p in rng.uniform(0, 2 * np.pi, 4)],
                points=400)


def random_fwm_complex(rng):
    def complex_values(n):
        return [complex(x, y) for x, y in zip(rng.uniform(-1, 1, n), rng.uniform(-1, 1, n))]
    matrix = rng.uniform(-2, 2, (4, 4))
    matrix = (matrix + matrix.T) / 2
    return dict(u0=complex_values(4), v0=complex_values(4),
                a=[float(x) for x in rng.uniform(-1, 1, 4)],
                a_jk=[[float(x) for x in row] for row in matrix])


# ------------------------------------------------------------------- couplers

def coupler_invariants(u0, v0, aa, AA, mp):
    products = [u0[j] * v0[j] for j in range(2)]
    rho0 = -sum(products) / 2
    gamma = [p + rho0 for p in products]
    H = (-sum(aa[j] * products[j] for j in range(2))
         - sum(AA[j][k] * products[j] * products[k] / 2 for j in range(2) for k in range(2))
         + mp.fprod(u0) + mp.fprod(v0))
    b0 = H + sum(aa[j] * gamma[j] for j in range(2)) + sum(AA[j][k] * gamma[j] * gamma[k] / 2
                                                          for j in range(2) for k in range(2))
    b1 = -sum(aa) - sum(AA[j][k] * gamma[k] for j in range(2) for k in range(2))
    b2 = sum(sum(row) for row in AA) / 2
    d = [b0 * b0 - 4 * mp.fprod(gamma), 2 * b0 * b1, 2 * b0 * b2 + b1 * b1 - 4, 2 * b1 * b2, b2 * b2]
    g2 = d[0] * d[4] - d[1] * d[3] / 4 + d[2]**2 / 12
    g3 = (d[0] * d[2] * d[4] / 6 - d[0] * d[3]**2 / 16 - d[1]**2 * d[4] / 16
          + d[1] * d[2] * d[3] / 48 - d[2]**3 / 216)
    return g2, g3


def coupler_case(make_solution, mp, params, points=501, z_end=8.0):
    """Physical coupler dA_j/dz=i(beta_j+sum_k G_jk|A_k|^2)A_j+iA_{3-j}, mapped as in the manuscript."""
    beta = [mp.mpf(b) for b in params['beta']]
    G = [[mp.mpf(g) for g in row] for row in params['G']]
    A0 = [mp.mpc(*pair) for pair in params['fields']]
    phase = mp.exp(-mp.j * mp.pi / 4)
    u0 = [A0[0] * phase, mp.conj(A0[1]) * phase]
    v0 = [-mp.conj(A0[0]) / phase, A0[1] / phase]
    aa = [-mp.j * beta[0], mp.j * beta[1]]
    AA = [[mp.j * G[0][0], -mp.j * G[0][1]], [-mp.j * G[1][0], mp.j * G[1][1]]]
    discriminant = normalised_discriminant(*coupler_invariants(u0, v0, aa, AA, mp))
    sol, R, _, _ = make_solution(u0, v0, aa, AA)
    z = np.linspace(0, z_end, points)
    ratios = [R(mp.mpf(float(t))) for t in z]
    angles = np.unwrap([float(mp.arg(r)) for r in ratios])
    logs = [mp.log(abs(r / ratios[0])) + mp.j * mp.mpf(float(angle - angles[0])) for r, angle in zip(ratios, angles)]
    fields = np.array([[complex(x) for x in sol(mp.mpf(float(t)), lr)] for t, lr in zip(z, logs)])
    analytic = np.array([fields[:, 0] / complex(phase), fields[:, 1].conj() * complex(phase)])
    beta_f = np.array([float(b) for b in beta])
    G_f = np.array([[float(g) for g in row] for row in G])

    def rhs(_t, A):
        return 1j * (beta_f + G_f @ np.abs(A)**2) * A + 1j * A[::-1]

    numeric = solve_ivp(rhs, (0, z_end), np.array([complex(x) for x in A0]), t_eval=z,
                        method='DOP853', rtol=2e-13, atol=2e-14)
    assert numeric.success, numeric.message
    scale = float(np.max(np.abs(numeric.y)))
    error = float(np.max(np.abs(analytic - numeric.y)))
    assert np.isfinite(error), 'non-finite reconstruction'
    return dict(error=error / scale, absolute_error=error, field_scale=scale,
                normalised_discriminant=discriminant)


def random_coupler(rng):
    amplitudes = rng.uniform(0.1, 1.2, 2)
    angles = rng.uniform(0, 2 * np.pi, 2)
    G12 = rng.uniform(0, 0.5)
    return dict(beta=[float(x) for x in rng.uniform(-1, 1, 2)],
                G=[[float(rng.uniform(0.1, 2.0)), float(G12)], [float(G12), float(rng.uniform(0.1, 2.0))]],
                fields=[[float(r * np.cos(t)), float(r * np.sin(t))] for r, t in zip(amplitudes, angles)])


def projection_case(projection, params):
    data = projection.initial_data(fields=params['fields'], beta=params['beta'], nonlinear=params['G'])
    run = projection.compare(data, 2.5e-13, 2.5e-15)
    return dict(error=run['scale_normalised_field_difference'],
                absolute_error=run['max_absolute_field_difference'],
                min_denominator=min(run['sampled_min_abs_bar_u3'], run['sampled_min_abs_bar_v3']),
                energy_drift=run['max_absolute_energy_drift'],
                weighted_power_drift=run['max_absolute_weighted_power_drift'])


def symmetric_critical_power(mp, minor=1e-3):
    """Bisect the sign change of the discriminant of the symmetric coupler (G=1, beta=0)."""
    phase = mp.exp(-mp.j * mp.pi / 4)
    aa = [mp.mpc(0), mp.mpc(0)]
    AA = [[mp.j, mp.mpc(0)], [mp.mpc(0), mp.j]]

    def signed(power):
        A0 = [mp.sqrt(power), mp.mpf(minor)]
        u0 = [A0[0] * phase, mp.conj(A0[1]) * phase]
        v0 = [-mp.conj(A0[0]) / phase, A0[1] / phase]
        g2, g3 = coupler_invariants(u0, v0, aa, AA, mp)
        return mp.re(g2**3 - 27 * g3**2)

    low, high = mp.mpf('3.9'), mp.mpf('4.1')
    assert signed(low) * signed(high) < 0
    for _ in range(120):
        middle = (low + high) / 2
        low, high = (middle, high) if signed(low) * signed(middle) > 0 else (low, middle)
    return (low + high) / 2


# ---------------------------------------------------------------- diagnostics

def fwm_error_source(notebook, params):
    """Locate the notebook evaluator's error on a nearly singular physical FWM case: integration or reconstruction?"""
    base = fwm_physical_case(notebook, params)
    ns = notebook.ns
    analytic = np.array(ns['case2_As_ana'] + ns['case2_Acs_ana'])
    reference = ns['case2_A_solution'].y
    scale = float(np.max(np.abs(reference)))
    z = ns['case2_z_eval']
    spread = 0.0
    for rtol, max_step in [(1e-10, 10.0), (1e-13, 1.0), (1e-13, 0.1)]:
        run = solve_ivp(ns['case_2_A_f_'], (0, z[-1]), ns['case2_init_A_numeric_only'], method='DOP853',
                        t_eval=z, rtol=rtol, atol=rtol / 100, max_step=max_step)
        spread = max(spread, float(np.max(np.abs(run.y - reference))) / scale)
    nudged = dict(params, powers_w=[params['powers_w'][0] * (1 + 1e-15)] + params['powers_w'][1:])
    fwm_physical_case(notebook, nudged)
    analytic_nudged = np.array(ns['case2_As_ana'] + ns['case2_Acs_ana'])
    numeric_nudged = ns['case2_A_solution'].y
    return dict(error=base['error'], notebook_error=base['notebook_error'],
                normalised_discriminant=base['normalised_discriminant'],
                integration_spread_over_tolerances_and_steps=spread,
                reconstruction_change_for_input_nudge=float(np.max(np.abs(analytic_nudged - analytic))) / scale,
                integration_change_for_input_nudge=float(np.max(np.abs(numeric_nudged - reference))) / scale)


def separatrix_error_source(make_solution, mp, params):
    """Near the symmetric separatrix: residual of the elliptic solution vs spread of direct integration."""
    A0 = [mp.mpc(*pair) for pair in params['fields']]
    phase = mp.exp(-mp.j * mp.pi / 4)
    u0 = [A0[0] * phase, mp.conj(A0[1]) * phase]
    v0 = [-mp.conj(A0[0]) / phase, A0[1] / phase]
    aa = [mp.mpc(0), mp.mpc(0)]
    AA = [[mp.j, mp.mpc(0)], [mp.mpc(0), mp.j]]
    sol, _, _, _ = make_solution(u0, v0, aa, AA)
    residual = mp.mpf(0)
    for t in [mp.mpf(1), mp.mpf(4), mp.mpf('7.5')]:
        values = sol(t)
        products = [values[j] * values[j + 2] for j in range(2)]
        rhs = [-(sum(AA[j][m] * products[m] for m in range(2))) * values[j] + values[3 - j] for j in range(2)]
        residual = max(residual, max(abs(mp.diff(lambda x: sol(x)[j], t) - rhs[j]) for j in range(2)))
    z = np.linspace(0, 8, 501)
    y0 = np.array([complex(x) for x in A0])
    runs = [solve_ivp(lambda _t, A: 1j * np.abs(A)**2 * A + 1j * A[::-1], (0, 8), y0, t_eval=z,
                      method='DOP853', rtol=rtol, atol=rtol / 10).y for rtol in (1e-10, 2e-13)]
    return dict(elliptic_solution_ode_residual=float(residual),
                integration_spread_between_tolerances=float(np.max(np.abs(runs[0] - runs[1])) / np.max(np.abs(runs[1]))))


# --------------------------------------------------------------------- report

def write_markdown(report, path):
    cases = report['cases']
    labels = dict(fwm_physical='Physical FWM', fwm_complex='Complexified FWM', coupler='Asymmetric physical couplers',
                  projection='Projection (independent integrations)',
                  near_degenerate_a='Near-degenerate (a): asymmetric coupler, input scaled',
                  near_degenerate_b='Near-degenerate (b): symmetric coupler near critical power')
    digits = report['digits']
    lines = ['# Parameter sweep results', '',
             f"Generated by `parameter_sweep.py` (seed {report['seed']}); full per-case data in "
             '`parameter_sweep_results.json`. Error is the maximum complex-field discrepancy between the '
             'reconstruction and direct DOP853 integration, divided by the maximum field amplitude. '
             f"FWM envelopes are evaluated at {digits['fwm_high_precision']} digits by `fwm_high_precision.py`; "
             f"the notebook column repeats the comparison with the FWM notebook's own evaluator "
             f"(double-precision elliptic data, mpmath at {digits['notebook']} digits). Coupler envelopes are "
             f"evaluated at {digits['coupler']} digits. "
             'δ is the normalised discriminant |g₂³−27g₃²|/(|g₂|³+27|g₃|²), zero for a singular curve.', '',
             f"Versions: {', '.join(f'{k} {v}' for k, v in report['versions'].items())}.", '',
             '## Summary', '',
             '| Group | Cases | Median error | Max error | Notebook evaluator: median / max | Min δ |',
             '|---|---|---|---|---|---|']
    for group, summary in report['summary'].items():
        notebook = (f"{summary['median_notebook_error']:.1e} / {summary['max_notebook_error']:.1e}"
                    if 'median_notebook_error' in summary else '—')
        minimum = f"{summary['min_normalised_discriminant']:.1e}" if 'min_normalised_discriminant' in summary else '—'
        lines.append(f"| {labels[group]} | {summary['succeeded']}/{summary['attempted']} | "
                     f"{summary.get('median_error', float('nan')):.1e} | {summary.get('max_error', float('nan')):.1e} | "
                     f"{notebook} | {minimum} |")
    split = report['summary']['fwm_physical']
    lines += ['', f"Physical FWM split at δ = {DISCRIMINANT_SPLIT:g}: "
              + '; '.join(f"δ {label} {DISCRIMINANT_SPLIT:g}: {split[key]['count']} cases, max error "
                          f"{split[key]['max_error']:.1e} (notebook evaluator: median {split[key]['median_notebook_error']:.1e}, "
                          f"max {split[key]['max_notebook_error']:.1e})"
                          for label, key in [('≥', f'above_{DISCRIMINANT_SPLIT:g}'), ('<', f'below_{DISCRIMINANT_SPLIT:g}')]
                          if key in split) + '.', '']
    fwm_groups = [report['summary'][group] for group in ('fwm_physical', 'fwm_complex')]
    lines += [f"Checks of the {digits['fwm_high_precision']}-digit FWM solution over all FWM cases: the manuscript's "
              f"normalisation constant W_j holds to {max(s['max_normalisation_error'] for s in fwm_groups):.0e}, and the "
              f"relative residual in the mode equations is at most {max(s['max_ode_residual'] for s in fwm_groups):.0e}.", '']

    def table(group, columns):
        rows = sorted((c for c in cases if c['group'] == group and c['status'] == 'ok'),
                      key=lambda c: c['normalised_discriminant'])
        out = ['| ' + ' | '.join(name for name, _ in columns) + ' |', '|' + '---|' * len(columns)]
        out += ['| ' + ' | '.join(fn(c) for _, fn in columns) + ' |' for c in rows]
        return out

    lines += ['## Physical FWM cases', '', 'Sorted by δ.', '']
    lines += table('fwm_physical', [
        ('δ', lambda c: f"{c['normalised_discriminant']:.1e}"), ('Error', lambda c: f"{c['error']:.1e}"),
        ('Notebook evaluator', lambda c: f"{c['notebook_error']:.1e}"),
        ('Powers (W)', lambda c: ', '.join(f'{p:.3g}' for p in c['params']['powers_w'])),
        ('β₂ (ps²/km)', lambda c: f"{c['params']['beta2_s2_per_m'] * 1e27:.1f}"),
        ('Spacing (GHz)', lambda c: f"{c['params']['spacing_hz'] / 1e9:.0f}"),
        ('Offsets (×spacing)', lambda c: f"±1, ±{c['params']['q']:.2f}"),
        ('A_eff (µm²)', lambda c: f"{c['params']['area_m2'] * 1e12:.1f}"),
        ('Length (m)', lambda c: f"{c['length_m']:.0f}")])
    lines += ['', '## Near-degenerate families', '']
    lines += table('near_degenerate_a', [('Input scale', lambda c: f"{c['params']['scale']:g}"),
                                         ('δ', lambda c: f"{c['normalised_discriminant']:.1e}"),
                                         ('Error', lambda c: f"{c['error']:.1e}")])
    lines += ['', f"Critical power of the symmetric coupler (minor input 10⁻³): {report['critical_power']:.6f}.", '']
    lines += table('near_degenerate_b', [('Offset from critical', lambda c: f"{c['params']['relative_offset_from_critical']:+.0e}"),
                                         ('δ', lambda c: f"{c['normalised_discriminant']:.1e}"),
                                         ('Error', lambda c: f"{c['error']:.1e}")])
    fwm, sep = report['diagnostics']['fwm_worst'], report['diagnostics']['separatrix']
    lines += ['', '## Where the error arises', '',
              f"- Physical FWM case with the largest notebook-evaluator error (δ = {fwm['normalised_discriminant']:.1e}, "
              f"notebook error {fwm['notebook_error']:.1e}, {digits['fwm_high_precision']}-digit error {fwm['error']:.1e}): "
              f"direct integration changes by at most {fwm['integration_spread_over_tolerances_and_steps']:.1e} "
              f"under tolerances 1e-10 to 1e-13 and maximum steps 10 to 0.1. Changing one input power by one part in 10¹⁵ "
              f"changes the integration by {fwm['integration_change_for_input_nudge']:.1e} but the notebook reconstruction by "
              f"{fwm['reconstruction_change_for_input_nudge']:.1e}. The notebook error therefore arises in its "
              'double-precision preparation of the elliptic data, amplified on the nearly singular curve; '
              'extended-precision evaluation of the same formulas removes it.',
              f"- Symmetric coupler at relative offset {sep['offset']:+.0e} from critical power: the elliptic solution "
              f"(prepared at 45 digits) satisfies the mode equations with residual {sep['elliptic_solution_ode_residual']:.0e}, "
              f"whereas DOP853 runs at rtol 1e-10 and 2e-13 differ by {sep['integration_spread_between_tolerances']:.1e}. "
              'Here the limiting error is that of the direct integration.', '']
    path.write_text('\n'.join(lines))


# -------------------------------------------------------------------- driver

def attempt(group, params, function, *args):
    start = time.time()
    try:
        result = function(*args, params)
        result['status'] = 'ok'
    except Exception as error:  # recorded, not hidden: each failure is reported by type
        result = dict(status=type(error).__name__, message=str(error)[:300])
    result.update(group=group, params=params, seconds=round(time.time() - start, 2))
    print(f"{group:>16} {result['status']:>12} error={result.get('error', float('nan')):.3g} "
          f"notebook={result.get('notebook_error', float('nan')):.3g} "
          f"disc={result.get('normalised_discriminant', float('nan')):.3g} ({result['seconds']} s)", flush=True)
    return result


def main():
    if '--report-only' in sys.argv:
        report = json.loads((HERE / 'parameter_sweep_results.json').read_text())
        write_markdown(report, HERE / 'parameter_sweep_results.md')
        return
    quick = '--quick' in sys.argv
    counts = dict(fwm_physical=3, fwm_complex=2, coupler=4) if quick else dict(fwm_physical=24, fwm_complex=12, coupler=40)
    rng = np.random.default_rng(SEED)
    results = []

    sys.path.insert(0, str(HERE))
    with contextlib.redirect_stdout(io.StringIO()):
        from audit_coupler import make_solution  # importing also runs its checks
    import projection_numeric_check as projection
    from mpmath import mp
    mp.dps = 45

    couplers = [random_coupler(rng) for _ in range(counts['coupler'])]
    for params in couplers:
        results.append(attempt('coupler', params, lambda p: coupler_case(make_solution, mp, p)))
        results.append(attempt('projection', params, lambda p: projection_case(projection, p)))

    for scale in ([0.1, 1.0, 3.0] if quick else [0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 3.0]):
        params = dict(beta=[0.3, -0.2], G=[[1.2, 0.25], [0.25, 0.7]],
                      fields=[[0.9 * scale, 0.2 * scale], [0.3 * scale, -0.1 * scale]], scale=scale)
        points = 501 * max(1, math.ceil(scale**2))
        results.append(attempt('near_degenerate_a', params, lambda p: coupler_case(make_solution, mp, p, points=points)))

    critical = symmetric_critical_power(mp)
    for k in ([2, 4] if quick else [1, 2, 3, 4, 5, 6]):
        for side in (-1, 1):
            power = critical * (1 + side * mp.mpf(10)**-k)
            params = dict(beta=[0.0, 0.0], G=[[1.0, 0.0], [0.0, 1.0]],
                          fields=[[float(mp.sqrt(power)), 0.0], [1e-3, 0.0]],
                          relative_offset_from_critical=float(side * 10.0**-k))
            results.append(attempt('near_degenerate_b', params, lambda p: coupler_case(make_solution, mp, p)))

    notebook = Notebook()
    for _ in range(counts['fwm_physical']):
        results.append(attempt('fwm_physical', random_fwm_physical(rng), lambda p: fwm_physical_case(notebook, p)))
    for _ in range(counts['fwm_complex']):
        results.append(attempt('fwm_complex', random_fwm_complex(rng), lambda p: fwm_complex_case(notebook, p)))

    worst = max((r for r in results if r['group'] == 'fwm_physical' and r['status'] == 'ok'),
                key=lambda r: r['notebook_error'])
    offset = -10.0**-(2 if quick else 6)
    separatrix_params = dict(beta=[0.0, 0.0], G=[[1.0, 0.0], [0.0, 1.0]],
                             fields=[[float(mp.sqrt(critical * (1 + mp.mpf(offset)))), 0.0], [1e-3, 0.0]])
    diagnostics = dict(fwm_worst=fwm_error_source(notebook, worst['params']),
                       separatrix=dict(separatrix_error_source(make_solution, mp, separatrix_params), offset=offset))

    groups = ['fwm_physical', 'fwm_complex', 'coupler', 'projection', 'near_degenerate_a', 'near_degenerate_b']
    report = dict(seed=SEED, quick=quick, critical_power=float(critical), precheck_tolerances=PRECHECK_TOLERANCES,
                  digits=dict(fwm_high_precision=HIGH_PRECISION_DPS, notebook=NOTEBOOK_DPS, coupler=45),
                  versions=dict(python=sys.version.split()[0], numpy=np.__version__, scipy=scipy.__version__,
                                sympy=sympy.__version__, mpmath=mpmath.__version__),
                  summary={group: summarise([r for r in results if r['group'] == group]) for group in groups},
                  diagnostics=diagnostics)
    print(json.dumps(report, indent=2))
    if not quick:
        (HERE / 'parameter_sweep_results.json').write_text(
            json.dumps(dict(report, cases=results), indent=1, default=str) + '\n')
        write_markdown(dict(report, cases=results), HERE / 'parameter_sweep_results.md')


if __name__ == '__main__':
    main()
