"""Nature and domain of the FWM normal-form transformation (review point M6).

Run: .venv/bin/python code/ai_numerical_checks/check_normal_form_chart.py

Checks:
  1. The hat, bar and tilde systems (Eqs. uv-hat-system, uv-bar-system, uv-tilde-system) are
     the canonical equations of the stated Hamiltonians (Supplement S5.1, S5.2, Eq. H-tilde).
  2. The reciprocal-gauge phases of Supplement S5.1, built from integrals of the modal products
     along the trajectory, carry the original solution to a solution of the hat system.
  3. The gauge is not a symplectic map: for the map from initial data to (hat u, hat v)(z), the
     pulled-back form differs from sum du^dv by sum_j dphi_j ^ dI_j, which is nonzero; the
     original flow map, as a control, is symplectic.
  4. On physical fibre paths (and random physical-slice systems), rho(z) is imaginary and runs
     between two roots of the quartic; the other two roots are never reached, so with either of
     them as lambda_1 the normalisation h = lambda_1 d_5/(lambda_1 - rho) stays finite and nonzero
     along the whole real path, whereas a visited root makes h singular at the turning points.
"""
import contextlib
import io
import json
import sys
from pathlib import Path

import numpy as np
import sympy as sp
from mpmath import mp
from scipy.integrate import solve_ivp

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from fwm_high_precision import FWMSolution

N = 4
S = np.array([1, 1, -1, -1])
report = {}

# ---------------------------------------------------------------- 1. Hamiltonians
u, v = sp.symbols('u1:5'), sp.symbols('v1:5')
b1, b2, chi, sigma = sp.symbols('b1 b2 chi varsigma')
I = [u[j] * v[j] for j in range(N)]
others = lambda w, j: sp.prod([w[k] for k in range(N) if k != j])
systems = {
    'hat': (sp.prod(u) + sp.prod(v) - sum(b2 * i**2 - b1 * i for i in I) / 4,
            [(b1 - 2 * b2 * I[j]) * u[j] / 4 + others(v, j) for j in range(N)],
            [-(b1 - 2 * b2 * I[j]) * v[j] / 4 - others(u, j) for j in range(N)]),
    'bar': (sum(chi * i**2 / 8 - i / chi for i in I) - sigma * chi * (sp.prod(u) + sp.prod(v)) / 4,
            [-(1 / chi - chi * I[j] / 4) * u[j] - sigma * chi * others(v, j) / 4 for j in range(N)],
            [(1 / chi - chi * I[j] / 4) * v[j] + sigma * chi * others(u, j) / 4 for j in range(N)]),
    'tilde': (sum(i**2 / 8 - i for i in I) - (sp.prod(u) + sp.prod(v)) / 4,
              [-(1 - I[j] / 4) * u[j] - others(v, j) / 4 for j in range(N)],
              [(1 - I[j] / 4) * v[j] + others(u, j) / 4 for j in range(N)]),
}
for name, (H, du, dv) in systems.items():
    for j in range(N):
        assert sp.expand(sp.diff(H, v[j]) - du[j]) == 0 and sp.expand(-sp.diff(H, u[j]) - dv[j]) == 0, name
print('PASS: hat, bar and tilde equations are canonical for their stated Hamiltonians')


# ---------------------------------------------------------------- 2-3. Gauge
def original_rhs(_z, state, a, M):
    uu, vv = state[:N], state[N:2 * N]
    products = uu * vv
    phase = a + M @ products
    du = -phase * uu + np.array([np.prod(np.delete(vv, j)) for j in range(N)])
    dv = phase * vv - np.array([np.prod(np.delete(uu, j)) for j in range(N)])
    return np.concatenate([du, dv, products])  # last block: integrals of the modal products


def hat_rhs(_z, state, b1_value, b2_value):
    uu, vv = state[:N], state[N:]
    lin = (b1_value - 2 * b2_value * uu * vv) / 4
    return np.concatenate([lin * uu + np.array([np.prod(np.delete(vv, j)) for j in range(N)]),
                           -lin * vv - np.array([np.prod(np.delete(uu, j)) for j in range(N)])])


def leaf_constants(x0, a, M):
    products = x0[:N] * x0[N:]
    gamma = products - products.mean()
    return gamma, -a.sum() - (M @ gamma).sum(), M.sum() / 2


def gauged(x0, a, M, z):
    """(hat u, hat v)(z), phases phi_j(z) and products I_j(z), from the original flow and the S5.1 phases."""
    gamma = leaf_constants(x0, a, M)[0]
    run = solve_ivp(original_rhs, (0, z), np.concatenate([x0, np.zeros(N, complex)]), args=(a, M),
                    method='DOP853', rtol=1e-13, atol=1e-15)
    end = run.y[:, -1]
    linear = z * (a - a.sum() / 4 - gamma * M.sum() / 4)
    nonlinear = (M - M.sum(axis=0)[None, :] / 4) @ end[2 * N:]
    phi = linear + nonlinear
    return np.concatenate([end[:N] * np.exp(phi), end[N:2 * N] * np.exp(-phi)]), phi, end[:N] * end[N:2 * N], end[:2 * N]


def jacobian(function, x0, step=1e-6):
    columns = []
    for k in range(2 * N):
        e = np.zeros(2 * N, complex)
        e[k] = step
        columns.append((function(x0 + e) - function(x0 - e)) / (2 * step))
    return np.array(columns).T


omega = np.block([[np.zeros((N, N)), np.eye(N)], [-np.eye(N), np.zeros((N, N))]])
rng = np.random.default_rng(20261210)
gauge_errors, phase_sums, flow_defects, gauge_defects, prediction_errors = [], [], [], [], []
for _ in range(6):
    x0 = 0.6 * (rng.normal(size=2 * N) + 1j * rng.normal(size=2 * N))
    a = rng.normal(size=N) + 1j * rng.normal(size=N)
    M = rng.normal(size=(N, N)) + 1j * rng.normal(size=(N, N))
    M = (M + M.T) / 2
    z = 0.7
    hat_end, phi, _, _ = gauged(x0, a, M, z)
    _, b1_value, b2_value = leaf_constants(x0, a, M)
    direct = solve_ivp(hat_rhs, (0, z), x0, args=(b1_value, b2_value), method='DOP853', rtol=1e-13, atol=1e-15).y[:, -1]
    gauge_errors.append(float(np.max(np.abs(direct - hat_end)) / np.max(np.abs(direct))))
    phase_sums.append(float(abs(phi.sum())))
    J_flow = jacobian(lambda p: gauged(p, a, M, z)[3], x0)
    J_gauge = jacobian(lambda p: gauged(p, a, M, z)[0], x0)
    flow_defects.append(float(np.max(np.abs(J_flow.T @ omega @ J_flow - omega))))
    defect = J_gauge.T @ omega @ J_gauge - omega
    gauge_defects.append(float(np.max(np.abs(defect))))
    grad_phi = jacobian(lambda p: gauged(p, a, M, z)[1], x0)
    grad_I = jacobian(lambda p: gauged(p, a, M, z)[2], x0)
    predicted = sum(np.outer(grad_phi[j], grad_I[j]) - np.outer(grad_I[j], grad_phi[j]) for j in range(N))
    prediction_errors.append(float(np.max(np.abs(defect - predicted)) / np.max(np.abs(predicted))))
assert max(gauge_errors) < 1e-9 and max(phase_sums) < 1e-12
assert max(flow_defects) < 1e-6 and min(gauge_defects) > 1e-2 and max(prediction_errors) < 1e-6
report['gauge'] = dict(cases=len(gauge_errors), hat_system_mismatch=max(gauge_errors), max_phase_sum=max(phase_sums),
                       flow_symplectic_defect=max(flow_defects), gauge_symplectic_defect_min=min(gauge_defects),
                       gauge_defect_vs_sum_dphi_dI=max(prediction_errors))
print(f'PASS: S5.1 phases map solutions to hat-system solutions (mismatch {max(gauge_errors):.0e}); sum of phases 0')
print(f'PASS: flow map symplectic (defect {max(flow_defects):.0e}); gauge map not symplectic (defect >= '
      f'{min(gauge_defects):.2f}), equal to sum_j dphi_j^dI_j to {max(prediction_errors):.0e}')

# ---------------------------------------------------------------- 4. Physical paths
mp.dps = 30


def path_analysis(u0, v0, a, M, samples=20000):
    with mp.workdps(30):
        solution = FWMSolution(u0, v0, a, M)
        d = solution.d
        roots = mp.polyroots(list(reversed(d)), maxsteps=800, extraprec=4 * mp.prec)
        b = solution.b
        info = [dict(root=complex(r), d5=complex(sum(k * d[k] * r**(k - 1) for k in range(1, 5))),
                     Q=complex(b[0] + b[1] * r + b[2] * r * r)) for r in roots]
        half_periods = [abs(complex(w)) for w in solution.om]
    z_end = 8 * max(half_periods)
    a_np, M_np = np.array(a, complex), np.array(M, complex)
    run = solve_ivp(original_rhs, (0, z_end), np.concatenate([u0, v0, np.zeros(N, complex)]), args=(a_np, M_np),
                    method='DOP853', rtol=1e-12, atol=1e-14, dense_output=True)
    states = run.sol(np.linspace(0, z_end, samples))
    rho = -(states[:N] * states[N:2 * N]).mean(axis=0)
    extremes = [rho[np.argmax(rho.imag)], rho[np.argmin(rho.imag)]]
    width = abs(extremes[0] - extremes[1])
    scale = max(abs(r['root']) for r in info)
    for r in info:
        r['distance_to_turning_point'] = min(abs(r['root'] - e) for e in extremes) / width
        r['min_distance_to_path'] = float(np.min(np.abs(r['root'] - rho)) / width)
        r['visited'] = r['distance_to_turning_point'] < 1e-5
        h = r['root'] * r['d5'] / (r['root'] - rho)
        r['h_range'] = [float(np.min(np.abs(h))), float(np.max(np.abs(h)))]
        r['admissibility'] = min(abs(r['root']) / scale, abs(r['d5']) / max(abs(complex(x)) for x in d) / scale**3,
                                 abs(r['Q']) / max(abs(r2['Q']) for r2 in info))
    return dict(real_part_of_rho=float(np.max(np.abs(rho.real)) / np.max(np.abs(rho))),
                normalised_discriminant=solution.normalised_discriminant, roots=info)


with contextlib.redirect_stdout(io.StringIO()):
    import parameter_sweep as sweep
notebook = sweep.Notebook()
fibre_rng = np.random.default_rng(20261211)
fibres = [dict(spacing_hz=100e9, q=3.0, beta2_s2_per_m=-30e-27, area_m2=10e-12, powers_w=[1.0, 8.5, 0.4, 0.01],
               phases=[0.023, 0.65, 0.62, 1.95])] + [sweep.random_fwm_physical(fibre_rng) for _ in range(7)]
analyses = []
for params in fibres:
    notebook.run(43, [
        ('omega_spacing = 2*np.pi*100e9', f"omega_spacing = 2*np.pi*{params['spacing_hz']!r}"),
        ('np.array([-1.0, 1.0, -3.0, 3.0])', f"np.array({[-1.0, 1.0, -params['q'], params['q']]!r})"),
        ('beta2_dispersion = -30e-27', f"beta2_dispersion = {params['beta2_s2_per_m']!r}"),
        ('effective_area = 10e-12', f"effective_area = {params['area_m2']!r}"),
        ('P_freq_inits = np.array([1.0, 8.5, 0.4, 0.01])', f"P_freq_inits = np.array({params['powers_w']!r})"),
        ('phi_freq_inits = np.array([0.023, 0.65, 0.62, 1.95])', f"phi_freq_inits = np.array({params['phases']!r})")])
    ns = notebook.ns
    coefficients, initial = dict(ns['case2_a_params']), dict(ns['case2_u_v_0_init_vals'])
    analyses.append(('fibre', path_analysis(
        np.array([complex(initial[ns['u'](0, ns['mu'][j])]) for j in range(1, 5)]),
        np.array([complex(initial[ns['v'](0, ns['mu'][j])]) for j in range(1, 5)]),
        [complex(coefficients[ns['a'][j]]) for j in range(1, 5)],
        [[complex(coefficients[ns['a'][j, k]]) for k in range(1, 5)] for j in range(1, 5)])))
for _ in range(12):
    u0 = rng.normal(size=N) + 1j * rng.normal(size=N)
    M = rng.normal(size=(N, N))
    analyses.append(('random slice', path_analysis(u0, -1j * S * np.conj(u0), list(1j * rng.normal(size=N)),
                                                   ((M + M.T) / 2).tolist())))

summary = dict(cases=len(analyses), max_real_part_of_rho=0.0, visited_counts=[], min_unvisited_distance=np.inf,
               unvisited_h_max_min=0.0, visited_h_max_min=np.inf, min_admissibility=np.inf,
               min_normalised_discriminant=min(an['normalised_discriminant'] for _, an in analyses))
for kind, analysis in analyses:
    summary['max_real_part_of_rho'] = max(summary['max_real_part_of_rho'], analysis['real_part_of_rho'])
    visited = [r for r in analysis['roots'] if r['visited']]
    unvisited = [r for r in analysis['roots'] if not r['visited']]
    summary['visited_counts'].append(len(visited))
    for r in unvisited:
        summary['min_unvisited_distance'] = min(summary['min_unvisited_distance'], r['min_distance_to_path'])
        summary['unvisited_h_max_min'] = max(summary['unvisited_h_max_min'], r['h_range'][1] / r['h_range'][0])
        summary['min_admissibility'] = min(summary['min_admissibility'], r['admissibility'])
    for r in visited:
        summary['visited_h_max_min'] = min(summary['visited_h_max_min'], r['h_range'][1] / r['h_range'][0])
assert summary['max_real_part_of_rho'] < 1e-10 and set(summary['visited_counts']) == {2}
assert summary['min_unvisited_distance'] > 1e-3 and summary['min_admissibility'] > 1e-8
report['physical_paths'] = summary
print(f"PASS: {len(analyses)} physical paths ({len(fibres)} fibres, 12 random slice systems; min normalised "
      f"discriminant {summary['min_normalised_discriminant']:.1e}): rho imaginary, exactly two roots reached "
      f"(turning points), the other two at least {summary['min_unvisited_distance']:.1e} orbit widths from the path")
print(f"PASS: along each path max|h|/min|h| <= {summary['unvisited_h_max_min']:.1f} with an unreached root, "
      f"but >= {summary['visited_h_max_min']:.0e} with a reached root (h singular at the turning points)")
print(json.dumps(report, indent=2, default=float))
