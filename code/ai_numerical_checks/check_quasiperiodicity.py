"""Quasiperiodicity multipliers of the Baker-Akhiezer factors and envelopes (review point M5).

Run: .venv/bin/python code/ai_numerical_checks/check_quasiperiodicity.py

  Q1. For random complex lattices, Psi(x, a) of Eq. (eq:ba-kronecker) satisfies
        Psi(x + 2 omega_k, a) = Psi(x, a) exp[2 (eta_k a - omega_k zeta(a))],   eta_k = zeta(omega_k),
      for both half-periods (sigma(y + 2 omega_k) = -exp[2 eta_k (y + omega_k)] sigma(y)).
  Q2. Physical trajectories (random physical-slice systems, each root of the quartic as lambda_1: z0 is real
      for a root reached at a turning point, and half a period off the axis otherwise). With P the
      primitive real period of the powers and eta_P = (zeta(y + P) - zeta(y)) / 2:
      (a) u_j(z + P) = M_j u_j(z) with M_j independent of z, |M_j| = 1 and prod_j M_j = 1, so arg M_j is the
          phase change of mode j over one period of power exchange (the v_j are multiplied by 1/M_j);
      (b) continuing the sigma factors of Eq. (eq:u-v-quartic) over one period gives
            M_j = -exp[P r_{0,j} + 2 eta_P (nu_j + 2 r_{1,j} z1) + i pi ((r_{1,j} - 1/2) n_+ - (r_{1,j} + 1/2) n_-)],
          where n_+- = -sgn Im(+-z1 - z0) (for z1, z0 representatives whose offsets lie below the nearest
          off-axis row of lattice points; checked) are the half-turns of log sigma(z - z0 +- z1) along the real
          path. Checked against the continued logarithms, against the envelope evaluator, and against
          independent direct integration (scipy DOP853) over one period.
"""
import json
import sys
from pathlib import Path

import numpy as np
from mpmath import mp
from scipy.integrate import solve_ivp

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from fwm_high_precision import FWMSolution, _refined_half_periods, we

mp.dps = 40
rng = np.random.default_rng(20261211)
report = {}

# ------------------------------------------------------------------ Q1. Baker-Akhiezer multipliers
errors = []
for _ in range(6):
    g2, g3 = (mp.mpc(complex(w)) for w in rng.normal(size=2) + 1j * rng.normal(size=2))
    om = _refined_half_periods(g2, g3)
    sigma, zeta = (lambda y: we.wsigma(y, om)), (lambda y: we.wzeta(y, om))
    Psi = lambda x, a: sigma(x + a) / (sigma(x) * sigma(a)) * mp.exp(-x * zeta(a))
    for w in om:
        x, a = (mp.mpc(complex(v)) for v in 0.3 * (rng.normal(size=2) + 1j * rng.normal(size=2)))
        multiplier = mp.exp(2 * (zeta(w) * a - w * zeta(a)))
        errors.append(abs(Psi(x + 2 * w, a) / (Psi(x, a) * multiplier) - 1))
report['Q1_ba_multiplier_error'] = float(max(errors))
assert max(errors) < 1e-30
print(f'PASS Q1: Psi(x + 2 omega_k, a) = Psi(x, a) exp[2(eta_k a - omega_k zeta(a))] ({float(max(errors)):.0e})')

# ------------------------------------------------------------------ Q2. physical per-period multipliers
S = [1, 1, -1, -1]


def lattice_vectors(om, size=4):
    return [(m, n, 2 * m * om[0] + 2 * n * om[1]) for m in range(-size, size + 1) for n in range(-size, size + 1)
            if (m, n) != (0, 0)]


def original_rhs(_z, s, a, M):
    u, v = s[:4], s[4:]
    phase = a + M @ (u * v)
    return np.concatenate([-phase * u + [np.prod(np.delete(v, j)) for j in range(4)],
                           phase * v - [np.prod(np.delete(u, j)) for j in range(4)]])


rows = []
while len(rows) < 24:
    u0 = [mp.mpc(complex(w)) for w in rng.normal(size=4) + 1j * rng.normal(size=4)]
    v0 = [-1j * S[j] * mp.conj(u0[j]) for j in range(4)]
    aa = [mp.mpc(0, w) for w in rng.normal(size=4)]
    A = rng.normal(size=(4, 4))
    A = (A + A.T) / 2
    first = FWMSolution(u0, v0, aa, A.tolist())
    for root in mp.polyroots(first.d[::-1], maxsteps=800, extraprec=4 * mp.prec):
        sol = FWMSolution(u0, v0, aa, A.tolist(), root=root)
        vectors = lattice_vectors(sol.om)
        P = min((mp.re(p) for _, _, p in vectors if abs(mp.im(p)) < 1e-25 * abs(p) and mp.re(p) > 0))
        height = min(abs(mp.im(p)) for _, _, p in vectors if abs(mp.im(p)) > 1e-25 * abs(p))
        m, n = next((m, n) for m, n, p in vectors if abs(p - P) < 1e-25 * abs(P))
        eta = m * sol.zeta(sol.om[0]) + n * sol.zeta(sol.om[1])
        offsets = [sol.z1 - sol.z0, -sol.z1 - sol.z0]
        n_rule = [-mp.sign(mp.im(t)) for t in offsets]
        zs = [mp.mpf('0.3'), mp.mpf('0.3') + P, mp.mpf('1.1'), mp.mpf('1.1') + P]
        logs = sol.continued_logs(zs)
        n_continued = [(logs[1][k] - logs[0][k] - 2 * eta * (zs[0] + offsets[k] + P / 2)) / (1j * mp.pi) for k in (0, 1)]
        f = sol.evaluate(zs)
        ratio = [[f[i + 1][j] / f[i][j] for j in range(4)] for i in (0, 2)]
        v_ratio = [f[1][4 + j] / f[0][4 + j] for j in range(4)]
        closed = [-mp.exp(P * sol.r0[j] + 2 * eta * (sol.nus[j] + 2 * sol.r1[j] * sol.z1)
                          + 1j * mp.pi * ((sol.r1[j] - mp.mpf(1) / 2) * n_rule[0] - (sol.r1[j] + mp.mpf(1) / 2) * n_rule[1]))
                  for j in range(4)]
        run = solve_ivp(original_rhs, (0, float(P)), np.array([complex(w) for w in u0 + v0]),
                        args=(np.array([complex(w) for w in aa]), A), method='DOP853', rtol=1e-13, atol=1e-15)
        direct = run.y[:4, -1] / np.array([complex(w) for w in u0])
        rows.append(dict(
            P=float(P), lattice=(m, n), im_z0=float(mp.im(sol.z0)), im_z1=float(mp.im(sol.z1)), height=float(height),
            in_strip=all(0 < abs(mp.im(t)) < height for t in offsets),
            lambda1_reached=bool(abs(mp.im(sol.z0)) < 1e-20 * height),    # z0 real: rho = lambda_1 on the path
            n_rule=[int(v) for v in n_rule],
            n_rule_vs_continued=float(max(abs(a - b) for a, b in zip(n_rule, n_continued))),
            constant_over_z=float(max(abs(p - q) for p, q in zip(*ratio))),
            unimodular=float(max(abs(abs(q) - 1) for q in ratio[0])),
            product=float(abs(mp.fprod(ratio[0]) - 1)),
            v_reciprocal=float(max(abs(p * q - 1) for p, q in zip(ratio[0], v_ratio))),
            closed_form=float(max(abs(p - q) for p, q in zip(ratio[0], closed))),
            direct_integration=float(np.max(np.abs(direct - np.array([complex(q) for q in closed])))),
            phase_shift_over_pi=[float(mp.arg(q) / mp.pi) for q in closed]))
worst = {key: max(r[key] for r in rows) for key in ('n_rule_vs_continued', 'constant_over_z', 'unimodular', 'product',
                                                    'v_reciprocal', 'closed_form', 'direct_integration')}
report['Q2_physical'] = dict(cases=len(rows), worst=worst,
                             n_rule_patterns={kind: sorted({tuple(r['n_rule']) for r in rows if r['lambda1_reached'] == flag})
                                              for kind, flag in (('lambda1_reached', True), ('lambda1_unreached', False))},
                             rows=rows)
assert all(r['in_strip'] for r in rows) and {r['lambda1_reached'] for r in rows} == {True, False}
assert worst['n_rule_vs_continued'] < 1e-30 and worst['constant_over_z'] < 1e-30
assert worst['unimodular'] < 1e-30 and worst['product'] < 1e-30 and worst['v_reciprocal'] < 1e-30
assert worst['closed_form'] < 1e-30 and worst['direct_integration'] < 1e-9
print(f"PASS Q2: {len(rows) // 4} physical systems, each root as lambda_1 ({len(rows)} charts, reached and unreached "
      "roots): u_j(z + P) = M_j u_j(z) with M_j constant "
      f"({worst['constant_over_z']:.0e}), |M_j| = 1 ({worst['unimodular']:.0e}), prod M_j = 1 ({worst['product']:.0e}), "
      f"v_j multiplied by 1/M_j; closed form vs evaluator {worst['closed_form']:.0e}, vs direct integration "
      f"{worst['direct_integration']:.0e}; n_+- = -sgn Im(+-z1 - z0) matches the continued logarithms "
      f"(patterns {report['Q2_physical']['n_rule_patterns']})")
print(json.dumps({k: v for k, v in report.items() if k != 'Q2_physical'} | {'Q2_worst': worst}, indent=2))
