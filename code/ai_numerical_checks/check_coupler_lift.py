"""Generality and direction of the degenerate-FWM lift of the coupler (review point M8).

Run: .venv/bin/python code/ai_numerical_checks/check_coupler_lift.py

  A. Forward. For random complex gauged-coupler data (hat u, hat v)(0), b1, b2, and every root
     lambda_1 of the coupler quartic, the lift initial data of Supplement S9.2, with a random
     value of the free scaling bar u_3(0), satisfy the matched power differences and Hamiltonian
     value (Eqs. cc:eq:projection-powers, cc:eq:projection-energy) at 50 digits, and the
     degenerate-FWM and gauged-coupler solutions, integrated independently at 30 digits (mpmath Taylor
     method), agree under the ratio map at z = 0.5 and 1.
  B. Counting. The matched leaf values (chi, 2 bar J_1 - bar J_3, 2 bar J_2 - bar J_3, bar H)
     are functions of the coupler leaf data (gamma_1, b_0, b_1, b_2), with lambda_1 following its
     root. Their Jacobian has rank 3, and its null direction is the coupler scaling
     (hat u, hat v, b_2) -> (k hat u, k hat v, b_2/k^2), which leaves the matched data unchanged.
     The matched degenerate-FWM leaves therefore satisfy one relation: for fixed chi they form a
     codimension-one family of leaves, and the lifts of a given coupler trajectory lie on a single
     level set of the three degenerate-FWM invariants.
"""
import json

import numpy as np
from mpmath import mp

mp.dps = 50
rng = np.random.default_rng(20261210)


def crandom(size=None, scale=1.0):
    return scale * (rng.normal(size=size) + 1j * rng.normal(size=size))


def quartic(gamma1, b0, b1, b2):
    # Q(rho)^2 - 4 (gamma_1 - rho)(gamma_2 - rho), gamma_2 = -gamma_1
    return [b0**2 + 4 * gamma1**2, 2 * b0 * b1, 2 * b0 * b2 + b1**2 - 4, 2 * b1 * b2, b2**2]


def matching(gamma1, b0, b1, b2, root):
    d = quartic(gamma1, b0, b1, b2)
    d5 = sum(k * d[k] * root**(k - 1) for k in range(1, 5))
    q1 = b0 + b1 * root + b2 * root**2
    chi = 8 * q1 / d5
    energy = -b2 * d5 / 8 - 2 / chi + 64 * (d5 + 16 * root) * root / (chi**3 * d5**2)
    return dict(d=d, d5=d5, q1=q1, chi=chi, energy=energy,
                powers=[d5 / (4 * (g - root)) for g in (gamma1, -gamma1)],
                theta=-b2 * gamma1 + 2 * gamma1 / q1)


def dfwm_invariants(state, chi, sign):
    bu, bv = state[:3], state[3:]
    J = [bu[j] * bv[j] for j in range(3)]
    H = (-sign * chi * (bu[0] * bu[1] * bu[2]**2 + bv[0] * bv[1] * bv[2]**2) / 4
         + chi * (J[0]**2 + J[1]**2) / 4 + chi * J[2]**2 / 8 - sum(J) / chi)
    return [2 * J[0] - J[2], 2 * J[1] - J[2], H]


def compare(source0, target0, data, points=(0.5, 1.0)):
    """Integrate both systems with mpmath's Taylor method at 30 digits; scale-normalised projection discrepancy."""
    chi, sign, b1, b2, factors, theta = (data[k] for k in ('chi', 'sign', 'b1', 'b2', 'factors', 'theta'))

    def source(_z, s):
        u1, u2, u3, v1, v2, v3 = s
        return [-u1 / chi + chi * u1**2 * v1 / 2 - sign * chi * v2 * v3**2 / 4,
                -u2 / chi + chi * u2**2 * v2 / 2 - sign * chi * v1 * v3**2 / 4,
                -u3 / chi + chi * u3**2 * v3 / 4 - sign * chi * v1 * v2 * v3 / 2,
                v1 / chi - chi * v1**2 * u1 / 2 + sign * chi * u2 * u3**2 / 4,
                v2 / chi - chi * v2**2 * u2 / 2 + sign * chi * u1 * u3**2 / 4,
                v3 / chi - chi * v3**2 * u3 / 4 + sign * chi * u1 * u2 * u3 / 2]

    def target(_z, s):
        u1, u2, v1, v2 = s
        return [(b1 - 2 * b2 * u1 * v1) * u1 / 2 + v2, (b1 - 2 * b2 * u2 * v2) * u2 / 2 + v1,
                (-b1 + 2 * b2 * u1 * v1) * v1 / 2 - u2, (-b1 + 2 * b2 * u2 * v2) * v2 / 2 - u1]

    with mp.workdps(30):
        source_solution, target_solution = mp.odefun(source, 0, source0), mp.odefun(target, 0, target0)
        worst = mp.mpf(0)
        for z in points:
            s, t = source_solution(mp.mpf(z)), target_solution(mp.mpf(z))
            phase = mp.exp(theta * z)
            projected = [factors[0] * s[0] * phase / s[5], factors[1] * s[1] / phase / s[5],
                         factors[0] * s[3] / phase / s[2], factors[1] * s[4] * phase / s[2]]
            worst = max(worst, max(abs(p - q) for p, q in zip(projected, t)) / max(abs(q) for q in t))
    return float(worst)


def as_data(chi, sign, b1, b2, factors, theta):
    return dict(chi=chi, sign=sign, b1=b1, b2=b2, factors=factors, theta=theta)


report = {}

# ------------------------------------------------------------------ A. forward
residuals, discrepancies = [], []
for _ in range(10):
    hat = [mp.mpc(complex(x)) for x in crandom(4, 0.5)]
    b1, b2 = (mp.mpc(complex(x)) for x in crandom(2))
    products = [hat[j] * hat[j + 2] for j in range(2)]
    rho0 = -sum(products) / 2
    gamma1 = products[0] + rho0
    b0 = hat[0] * hat[1] + hat[2] * hat[3] - b1 * rho0 - b2 * rho0**2   # Q(rho0) = u1 u2 + v1 v2
    for root in mp.polyroots(list(reversed(quartic(gamma1, b0, b1, b2))), maxsteps=800, extraprec=400):
        m = matching(gamma1, b0, b1, b2, root)
        factors = [mp.sqrt(2) * mp.sqrt(g - root) for g in (gamma1, -gamma1)]
        sign_value = factors[0] * factors[1] / m['q1']
        assert abs(sign_value**2 - 1) < mp.mpf('1e-40')
        sign = 1 if mp.re(sign_value) > 0 else -1
        scale = mp.mpc(complex(crandom()))           # free lift scaling bar u_3(0)
        j30 = m['d5'] / (4 * (root - rho0))
        bar = ([hat[j] * (j30 / scale) / factors[j] for j in range(2)] + [scale]
               + [hat[j + 2] * scale / factors[j] for j in range(2)] + [j30 / scale])
        invariants = dfwm_invariants(bar, m['chi'], sign)
        residuals.append(float(max(abs(invariants[0] - m['powers'][0]), abs(invariants[1] - m['powers'][1]),
                                   abs(invariants[2] - m['energy']))))
        discrepancies.append(compare(bar, hat, as_data(m['chi'], sign, b1, b2, factors, m['theta'])))
assert max(residuals) < 1e-40 and max(discrepancies) < 1e-25
report['forward'] = dict(couplers=10, lifts=len(residuals), max_matching_residual=max(residuals),
                         median_projection_discrepancy=float(np.median(discrepancies)),
                         max_projection_discrepancy=max(discrepancies))
print(f'PASS: S9.2 lift for 10 random complex couplers x 4 roots, random free scaling: matching residual '
      f'{max(residuals):.0e}; projected discrepancy median {np.median(discrepancies):.0e}, max {max(discrepancies):.0e}')


# ------------------------------------------------------------------ B. counting
def leaf_map(coupler, root_guess):
    gamma1, b0, b1, b2 = coupler
    root = mp.findroot(lambda r: mp.polyval(list(reversed(quartic(gamma1, b0, b1, b2))), r), root_guess)
    m = matching(gamma1, b0, b1, b2, root)
    return [m['chi'], *m['powers'], m['energy']], root


ranks, alignments, scaling_changes = [], [], []
for _ in range(20):
    coupler = [mp.mpc(complex(x)) for x in crandom(4)]
    root = mp.polyroots(list(reversed(quartic(*coupler))), maxsteps=800, extraprec=400)[0]
    base, _ = leaf_map(coupler, root)
    step = mp.mpf('1e-20')
    columns = []
    for k in range(4):
        shifted = list(coupler)
        shifted[k] += step
        columns.append([(p - q) / step for p, q in zip(leaf_map(shifted, root)[0], base)])
    jac = np.array([[complex(columns[k][i]) for k in range(4)] for i in range(4)])
    _, singular, vh = np.linalg.svd(jac)
    ranks.append(int(np.sum(singular > 1e-12 * singular[0])))
    # Generator of the coupler scaling (hat u, hat v, b_2) -> (k hat u, k hat v, b_2/k^2) at k = 1.
    generator = np.array([complex(2 * coupler[0]), complex(2 * coupler[1]), 0, complex(-2 * coupler[3])])
    null = vh[-1].conj()
    alignments.append(float(abs(np.vdot(generator, null)) / np.linalg.norm(generator)))
    k = mp.mpc(complex(crandom()))
    scaled, _ = leaf_map([k**2 * coupler[0], k**2 * coupler[1], coupler[2], coupler[3] / k**2], root * k**2)
    scaling_changes.append(float(max(abs(p - q) / abs(q) for p, q in zip(scaled, base))))
assert set(ranks) == {3} and min(alignments) > 1 - 1e-12 and max(scaling_changes) < 1e-40
report['counting'] = dict(points=20, ranks=sorted(set(ranks)), null_vector_alignment_with_scaling=min(alignments),
                          change_under_finite_scaling=max(scaling_changes))
print('PASS: (gamma_1, b_0, b_1, b_2) -> (chi, matched powers, bar H) has rank 3 at 20 random couplers; its null '
      f'direction is the coupler scaling (alignment {min(alignments):.12f}), which leaves the matched data unchanged '
      f'({max(scaling_changes):.0e}). The matched degenerate-FWM leaves therefore satisfy one relation among '
      'chi, the two weighted power differences and bar H: for fixed chi they form a codimension-one family, and '
      'the lifts of one coupler trajectory lie on a single level set (codimension three).')
print(json.dumps(report, indent=2))
