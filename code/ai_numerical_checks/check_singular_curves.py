"""FWM envelopes on singular elliptic curves (review point M4).

Run: .venv/bin/python code/ai_numerical_checks/check_singular_curves.py

Symbolic (SymPy, exact):
  S1. For g2 = 12 e^2, g3 = -8 e^3 (cubic 4 (t - e)^2 (t + 2e)) and k^2 = 3e,
        wp = e + k^2 / sinh(kz)^2,  zeta = -e z + k coth(kz),  sigma = exp(-e z^2 / 2) sinh(kz) / k
      satisfy wp'^2 = 4 wp^3 - g2 wp - g3, zeta' = -wp and sigma'/sigma = zeta, with wp ~ 1/z^2,
      zeta ~ 1/z, sigma ~ z; at e = 0 (g2 = g3 = 0) they become 1/z^2, 1/z, z. Both sets satisfy the zeta
      addition and sigma product identities used to derive and normalise Eq. (eq:u-v-quartic).
  S2. If the quartic F has a double root rho_d and simple roots lambda_1, r, then g2^3 = 27 g3^2,
      and the substitution xi(rho) = c + F'(lambda_1) / (4 (rho - lambda_1)) of Eq. (eq:rho-wp)
      sends rho_d to the double root e of the cubic. A triple root gives g2 = g3 = 0.
  S3. wp(x) = e has no finite solution, so an inversion diverges only if its point is rho_d:
      z0 (point rho_0) only for the equilibrium rho_0 = rho_d; z1 (point rho = infinity, xi = c) never,
      since c - e = -F'(lambda_1) / (4 (rho_d - lambda_1)) != 0; mu_j (point gamma_j) only if
      Q(gamma_j) = 0 and gamma_k = gamma_j for some k != j. lambda_1 must be a simple root.
  S4. With these functions the Baker-Akhiezer function of Eq. (eq:ba-kronecker) is
        Psi(x, a) = k sinh(k(x + a)) / (sinh(kx) sinh(ka)) exp(-kx coth(ka))   ((x + a) / (xa) exp(-x / a) at e = 0),
      satisfies the Lame equation (eq:general-ba-lame), and U = Psi(x, a), V = -Psi(x, -a) have Wronskian wp'(a).
Numerical (mpmath, 50 digits). The envelopes of Eq. (eq:u-v-quartic) are evaluated by
fwm_high_precision.py with the elementary functions of S1 in place of wp, zeta, sigma:
  N1. complex data tuned to a double root: initial data, normalisation, mode-equation residual,
      and agreement with direct integration (mpmath Taylor method, 30 digits);
  N2. physical-slice data with a double root, as N1. (a) Constructed so that two allowed bands touch
      at rho_d: k is real and rho tends to rho_d as z -> +-infinity (the separatrix, hyperbolic).
      (b) A phase mismatch tuned so that a band away from rho_0 shrinks to a point: k is imaginary
      and the orbit is periodic with period pi/|k| (trigonometric);
  N3. complex data tuned to a triple root (rational case): as N1;
  N4. continuity: for the N1, N2a and N2b data moved off the singular curve by eps, the elliptic
      constants z0, z1, nu_j (up to periods) and the envelopes converge to the singular ones. The
      complex case is followed to eps = 1e-8 (normalised discriminant ~4e-9), below which the half-period
      initialiser of weierstrass_modified.py fails; the physical cases to eps = 1e-16.
  N5. normal form (Section 3) on the singular curves of N1, N2a, N2b and N3. Each trajectory is mapped by the
      gauge (Supplement S5.1, with mp.quad for the product integrals), the normalisation (eq:hat-to-bar) and the
      rescaling to the parameter-free variables. From the mapped initial data alone, Supplement S13 gives tilde
      invariants equal to chi^4 g2, chi^6 g3 (still singular), xi0 = z0/chi and a_j = nu_j/chi; the envelopes
      (eq:u-v-tilde), with the elementary functions, then reproduce the mapped trajectory and solve
      (eq:uv-tilde-system). The Baker-Akhiezer, Wronskian and Lame relations of Supplement S8.1 hold, and the
      Abel sums of nu_j and a_j vanish modulo the surviving period i pi / k (exactly for the rational case).
      Physical charts: the separatrix reaches one simple root, so the other keeps h finite and nonzero on the
      whole real line; on the periodic singular curve both simple roots are turning points, so h is singular
      at one turning point on either chart and overlapping local charts are used.
"""
import json

import numpy as np
import sympy as sp
from mpmath import mp

from fwm_high_precision import FWMSolution

mp.dps = 50
rng = np.random.default_rng(20261210)
report = {}

# ------------------------------------------------------------------ S1. elementary wp, zeta, sigma
z, e = sp.symbols('z e')
k = sp.sqrt(3 * e)
wp_s = e + k**2 / sp.sinh(k * z)**2
zeta_s = -e * z + k * sp.coth(k * z)
sigma_s = sp.exp(-e * z**2 / 2) * sp.sinh(k * z) / k
g2_s, g3_s = 12 * e**2, -8 * e**3
assert sp.simplify((sp.diff(wp_s, z)**2 - (4 * wp_s**3 - g2_s * wp_s - g3_s)).rewrite(sp.exp)) == 0
assert sp.simplify((sp.diff(zeta_s, z) + wp_s).rewrite(sp.exp)) == 0
assert sp.simplify((sp.diff(sigma_s, z) / sigma_s - zeta_s).rewrite(sp.exp)) == 0
assert sp.series(wp_s - 1 / z**2, z, 0, 2).removeO() == 0          # wp = 1/z^2 + O(z^2)
assert sp.series(zeta_s - 1 / z, z, 0, 3).removeO() == 0           # zeta = 1/z + O(z^3)
assert sp.series(sigma_s - z, z, 0, 5).removeO() == 0              # sigma = z + O(z^5)
assert sp.expand(4 * z**3 - g2_s * z - g3_s - 4 * (z - e)**2 * (z + 2 * e)) == 0
assert [sp.limit(f, e, 0) for f in (wp_s, zeta_s, sigma_s)] == [z**-2, 1 / z, z]
# The identities used to derive and normalise Eq. (eq:u-v-quartic), at random complex points (50 digits):
#   wp'(x) / (wp(x) - wp(y)) = zeta(x + y) + zeta(x - y) - 2 zeta(x),
#   wp(x) - wp(y) = -sigma(x + y) sigma(x - y) / (sigma(x)^2 sigma(y)^2).
wp_f, wpd_f, zeta_f, sigma_f = (sp.lambdify((z, e), f, 'mpmath') for f in (wp_s, sp.diff(wp_s, z), zeta_s, sigma_s))
identity_errors = []
for _ in range(20):
    xv, yv, ev = (mp.mpc(*rng.normal(size=2)) for _ in range(3))
    identity_errors.append(abs(wpd_f(xv, ev) / (wp_f(xv, ev) - wp_f(yv, ev))
                               - zeta_f(xv + yv, ev) - zeta_f(xv - yv, ev) + 2 * zeta_f(xv, ev)))
    identity_errors.append(abs((wp_f(xv, ev) - wp_f(yv, ev)) * sigma_f(xv, ev)**2 * sigma_f(yv, ev)**2
                               + sigma_f(xv + yv, ev) * sigma_f(xv - yv, ev)))
    identity_errors.append(abs(-2 / xv**3 / (xv**-2 - yv**-2) - 1 / (xv + yv) - 1 / (xv - yv) + 2 / xv)
                           + abs((xv**-2 - yv**-2) * xv**2 * yv**2 + (xv + yv) * (xv - yv)))
assert max(identity_errors) < 1e-45
print('PASS S1: elementary wp, zeta, sigma for g2 = 12e^2, g3 = -8e^3 (and 1/z^2, 1/z, z at e = 0), '
      f'with the zeta addition and sigma product identities ({float(max(identity_errors)):.0e})')


# ------------------------------------------------------------------ S2. quartic with a double root
def weierstrass_data(d, lam):
    g2 = d[0] * d[4] - d[1] * d[3] / 4 + d[2]**2 / 12
    g3 = d[0] * d[2] * d[4] / 6 - d[0] * d[3]**2 / 16 - d[1]**2 * d[4] / 16 + d[1] * d[2] * d[3] / 48 - d[2]**3 / 216
    fp = sum(l * d[l] * lam**(l - 1) for l in range(1, 5))
    c = d[2] / 12 + d[3] * lam / 4 + d[4] * lam**2 / 2
    return g2, g3, fp, c


rho, d4, rd, lam1, r3 = sp.symbols('rho d4 rho_d lambda_1 r_3')
for F, label in ((d4 * (rho - rd)**2 * (rho - lam1) * (rho - r3), 'double'),
                 (d4 * (rho - rd)**3 * (rho - lam1), 'triple')):
    d = sp.Poly(sp.expand(F), rho).all_coeffs()[::-1]
    g2, g3, fp, c = weierstrass_data(d, lam1)
    xi = lambda r: c + fp / (4 * (r - lam1))
    # The substitution maps rho'^2 = F to xi'^2 = 4 xi^3 - g2 xi - g3.
    assert sp.cancel(fp**2 * F / (16 * (rho - lam1)**4) - (4 * xi(rho)**3 - g2 * xi(rho) - g3)) == 0
    if label == 'double':
        assert sp.expand(g2**3 - 27 * g3**2) == 0
        e_d = xi(rd)
        assert sp.cancel(4 * e_d**3 - g2 * e_d - g3) == 0 and sp.cancel(12 * e_d**2 - g2) == 0
        assert sp.cancel(c - e_d + fp / (4 * (rd - lam1))) == 0
    else:
        assert sp.expand(g2) == 0 and sp.expand(g3) == 0
print('PASS S2: double root -> g2^3 = 27 g3^2 with xi(rho_d) the double root of the cubic; triple root -> g2 = g3 = 0')

# ------------------------------------------------------------------ S3. which inversions can diverge
x = sp.symbols('x')
assert sp.solve(sp.Eq(wp_s.subs(z, x), e), x) == []                 # wp(x) = e: no finite x
gam = sp.symbols('gamma1:5')
b = sp.symbols('b0:3')
Q = b[0] + b[1] * rho + b[2] * rho**2
F = Q**2 - 4 * sp.prod([g - rho for g in gam])
for j in range(4):
    others = sp.prod([gam[m] - gam[j] for m in range(4) if m != j])
    assert sp.expand(F.subs(rho, gam[j]) - Q.subs(rho, gam[j])**2) == 0
    assert sp.expand(sp.diff(F, rho).subs(rho, gam[j]) - (2 * Q * sp.diff(Q, rho)).subs(rho, gam[j]) - 4 * others) == 0
print('PASS S3: wp(x) = e has no finite solution; gamma_j is a double root iff Q(gamma_j) = 0 and gamma_k = gamma_j')


# ------------------------------------------------------------------ S4. Baker-Akhiezer factors
# Psi(x, a) = sigma(x + a) / (sigma(x) sigma(a)) exp(-x zeta(a)) of Eq. (eq:ba-kronecker), with k^2 = 3e.
a, kk = sp.symbols('a'), sp.symbols('k', positive=True)
on_k = lambda f: f.subs(e, kk**2 / 3)
wp_k, wpd_k = (lambda w: on_k(wp_s).subs(z, w)), (lambda w: on_k(sp.diff(wp_s, z)).subs(z, w))
Psi_s = (on_k(sigma_s).subs(z, x + a) / (on_k(sigma_s).subs(z, x) * on_k(sigma_s).subs(z, a))
         * sp.exp(-x * on_k(zeta_s).subs(z, a)))
Psi_elem = kk * sp.sinh(kk * (x + a)) / (sp.sinh(kk * x) * sp.sinh(kk * a)) * sp.exp(-kk * x * sp.coth(kk * a))
Psi_rat = (x + a) / (x * a) * sp.exp(-x / a)
assert sp.simplify(sp.powsimp(Psi_s / Psi_elem, force=True)) == 1        # the Gaussian factors cancel
for Psi, wp_a, wp_x, wpd_a in ((Psi_elem, wp_k(a), wp_k(x), wpd_k(a)), (Psi_rat, a**-2, x**-2, -2 / a**3)):
    U_, V_ = Psi, -Psi.subs(a, -a)
    assert sp.simplify(((sp.diff(Psi, x, 2) - (2 * wp_x + wp_a) * Psi) / Psi).rewrite(sp.exp)) == 0
    assert sp.simplify((sp.diff(U_, x) * V_ - U_ * sp.diff(V_, x) - wpd_a).rewrite(sp.exp)) == 0
print('PASS S4: on singular curves Psi(x, a) = k sinh(k(x + a)) / (sinh(kx) sinh(ka)) exp(-kx coth(ka)) '
      '(rational: (x + a) / (xa) exp(-x / a)) satisfies the Lame equation with potential 2 wp(x) + wp(a), '
      "and U = Psi(x, a), V = -Psi(x, -a) have Wronskian wp'(a)")
report['symbolic'] = 'S1-S4 pass'


# ------------------------------------------------------------------ singular-curve evaluator
class SingularCurve:
    """wp, zeta and sigma on the singular curve with invariants g2, g3 (triple: g2 = g3 = 0)."""

    def __init__(self, g2, g3, triple=False):
        self.triple = triple
        self._set_lattice(g2, g3)

    @property
    def period(self):
        """The surviving period i pi / k of wp (None for the rational case)."""
        return None if self.triple else 1j * mp.pi / self.k

    def _set_lattice(self, g2, g3):
        self.e = mp.mpc(0) if self.triple else -3 * g3 / (2 * g2)
        self.k = mp.sqrt(3 * self.e)
        scale = max(abs(g2), abs(g3)**(mp.mpf(2) / 3), abs(self.e)**2, mp.mpf(1))
        self.curve_error = float(max(abs(g2 - 12 * self.e**2), abs(g3 + 8 * self.e**3)**(mp.mpf(2) / 3)) / scale)
        self.om = None
        return None

    def wp(self, x):
        return 1 / x**2 if self.triple else self.e + self.k**2 / mp.sinh(self.k * x)**2

    def wp_prime(self, x):
        return -2 / x**3 if self.triple else -2 * self.k**3 * mp.cosh(self.k * x) / mp.sinh(self.k * x)**3

    def invwp(self, value, derivative):
        x = 1 / mp.sqrt(value) if self.triple else mp.asinh(self.k / mp.sqrt(value - self.e)) / self.k
        if abs(self.wp_prime(x) - derivative) > abs(self.wp_prime(x) + derivative):
            x = -x
        assert abs(self.wp(x) - value) + abs(self.wp_prime(x) - derivative) < mp.mpf(10)**(-30) * (1 + abs(derivative))
        return x

    def zeta(self, x):
        return 1 / x if self.triple else -self.e * x + self.k * mp.coth(self.k * x)

    def sigma(self, x):
        return x if self.triple else mp.exp(-self.e * x**2 / 2) * mp.sinh(self.k * x) / self.k


class SingularFWMSolution(SingularCurve, FWMSolution):
    """Eq. (eq:u-v-quartic) with wp, zeta, sigma replaced by their forms on the singular curve."""

    def __init__(self, *args, triple=False, **kwargs):
        self.triple = triple
        FWMSolution.__init__(self, *args, **kwargs)


def quartic(u0, v0, aa, AA):
    """Coefficients d_l of rho'^2 = F(rho), as in fwm_high_precision.FWMSolution."""
    products = [u * v for u, v in zip(u0, v0)]
    rho0 = -sum(products) / 4
    gamma = [p + rho0 for p in products]
    H = (-sum(aa[j] * products[j] for j in range(4)) - sum(AA[j][m] * products[j] * products[m]
                                                          for j in range(4) for m in range(4)) / 2
         + mp.fprod(u0) + mp.fprod(v0))
    b0 = H + sum(aa[j] * gamma[j] for j in range(4)) + sum(AA[j][m] * gamma[j] * gamma[m]
                                                          for j in range(4) for m in range(4)) / 2
    b1 = -sum(aa) - sum(AA[j][m] * gamma[m] for j in range(4) for m in range(4))
    b2 = sum(sum(row) for row in AA) / 2
    poly = [b2**2, 2 * b1 * b2, b1**2 + 2 * b0 * b2, 2 * b0 * b1, b0**2]     # Q^2, highest first
    gamma_poly = [mp.mpc(1)]
    for g in gamma:
        gamma_poly = list(np.polymul(gamma_poly, [-1, g]))
    return [poly[i] - 4 * gamma_poly[i] for i in range(5)][::-1], rho0, gamma


def invariants(u0, v0, aa, AA):
    d, _, _ = quartic(u0, v0, aa, AA)
    g2, g3, _, _ = weierstrass_data(d, 0)
    return g2, g3


def roots_and_double(d):
    roots = mp.polyroots(d[::-1], maxsteps=800, extraprec=4 * mp.prec)
    pairs = [(abs(roots[i] - roots[j]), i, j) for i in range(4) for j in range(i + 1, 4)]
    _, i, j = min(pairs)
    rho_d = (roots[i] + roots[j]) / 2
    simple = [roots[m] for m in range(4) if m not in (i, j)]
    derivative = lambda r: sum(l * d[l] * r**(l - 1) for l in range(1, 5))
    lam = max(simple, key=lambda r: abs(derivative(r)))
    return roots, rho_d, lam


def rhs(aa, AA):
    def f(_z, s):
        us, vs = s[:4], s[4:]
        phase = [aa[j] + sum(AA[j][m] * us[m] * vs[m] for m in range(4)) for j in range(4)]
        return ([-phase[j] * us[j] + mp.fprod(vs[m] for m in range(4) if m != j) for j in range(4)]
                + [phase[j] * vs[j] - mp.fprod(us[m] for m in range(4) if m != j) for j in range(4)])
    return f


def integration_discrepancy(solution, points):
    with mp.workdps(30):
        ode = mp.odefun(rhs(solution.aa, solution.AA), 0, solution.u0 + solution.v0)
        worst = mp.mpf(0)
        for zv, fields in zip(points, solution.evaluate(points)):
            exact = ode(mp.mpf(zv))
            worst = max(worst, max(abs(p - q) for p, q in zip(fields, exact)) / max(abs(q) for q in exact))
    return float(worst)


def describe(solution, rho_d, points):
    gaps = dict(rho0=abs(-sum(u * v for u, v in zip(solution.u0, solution.v0)) / 4 - rho_d),
                gamma=min(abs(g - rho_d) for g in solution.gamma), lambda1=abs(solution.lam1 - rho_d))
    constants = [solution.z0, solution.z1] + list(solution.nus)
    return dict(curve_error=solution.curve_error,
                normalised_discriminant=solution.normalised_discriminant,
                e=complex(solution.e), k=complex(solution.k),
                distance_from_double_root={key: float(v) for key, v in gaps.items()},
                max_abs_constant=float(max(abs(cst) for cst in constants)),
                normalisation_error=float(solution.normalisation_error),
                ode_residual=solution.ode_residual(points),
                integration_discrepancy=integration_discrepancy(solution, points))


def crandom(size, scale=1.0):
    return [mp.mpc(complex(w)) for w in scale * (rng.normal(size=size) + 1j * rng.normal(size=size))]


def symmetric(values):
    it = iter(values)
    M = [[None] * 4 for _ in range(4)]
    for j in range(4):
        for m in range(j, 4):
            M[j][m] = M[m][j] = next(it)
    return M


points = [mp.mpf('0.5'), mp.mpf(1), mp.mpf(2)]
tolerance = mp.mpf(10)**(-45)

# ------------------------------------------------------------------ N1. complex, double root
u0, v0, aa, AA = crandom(4, 0.6), crandom(4, 0.6), crandom(4), symmetric(crandom(10, 0.5))


def disc_complex(t):
    g2, g3 = invariants([t] + u0[1:], v0, aa, AA)
    return (g2**3 - 27 * g3**2) / (abs(g2)**3 + 27 * abs(g3)**2)


t_complex = mp.findroot(disc_complex, u0[0], tol=tolerance**2)
u0_n1 = [t_complex] + u0[1:]
d, _, _ = quartic(u0_n1, v0, aa, AA)
_, rho_d1, lam = roots_and_double(d)
n1 = SingularFWMSolution(u0_n1, v0, aa, AA, root=lam)
report['N1_complex_double_root'] = describe(n1, rho_d1, points)
r = report['N1_complex_double_root']
assert r['curve_error'] < 1e-30 and r['normalisation_error'] < 1e-40
assert r['ode_residual'] < 1e-30 and r['integration_discrepancy'] < 1e-25
print(f"PASS N1: complex double root; residual {r['ode_residual']:.0e}, "
      f"direct integration {r['integration_discrepancy']:.0e}, constants |.| <= {r['max_abs_constant']:.2f}")

# ------------------------------------------------------------------ N2. physical slice
# On the slice, gamma_j = i c_j, rho = i y and F(i y) = q(y)^2 - 4 P(y), with P(y) = prod_j (c_j - y)
# fixed by the powers and q(y) = Q(i y) a real quadratic set by a_j, a_jk and the input phase.
S = [1, 1, -1, -1]
slice_v = lambda us: [-1j * S[j] * mp.conj(us[j]) for j in range(4)]


def physical_from_q(c, y0, q, phases, A_shape, alpha):
    """Slice data with gamma_j = i c_j, rho_0 = i y0 and Q(i y) = q0 + q1 y + q2 y^2."""
    q0, q1, q2 = q
    b2, b1 = -q2, -1j * q1
    AA = [[mp.mpc(A_shape[j][m] * 2 * b2 / sum(map(sum, A_shape))) for m in range(4)] for j in range(4)]
    gamma = [1j * cj for cj in c]
    alpha = [mp.mpf(a) for a in alpha]
    alpha[0] += mp.im(-b1 - sum(AA[j][m] * gamma[m] for j in range(4) for m in range(4))) - sum(alpha)
    aa = [mp.mpc(0, a) for a in alpha]
    powers = [-S[j] * (c[j] - y0) for j in range(4)]
    P0 = mp.fprod(cj - y0 for cj in c)
    theta = [mp.mpf(p) for p in phases]
    theta[0] = mp.acos((q0 + q1 * y0 + q2 * y0**2) / (2 * mp.sqrt(P0))) - sum(theta[1:])
    us = [mp.sqrt(p) * mp.expj(th) for p, th in zip(powers, theta)]
    return us, slice_v(us), aa, AA


# N2a. Separatrix: q tangent to 2 sqrt(P) from below at y_d, so two allowed bands (F <= 0) touch at y_d.
c_sep, y_d, y0_sep = [mp.mpf(v) for v in ('-1.1', '-0.6', '0.7', '1.0')], mp.mpf('0.1'), mp.mpf('0.25')
g = lambda y: 2 * mp.sqrt(mp.fprod(cj - y for cj in c_sep))
g0, g1, g2_ = g(y_d), mp.diff(g, y_d), mp.diff(g, y_d, 2)
kappa = g2_ / 2 - 1
q_sep = (g0 - g1 * y_d + kappa * y_d**2, g1 - 2 * kappa * y_d, kappa)
A_shape = symmetric([mp.mpf(w) for w in rng.uniform(0.5, 1.5, size=10)])
alpha_sep, phases_sep = list(rng.normal(size=4)), list(rng.uniform(0, 2 * np.pi, size=4))
sep_data = physical_from_q(c_sep, y0_sep, q_sep, phases_sep, A_shape, alpha_sep)
d, _, _ = quartic(*sep_data)
_, rho_d2, lam = roots_and_double(d)
assert abs(rho_d2 - 1j * y_d) < 1e-20
n2 = SingularFWMSolution(*sep_data, root=lam)
report['N2a_physical_separatrix'] = describe(n2, rho_d2, points)
far = [mp.mpf(v) for v in (5, 10, 20)]
approach = {}
for sign in (1, -1):
    zs = [sign * v for v in far]
    for zv, fields in zip(zs, n2.evaluate(zs)):
        approach[f'{float(zv):+.0f}'] = float(abs(n2.gamma[0] - fields[0] * fields[4] - rho_d2))
r = report['N2a_physical_separatrix']
r['rho_minus_rho_d'] = approach
r['k'] = complex(n2.k)
assert r['curve_error'] < 1e-30 and r['normalisation_error'] < 1e-40
assert r['ode_residual'] < 1e-30 and r['integration_discrepancy'] < 1e-25
assert abs(mp.im(n2.k)) < 1e-30 * abs(n2.k)          # k real: hyperbolic along real z
assert approach['+20'] < 1e-6 * approach['+5'] and approach['-20'] < 1e-6 * approach['-5']
print(f"PASS N2a: physical separatrix (k = {r['k'].real:.3f}, real); residual {r['ode_residual']:.0e}, "
      f"direct integration {r['integration_discrepancy']:.0e}; |rho - rho_d| at z = -20, -5, 5, 20: "
      + ', '.join(f"{approach[key]:.0e}" for key in ('-20', '-5', '+5', '+20')))

# N2b. Periodic: random slice data with the phase mismatch a_1 tuned until an allowed band away from
# rho_0 shrinks to a point (an elliptic fixed point); the orbit through rho_0 stays periodic.
def disc_physical(t):
    g2, g3 = invariants(*per_data(t))
    assert abs(mp.im(g2)) + abs(mp.im(g3)) < mp.mpf(10)**(-40) * (abs(g2) + abs(g3))   # real on the slice
    return mp.re(g2**3 - 27 * g3**2)


grid = [mp.mpf(i) / 5 for i in range(-75, 76)]
bracket = None
while bracket is None:      # draw slice data until the scan of a_1 crosses a singular curve
    u_per = crandom(4, 1.0)
    alpha_per = list(rng.normal(size=4))
    AA_per = symmetric([mp.mpc(w) for w in rng.normal(size=10) * 0.5])
    per_data = lambda t: (u_per, slice_v(u_per), [mp.mpc(0, t)] + [mp.mpc(0, a) for a in alpha_per[1:]], AA_per)
    values = [disc_physical(t) for t in grid]
    bracket = next(((grid[i], grid[i + 1]) for i in range(len(grid) - 1) if values[i] * values[i + 1] < 0), None)
t_per = mp.findroot(disc_physical, bracket, solver='anderson', tol=tolerance**2)
d, _, _ = quartic(*per_data(t_per))
_, rho_dp, lam = roots_and_double(d)
n2b = SingularFWMSolution(*per_data(t_per), root=lam)
report['N2b_physical_periodic'] = describe(n2b, rho_dp, points)
r = report['N2b_physical_periodic']
r['k'] = complex(n2b.k)
period = mp.pi / abs(n2b.k)
r['period'] = float(period)
z_late = [mp.mpf('0.3'), mp.mpf('0.3') + period, mp.mpf('0.3') + 3 * period]
late = n2b.evaluate(z_late)
r['rho_repeat_error'] = float(max(abs((late[i][0] * late[i][4]) - (late[0][0] * late[0][4])) for i in (1, 2)))
assert r['curve_error'] < 1e-30 and r['normalisation_error'] < 1e-40
assert r['ode_residual'] < 1e-30 and r['integration_discrepancy'] < 1e-25
assert abs(mp.re(n2b.k)) < 1e-30 * abs(n2b.k) and r['rho_repeat_error'] < 1e-35   # k imaginary: periodic
print(f"PASS N2b: physical periodic double root (k = {r['k'].imag:.3f}i); residual {r['ode_residual']:.0e}, "
      f"direct integration {r['integration_discrepancy']:.0e}; rho repeats with period pi/|k| "
      f"to {r['rho_repeat_error']:.0e}")

# ------------------------------------------------------------------ N3. complex, triple root
u0_t, v0_t, aa_t, AA_t = crandom(4, 0.6), crandom(4, 0.6), crandom(4), symmetric(crandom(10, 0.5))


def g_pair(t0, t1):
    g2, g3 = invariants([t0, t1] + u0_t[2:], v0_t, aa_t, AA_t)
    return g2, g3


t_pair = mp.findroot(g_pair, (u0_t[0], u0_t[1]), tol=mp.mpf(10)**-80, maxsteps=200)
u0_n3 = [t_pair[0], t_pair[1]] + u0_t[2:]
d, _, _ = quartic(u0_n3, v0_t, aa_t, AA_t)
roots = mp.polyroots(d[::-1], maxsteps=800, extraprec=4 * mp.prec)
centre = sum(roots) / 4
rho_t = min(roots, key=lambda r: sum(abs(r - s) for s in roots))
lam_t = max(roots, key=lambda r: abs(r - centre))
n3 = SingularFWMSolution(u0_n3, v0_t, aa_t, AA_t, root=lam_t, triple=True)
report['N3_complex_triple_root'] = describe(n3, rho_t, points)
r = report['N3_complex_triple_root']
assert r['curve_error'] < 1e-30 and r['normalisation_error'] < 1e-40
assert r['ode_residual'] < 1e-30 and r['integration_discrepancy'] < 1e-25
print(f"PASS N3: complex triple root (rational case); residual {r['ode_residual']:.0e}, "
      f"direct integration {r['integration_discrepancy']:.0e}")


# ------------------------------------------------------------------ N4. continuity
def nearest_translate(value, target, om):
    periods = [2 * om[0], 2 * om[1]]
    basis = mp.matrix([[mp.re(p) for p in periods], [mp.im(p) for p in periods]])
    m, n = mp.lu_solve(basis, mp.matrix([mp.re(target - value), mp.im(target - value)]))
    best = None
    for i in (mp.floor(m), mp.ceil(m)):
        for j in (mp.floor(n), mp.ceil(n)):
            candidate = value + i * periods[0] + j * periods[1]
            best = candidate if best is None or abs(candidate - target) < abs(best - target) else best
    return best


def continuity(singular, build, epsilons=('1e-4', '1e-8', '1e-12', '1e-16')):
    rows = []
    for eps in epsilons:
        elliptic = build(mp.mpf(eps))
        names = ['z0', 'z1'] + [f'nu{j + 1}' for j in range(4)]
        pairs = zip([elliptic.z0, elliptic.z1] + list(elliptic.nus), [singular.z0, singular.z1] + list(singular.nus))
        constant_gap = max(abs(nearest_translate(a, b, elliptic.om) - b) for a, b in pairs)
        field_gap = max(max(abs(p - q) for p, q in zip(fe, fs)) / max(abs(q) for q in fs)
                        for fe, fs in zip(elliptic.evaluate(points), singular.evaluate(points)))
        long_period = max(abs(2 * w) for w in elliptic.om)
        rows.append(dict(eps=float(eps), normalised_discriminant=elliptic.normalised_discriminant,
                         long_period=float(long_period), constants_gap=float(constant_gap),
                         fields_gap=float(field_gap)))
    return rows


report['N4_continuity'] = dict(
    # Below eps ~ 1e-8 here the helper's half-period initialiser fails (nome too close to 1).
    complex=continuity(n1, lambda eps: FWMSolution([t_complex + eps] + u0[1:], v0, aa, AA, root=n1.lam1),
                       epsilons=('1e-4', '1e-6', '1e-8')),
    separatrix=continuity(n2, lambda eps: FWMSolution(sep_data[0], sep_data[1], [sep_data[2][0] + mp.mpc(0, eps)]
                                                      + sep_data[2][1:], sep_data[3], root=n2.lam1)),
    periodic=continuity(n2b, lambda eps: FWMSolution(*per_data(t_per + eps), root=n2b.lam1)))
for label, rows in report['N4_continuity'].items():
    gaps = [row['fields_gap'] for row in rows]
    assert all(b < a for a, b in zip(gaps, gaps[1:])) and gaps[-1] < 1e2 * rows[-1]['eps'], (label, rows)
    assert all(row['constants_gap'] < 1e-2 for row in rows[1:]), (label, rows)
    print(f'PASS N4 ({label}): eps = ' + ', '.join(f"{row['eps']:.0e}" for row in rows)
          + '; long period ' + ', '.join(f"{row['long_period']:.0f}" for row in rows)
          + '; constants gap ' + ', '.join(f"{row['constants_gap']:.0e}" for row in rows)
          + '; envelope gap ' + ', '.join(f'{g:.0e}' for g in gaps))


# ------------------------------------------------------------------ N5. normal form
def modulo(value, period):
    """Distance of value from the period multiples (from 0 for the rational case)."""
    if period is None:
        return abs(value)
    ratio = value / period
    return abs(ratio - mp.nint(mp.re(ratio))) * abs(period)


def path_roots(solution, z_lo, z_hi, samples=4000):
    """Distance (in orbit widths) from the real path rho(z), z in [z_lo, z_hi], to each root of the quartic."""
    path = [solution.lam1 + solution.fp / (4 * (solution.wp(z_lo + (z_hi - z_lo) * i / samples - solution.z0)
                                                - solution.c)) for i in range(samples + 1)]
    width = max(abs(p - q) for p in (min(path, key=mp.im), max(path, key=mp.im)) for q in path)
    roots = mp.polyroots(solution.d[::-1], maxsteps=800, extraprec=4 * mp.prec)
    return [(r, float(min(abs(r - p) for p in path) / width)) for r in roots]


def normal_form_chain(solution, z_values):
    """Tilde fields at z_values from the trajectory, by the gauge (S5.1), normalisation (eq:hat-to-bar)
    and rescaling of Section 3, with the root branches fixed by continuity from z = 0."""
    gamma, (b0, b1, b2), lam, d5, aa, AA = solution.gamma, solution.b, solution.lam1, solution.fp, solution.aa, solution.AA
    q1 = b0 + b1 * lam + b2 * lam**2
    chi = 8 * q1 / d5
    c = [mp.sqrt(4 * lam * (g - lam)) for g in gamma]
    varsigma = q1 / (2 * mp.fprod(c) / (16 * lam**2))
    assert abs(varsigma**2 - 1) < 1e-40
    varsigma = mp.nint(mp.re(varsigma))
    fourth = mp.mpc(varsigma)**(mp.mpf(1) / 4)
    theta = [q1 / (2 * (g - lam)) + b1 / 4 + b2 * (g + lam) / 2 - 1 / chi for g in gamma]
    assert abs(sum(theta)) < 1e-40 * max(abs(t) for t in theta)
    sum_A = sum(map(sum, AA))
    linear = [aa[j] - sum(aa) / 4 - gamma[j] * sum_A / 4 for j in range(4)]
    M = [[AA[j][m] - sum(AA[l][m] for l in range(4)) / 4 for m in range(4)] for j in range(4)]
    rho = lambda t: lam + d5 / (4 * (solution.wp(t - solution.z0) - solution.c))
    h = lambda t: lam * d5 / (lam - rho(t))
    out, root_h, previous, integral = [], mp.sqrt(h(0)), mp.mpf(0), mp.mpf(0)
    for zv, fields in zip(z_values, solution.evaluate(z_values)):
        integral += mp.quad(rho, [previous, zv])                   # int rho, so int u_m v_m = gamma_m z - int rho
        steps = max(50, int(50 * abs(zv - previous)))
        for i in range(1, steps + 1):
            candidate = mp.sqrt(h(previous + (zv - previous) * i / steps))
            root_h = candidate if abs(candidate - root_h) <= abs(candidate + root_h) else -candidate
        previous = zv
        phi = [zv * linear[j] + sum(M[j][m] * (gamma[m] * zv - integral) for m in range(4)) for j in range(4)]
        out.append([chi * root_h * mp.exp(theta[j] * zv + phi[j]) * fields[j] / (c[j] * varsigma * fourth)
                    for j in range(4)]
                   + [chi * fourth * root_h * mp.exp(-theta[j] * zv - phi[j]) * fields[4 + j] / (c[j] * varsigma)
                      for j in range(4)])
    return out, chi


class TildeSolution:
    """Eq. (eq:u-v-tilde) on a singular curve, from tilde initial data alone (Supplement S13)."""

    def __init__(self, ut0, vt0, triple=False):
        I = [p * q for p, q in zip(ut0, vt0)]
        total = sum(I)
        gt = [i - total / 4 for i in I]
        Ht = sum(i**2 / 8 - i for i in I) - (mp.fprod(ut0) + mp.fprod(vt0)) / 4
        e2 = sum(gt[i] * gt[j] for i in range(4) for j in range(i + 1, 4))
        e3 = sum(gt[i] * gt[j] * gt[m] for i in range(4) for j in range(i + 1, 4) for m in range(j + 1, 4))
        e4 = mp.fprod(gt)
        g2 = Ht**2 / 12 + Ht * (e2 / 12 + mp.mpf(16) / 3) + e2**2 / 48 + 2 * e2 / 3 - e3 / 4 + mp.mpf(64) / 3
        g3 = (Ht**3 / 216 + Ht**2 * (e2 / 144 - mp.mpf(5) / 9) + Ht * (e2**2 / 288 - 2 * e2 / 9 - e3 / 48 - mp.mpf(64) / 9)
              + e2**3 / 1728 - 5 * e2**2 / 144 - e2 * e3 / 96 - 8 * e2 / 9 + e3 / 3 + e4 / 4 - mp.mpf(512) / 27)
        curve = SingularCurve(g2, g3, triple)
        base = -Ht / 12 - e2 / 24 + mp.mpf(4) / 3
        xi0 = curve.invwp(base - total / 4, (mp.fprod(ut0) - mp.fprod(vt0)) / 4)
        spectral = [curve.invwp(base + g, Ht + e2 / 4 - g**2 / 2 - 4 * g) for g in gt]     # a_j = mu_j - xi_0
        alpha = [ut0[j] * curve.sigma(-xi0) * curve.sigma(spectral[j]) / curve.sigma(spectral[j] - xi0)
                 for j in range(4)]
        self.__dict__.update(gt=gt, Ht=Ht, g2=g2, g3=g3, curve=curve, xi0=xi0, a=spectral, alpha=alpha)
        self.v0_error = max(abs(p - q) for p, q in zip(self.fields(0)[4:], vt0)) / max(abs(q) for q in vt0)

    def fields(self, xi):
        cv, x = self.curve, xi - self.xi0
        out_u, out_v = [], []
        for j, aj in enumerate(self.a):
            growth = mp.exp(xi * (1 + self.gt[j] / 2 - cv.zeta(aj)))
            denominator = cv.sigma(x) * cv.sigma(aj)
            out_u.append(self.alpha[j] * cv.sigma(x + aj) * growth / denominator)
            out_v.append(cv.sigma(x - aj) / (self.alpha[j] * growth * denominator))
        return out_u + out_v

    def residual(self, xi):
        """Relative residual of the parameter-free equations (eq:uv-tilde-system) at xi."""
        f = self.fields(xi)
        us, vs = f[:4], f[4:]
        rhs_ = ([-(1 - us[j] * vs[j] / 4) * us[j] - mp.fprod(vs[m] for m in range(4) if m != j) / 4 for j in range(4)]
                + [(1 - us[j] * vs[j] / 4) * vs[j] + mp.fprod(us[m] for m in range(4) if m != j) / 4 for j in range(4)])
        return max(abs(mp.diff(lambda t: self.fields(t)[i], xi) - rhs_[i]) for i in range(8)) / max(map(abs, rhs_))

    def spectral_errors(self, xi):
        """Relative errors of U_j = B_j Psi(x, a_j), the Wronskian wp'(a_j) and the Lame equation (S8.1) at xi."""
        cv, x, worst = self.curve, xi - self.xi0, [mp.mpf(0)] * 3
        products = sum(p * q for p, q in zip(self.fields(xi)[:4], self.fields(xi)[4:]))
        for j, aj in enumerate(self.a):
            cj = 1 + self.gt[j] / 2
            U = lambda t: mp.exp(-cj * t) * self.fields(t)[j]
            V = lambda t: mp.exp(cj * t) * self.fields(t)[4 + j]
            Psi = cv.sigma(x + aj) / (cv.sigma(x) * cv.sigma(aj)) * mp.exp(-x * cv.zeta(aj))
            B = self.alpha[j] * mp.exp(-self.xi0 * cv.zeta(aj))
            worst[0] = max(worst[0], abs(U(xi) - B * Psi) / abs(U(xi)))
            W = mp.diff(U, xi) * V(xi) - U(xi) * mp.diff(V, xi)
            worst[1] = max(worst[1], abs(W - cv.wp_prime(aj)) / abs(cv.wp_prime(aj)))
            potential = 2 * cv.wp(x) + cv.wp(aj)
            in_products = 4 - self.Ht / 4 + sum(g**2 for g in self.gt) / 16 + self.gt[j] - products / 2
            worst[2] = max(worst[2], abs(mp.diff(U, xi, 2) - potential * U(xi)) / abs(potential * U(xi)),
                           abs(potential - in_products) / abs(potential))
        return worst


def normal_form_case(solution, z_values):
    chain, chi = normal_form_chain(solution, [mp.mpf(0)] + z_values)
    tilde = TildeSolution(chain[0][:4], chain[0][4:], triple=solution.triple)
    period = tilde.curve.period
    xis = [zv / chi for zv in z_values]
    spectral = [max(errs) for errs in zip(*(tilde.spectral_errors(xi) for xi in xis))]
    return dict(
        chi=complex(chi),
        invariant_scaling=float(max(abs(tilde.g2), abs(tilde.g3)) if solution.triple else
                                max(abs(tilde.g2 / (chi**4 * solution.g2) - 1), abs(tilde.g3 / (chi**6 * solution.g3) - 1))),
        tilde_curve_error=tilde.curve.curve_error,
        constants_vs_scaled=float(max([modulo(tilde.xi0 - solution.z0 / chi, period)]
                                      + [modulo(aj - nu / chi, period) for aj, nu in zip(tilde.a, solution.nus)])),
        abel_original=float(modulo(sum(solution.nus), solution.period)),
        abel_tilde=float(modulo(sum(tilde.a), period)),
        v0_error=float(tilde.v0_error),
        formula_vs_chain=float(max(max(abs(p - q) for p, q in zip(tilde.fields(xi), fields)) / max(map(abs, fields))
                                   for xi, fields in zip(xis, chain[1:]))),
        tilde_residual=float(max(tilde.residual(xi) for xi in xis)),
        ba_wronskian_lame=[float(w) for w in spectral])


# Which roots a physical path reaches: the separatrix reaches one simple root (and tends to rho_d);
# on the periodic singular curve both simple roots are turning points.
sep_roots, per_roots = path_roots(n2, -20, 20), path_roots(n2b, 0, period)
unvisited = [r for r, dist in sep_roots if dist > 1e-2 and abs(r - rho_d2) > 1e-10]
assert len(unvisited) == 1
assert sorted(dist for r, dist in per_roots if abs(r - rho_dp) > 1e-10)[-1] < 1e-4
n2c = SingularFWMSolution(*sep_data, root=unvisited[0])          # chart with the unreached simple root
h_path = [abs(4 * n2c.lam1 * (n2c.c - n2c.wp(mp.mpf(t) / 10 - n2c.z0))) for t in range(-200, 201)]   # (eq:dwp-h-bar)
report['N5_physical_charts'] = dict(
    separatrix_root_distances=[float(dist) for _, dist in sep_roots],
    separatrix_h_max_over_min=float(max(h_path) / min(h_path)),
    periodic_root_distances=[float(dist) for _, dist in per_roots])
assert max(h_path) / min(h_path) < 1e3
print('PASS N5 (charts): the separatrix reaches one simple root, so the other gives h finite and nonzero on the '
      f"whole real line (max|h|/min|h| = {report['N5_physical_charts']['separatrix_h_max_over_min']:.1f} on [-20, 20]); "
      'on the periodic singular '
      'curve both simple roots are turning points, so overlapping local charts are needed')

# The z0 of a periodic case with a reached lambda_1 is a real pole of h: stay inside one chart.
pole = mp.re(n2b.z0) % period
assert abs(mp.im(n2b.z0)) < 1e-30
cases = dict(N1_complex_double_root=(n1, points),
             N2a_physical_separatrix=(n2c, [mp.mpf(2), mp.mpf(10), mp.mpf(-2), mp.mpf(-10)]),
             N2b_physical_periodic=(n2b, [pole * f for f in (mp.mpf('0.2'), mp.mpf('0.5'), mp.mpf('0.8'))]),
             N3_complex_triple_root=(n3, points))
report['N5_normal_form'] = {}
for label, (solution, z_values) in cases.items():
    r = normal_form_case(solution, z_values)
    report['N5_normal_form'][label] = r
    assert r['invariant_scaling'] < 1e-30 and r['tilde_curve_error'] < 1e-25 and r['constants_vs_scaled'] < 1e-30
    assert r['abel_original'] < 1e-30 and r['abel_tilde'] < 1e-30 and r['v0_error'] < 1e-40
    assert r['formula_vs_chain'] < 1e-35 and r['tilde_residual'] < 1e-30 and max(r['ba_wronskian_lame']) < 1e-25
    print(f"PASS N5 ({label}): tilde invariants chi^4 g2, chi^6 g3 (singular); xi0, a_j = z0/chi, nu_j/chi; "
          f"sum a_j = 0 mod period ({r['abel_tilde']:.0e}); (eq:u-v-tilde) vs mapped trajectory "
          f"{r['formula_vs_chain']:.0e}, tilde residual {r['tilde_residual']:.0e}; BA, Wronskian, Lame "
          + ', '.join(f'{w:.0e}' for w in r['ba_wronskian_lame']))
print(json.dumps(report, indent=2, default=lambda w: [w.real, w.imag]))
