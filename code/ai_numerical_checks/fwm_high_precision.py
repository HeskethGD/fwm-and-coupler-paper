"""Extended-precision evaluation of the general FWM envelope solution, Eq. (eq:u-v-quartic).

Independent of the notebook evaluator: every constant is computed in mpmath at the
working precision (default 40 digits) directly from the manuscript's formulas,

  gamma_j, b_l, d_l, lambda_1, g2, g3      Eqs. (eq:uvj-gam-rho)-(eq:3-d)
  z0, z1, nu_j = mu_j - z0                 rho(z0 +- z1) poles, rho(mu_j)=gamma_j, rho'(mu_j)=Q(gamma_j)
  Lambda_{0,j}, Lambda_{1,j}, r_{0,j}, r_{1,j}

and the envelopes are evaluated in the factorised form of Section 2.4,

  u_j = C_j exp(z r_{0,j}) sigma(x+nu_j) sigma(x+z1)^(r_{1,j}-1/2) sigma(x-z1)^(-r_{1,j}-1/2),
  v_j = D_j exp(-z r_{0,j}) sigma(x-nu_j) sigma(x+z1)^(-r_{1,j}-1/2) sigma(x-z1)^(r_{1,j}-1/2),

with x = z - z0 and log sigma(x +- z1) continued along the sampled path. C_j and D_j
are fixed by u_j(0) and v_j(0); the manuscript's normalisation then predicts
C_j D_j = W_j sigma(z1)^2 / sigma(nu_j)^2 with W_j = gamma_j - lambda_1, which is checked.
The helper weierstrass_modified.py is used unchanged; its half-period initialiser
contains machine-precision constants, so the half-periods are refined here.
"""
import sys
from pathlib import Path

from mpmath import mp

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'notebooks'))
from weierstrass_modified import Weierstrass

we = Weierstrass()


def _poly_mul(p, q):
    out = [mp.mpc(0)] * (len(p) + len(q) - 1)
    for i, x in enumerate(p):
        for j, y in enumerate(q):
            out[i + j] += x * y
    return out


def _refined_half_periods(g2, g3):
    om = list(we.omega_from_g(g2, g3)[:2])
    if mp.im(om[1] / om[0]) < 0:
        om[1] = -om[1]

    def invariants(x, y):
        # g_from_omega multiplies by the floats 4/3 and 8/27; replace them by exact ratios.
        h2, h3 = we.g_from_omega(x, y)
        return h2 * (mp.mpf(4) / 3) / mp.mpf(4 / 3), h3 * (mp.mpf(8) / 27) / mp.mpf(8 / 27)

    tolerance = mp.mpf(10) ** (-mp.dps + 5) * max(1, abs(g2), abs(g3))
    om = list(mp.findroot(lambda x, y: tuple(p - q for p, q in zip(invariants(x, y), (g2, g3))), tuple(om),
                          tol=tolerance**2))
    if mp.im(om[1] / om[0]) < 0:
        om[1] = -om[1]
    return om


class FWMSolution:
    """Elliptic data and envelopes for du_j/dz = -(a_j + sum_k a_jk u_k v_k) u_j + prod_{k!=j} v_k, etc."""

    def __init__(self, u0, v0, aa, AA, root=None):
        n = 4
        self.u0, self.v0 = [mp.mpc(x) for x in u0], [mp.mpc(x) for x in v0]
        self.aa = [mp.mpc(x) for x in aa]
        self.AA = [[mp.mpc(x) for x in row] for row in AA]
        u0, v0, aa, AA = self.u0, self.v0, self.aa, self.AA
        products = [u0[j] * v0[j] for j in range(n)]
        rho0 = -sum(products) / n
        gamma = [p + rho0 for p in products]
        H = (-sum(aa[j] * products[j] for j in range(n))
             - sum(AA[j][k] * products[j] * products[k] for j in range(n) for k in range(n)) / 2
             + mp.fprod(u0) + mp.fprod(v0))
        sum_A = sum(sum(row) for row in AA)
        b0 = H + sum(aa[j] * gamma[j] for j in range(n)) + sum(
            AA[j][k] * gamma[j] * gamma[k] for j in range(n) for k in range(n)) / 2
        b1 = -sum(aa) - sum(AA[j][k] * gamma[k] for j in range(n) for k in range(n))
        b2 = sum_A / 2
        Q = [b0, b1, b2]
        prod_gamma = [mp.mpc(1)]
        for g in gamma:
            prod_gamma = _poly_mul(prod_gamma, [g, mp.mpc(-1)])
        Q2 = _poly_mul(Q, Q)
        d = [Q2[l] - 4 * prod_gamma[l] for l in range(5)]
        g2 = d[0] * d[4] - d[1] * d[3] / 4 + d[2]**2 / 12
        g3 = d[0] * d[2] * d[4] / 6 - d[0] * d[3]**2 / 16 - d[1]**2 * d[4] / 16 + d[1] * d[2] * d[3] / 48 - d[2]**3 / 216
        if root is None:
            lam1 = mp.polyroots(list(reversed(d)), maxsteps=800, extraprec=4 * mp.prec)[0]
        else:   # refine a chosen root of the quartic
            lam1 = mp.findroot(lambda r: mp.polyval(list(reversed(d)), r), mp.mpc(root))
        fp = d[1] + 2 * d[2] * lam1 + 3 * d[3] * lam1**2 + 4 * d[4] * lam1**3      # f'(lambda_1)
        c = d[2] / 12 + d[3] * lam1 / 4 + d[4] * lam1**2 / 2                     # f''(lambda_1)/24
        sqrt_d4 = mp.sqrt(d[4])
        om = self._set_lattice(g2, g3)
        # rho(z) = lambda_1 + f'(lambda_1) / (4 (wp(z - z0) - c)), hence
        # wp'(x) = -f'(lambda_1) rho'(z) / (4 (rho - lambda_1)^2) at x = z - z0.
        rho_prime0 = mp.fprod(u0) - mp.fprod(v0)
        z0 = self.invwp(c + fp / (4 * (rho0 - lam1)), fp * rho_prime0 / (4 * (rho0 - lam1)**2))
        z1 = self.invwp(c, -sqrt_d4 * fp / 4)
        Qg = [b0 + b1 * g + b2 * g * g for g in gamma]
        nus = [self.invwp(c + fp / (4 * (g - lam1)), -q * fp / (4 * (g - lam1)**2)) for g, q in zip(gamma, Qg)]
        zeta = self.zeta
        Lam1 = [sum(AA[j]) - sum_A / 4 for j in range(n)]
        Lam0 = [-aa[j] - gamma[j] * sum_A / 4 - sum(AA[j][k] * gamma[k] for k in range(n))
                + sum(gamma[k] * sum(AA[k]) for k in range(n)) / 2 + sum(aa) / 2 for j in range(n)]
        r1 = [L / sqrt_d4 for L in Lam1]
        r0 = [Lam0[j] + Lam1[j] * lam1 - 2 * zeta(z1) * Lam1[j] / sqrt_d4
              - (zeta(nus[j] - z1) + zeta(nus[j] + z1)) / 2 for j in range(n)]
        self.__dict__.update(gamma=gamma, b=Q, d=d, g2=g2, g3=g3, lam1=lam1, fp=fp, c=c, om=om,
                             z0=z0, z1=z1, nus=nus, r0=r0, r1=r1, Lam0=Lam0, Lam1=Lam1)
        # Constants from the initial data, using principal logarithms at z = 0.
        l_plus0, l_minus0 = mp.log(self.sigma(-z0 + z1)), mp.log(self.sigma(-z0 - z1))
        self.logs0 = (l_plus0, l_minus0)
        self.C = [u0[j] / (self.sigma(-z0 + nus[j]) * mp.exp((r1[j] - mp.mpf(1) / 2) * l_plus0
                                                           - (r1[j] + mp.mpf(1) / 2) * l_minus0)) for j in range(n)]
        self.D = [v0[j] / (self.sigma(-z0 - nus[j]) * mp.exp(-(r1[j] + mp.mpf(1) / 2) * l_plus0
                                                           + (r1[j] - mp.mpf(1) / 2) * l_minus0)) for j in range(n)]
        predicted = [(g - lam1) * self.sigma(z1)**2 / self.sigma(nu)**2 for g, nu in zip(gamma, nus)]
        self.normalisation_error = max(abs(self.C[j] * self.D[j] / predicted[j] - 1) for j in range(n))

    # Weierstrass functions for invariants g2, g3; a subclass may replace them (e.g. singular curves).
    def _set_lattice(self, g2, g3):
        self.om = _refined_half_periods(g2, g3)
        return self.om

    def invwp(self, value, derivative):
        """The x with wp(x) = value and wp'(x) = derivative."""
        return we.invwp(value, self.om, derivative)

    def zeta(self, x):
        return we.wzeta(x, self.om)

    def sigma(self, x):
        return we.wsigma(x, self.om)

    @property
    def normalised_discriminant(self):
        return float(abs(self.g2**3 - 27 * self.g3**2) / (abs(self.g2)**3 + 27 * abs(self.g3)**2))

    def fields(self, z, logs):
        """u_1..u_4, v_1..v_4 at z, given continued values of log sigma(z - z0 +- z1)."""
        x = z - self.z0
        l_plus, l_minus = logs
        half = mp.mpf(1) / 2
        us = [self.C[j] * mp.exp(z * self.r0[j] + (self.r1[j] - half) * l_plus - (self.r1[j] + half) * l_minus)
              * self.sigma(x + self.nus[j]) for j in range(4)]
        vs = [self.D[j] * mp.exp(-z * self.r0[j] - (self.r1[j] + half) * l_plus + (self.r1[j] - half) * l_minus)
              * self.sigma(x - self.nus[j]) for j in range(4)]
        return us + vs

    def continued_logs(self, z_values, max_step_angle=0.5):
        """log sigma(z - z0 +- z1) continued from the principal values at the first sample."""
        out, current, previous_z = [], list(self.logs0), mp.mpf(0)
        for z in z_values:
            z = mp.mpf(z)
            for k, shift in enumerate((self.z1, -self.z1)):
                current[k] = self._continue(current[k], previous_z, z, shift, max_step_angle)
            out.append(tuple(current))
            previous_z = z
        return out

    def _continue(self, log_value, z_start, z_end, shift, max_step_angle):
        # Subdivide until zeta = (log sigma)' varies little over the step; the trapezoid estimate of
        # the step is then accurate to well within pi and selects the branch of the logarithm.
        if z_end == z_start:
            return log_value
        a, b = z_start - self.z0 + shift, z_end - self.z0 + shift
        zeta_a, zeta_b = self.zeta(a), self.zeta(b)
        if abs((zeta_b - zeta_a) * (z_end - z_start)) > max_step_angle:
            middle = (z_start + z_end) / 2
            log_value = self._continue(log_value, z_start, middle, shift, max_step_angle)
            return self._continue(log_value, middle, z_end, shift, max_step_angle)
        estimate = (zeta_a + zeta_b) * (z_end - z_start) / 2
        step = mp.log(self.sigma(b) / self.sigma(a))
        step += 2j * mp.pi * mp.nint(mp.im(estimate - step) / (2 * mp.pi))
        assert abs(step - estimate) < 1, 'log sigma continuation lost its branch'
        return log_value + step

    def evaluate(self, z_values):
        logs = self.continued_logs(z_values)
        return [self.fields(mp.mpf(z), lz) for z, lz in zip(z_values, logs)]

    def ode_residual(self, z_values):
        """Max |d/dz(field) - RHS| relative to max |RHS|, at the given points (numerical differentiation)."""
        logs = self.continued_logs(z_values)
        worst = mp.mpf(0)
        for z, (l_plus, l_minus) in zip(z_values, logs):
            z = mp.mpf(z)

            def at(t, k):
                local = (l_plus + mp.log(self.sigma(t - self.z0 + self.z1) / self.sigma(z - self.z0 + self.z1)),
                         l_minus + mp.log(self.sigma(t - self.z0 - self.z1) / self.sigma(z - self.z0 - self.z1)))
                return self.fields(t, local)[k]

            values = self.fields(z, (l_plus, l_minus))
            us, vs = values[:4], values[4:]
            phase = [self.aa[j] + sum(self.AA[j][k] * us[k] * vs[k] for k in range(4)) for j in range(4)]
            rhs = ([-phase[j] * us[j] + mp.fprod(vs[k] for k in range(4) if k != j) for j in range(4)]
                   + [phase[j] * vs[j] - mp.fprod(us[k] for k in range(4) if k != j) for j in range(4)])
            scale = max(abs(r) for r in rhs)
            worst = max(worst, max(abs(mp.diff(lambda t: at(t, k), z) - rhs[k]) for k in range(8)) / scale)
        return float(worst)
