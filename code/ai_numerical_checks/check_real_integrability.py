"""Real Liouville integrability of the FWM system on the physical slice (review point M3).

Run: .venv/bin/python code/ai_numerical_checks/check_real_integrability.py

On the slice v_j = -i s_j conj(u_j), s = (1, 1, -1, -1), with u_j = x_j + i y_j, checks:
  1. the slice is invariant under the flow exactly when a_j is imaginary and a_jk real;
  2. H is real and C_j = I_j - I_4 is imaginary there, so H, iC_1, iC_2, iC_3 are real;
  3. the canonical two-form restricts to the real form omega = sum_j c_j dx_j ^ dy_j,
     c_j = -2 s_j, and the restricted flow is the Hamiltonian flow of the real H;
  4. H, iC_1, iC_2, iC_3 Poisson-commute for omega;
  5. they are independent (Jacobian rank 4) at random slice points;
  6. their level sets are compact (iC_j are sums and differences of |u_j|^2);
  7. the coefficients produced by the FWM numerical notebook for physical fibres satisfy 1.
Identities are tested exactly in rational arithmetic at random points.
"""
import contextlib
import io
import json
import random
import sys
from pathlib import Path

import numpy as np
import sympy as sp

HERE = Path(__file__).resolve().parent
N = 4
s = [1, 1, -1, -1]
x = sp.symbols('x1:5', real=True)
y = sp.symbols('y1:5', real=True)
alpha = sp.symbols('alpha1:5', real=True)
A = sp.Matrix(4, 4, lambda j, k: sp.Symbol(f'A{min(j, k) + 1}{max(j, k) + 1}', real=True))
U = sp.symbols('u1:5')
V = sp.symbols('v1:5')
a_c = sp.symbols('a1:5')
A_c = sp.Matrix(4, 4, lambda j, k: sp.Symbol(f'a{min(j, k) + 1}{max(j, k) + 1}'))
rng = random.Random(20261210)


def rational():
    return sp.Rational(rng.randint(-40, 40), rng.randint(1, 13))


def exactly_zero(expr, symbols, trials=4):
    for _ in range(trials):
        value = sp.expand(sp.nsimplify(expr.subs({sym: rational() for sym in symbols})))
        if value != 0:
            return False
    return True


def hamiltonian(u, v, a, M):
    I = [u[j] * v[j] for j in range(N)]
    return (-sum(a[j] * I[j] for j in range(N)) - sum(M[j, k] * I[j] * I[k] for j in range(N) for k in range(N)) / 2
            + sp.prod(u) + sp.prod(v))


def vector_field(u, v, a, M):
    I = [u[j] * v[j] for j in range(N)]
    phase = [a[j] + sum(M[j, k] * I[k] for k in range(N)) for j in range(N)]
    du = [-phase[j] * u[j] + sp.prod([v[k] for k in range(N) if k != j]) for j in range(N)]
    dv = [phase[j] * v[j] - sp.prod([u[k] for k in range(N) if k != j]) for j in range(N)]
    return du, dv


report = {}

# 1. Slice invariance: d/dz (v_j + i s_j conj u_j) = 0 on the slice, for general complex coefficients.
u_s = [x[j] + sp.I * y[j] for j in range(N)]
v_s = [-sp.I * s[j] * (x[j] - sp.I * y[j]) for j in range(N)]
ar, ai = sp.symbols('ar1:5', real=True), sp.symbols('ai1:5', real=True)
Mr = sp.Matrix(4, 4, lambda j, k: sp.Symbol(f'Mr{min(j, k) + 1}{max(j, k) + 1}', real=True))
Mi = sp.Matrix(4, 4, lambda j, k: sp.Symbol(f'Mi{min(j, k) + 1}{max(j, k) + 1}', real=True))
general_a = [ar[j] + sp.I * ai[j] for j in range(N)]
general_M = Mr + sp.I * Mi
du, dv = vector_field(u_s, v_s, general_a, general_M)
defect = [dv[j] + sp.I * s[j] * sp.conjugate(du[j]) for j in range(N)]
all_real = list(x) + list(y) + list(ar) + list(ai) + list(Mr.free_symbols) + list(Mi.free_symbols)
physical_coefficients = {**{ar[j]: 0 for j in range(N)}, **{m: 0 for m in Mi.free_symbols}}
assert all(exactly_zero(d.subs(physical_coefficients), all_real) for d in defect)
# Conversely the slice is not preserved for a real part of a_1 or an imaginary part of a_12.
for extra in [{ar[0]: 1}, {sp.Symbol('Mi12', real=True): 1}]:
    coefficients = {**physical_coefficients}
    coefficients.update(extra)
    assert not all(exactly_zero(d.subs(coefficients), all_real) for d in defect)
print('PASS: slice v_j=-i s_j conj(u_j) is invariant iff a_j imaginary and a_jk real (tested for each)')

# 2. Reality of the integrals with a_j = i alpha_j, a_jk = A_jk real.
a_phys = [sp.I * alpha[j] for j in range(N)]
H = hamiltonian(u_s, v_s, a_phys, A)
I_s = [sp.expand(u_s[j] * v_s[j]) for j in range(N)]
C = [I_s[j] - I_s[3] for j in range(3)]
phys_symbols = list(x) + list(y) + list(alpha) + list(A.free_symbols)
assert exactly_zero(sp.im(sp.expand(H)), phys_symbols)
assert all(exactly_zero(sp.re(c), phys_symbols) for c in C)
real_integrals = [sp.expand(H)] + [sp.expand(sp.I * c) for c in C]
real_integrals = [sp.re(f) for f in real_integrals]
for j in range(N):
    assert sp.expand(sp.I * I_s[j] - s[j] * (x[j]**2 + y[j]**2)) == 0
print('PASS: H real and C_j imaginary on the slice; i u_j v_j = s_j |u_j|^2')

# 3. Restricted two-form and Hamiltonian flow. du^dv = -i s (dx + i dy)^(dx - i dy) = -2 s dx^dy;
#    with u' = dH/dv, v' = -dH/du the restricted flow is x' = dH/dy / c, y' = -dH/dx / c, c_j = -2 s_j.
du, dv = vector_field(u_s, v_s, a_phys, A)
c = [-2 * s[j] for j in range(N)]
Hr = real_integrals[0]
for j in range(N):
    assert exactly_zero(sp.re(du[j]) - sp.diff(Hr, y[j]) / c[j], phys_symbols)
    assert exactly_zero(sp.im(du[j]) + sp.diff(Hr, x[j]) / c[j], phys_symbols)
print('PASS: restricted flow is the Hamiltonian flow of the real H for omega = sum_j -2 s_j dx_j^dy_j')


# 4. Involution for the real bracket {F,G} = sum_j (F_x G_y - F_y G_x) / c_j.
def bracket(F, G):
    return sum((sp.diff(F, x[j]) * sp.diff(G, y[j]) - sp.diff(F, y[j]) * sp.diff(G, x[j])) / c[j] for j in range(N))


for p in range(4):
    for q in range(p + 1, 4):
        assert exactly_zero(bracket(real_integrals[p], real_integrals[q]), phys_symbols)
print('PASS: H, iC_1, iC_2, iC_3 are pairwise in involution for the real symplectic form')

# 5. Independence: rank of the 4x8 real Jacobian at random slice points with random physical coefficients.
grad = sp.Matrix([[sp.diff(f, v) for v in list(x) + list(y)] for f in real_integrals])
grad_f = sp.lambdify(phys_symbols, grad, 'numpy')
nprng = np.random.default_rng(20261210)
ranks, smallest = [], []
for _ in range(200):
    values = nprng.normal(size=len(phys_symbols))
    singular = np.linalg.svd(np.array(grad_f(*values), dtype=float), compute_uv=False)
    ranks.append(int(np.sum(singular > 1e-10 * singular[0])))
    smallest.append(float(singular[-1] / singular[0]))
assert min(ranks) == 4
report['independence'] = dict(points=len(ranks), min_rank=min(ranks), min_relative_singular_value=min(smallest))
print(f'PASS: rank 4 at all {len(ranks)} random slice points (smallest relative singular value {min(smallest):.1e})')

# 6. Compactness: iC_1 = |u1|^2+|u4|^2, iC_2 = |u2|^2+|u4|^2, iC_3 = |u4|^2-|u3|^2.
P = [x[j]**2 + y[j]**2 for j in range(N)]
expected = [P[0] + P[3], P[1] + P[3], P[3] - P[2]]
assert all(sp.expand(real_integrals[k + 1] - expected[k]) == 0 for k in range(3))
print('PASS: fixing iC_1, iC_2, iC_3 bounds every |u_j|, so the real level sets are compact')

# 7. Coefficients produced by the numerical notebook for physical fibres.
sys.path.insert(0, str(HERE))
with contextlib.redirect_stdout(io.StringIO()):
    import parameter_sweep as sweep
notebook = sweep.Notebook()
fibre_rng = np.random.default_rng(20261210)
cases = [dict(spacing_hz=100e9, q=3.0, beta2_s2_per_m=-30e-27, area_m2=10e-12, powers_w=[1.0, 8.5, 0.4, 0.01],
              phases=[0.023, 0.65, 0.62, 1.95])] + [sweep.random_fwm_physical(fibre_rng) for _ in range(5)]
worst = dict(re_a_j=0.0, im_a_jk=0.0, slice=0.0)
for params in cases:
    replacements = [
        ('omega_spacing = 2*np.pi*100e9', f"omega_spacing = 2*np.pi*{params['spacing_hz']!r}"),
        ('np.array([-1.0, 1.0, -3.0, 3.0])', f"np.array({[-1.0, 1.0, -params['q'], params['q']]!r})"),
        ('beta2_dispersion = -30e-27', f"beta2_dispersion = {params['beta2_s2_per_m']!r}"),
        ('effective_area = 10e-12', f"effective_area = {params['area_m2']!r}"),
        ('P_freq_inits = np.array([1.0, 8.5, 0.4, 0.01])', f"P_freq_inits = np.array({params['powers_w']!r})"),
        ('phi_freq_inits = np.array([0.023, 0.65, 0.62, 1.95])', f"phi_freq_inits = np.array({params['phases']!r})")]
    notebook.run(43, replacements)
    ns = notebook.ns
    coefficients, initial = dict(ns['case2_a_params']), dict(ns['case2_u_v_0_init_vals'])
    a_vals = [complex(coefficients[ns['a'][j]]) for j in range(1, 5)]
    A_vals = [complex(coefficients[ns['a'][j, k]]) for j in range(1, 5) for k in range(1, 5)]
    u0 = [complex(initial[ns['u'](0, ns['mu'][j])]) for j in range(1, 5)]
    v0 = [complex(initial[ns['v'](0, ns['mu'][j])]) for j in range(1, 5)]
    worst['re_a_j'] = max(worst['re_a_j'], max(abs(a.real) / abs(a) for a in a_vals if a))
    worst['im_a_jk'] = max(worst['im_a_jk'], max(abs(a.imag) / abs(a) for a in A_vals))
    worst['slice'] = max(worst['slice'], max(abs(v0[j] + 1j * s[j] * np.conj(u0[j])) / abs(v0[j]) for j in range(N)))
assert max(worst.values()) < 1e-12, worst
report['notebook_physical_coefficients'] = dict(cases=len(cases), **worst)
print(f'PASS: notebook coefficients for {len(cases)} fibres: a_j imaginary, a_jk real, initial data on the slice '
      f'(relative deviations <= {max(worst.values()):.1e})')
print(json.dumps(report, indent=2))
