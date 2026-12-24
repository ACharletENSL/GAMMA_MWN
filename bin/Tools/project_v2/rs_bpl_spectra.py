"""Paper I, Sect. 5 (Round 8 v17, 2026-11-13; observed frame 2026-12-11: figure() sums the line-of-sight spectra over the
latitudes, observed_full(), for the shell and the usual model): reverse-shock spectra as BROKEN POWER LAWS built from the article's
segment results only (author's choice: no quadrature, no exponential cutoff, no kernel smoothing).

Inputs: the power-law indices of tab:indices (rs_analytic_spectra.rows, constant magnetization of the ejecta) and the
cooling regime of the newest elements, Q = gamma_c/gamma_m, from fiducial afterglow parameters (FID).
Comoving units: frequency in nu'_m of the newest element, luminosity in the peak of the usual model (SPN98 broken power
law of the newest conditions: F_max at min(nu'_m, nu'_c)). Observed spectra along the line of sight: shifted with
nu_m(T) and F_max(T) of the usual model (Eq. nu_obs_T during the injection, after-crossing rows of tab:indices after).

Shell, newest elements in slow cooling (Q > 1):
  elements older than t'_tr = t'_inj Q^(-1/(eta - zeta)) are in fast cooling (gamma_m/gamma_M ~ t_i^(zeta - eta));
  high line F nu^-(p-1)/2 from nu'_m (F: brightness factor over the slow cooling elements, finite tau_inj);
  above nu'_m the shell is F times the usual model, its -p/2 cooled segment above nu'_c = Q^2 included;
  below nu'_m: adiabatic tail clip(alpha_SC, -(p-1)/2, 1/3) down to nu'_tr (or nu'_m,ad); if hidden (alpha_SC > 1/3 or
  2 zeta + lambda_B - kappa_B <= 0), a 1/3 line at the low-frequency factor F_lo meeting the high line;
  relic tail clip(alpha_FC, -1/2, 1/3) from nu'_c,ad up to nu'_tr; 1/3 below the lowest break.
Shell, newest elements in fast cooling (Q < 1): cooled line Q nu^-p/2 above nu'_m, -1/2 down to nu'_c = Q^2,
  relic tail clip(alpha_FC, -1/2, 1/3) down to nu'_c,ad, 1/3 below.
Electrons below gamma_e = sqrt(2) do not radiate: each tail stops at the element whose minimum (slow cooling) or maximum
(fast cooling) is sqrt(2), which moves up after the crossing as all the electrons cool adiabatically.
After the crossing: no young electrons; the shape at the crossing ends at the last element's break (Q^2) and shifts
rigidly. Self-absorption frequency of the shell (nu_a, dotted vertical lines; author 2026-11-13): total optical
depth of the layered elements = 1 (2026-12-23; nu_a_onezone before), absolute values from the fiducials at T_dec evolved with tab:indices.
Normalizations: use_norm('limits') (default, Paper I since 2026-12-24) or use_norm('exact') (exact planar reverse shock),
each without (default) or with (delays=True) the delays behind the shock; use_norm('exact', delays=True) is commit e6ab89d.
Magnetization: use_flux('mass') (default, Paper I since 2026-12-24: same magnetic flux per unit mass in all the ejecta,
sigma_4 = FID['sigma4'] at R_dec in every case) or use_flux('const') (constant sigma_4 = 1e-4, commit 7f8e323).
From the shell, for any script: RS_NORM=exact RS_DELAYS=1 RS_FLUX=const python3 ...  Usage: python3 rs_bpl_spectra.py  -> report + figures/cooling_distributions/rs_observed_spectra.png
"""
import os
from functools import lru_cache
import numpy as np
import rs_analytic_spectra as _ras
from rs_analytic_spectra import G, AFTER, inj_indices, KEJ, P, TITLES, T_OBS

# Field models (author 2026-12-18): 'tor' = toroidal field frozen in the ejecta (B' ~ n'R before and after
# the shock with use_flux('mass'), B'_i ~ (Gamma_34 n'_i)^(1/2) with 'const'; older elements keep stronger fields); 'ceps' = constant eps_B, B'^2 = 8 pi eps_B e' with the shared pressure e':
# homogeneous shell, kappa_B = lambda_B = hat_gamma lambda_n/2 (5/3 thin and stratified, 4/3 thick; after the crossing 5/3
# thin, 4/3 BM). eps_B = the toroidal value of the latest element at T_dec (crossing for thin shells), so that both usual
# models agree at T_dec. The usual model of the literature has a constant eps_B. Switch with use_field().
FIELD = 'tor'
_rows_tor = _ras.rows
_AFTER_TOR = dict(AFTER)
HGAMMA = {'thin': 5/3, 'thick': 4/3, 'strat': 5/3}


def rows(k):
  r = _rows_tor(k)
  if FIELD == 'ceps':
    for kd, gh in HGAMMA.items():
      r[kd]['lB'] = r[kd]['kB'] = gh*r[kd]['ln']/2
  return r


_ras.rows = rows                                  # inj_indices of rs_analytic_spectra follows the field model


def _after_ceps(kd, k):
  lnb, gb = after_ln_g(kd, k)
  lB = after_lB(kd, k)
  return ((-gb - (1 + gb)*(2*lnb/3 + lB))/(1 + 2*gb), (-gb - (1 + gb)*lB)/(1 + 2*gb))


def use_field(model):
  """switch the field model ('tor' or 'ceps') of every function of this module"""
  global FIELD
  assert model in ('tor', 'ceps')
  FIELD = model
  for f in (epsilon, _K_table, _D):
    f.cache_clear()
  AFTER.update(_AFTER_TOR)
  if model == 'ceps':
    for key in _AFTER_TOR:
      AFTER[key] = _after_ceps(*key)


def _homogeneous_nofreeze(ix, Q):
  """constant eps_B with s < 0 (eta = 0): no old element is in fast cooling (its minimum gamma_m u^zeta stays above its
  maximum |s| gamma_c (1 - u^|s|)^(-1)), checked on a grid"""
  if FIELD != 'ceps' or ix['s'] >= 0 or abs(ix['D']) > 1e-12:
    return False
  u = np.geomspace(1e-8, 1, 4000)
  assert (u**ix['zeta']*(1 - u**abs(ix['s']))).max() < abs(ix['s'])*Q, (ix, Q)
  return True

ME, MP, SIGT, C = 9.1094e-28, 1.6726e-24, 6.6524e-25, 2.9979e10
SIGMA4 = {'mass': 1e-5, 'const': 1e-4}   # sigma_4 at R_dec: 1e-5 (author 2026-12-24) so that most of the thin shell radiates
FID = dict(E=1e53, G4=300., eps_e=0.3, sigma4=SIGMA4[_ras.FLUX], n=1., Astar=0.01, xi=10., xi_e=0.01)   # xi_e: accelerated fraction
# 2026-12-12 (author): xi_e 0.1 -> 0.01 (particle-in-cell ~2%) and A_* 0.1 -> 0.01 (tenuous wind), so that the tails are
# optically thin (scan notes/scripts/ssa_fiducial_scan.py)
NS06 = {0.: 0.106, 2.: 0.025}       # Gamma_34 - 1 of the self-similar solution for k_ej = 1.5 (planar runs, 2026-11-12)
TAU_DEC_STRAT_THICK = 1e4            # t'_inj/t'_0 at T_dec, i.e. R_0 ~ 1e-3 to 1e-4 R_dec
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'figures', 'cooling_distributions',
                   'rs_observed_spectra.png')


# Normalizations of the reverse shock (author 2026-12-24): 'limits' = Newtonian (thin) or relativistic (thick) limit, as in
# Paper I; 'exact' = exact planar solution, planar(). The indices are those of the limits in both cases, and stratified
# ejecta take Gamma_34 from NS06. DELAYS: observed_full() includes the delays behind the shock (lag_factor). Set by use_norm()
NORM = os.environ.get('RS_NORM', 'limits')
DELAYS = os.environ.get('RS_DELAYS', '0') not in ('', '0')
assert NORM in ('limits', 'exact'), f"RS_NORM={NORM}: 'limits' or 'exact'"


def use_norm(model, delays=False):
  """switch the normalizations ('limits' or 'exact') and the delays behind the shock of every function of this module; the
  field model (use_field) is kept"""
  global NORM, DELAYS
  assert model in ('limits', 'exact')
  NORM, DELAYS = model, bool(delays)
  _clear_caches()


def _clear_caches():
  for f in list(globals().values()):              # all the cached functions depend on the normalizations
    if hasattr(f, 'cache_clear') and getattr(f, '__module__', None) == __name__:
      f.cache_clear()


def use_flux(model):
  """switch the magnetization of the ejecta ('mass' or 'const') and its value at R_dec (SIGMA4)"""
  assert model in ('mass', 'const')
  _ras.FLUX = model
  FID['sigma4'] = SIGMA4[model]
  _clear_caches()


@lru_cache(maxsize=None)
def planar(kd, k):
  """exact planar reverse shock (2026-12-23, author: exact normalizations, limiting indices): pressure balance
  (Gamma_34^2-1) n'_4 = Gamma_3^2 n'_1 with hat_gamma = (4 Gamma_34+1)/(3 Gamma_34); with x = n'_4/(Gamma_4^2 n'_1)
  (Eq. Upsilon) and the rapidity h between regions 3 and 4, exp(2h) = 1 + 2/sqrt(x), Gamma_34 = cosh h,
  Gamma_3 = Gamma_4 exp(-h). Shock speed beta_34/3 in the shocked ejecta. Grids in R/R_dec up to the crossing: r,
  Gamma_34, Gamma_3/Gamma_4, N_3/N_ej, T/T_dec = int dr (Gamma_4/Gamma_3)^2"""
  U0 = 1/FID['xi']                                # Upsilon_0 = R_dec/(Gamma_4^2 Delta_4,0) of the thick shell
  r = np.geomspace(1e-9, 1e2, 110001)
  x = r**(k - 3)/(3 - k) if kd == 'thin' else U0*r**(k - 2)/(3 - k)
  h = .5*np.log1p(2/np.sqrt(x))
  b = np.tanh(h)/3
  dN = (np.exp(2*h)*(1 + b)/(1 - b) - 1)/2*(1/r if kd == 'thin' else U0)
  cum = lambda f: np.concatenate([[0.], np.cumsum(.5*(f[1:] + f[:-1])*np.diff(r))])
  N, T = cum(dN), r[0] + cum(np.exp(2*h))
  i = np.searchsorted(N, 1.)
  at = lambda f: np.interp(1., N, f)
  return [np.append(f[:i], at(f)) for f in (r, np.cosh(h), np.exp(-h), N, T)]


def planar_at(kd, k, T):
  """(R/R_dec, Gamma_34, Gamma_3/Gamma_4, N_3/N_ej) at min(T, T_RS)"""
  r, G34, g3, N, Tg = planar(kd, k)
  lT, lTg, lf = np.log(min(T, Tg[-1])), *_planar_logs(kd, k)
  return tuple(float(np.exp(np.interp(lT, lTg, f))) for f in lf)


@lru_cache(maxsize=None)
def _planar_logs(kd, k):
  r, G34, g3, N, Tg = planar(kd, k)
  return np.log(Tg[1:]), [np.log(f[1:]) for f in (r, G34, g3, N)]


# limits: e'_3/(Gamma_3^2 rho_ext c^2) at the pressure of the shocked medium, 4/3 Gamma_3^2 rho_ext c^2: 2 for a Newtonian reverse
# shock (5/3), 4 for a relativistic one (4/3)
E3FAC = {kd: 4/(3*(gh - 1)) for kd, gh in HGAMMA.items()}


def thin_crossing(k):
  """thin shell (Delta_4 = R/Gamma_4^2): Newtonian reverse shock of Eqs. Upsilon, rs_inj (power-law limits), dN3/N_ej =
  (4 phi/3) dR/R with phi^2 = (3-k)(R/R_dec)^(3-k), so N3/N_ej = 8 phi/(3(3-k)): the crossing is at phi = 3(3-k)/8,
  R_RS/R_dec = (phi^2/(3-k))^(1/(3-k)), Gamma_34 - 1 = phi^2/2 (k=0: phi = 9/8, beyond the Newtonian limit; k=2:
  phi = 3/8). Returns phi, R_RS/R_dec, Gamma_34 - 1"""
  phi = 3*(3 - k)/8
  return phi, (phi**2/(3 - k))**(1/(3 - k)), phi**2/2


def T_rs(kd, k):
  """observer time of the end of the injection, in T_dec (limits: thin shells coast, T/T_dec = R/R_dec)"""
  if NORM == 'exact' and kd != 'strat':
    return float(planar(kd, k)[4][-1])
  return {'thin': thin_crossing(k)[1], 'thick': FID['xi'], 'strat': np.inf}[kd]


def gm_from(G34m1):
  return FID['eps_e']/FID['xi_e']*G34m1*MP/ME*(P - 2)/(P - 1)


@lru_cache(maxsize=None)
def _fiducial(kd, k):
  E, G4 = FID['E'], FID['G4']
  if k == 0.:
    rho = FID['n']*MP
    R = (3*E/(4*np.pi*rho*C**2*G4**2))**(1/3)
  else:
    A = 5e11*FID['Astar']
    R = E/(4*np.pi*A*G4**2*C**2)
    rho = A/R**2
  g = G[kd](k)
  new = _ras.FLUX == 'mass'
  x_dec = 1.                                      # radius at T_dec over that where the state is computed
  if NORM == 'exact':
    if kd == 'strat':                             # Gamma_34 of NS06, T = R/[2(1+2g) Gamma_3^2 c]
      G34, N = 1 + NS06[k], 1.
      b = G34 - np.sqrt(G34**2 - 1)
      r = ((1 + 2*g)*b**2)**(1/(1 + 2*g))
      g3 = b*r**-g
    else:
      r, G34, g3, N = planar_at(kd, k, np.inf if kd == 'thin' else 1.)
    G3, efac = G4*g3, 4*G34/(G34 + 1)             # e'_3/(Gamma_3^2 rho_ext c^2): 2 Newtonian, 4 relativistic
  else:                                           # radius reached (R_dec), N_3/N_ej (thick: at T_dec)
    r, N, G3, efac = 1., 1., G4, E3FAC[kd]
    if kd == 'thin':                                # gamma_m, gamma_c, and field all at the crossing (author 2026-12-24)
      _, r, G34m1 = thin_crossing(k)
      G34 = 1 + G34m1
    elif kd == 'thick':                             # state at the crossing R_RS = Upsilon_0^(-1/(4-k)) R_dec, evolved back to
      if new:                                       # T_dec = Upsilon_0 T_RS with tab:indices (2026-12-24; was at R_dec)
        r, x_dec = FID['xi']**(1/(4 - k)), FID['xi']**(-1/(1 + 2*g))
      G34 = np.sqrt(np.sqrt((3 - k)*FID['xi'])/2)*r**((2 - k)/4)
      G3 = G4/(G34 + np.sqrt(G34**2 - 1))
      N = FID['xi']**(-(4 - k)/(2*(1 + 2*g)))
    else:
      G34 = 1 + NS06[k]
  R, rho = R*r, rho*r**(-k)
  sig = FID['sigma4']
  if new:                                         # sigma_4 ~ n'_4 R^2, normalized at R_dec
    sig *= {'thin': 1/r, 'thick': 1., 'strat': r**(2 - k - 2*g)}[kd]
  G34m1 = G34 - 1
  gm = gm_from(G34m1)
  epsB = 2*sig*G34/(G34 - 1)
  gc = (1 + g)*3*ME/(4*efac*SIGT*epsB*G3*rho*R)
  if x_dec != 1.:                                 # thick shells: Gamma_3 ~ R^-g, Gamma_34 ~ R^g, eps_B constant
    gm, G34m1, G3 = gm*x_dec**g, G34m1*x_dec**g, G3*x_dec**-g
    r, R, rho, gc = r*x_dec, R*x_dec, rho*x_dec**-k, gc*x_dec**(g + k - 1)
  tau = (gm/np.sqrt(2))**(1/(3 - k)) if kd == 'thin' else TAU_DEC_STRAT_THICK
  return dict(gm=gm, gc=gc, Q=gc/gm, epsB=epsB, G34m1=G34m1, tau=tau, R=R, G3=G3, rho=rho, efac=efac, N=N, r=r)


def fiducial(kd, k):
  """gamma_m,i and Q = gamma_c/gamma_m of the newest element, and tau_inj, at the crossing (thin shells) or at T_dec
  (thick shells, stratified ejecta), at the radius reached then"""
  f = dict(_fiducial(kd, k))
  if FIELD == 'tor' and _ras.FLUX == 'mass':      # the injection starts where eps_B <= 1 - eps_e just behind the shock
    f['tau'] = min(f['tau'], 1/_u_epsB(kd, k))
  return f


def epsB_injection(kd, k, u):
  """eps_B just behind the shock for the element injected at t'_i = u t'_f, with t'_f the time of fiducial() (T_dec or crossing;
  u > 1: later elements): 2 sigma_4 Gamma_34/(Gamma_34 - 1), with sigma_4 ~ n'_4 R^2 (use_flux('mass'))"""
  f, g = _fiducial(kd, k), G[kd](k)
  if FIELD == 'ceps' or kd == 'thick':            # thick: Gamma_34 >> 1
    return f['epsB']*np.ones_like(u)
  if kd == 'strat':
    return f['epsB']*u**((2 - k - 2*g)/(1 + g) if _ras.FLUX == 'mass' else 0.)
  x, sig = f['G34m1'], f['epsB']*f['G34m1']/(2*(1 + f['G34m1']))
  y = x*u**(3 - k)
  return 2*sig*(u**-1. if _ras.FLUX == 'mass' else 1.)*(1 + y)/y


@lru_cache(maxsize=None)
def _u_epsB(kd, k):
  """injection time (over t'_f of fiducial()) after which eps_B <= 1 - eps_e, tangential field"""
  u = np.geomspace(1e-9, 1., 200001)
  bad = np.nonzero(epsB_injection(kd, k, u) > 1 - FID['eps_e'])[0]
  return u[0] if len(bad) == 0 else u[min(bad[-1] + 1, len(u) - 1)]


def check_epsB(T_max=1e3, verbose=False):
  """energy conservation at injection: eps_B <= 1 - eps_e just behind the shock for every injected element, up to T_max T_dec,
  for both fields. The later evolution of an element does not enter"""
  now = FIELD
  for model in ('tor', 'ceps'):
    use_field(model)
    for k in (0., 2.):
      for kd in ('thin', 'thick', 'strat'):
        f = fiducial(kd, k)
        top = 1. if kd == 'thin' else min(T_max, T_rs(kd, k))**inj_indices(kd, k)[2]
        e = epsB_injection(kd, k, np.geomspace(1/f['tau'], top, 4000))
        assert e.max() <= (1 - FID['eps_e'])*(1 + 1e-9), (model, kd, k, e.max())
        if verbose:
          print(f'  eps_B at injection, {model:4s} {kd:5s} k={k:.0f}: first {e[0]:.2e} last {e[-1]:.2e} (tau_f {f["tau"]:.3g})')
  use_field(now)


def _n_tot(ix, u0, kd):
  """electrons of the shell, int u^(1+kappa_N) dln u: from the first injected element, or, for thin shells with use_flux('mass'),
  from R = 0, as the ejecta shocked before the injection starts stay in N_3"""
  a = 1 + ix['kN']
  return 1/a if kd == 'thin' and _ras.FLUX == 'mass' else _int(a, u0)


def indices(kd, k):
  r = rows(k)[kd]
  zeta = r['ln']/3 - r['km']
  D = r['kB'] - r['lB']
  s = r['ln']/3 + 2*r['lB'] - 1
  eta = r['ln']/3 + 2*r['kB'] - 1 if s > 0 else (2*D if FIELD == 'tor' else max(2*D, 1e-9))
  kN = r['kN']
  xm = 2*zeta - D                               # frequency index of the old minima in t'_i
  xc = 2*eta - D                                # frequency index of the old maxima in t'_i

  def alpha_old(pX):
    den = 2*(1 + kN) - (1 - pX)*D
    return np.inf if abs(den) < 1e-12 else (1 - pX)*(1 + kN - D)/den
  aSC = alpha_old(1 - (1 + kN)/zeta)
  aFC = alpha_old(1 - (1 + kN)/eta)
  ehi = 1 + kN - D + xm*(P - 1)/2
  elo = 1 + kN - D - xm/3
  return dict(zeta=zeta, D=D, s=s, eta=eta, kN=kN, xm=xm, xc=xc, aSC=aSC, aFC=aFC, ehi=ehi, elo=elo,
              qexp=2*r['kB'] + r['km'] - 1)


def _int(e, ua):
  """int_ua^1 u^e dln u"""
  return -np.log(ua) if abs(e) < 1e-12 else (1 - ua**e)/e


def after_ln_g(kd, k):
  if kd == 'thin':
    g = 2. if k == 0 else 1.
    return 3*(3 + g)/(4*(1 + g)), g
  return (13 - 2*k)/(9 - 2*k), (7 - 2*k)/2


def state(kd, k, T):
  """tau_inj, Q of the newest element, whether the injection goes on, and gamma_m of the newest element (absolute,
  adiabatically shifted after the crossing), at T (units of T_dec)"""
  f, ix = fiducial(kd, k), indices(kd, k)
  if kd == 'thin':
    tau, Q, Tc = f['tau'], f['Q'], T_rs(kd, k)
    gm = f['gm']
  else:
    Tc = min(T, T_rs(kd, k))
    c = inj_indices(kd, k)[2]                   # d ln tau / d ln T
    tau = f['tau']*Tc**c
    Q = f['Q']*(tau/f['tau'])**ix['qexp']
    gm = f['gm']*(tau/f['tau'])**(-rows(k)[kd]['km'])
  if T > Tc:                                    # after the crossing: A = (t'/t'_RS)^(-lambda_n,b/3), T ~ R^(1+2g_b)
    lnb, gb = after_ln_g(kd, k)
    gm *= (T/Tc)**(-(1 + gb)*lnb/(3*(1 + 2*gb)))
  return tau, Q, T <= Tc if kd != 'thin' else False, gm


def t_over_tf(kd, k, T):
  """t'/t'_f: 1 during the injection, (T/T_c)^((1+g_b)/(1+2g_b)) after the crossing at T_c (thin shells: T_cross, before
  T_dec; 2026-12-23)"""
  Tc = T_cross(kd, k) if kd == 'thin' else min(T, T_rs(kd, k))
  if T <= Tc:
    return 1.
  gb = after_ln_g(kd, k)[1]
  return (T/Tc)**((1 + gb)/(1 + 2*gb))


def _u_tr(ix, Q):
  """t'_tr/t'_inj for a latest element in slow cooling (Q >= 1): the elements older than this are in fast cooling. For
  eta = zeta (thin shell in a wind, constant eps_B) all the elements have the same gamma_c/gamma_m = Q: none is"""
  d = ix['eta'] - ix['zeta']
  return 0. if abs(d) < 1e-9 else Q**(-1/d)


def lines_shell(kd, k, T, during=None):
  """list of (nu_lo, nu_hi, index) with an anchor (nu_a, L_a): comoving broken power law of the shell
  (during: force the young electrons in or out, e.g. a thin shell before its crossing)"""
  ix = indices(kd, k)
  tau, Q, dur, gm = state(kd, k, T)
  during = dur if during is None else during
  u0 = 1/tau
  r2 = np.sqrt(2)
  u_sc = (r2/gm)**(1/ix['zeta']) if gm > r2 else 1.          # slow cooling elements: minimum = sqrt(2)
  u_fc = (r2/(Q*gm))**(1/ix['eta']) if Q*gm > r2 else 1.     # fast cooling elements: maximum = sqrt(2)
  lo13, hi13 = -(P - 1)/2, 1/3
  info = dict(tau=tau, Q=Q, during=during)
  if Q >= 1:                                    # newest elements in slow cooling
    utr = _u_tr(ix, Q)                          # (t'_tr/t'_inj): older elements in fast cooling
    # 2026-12-12 (author: smooth the switch): the elements injected within the last dynamical time, t' - t'_i < t'_i/|s|
    # (Eq. eta_zeta), have not reached their late-age state: they are young electrons and radiate whatever their regime
    s_ = abs(ix['s'])
    uy = t_over_tf(kd, k, T)*s_/(1 + s_)
    utr = min(utr, uy)
    if _homogeneous_nofreeze(ix, Q):
      utr = 0.
    ua = max(u0, utr, u_sc)
    Ntot = _n_tot(ix, u0, kd)
    F = _int(ix['ehi'], ua)/Ntot
    Flo = _int(ix['elo'], ua)/Ntot
    info.update(utr=utr, F=F, Flo=Flo, mixed=utr > max(u0, u_fc), u_sc=u_sc, u_fc=u_fc, gm=gm)
    segs = []
    # top
    nu_end = Q**2
    if during:                                  # F times the usual model above nu'_m, cooling break included
      segs += [(1., nu_end, lo13), (nu_end, np.inf, -P/2)]
    else:
      segs += [(1., nu_end, lo13)]
    anchor = (1., F)
    # below nu'_m: one contiguous chain from the top segment down to zero
    a = ix['aSC']
    nu_a = ua**ix['xm'] if ix['xm'] > 0 else 1.
    below = []
    if ix['xm'] > 1e-6 and lo13 < a < hi13:     # visible adiabatic tail
      below.append((nu_a, 1., a))
      cursor = nu_a
    elif ix['xm'] > 1e-6 and a <= lo13:         # tail steeper than -(p-1)/2: injected slope extends down
      below.append((nu_a, 1., lo13))
      cursor = nu_a
    else:                                       # hidden tail: 1/3 at F_lo meeting the high line at nux
      nux = (F/Flo)**(1/(1/3 + (P - 1)/2))
      if nux > 1.:
        segs = [(1., nux, hi13)] + [(max(s_[0], nux), s_[1], s_[2]) for s_ in segs if s_[1] > nux]
        cursor = 1.
      else:
        below.append((nux, 1., lo13))
        cursor = nux
      anchor = (nux, Flo*nux**(1/3))
    if info['mixed']:                           # relic tail of the fast cooling elements below nu'_tr
      nu_ca = Q**2*max(u0, u_fc)**ix['xc']
      nu_tr = min(utr**ix['xm'] if ix['xm'] > 0 else 1., cursor)
      if nu_tr < cursor:                        # 1/3 line of the hidden tail down to nu'_tr
        below.append((nu_tr, cursor, hi13))
      af = min(max(ix['aFC'], -0.5), hi13)
      if nu_ca < nu_tr:
        below.append((nu_ca, nu_tr, af))
        cursor = nu_ca
      else:
        cursor = nu_tr
    below.append((0., cursor, hi13))
    return segs + below, anchor, info
  # newest elements in fast cooling
  nu_c = Q**2
  nu_ca = Q**2*max(u0, u_fc)**ix['xc']
  af = min(max(ix['aFC'], -0.5), hi13)
  info.update(utr=1., F=np.nan, Flo=np.nan, mixed=True, u_sc=u_sc, u_fc=u_fc, gm=gm)
  if during:
    segs = [(1., np.inf, -P/2), (nu_c, 1., -0.5), (nu_ca, nu_c, af), (0., nu_ca, hi13)]
    anchor = (1., Q)
  else:
    segs = [(nu_ca, nu_c, af), (0., nu_ca, hi13)]
    anchor = (nu_c, 1.)
  return segs, anchor, info


def lines_usual(kd, k, T, during=None):
  tau, Q, dur, gm = state(kd, k, T)
  during = dur if during is None else during
  if Q >= 1:
    segs = [(0., 1., 1/3), (1., Q**2, -(P - 1)/2)] + ([(Q**2, np.inf, -P/2)] if during else [])
    return segs, (1., 1.)
  segs = [(0., Q**2, 1/3)] + ([(Q**2, 1., -0.5), (1., np.inf, -P/2)] if during else [])
  return segs, (Q**2, 1.)


def evaluate(segs, anchor, nu):
  """continuous broken power law through the anchor; above a finite top, the last segment times exp(1 - nu/top)
  (2026-12-12: the synchrotron kernel of the electrons at the top of the distribution, instead of a hard edge that the
  sum over latitudes turned into a sharp drop); zero below the lowest segment"""
  segs = sorted([s_ for s_ in segs if s_[1] > s_[0]], key=lambda s_: s_[0])
  # levels at segment starts by continuity from the anchor
  na, La = anchor
  lev = {}
  ia = [i for i, s_ in enumerate(segs) if s_[0] <= na <= s_[1]][0]
  lo, hi, a = segs[ia]
  lev[ia] = (na, La)
  for i in range(ia + 1, len(segs)):            # upward
    pn, pL = lev[i - 1]
    x0 = segs[i][0]
    lev[i] = (x0, pL*(x0/pn)**segs[i - 1][2])
  for i in range(ia - 1, -1, -1):               # downward
    nn, nL = lev[i + 1]
    x1 = segs[i][1]
    xr = segs[i + 1][0]
    L1 = nL*(xr/nn)**segs[i + 1][2]
    lev[i] = (x1, L1)
  out = np.zeros_like(nu)
  for i, (lo, hi, a) in enumerate(segs):
    m = (nu >= lo) & (nu < hi)
    rn, rL = lev[i]
    out[m] = rL*(nu[m]/rn)**a
  lo, hi, a = segs[-1]
  if np.isfinite(hi):                           # exponential cutoff above the top
    m = nu >= hi
    rn, rL = lev[len(segs) - 1]
    out[m] = rL*(nu[m]/rn)**a*np.exp(np.maximum(1. - nu[m]/hi, -700.))
  return out


from functools import lru_cache
from scipy.integrate import quad


@lru_cache(maxsize=None)
def _D(a, b, g, gs):
  """constant of a segment L_los ~ nu^b T^a seen behind a front with g_sh = gs (Eq. D_b with the normalized time of
  the shock front, Ttilde = 1 + gs^2 (y^-(1+2g) - 1)/(1+2g), Charlet+2025, Rahaman+2024)"""
  if a <= b - 2:
    return np.nan
  f = lambda y: 2*y**((1 + 2*g)*a - 1)*(1 + gs**2*(y**(-(1 + 2*g)) - 1)/(1 + 2*g))**(b - 2)
  return quad(f, 0, 1, limit=400)[0]


def lag_factor(a, b, g, geff):
  """observed level of a segment whose electrons are seen with the mean delay of a front with g_sh = geff, relative to
  geff = 1: it is seen from the radius geff^(-2/(1+2g)) R_l, i.e. at T/geff^2, with the constant _D (App. C.6)"""
  if geff <= 1.0001:
    return 1.
  r = lambda x: round(float(x), 3)
  D1, Dg = _D(r(a), r(b), r(g), 1.), _D(r(a), r(b), r(g), r(geff))
  if not (np.isfinite(D1) and np.isfinite(Dg)):
    return 1.
  return geff**(-2*a)*Dg/D1


@lru_cache(maxsize=None)
def _epsilon_table(kd, k):
  """ln T_i and epsilon on a fine grid (cumulative trapezoid in T)"""
  lT = np.linspace(-40., 12., 26001)
  if kd != 'strat':
    lT = np.sort(np.append(lT, np.log(T_rs(kd, k))))
  T = np.exp(lT)
  f = np.array([g_sh(kd, k, x)**2 - 1. for x in T])
  return lT, (f[0]*T[0] + np.concatenate([[0.], np.cumsum(np.diff(T)*(f[1:] + f[:-1])/2)]))/T


@lru_cache(maxsize=None)
def epsilon(kd, k, lTi):
  """delay of the electrons injected at the observer time T_i = exp(lTi), in units of T_i: the shock front, slower than
  the shocked ejecta, reaches each radius later; its photons from R_i arrive after those of the shared-Gamma(R)
  trajectory by int_0^{T_i} (g_sh^2 - 1) dT' (both line-of-sight times scale as R^(1+2g); App. C.6)"""
  lT, e = _epsilon_table(kd, k)
  return float(np.interp(lTi, lT, e))


def _eps(kd, k, Ti):
  return epsilon(kd, k, round(float(np.log(Ti)), 3))


@lru_cache(maxsize=None)
def _K_table(a, b, g):
  """K(kappa) = (1+kappa)^-a D_b(sqrt(1+kappa))/D_b(1): observed level of a population of electrons whose photons are
  delayed by kappa T_r(R) at every radius, relative to no delay (Eq. D_b, normalized time of the shock front of
  Rahaman+2024, Charlet+2025 with g_sh^2 = 1 + kappa)"""
  kap = np.concatenate([[0.], np.geomspace(1e-4, 3., 48)])
  K = np.array([lag_factor(a, b, g, np.sqrt(1. + x)) for x in kap])
  return kap, K


def K_pop(a, b, g, kappa):
  r = lambda x: round(float(x), 2)
  kap, K = _K_table(r(a), r(b), r(g))
  return np.interp(kappa, kap, K)


def segment_K(kd, k, T, which, segs, during, a_of, T_lag):
  """constant factor of each line-of-sight segment from the delays of its electrons (App. C.6): the electrons injected
  at T_i are delayed by eps(T_i) T_i, i.e. by kappa = eps(T_i) T_i/T in units of the current line-of-sight time; the
  factor of a segment averages K_pop over its elements, weighted by their contributions: the cooled segments of the
  newest electrons are radiated at the shock (T_i = T), the injected segment and the 1/3 segment below it by all the
  radiating elements, and the tails by old elements, whose delay we neglect"""
  ix = indices(kd, k)
  Tx = T_cross(kd, k)
  ext = kd == 'thin' and T < Tx                   # crossing-time shape extended back with the injection laws
  T_state = Tx if ext else T
  T_now = T_lag if ext else T
  tau, Q, dur, gm = state(kd, k, T_state)
  gc = G[kd](k)                                    # deceleration index of the injection phase
  qc = (1 + 2*gc)/(1 + gc)                         # T_i/T_f = u^qc during the injection
  T_f = T_now if (during or ext) else (Tx if kd == 'thin' else min(T, T_rs(kd, k)))
  u0 = 1/tau
  if which == 'usual':
    lo_inj, e_inj, e_low = u0, 1 + ix['kN'], 1 + ix['kN']
  else:
    r2 = np.sqrt(2)
    u_sc = (r2/gm)**(1/ix['zeta']) if gm > r2 else 1.
    s_ = abs(ix['s'])
    uy = t_over_tf(kd, k, T_state)*s_/(1 + s_)
    utr = min(_u_tr(ix, Q), uy) if Q >= 1 else uy
    if _homogeneous_nofreeze(ix, Q):
      utr = 0.
    lo_inj, e_inj, e_low = max(u0, utr, u_sc), ix['ehi'], ix['elo']
  lo_inj = min(lo_inj, 1.)
  u = np.exp(np.linspace(np.log(lo_inj), 0., 300))
  Ti = T_f*u**qc
  kap = np.array([_eps(kd, k, t_) for t_ in Ti])*Ti/T_now
  kap_new = _eps(kd, k, T_f)*T_f/T_now
  lo13 = -(P - 1)/2
  Ks = []
  for lo, hi, b in segs:
    if hi <= lo:
      Ks.append(1.); continue
    xm = np.sqrt(max(lo, hi*1e-6 if np.isfinite(hi) else lo)*(hi if np.isfinite(hi) else 10*lo))
    # 2026-12-18: the temporal index a is the secant of the light curve over the delay of the population, from
    # T/(1 + kappa) to T (a_of), not its local slope at T: across the end of an injection (thin shells just after
    # their crossing, index +3.4 -> -2.0) the delayed electrons are seen in the earlier phase, so that K stays
    # continuous (it jumped from 0.46 to 1.03 at the crossing of the thin shell in the uniform medium)
    if during and (abs(b + P/2) < 1e-9 or (abs(b + .5) < 1e-9 and Q < 1)):
      a = a_of(xm, b, kap_new)
      Ks.append(float(K_pop(a, b, g_phase(kd, k, T_state), kap_new)))        # radiated at the shock
    elif (abs(b - lo13) < 1e-9 and lo >= 1. - 1e-9) or (abs(b - 1/3) < 1e-9 and (which == 'usual' or hi >= 1. - 1e-9)):
      e = e_inj if abs(b - lo13) < 1e-9 else e_low
      w = u**e
      a = a_of(xm, b, float(np.sum(w*kap)/np.sum(w)))
      Kp = K_pop(a, b, g_phase(kd, k, T_state), kap)
      Ks.append(float(np.sum(w*Kp)/np.sum(w)))
    else:
      Ks.append(1.)                                 # tails of the old elements
  return Ks


def _envelope(lines, x_lo, x_hi):
  """lower envelope of lines (x0, L0, b) in log space, sorted by decreasing slope (concave spectrum): segments"""
  # y = c + b X, X = ln x
  L = [(np.log(L0) - b*np.log(x0), b) for x0, L0, b in lines]
  hull = []
  for c, b in L:
    while hull:
      c0, b0, X0 = hull[-1]
      X = (c - c0)/(b0 - b) if b0 != b else (np.inf if c >= c0 else -np.inf)
      if X <= X0:
        hull.pop(); continue
      hull.append((c, b, X)); break
    if not hull:
      hull.append((c, b, -np.inf))
  edges = [np.exp(h[2]) if np.isfinite(h[2]) else x_lo for h in hull] + [x_hi]
  edges[0] = x_lo
  segs = [(edges[i], edges[i + 1], hull[i][1]) for i in range(len(hull)) if edges[i + 1] > edges[i]]
  c, b = hull[0][0], hull[0][1]
  return segs, hull


def _bpl_levels(segs, anchor):
  """segments sorted, a point inside each, and the level of the continuous broken power law there"""
  segs = sorted([s_ for s_ in segs if s_[1] > s_[0]], key=lambda s_: s_[0])
  x = np.array([np.sqrt(max(s_[0], s_[1]*1e-6 if np.isfinite(s_[1]) else s_[0])*(s_[1] if np.isfinite(s_[1]) else 10*s_[0]))
                for s_ in segs])
  return segs, x, evaluate(segs, anchor, x)


def cooled_segments(kd, k, T, which, cool, during, a_of, T_lag, per_dec=10, n_dec=6):
  """cooled segments of the newest electrons (above nu'_c = Q^2 during an injection) with a lag factor that varies
  with frequency (2026-12-18, author): the electrons radiating at nu were injected within the last fraction
  (nu_c/nu)^(1/2) of the dynamical time (gamma_e = gamma_c t'/(t'-t'_i)), so the factor averages K_pop over the
  elements of that age, from the electrons of the last dynamical time at nu_c to those at the shock far above it.
  Returned as sub-segments whose index is that of the segment plus d ln K/d ln nu: the spectrum stays continuous at
  nu_c, where the factor joins that of the segment below"""
  ix = indices(kd, k)
  Tx = T_cross(kd, k)
  ext = kd == 'thin' and T < Tx
  T_now = T_lag if ext else T
  gc = G[kd](k)
  qc = (1 + 2*gc)/(1 + gc)
  g = g_phase(kd, k, Tx if ext else T)
  nu_c = min(c[0] for c in cool)
  base = lambda v: [c[2] for c in cool if c[0] <= v*(1 + 1e-9)][-1]
  lv = np.log(nu_c) + np.linspace(0., n_dec*np.log(10.), n_dec*per_dec + 1)
  u_tab = np.linspace(1e-6, 1., 41)               # delay of the element injected at u, tabulated once
  eps_tab = np.array([_eps(kd, k, T_now*x_**qc) for x_ in u_tab])
  s_ = np.linspace(0., 1., 41)
  lK, a_cache = [], {}
  for l in lv:
    v = np.exp(l)
    wa = np.sqrt(nu_c/v)                          # age window, in units of the dynamical time t'_f
    u = np.maximum(1. - wa*s_, 1e-6)
    kap = np.interp(u, u_tab, eps_tab)*u**qc
    w = u**ix['kN']
    b = base(v)
    if b not in a_cache:                          # temporal index of the segment, once per segment
      a_cache[b] = a_of(np.sqrt(nu_c*v) if v > nu_c else 2*nu_c, b, _eps(kd, k, T_now))
    a = a_cache[b]
    lK.append(np.log(np.sum(w*K_pop(a, b, g, kap))/np.sum(w)))
  lK = np.array(lK)
  out = []
  for i in range(len(lv) - 1):
    v0, v1 = np.exp(lv[i]), np.exp(lv[i + 1])
    out.append((v0, v1, base(np.sqrt(v0*v1)) + (lK[i + 1] - lK[i])/(lv[i + 1] - lv[i])))
  # base indices beyond the grid, and the breaks of the base segments inside it
  out.append((np.exp(lv[-1]), np.inf, cool[-1][2]))
  return out


def apply_lag(kd, k, T, which, segs, anchor, during, a_of, T_lag):
  """scale each segment by its lag factor and rebuild the spectrum: lower envelope of the scaled segment lines where
  the spectrum is concave (index decreasing with frequency), joins of adjacent lines otherwise. The cooled segments
  of the newest electrons (during an injection) get a factor varying with frequency (cooled_segments)"""
  cool = []
  if during:
    Tx = T_cross(kd, k)
    Q = state(kd, k, Tx if (kd == 'thin' and T < Tx) else T)[1]
    nu_c = Q**2
    cool = sorted([s_ for s_ in segs if s_[0] >= nu_c*(1 - 1e-9) and s_[1] > s_[0]
                   and (abs(s_[2] + P/2) < 1e-9 or (abs(s_[2] + .5) < 1e-9 and Q < 1))], key=lambda s_: s_[0])
    if cool:
      xs = np.sqrt(cool[0][0]*min(cool[0][1], 10*cool[0][0]))
      L_ref = evaluate(segs, anchor, np.array([cool[0][0]]))[0]
      segs = [s_ for s_ in segs if s_ not in cool]
      if not segs:
        return segs, anchor
      anchor = (cool[0][0], L_ref)
  segs, anchor = _apply_lag_const(kd, k, T, which, segs, anchor, during, a_of, T_lag)
  if cool:
    segs = segs + cooled_segments(kd, k, T, which, cool, during, a_of, T_lag)
  return segs, anchor


def _apply_lag_const(kd, k, T, which, segs, anchor, during, a_of, T_lag):
  segs_s, x, L = _bpl_levels(segs, anchor)
  Ks = segment_K(kd, k, T, which, segs_s, during, a_of, T_lag)
  if all(abs(K_ - 1.) < 1e-6 for K_ in Ks):
    return segs, anchor
  lines = [(xi, Li*Ki, s_[2]) for xi, Li, Ki, s_ in zip(x, L, Ks, segs_s)]
  bs = [s_[2] for s_ in segs_s]
  x_lo, x_hi = segs_s[0][0], segs_s[-1][1]
  if all(b1 > b2 + 1e-12 for b1, b2 in zip(bs[:-1], bs[1:])):
    new, hull = _envelope(lines, x_lo, x_hi)
  else:                                             # not concave: join adjacent lines, keep the order
    edges = [x_lo]
    for (x1, L1, b1), (x2, L2, b2), s_ in zip(lines[:-1], lines[1:], segs_s[1:]):
      xb = s_[0] if abs(b1 - b2) < 1e-12 else np.exp((np.log(L2) - b2*np.log(x2) - np.log(L1) + b1*np.log(x1))/(b1 - b2))
      edges.append(min(max(xb, edges[-1]), s_[1] if np.isfinite(s_[1]) else xb))
    edges.append(x_hi)
    new = [(edges[i], edges[i + 1], lines[i][2]) for i in range(len(lines)) if edges[i + 1] > edges[i]]
  # anchor: the line of the first kept segment
  lo, hi, b = new[0]
  j = [i for i, l_ in enumerate(lines) if abs(l_[2] - b) < 1e-12][0]
  x1, L1, b1 = lines[j]
  xa = np.sqrt(max(lo, hi*1e-6 if np.isfinite(hi) else lo)*(hi if np.isfinite(hi) else 10*lo)) if lo > 0 else hi*1e-3
  return new, (xa, L1*(xa/x1)**b1)


def observed(kd, k, T, nu, during=None, part='all', lag=False, T_lag=None):
  """F_nu / F_max^usual(T_dec) at nu / nu_m^usual(T_dec): (shell, usual). part = 'young': only the cooled segments of
  the latest electrons, above the cooling break during an injection (radiated just behind the shock); 'old': the rest"""
  lnu, lF = _units(kd, k, T)
  x = nu/np.exp(lnu)
  s, an, info = lines_shell(kd, k, T, during)
  u, au = lines_usual(kd, k, T, during)
  if lag:                                       # constant lag factor of each segment (App. C.6)
    dur = info['during']
    if kd == 'thin' and during:                 # crossing-time shape extended back with the injection laws
      ai, bi, _ = inj_indices(kd, k)
      a_of = lambda which: (lambda xi, b, kap=0.: bi - b*ai)
    else:
      def a_of(which):
        def a(xi, b, kap=0.):
          # secant of the line-of-sight light curve (no lag) at the observed frequency of the segment, back over the
          # delay ln(1 + kappa) of its electrons (at least 0.02), through the end of an injection if there is one
          v = np.array([xi*np.exp(lnu)])
          eps = max(np.log1p(kap), 0.02)
          F0 = los_extended(kd, k, T, v, which)[0]
          Fm = los_extended(kd, k, T*np.exp(-eps), v, which)[0]
          return np.log(F0/Fm)/eps if F0 > 0 and Fm > 0 else 0.
        return a
    TL = T if T_lag is None else T_lag
    s, an = apply_lag(kd, k, T, 'shell', s, an, dur, a_of('shell'), TL)
    u, au = apply_lag(kd, k, T, 'usual', u, au, dur, a_of('usual'), TL)
  sh, us = np.exp(lF)*evaluate(s, an, x), np.exp(lF)*evaluate(u, au, x)
  if part != 'all':
    m = (x > info['Q']**2) if info['during'] else np.zeros_like(x, dtype=bool)
    if part == 'old':
      m = ~m
    sh, us = sh*m, us*m
  info['nu_c'] = info['Q']**2*np.exp(lnu) if info['during'] else np.nan   # cooling break of the latest electrons
  return sh, us, info


def T_cross(kd, k):
  """observer time of the end of the crossing, in T_dec"""
  return T_rs(kd, k)


def g_phase(kd, k, T):
  """deceleration index of the shell at the observer time T (units of T_dec): crossing phase, then after the crossing"""
  return G[kd](k) if T <= T_cross(kd, k) else after_ln_g(kd, k)[1]


def nu_c_los(kd, k, T):
  """line-of-sight cooling break of the latest electrons at T during an injection (units of observed()), else nan"""
  Tx = T_cross(kd, k)
  if kd == 'thin' and T < Tx:
    ai = inj_indices(kd, k)[0]
    return observed(kd, k, Tx, np.ones(1), during=True)[2]['nu_c']*(T/Tx)**ai
  return observed(kd, k, T, np.ones(1))[2]['nu_c']


def los_extended(kd, k, T, nu, which, part='all', lag=False):
  """line-of-sight spectrum F_nu (units of observed()) at T; for a thin shell before its crossing (T < 1, the code
  places the crossing at T_dec), the crossing-time shape extended back with the injection laws of Eq. nu_obs_T"""
  i = 0 if which == 'shell' else 1
  Tx = T_cross(kd, k)
  if kd == 'thin' and T < Tx:                   # the after-crossing laws hold back to the crossing; earlier, the injection
    ai, bi, _ = inj_indices(kd, k)
    return (T/Tx)**bi*observed(kd, k, Tx, nu/(T/Tx)**ai, during=True, part=part, lag=lag, T_lag=T)[i]
  return observed(kd, k, T, nu, part=part, lag=lag)[i]


def g_sh(kd, k, Te):
  """Gamma_3/Gamma_RS at the observer time Te (units of T_dec), from the speed of the reverse shock relative to the
  shocked ejecta, beta_34/3 (Sect. 3, Eq. inj_rate): g_sh = [(3+beta_34)/(3-beta_34)]^(1/2) (App. C.6), with Gamma_34
  of the exact planar solution or in the limits of Sect. 5.1 (thin: Newtonian; thick: relativistic, floored at 1), and
  of NS06 for stratified ejecta"""
  if NORM == 'exact' and kd != 'strat':
    G34 = planar_at(kd, k, Te)[1]
  elif kd == 'thin':
    G34 = 1. + (3 - k)*min(Te, T_rs(kd, k))**(3 - k)/2
  elif kd == 'thick':
    Rr = min(Te, T_rs(kd, k))**(1/(1 + 2*G[kd](k)))
    G34 = max(np.sqrt(np.sqrt((3 - k)*FID['xi']*Rr**(2 - k))/2), 1.)
  else:
    G34 = 1. + NS06[k]
  b = np.sqrt(1. - 1./G34**2)/3
  return np.sqrt((1 + b)/(1 - b))


def _units(kd, k, T):
  """logs of the frequency and flux units of observed(), nu_m and F_max of the newest element at T relative to those of
  the usual model (constant eps_B) at T_dec: injection laws until T_RS, laws after the crossing beyond. Both fields agree
  at the time of fiducial(): the crossing for thin shells, T_dec for the others"""
  Tref = T_rs(kd, k) if kd == 'thin' else 1.
  return _units_raw(kd, k, T) - _units_raw(kd, k, Tref) + _units_ref(kd, k)


@lru_cache(maxsize=None)
def _units_ref(kd, k):
  """same logs for the constant eps_B at the time of fiducial() (independent of the current field)"""
  now = FIELD
  use_field('ceps')
  off = _units_raw(kd, k, T_rs(kd, k) if kd == 'thin' else 1.) - _units_raw(kd, k, 1.)
  use_field(now)
  return off


def _units_raw(kd, k, t):
  ai, bi, _ = inj_indices(kd, k)
  a, b = AFTER[(kd, k)]
  tc = min(t, T_rs(kd, k))
  up = np.log(t/tc)
  return np.array([ai*np.log(tc) + a*up, bi*np.log(tc) + b*up])


def _lnu(kd, k, T):
  return _units(kd, k, T)[0]


def observed_full(kd, k, T, nu, which='shell', n=2400, span=18., gsh=None):
  """observed spectrum at T, summed over the latitudes (Eq. Lnu_obs, radially thin shell, shared Gamma):
  L_nu(T) = 2 int dln R (Gamma/Ttilde^2) L'_nu' = 2 int dln T_e [T_e/T_theta] F_los(nu Ttilde, T_e)/Ttilde^2,
  with T_theta = (1+2g) T_e the angular time at the emission and Ttilde = 1 + (T - T_e)/T_theta. gsh: the
  line-of-sight segments carry the constant factors of the lag of the reverse shock (lag_factor); None: as set by
  use_norm(), off by default (neglected in Paper I since 2026-12-24)"""
  gsh = DELAYS if gsh is None else gsh
  lte = np.linspace(np.log(T) - span, np.log(T), n)
  w = np.full(n, lte[1] - lte[0]); w[[0, -1]] *= .5
  out = np.zeros_like(nu)
  for le, wi in zip(lte, w):
    Te = np.exp(le)
    Tth = (1. + 2.*g_phase(kd, k, Te))*Te
    Tt = 1. + (T - Te)/Tth
    out += 2.*wi*(Te/Tth)*los_extended(kd, k, Te, nu*Tt, which, lag=gsh)/Tt**2
  return out


def after_lB(kd, k):
  """comoving field index after the crossing (tab:indices)"""
  if FIELD == 'ceps':
    return (5/3 if kd == 'thin' else 4/3)*after_ln_g(kd, k)[0]/2
  if kd == 'thin':
    g = 2. if k == 0 else 1.
    return (3*g + 5)/(4*(1 + g))
  return (11 - 2*k)/(9 - 2*k)


ECH = 4.8032e-10


def _kernels():
  """tables of the isotropic kernel K(y) = p'_nu'/p'_syn (App. A, y = nu'/nu'_syn) and of the absorption kernel
  K_a(y) = (1/gamma) d(gamma^2 K)/dgamma = 2 (K - dK/dln y), on ln y; power law 1/3 below the table, 0 above"""
  global _KT
  if _KT is None:
    from cooling_shell_spectrum import kernel_full
    ly = np.linspace(-20., 5.5, 4001)
    K = np.maximum(kernel_full(np.exp(ly)), 0.)
    _KT = (ly, K, 2*(K - np.gradient(K, ly)))
  return _KT


_KT = None


def _kern(tab, ly):
  l0 = _KT[0]
  return np.where(ly < l0[0], tab[0]*np.exp((np.minimum(ly, l0[0]) - l0[0])/3), np.interp(ly, l0, tab, right=0.))


def element_sum(nup, N, gmin, gmax, B, R, gcut=np.sqrt(2.), nv=240):
  """comoving luminosity and radial optical depth of each fluid element at nu' = nup (App. E, 2026-12-23): element i
  holds N[i] electrons, injected as a power law -p, with its own minimum gmin, maximum gmax (Eq. edge_ti) and field B.
  Electron by electron: gamma = 1/(1/(gmin v) + 1/gmax), v^(1-p) dln v; electrons below gcut neither emit nor absorb.
  Returns dL, dtau (len(nup), len(N))"""
  ly0, K, Ka = _kernels()
  lv = np.linspace(0., np.log(1e6), nv)
  w = np.exp((1 - P)*lv); w[[0, -1]] *= .5; w /= w.sum()
  v = np.exp(lv)
  dL, dt = np.zeros((len(nup), len(N))), np.zeros((len(nup), len(N)))
  for i in range(len(N)):
    g = 1/(1/(gmin[i]*v) + 1/gmax[i])
    ok = g >= gcut
    if not ok.any():
      continue
    g, wi = g[ok], w[ok]
    ps = 0.353*SIGT*ME*C**2*B[i]/ECH
    ly = np.log(nup)[:, None] - np.log(1.26*g**2*ECH*B[i]/(2*np.pi*ME*C))
    dL[:, i] = N[i]*ps*(_kern(K, ly)*wi).sum(1)
    dt[:, i] = N[i]*ps/(4*np.pi*R**2)/(8*np.pi*ME*nup**2)*(_kern(Ka, ly)*wi/g).sum(1)
  return dL, dt


def transfer(dL, dt, order='rs'):
  """luminosity of the layered shell, elements in order of injection: 'rs' the oldest in front (reverse shock, contact
  discontinuity towards the observer), 'fs' the latest in front (forward shock), 'mixed' one zone, L (1 - e^-tau)/tau"""
  esc = lambda t: np.where(t > 1e-8, -np.expm1(-t)/np.maximum(t, 1e-300), 1.)
  if order == 'mixed':
    return dL.sum(1)*esc(dt.sum(1))
  if order == 'fs':
    dL, dt = dL[:, ::-1], dt[:, ::-1]
  return (dL*esc(dt)*np.exp(-(np.cumsum(dt, 1) - dt))).sum(1)


def shell_NBR(kd, k, T):
  """accelerated electrons, field of the latest element, and radius at T (absolute; see nu_a_onezone)"""
  f, r = fiducial(kd, k), rows(k)[kd]
  Nej = FID['xi_e']*FID['E']/(FID['G4']*MP*C**2)
  B = np.sqrt(8*np.pi*f['epsB']*f['efac']*f['G3']**2*f['rho']*C**2)
  g, N, R, Tc = G[kd](k), Nej*f['N'], f['R'], T_rs(kd, k)   # thin shells: state at the crossing, also before it
  if kd != 'thin':
    Tc = min(T, Tc)
    c = inj_indices(kd, k)[2]
    N *= Tc**(c*(1 + r['kN'])); B *= Tc**(-c*r['kB']); R *= Tc**(1/(1 + 2*g))
  if T > Tc:
    lnb, gb = after_ln_g(kd, k)
    B *= (T/Tc)**(-(1 + gb)*after_lB(kd, k)/(1 + 2*gb)); R *= (T/Tc)**(1/(1 + 2*gb))
  return N, B, R


def shell_elements(kd, k, T, n=400):
  """fluid elements of the shell at T, in order of injection: u = t'_i/t'_f, N, minimum and maximum Lorentz factors
  (exact Eq. edge_ti; after the crossing the cooling restarts in the field of each element, Eq. restart), field"""
  r, ix = rows(k)[kd], indices(kd, k)
  N, B, R = shell_NBR(kd, k, T)
  tau, Q, _, gm = state(kd, k, T)
  edges = np.concatenate([np.linspace(-np.log(tau), -.05, n), -np.geomspace(.05, 1e-7, n//2)[1:], [0.]])
  e = 1 + r['kN']
  Ni = N*np.diff(np.exp(e*edges))/(e*_n_tot(ix, 1/tau, kd))
  u = np.exp((edges[1:] + edges[:-1])/2)
  s, D = ix['s'], ix['D']
  gM = Q*gm*u**(r['ln']/3 + 2*r['kB'] - 1)*(s/(1 - u**s) if abs(s) > 1e-9 else -1/np.log(u))
  x = t_over_tf(kd, k, T)
  if x > 1:
    lnb = after_ln_g(kd, k)[0]
    sb = lnb/3 + 2*after_lB(kd, k) - 1
    gM = 1/(1/gM + u**(-2*D)*(1 - x**(-sb))/(sb*Q*gm))
  return dict(u=u, N=Ni, gmin=gm*u**ix['zeta'], gmax=gM, B=B*u**(-D), R=R, gm=gm, B0=B)


def nu_a(kd, k, T, full=False, n=400):
  """self-absorption frequency of the shell along the line of sight, in units of nu_m^usual(T_dec): radial optical depth
  of all the fluid elements, each with its own electrons and field, equal to one (GS02 Eq. A20 in injection time; App. E,
  2026-12-23). It does not depend on the order of the elements. full: dict with nu_a/nu_m(T), the injection times
  (t'_i/t'_f) that hold 16, 50, 84% of tau and of the thin emission at nu_a, and the closure Lorentz factor gamma_a"""
  el = shell_elements(kd, k, T, n)
  num = 1.26*el['gm']**2*ECH*el['B0']/(2*np.pi*ME*C)
  arg = [el[c] for c in ('N', 'gmin', 'gmax', 'B', 'R')]
  x = np.geomspace(1e-12, 1e4, 161)
  tt = element_sum(x*num, *arg)[1].sum(1)
  j = np.nonzero(tt > 1)[0][-1]
  for _ in range(3):
    x = np.geomspace(x[j], x[j + 1], 9)
    tt = element_sum(x*num, *arg)[1].sum(1)
    j = min(np.nonzero(tt >= 1)[0][-1], 7) if (tt >= 1).any() else 0
  xa = np.sqrt(x[j]*x[j + 1])
  scale = observed_shift(kd, k, T)
  if not full:
    return xa*scale, False
  dL, dt = element_sum(np.array([xa*num]), *arg)
  q = lambda a: [el['u'][np.searchsorted(np.cumsum(a[0])/a[0].sum(), f)] for f in (.16, .5, .84)]
  gdom = dict(gabs=float(np.exp((dt[0]*np.log(np.minimum(el['gmin'], el['gmax']))).sum()/dt[0].sum())))
  return dict(xa=xa, nu=xa*scale, abs=q(dt), em=q(dL), num=num, el=el, tau=dt[0], L=dL.sum(),
              gamma_a=dL.sum()/(16*np.pi**2*el['R']**2*ME*(xa*num)**2), **gdom)


def observed_shift(kd, k, T):
  """nu_m^usual(T)/nu_m^usual(T_dec) along the line of sight"""
  return float(np.exp(_lnu(kd, k, T)))


def nu_a_onezone(kd, k, T):
  """former estimate of nu_a (until 2026-12-23), kept for comparison, in units of nu_m^usual(T_dec) (mapping of observed()).
  One zone (App. D): optically thin comoving luminosity L' = N_e p'_syn ell(x) (ell: the shell broken power law in units
  of the usual peak, x = nu'/nu'_m of the newest element) meets the optically thick one, 16 pi^2 R^2 m_e nu'^2 gamma_nu'
  (Eq. L_thick without its factor of order unity, gamma_nu' floored at sqrt 2), with gamma_nu' in the newest field.
  Absolute values at T_dec from the fiducials: R, B'^2 = 8 pi eps_B e'_3 and N_e = N_3 of
  fiducial(), E/(Gamma_4 m_p c^2) for stratified ejecta; then the power laws of tab:indices:
  N_e ~ tau^(1+kappa_N), B' ~ tau^(-kappa_B) of the newest element during the injection, R ~ T^(1/(1+2g)); after the
  crossing N_e constant, B' ~ t'^(-lambda_B,b), R ~ T^(1/(1+2g_b))."""
  f, r = fiducial(kd, k), rows(k)[kd]
  Nej = FID['xi_e']*FID['E']/(FID['G4']*MP*C**2)    # accelerated electrons
  B0 = np.sqrt(8*np.pi*f['epsB']*f['efac']*f['G3']**2*f['rho']*C**2)
  g = G[kd](k)
  N0 = Nej*f['N']
  if kd == 'thin':                                # before the crossing: the state at the crossing
    Tc = T_rs(kd, k)
    N, B, R = N0, B0, f['R']
  else:
    Tc = min(T, T_rs(kd, k))
    c = inj_indices(kd, k)[2]
    N = N0*Tc**(c*(1 + r['kN']))
    B = B0*Tc**(-c*r['kB'])
    R = f['R']*Tc**(1/(1 + 2*g))
  if T > Tc:
    lnb, gb = after_ln_g(kd, k)
    B *= (T/Tc)**(-(1 + gb)*after_lB(kd, k)/(1 + 2*gb))
    R *= (T/Tc)**(1/(1 + 2*gb))
  gm = state(kd, k, T)[3]
  psyn = 0.353*SIGT*ME*C**2*B/ECH
  num = 1.26*gm**2*ECH*B/(2*np.pi*ME*C)
  Sig = N/(4*np.pi*R**2)
  x = np.geomspace(1e-12, 1e8, 20001)
  s, an, _ = lines_shell(kd, k, T)
  ell = evaluate(s, an, x)
  # 2026-12-17 (author, GS02 / Rahaman+2025): on the 1/3 segment below the lowest break, the absorbing electrons sit at
  # the lowest Lorentz factor, so the optically thick flux grows as nu^2 gamma_low there (was gamma_nu' ~ nu^(1/2))
  x_low = max([sg[1] for sg in s if sg[0] == 0.] + [0.])
  thick = 4*np.pi*ME*num**2*x**2*np.maximum(gm*np.sqrt(np.maximum(x, x_low)), np.sqrt(2))/(Sig*psyn)
  over = np.nonzero((thick > ell) & (ell > 0))[0]
  thick_all = len(over) == 0                    # optically thick up to the highest frequency of the shell
  xa = x[ell > 0].max() if thick_all else x[over[0]]
  lnu = _lnu(kd, k, T)                          # observed mapping of observed()
  return xa*np.exp(lnu), thick_all


def report():
  check_epsB(verbose=True)
  for k in (0., 2.):
    for kd in ('thin', 'thick', 'strat'):
      f, ix = fiducial(kd, k), indices(kd, k)
      print(f"{kd:5s} k={k:.0f}: gamma_m={f['gm']:.1f} eps_B={f['epsB']:.2e} gamma_c={f['gc']:.3g} Q={f['Q']:.3g} "
            f"tau_dec={f['tau']:.3g} | s={ix['s']:.3f} zeta={ix['zeta']:.3f} eta={ix['eta']:.3f} "
            f"x_m={ix['xm']:.3f} x_c={ix['xc']:.3f} aSC={ix['aSC']:.3f} aFC={ix['aFC']:.3f} qexp={ix['qexp']:.3f}")
      for T in T_OBS:
        s, an, info = lines_shell(kd, k, T)
        print(f"     T={T:5g}: tau={info['tau']:.3g} Q={info['Q']:.3g} during={info['during']} gm={info['gm']:.3g} "
              f"t_tr/t_inj={info['utr']:.3g} mixed={info['mixed']} u_sqrt2: SC {info['u_sc']:.3g} FC {info['u_fc']:.3g} "
              f"(u0={1/info['tau']:.3g}) F={info['F']:.3g} Flo={info['Flo']:.3g}")
      print('     nu_a/nu_m^usual(T_dec), shell:', ', '.join(
        '%.3g%s' % (lambda r: (r[0], ' (thick throughout)' if r[1] else ''))(nu_a(kd, k, T)) for T in T_OBS))
      if kd != 'thin':                          # switch of the newest element during the injection
        c = inj_indices(kd, k)[2]
        if ix['qexp'] != 0:
          Tsw = (1/f['Q'])**(1/(ix['qexp']*c))
          print(f"     newest element switches regime at T/T_dec = {Tsw:.3g} (injection until {T_rs(kd, k)})")


GUIDE_COL = {'SC': '#7b3fa0', 'FC': '#8c5a2b'}
# guides of the index panels (2026-12-12, author: show the slopes actually present): name -> (label, colour, style)
GUIDES = {'13': (r'$1/3$', '#7f7f7f', ':'), 'SC': (r'$b_{\rm SC}$', GUIDE_COL['SC'], '-.'),
          'FC': (r'$b_{\rm FC}$', GUIDE_COL['FC'], '-.'), 'HL': (r'$b_{\rm HL}$', '#d17fb0', '-.'),
          'half': (r'$-1/2$', '#1f8a8a', ':'), 'inj': (r'$-(p-1)/2$', '#9a8c00', ':'), 'cool': (r'$-p/2$', '#b03a48', ':')}


def guide_values(kd, k):
  """candidate segment indices of a panel: usual segments, tails of tab:indices, high-latitude segment after the crossing"""
  ix = indices(kd, k)
  v = {'13': 1/3, 'half': -0.5, 'inj': -(P - 1)/2, 'cool': -P/2, 'SC': ix['aSC'], 'FC': ix['aFC']}
  a, b = AFTER[(kd, k)]
  if a < -1:
    v['HL'] = (b + 2)/(a + 1)
  for name in ('SC', 'FC', 'HL'):                 # a tail index equal to a usual one is shown as the usual one
    if name in v and any(abs(v[name] - v[u]) < 0.04 for u in ('13', 'half', 'inj', 'cool')):
      del v[name]
  return v


def present(nu, curves, values, tol=0.04, min_dec=0.5):
  """names of the candidate indices that a curve follows within tol over at least min_dec contiguous decades"""
  out = []
  for name, v in values.items():
    for x, b in curves:
      m = np.abs(b - v) < tol
      if not m.any():
        continue
      edges = np.flatnonzero(np.diff(np.r_[0, m.astype(int), 0]))
      if any(np.log10(x[j - 1]/x[i]) >= min_dec for i, j in zip(edges[::2], edges[1::2])):
        out.append(name)
        break
  return out


def tails_shown(kd, k):
  """(alpha, colour) of the adiabatic and relic tails that appear as segments of the shell at one of the times"""
  ix = indices(kd, k)
  out = []
  for name, a in (('SC', ix['aSC']), ('FC', ix['aFC'])):
    if not -(P - 1)/2 < a < 1/3:
      continue
    if any(abs(sg[2] - a) < 1e-9 and sg[1] > sg[0] for T in T_OBS for sg in lines_shell(kd, k, T)[0]):
      out.append((a, GUIDE_COL[name]))
  return out


def _frac_label(v, dmax=40):
  """index as a small fraction, or two decimals"""
  from fractions import Fraction
  f = Fraction(v).limit_denominator(dmax)
  if abs(float(f) - v) < 1e-6:
    if f.denominator == 1:
      return f'${f.numerator}$'
    return f'${"-" if f < 0 else ""}{abs(f.numerator)}/{f.denominator}$'
  return f'${v:.2f}$'.replace('-', '-')


def figure(out=OUT):
  import matplotlib
  matplotlib.use('Agg')
  import matplotlib.pyplot as plt
  from matplotlib.lines import Line2D
  check_epsB()
  import aa_figstyle as aa                       # A&A pass (2026-12-14): 17 cm, vector PDF, no red-green
  # times as the blue ramp of Figs. 4-5 (light -> dark with time), in place of blue / orange-red / green
  cols = list(plt.cm.Blues([.45, .72, 1.]))
  MUTED, INK, FS_LAB, FS_TICK, FS_ANN, LAB_GAP = '0.45', '0.15', 9., 8., 7., 8.5
  nu = np.geomspace(1e-9, 1e6, 1500)
  used = set()
  fig, axes = plt.subplots(4, 3, figsize=(7.13, 6.3), sharex=True,
                           gridspec_kw=dict(height_ratios=[2.2, 1, 2.2, 1], hspace=0.08, wspace=0.40))
  fig.subplots_adjust(top=0.87)                   # before the guide names are placed in points
  for row, k in enumerate((0., 2.)):
    for col, kd in enumerate(('thin', 'thick', 'strat')):
      ax, axi = axes[2*row, col], axes[2*row + 1, col]
      hi = 0.
      levs = []
      # author 2026-12-18: usual model with a constant eps_B (dotted), shell with a constant eps_B (dashed), shell with
      # the frozen toroidal field (solid); no self-absorption frequency
      for model, ls, lw, lwi in (('ceps', '--', 1.1, 0.9), ('tor', '-', 1.4, 1.)):
        use_field(model)
        curves, full = [], []
        for c, T in zip(cols, T_OBS):            # observed spectra, summed over the latitudes (2026-12-11)
          F = observed_full(kd, k, T, nu)
          draw = [(F, ls, lw)]
          if model == 'ceps':
            Fu = observed_full(kd, k, T, nu, 'usual')
            draw.append((Fu, ':', 1.))
            hi = max(hi, Fu.max())
          for y, ls_, lw_ in draw:
            ok = y > 0
            ax.loglog(nu[ok], y[ok], color=c, lw=lw_, ls=ls_)
          ok = F > 0
          idx = np.gradient(np.log(F[ok]), np.log(nu[ok]))
          axi.semilogx(nu[ok], idx, color=c, lw=lwi, ls=ls)
          sel = F[ok] > 1e-5*F.max()              # where the curve is drawn
          curves.append((nu[ok][sel], idx[sel]))
          full.append((nu[ok], idx))              # the index panels draw the whole curve
          hi = max(hi, F.max())
        vals = guide_values(kd, k)
        shown = present(nu, curves, vals)
        if 'cool' not in shown:                   # -p/2 also where only the index panel shows it (thin k=0, 2026-12-23)
          shown += present(nu, full, {'cool': vals['cool']})
        if 'HL' in shown:                         # b_HL is a segment of the times after the crossing only (2026-12-18:
          after = [cv for cv, T in zip(curves, T_OBS) if T > T_cross(kd, k)]   # the cooled segment, slightly
          if 'HL' not in present(nu, after, {'HL': vals['HL']}):             # steepened by the delays, matched it)
            shown.remove('HL')
        used.update(shown)
        for n in shown:                           # tails named by their value, both field models (author 2026-12-20)
          lab = GUIDES[n][0] if n in ('13', 'half', 'inj', 'cool') else _frac_label(vals[n])
          if not any(abs(vals[n] - v) < 0.02 for v, _ in levs):
            levs.append((vals[n], lab))
          print(f'  {kd} k={k:.0f} {model}: guide {n}={vals[n]:.3f}')
      ax.set_ylim(hi*1e-6, hi*3)
      # only the segment indices that the shell spectra follow: grey dashed, named beside the panel as in
      # Figs. 4-5 (A&A pass 2026-12-14: no colour key, no red-green pair), names spread LAB_GAP pt apart
      levs = sorted(levs, reverse=True)
      axi.set_ylim(-1.5, 0.6)
      for v, _ in levs:
        axi.axhline(v, color=MUTED, lw=0.8, ls='--', zorder=1.5)
      y = [axi.transData.transform((0., v))[1]*72./fig.dpi for v, _ in levs]
      z = list(y)
      for _ in range(200):
        moved = False
        for i in range(len(z) - 1):
          over = LAB_GAP - (z[i] - z[i + 1])
          if over > 1e-3:
            z[i] += over/2.; z[i + 1] -= over/2.; moved = True
        if not moved:
          break
      for (v, t), y0, z0 in zip(levs, y, z):
        axi.annotate(t, (1., v), xycoords=('axes fraction', 'data'), textcoords='offset points',
                     xytext=(3., z0 - y0), ha='left', va='center', fontsize=FS_ANN, color=INK,
                     annotation_clip=False)
      if col == 2:
        ax.text(1.04, 0.5, f'$k={k:.0f}$', transform=ax.transAxes, ha='left', va='center', fontsize=FS_LAB, rotation=90)
      axi.set_ylim(-1.5, 0.6)
      axi.set_yticks([-1, -0.5, 0, 0.5])
      axi.set_yticklabels(['$-1$', '', '$0$', ''])
      if row == 0:
        ax.set_title(TITLES[kd].lower(), fontsize=FS_LAB)        # A&A: lower case in figures
      if col == 0:
        ax.set_ylabel(r'$F_\nu/F^{\,\rm usual}_{\nu,\max}(T_{\rm dec})$', fontsize=FS_LAB)
        axi.set_ylabel('index', fontsize=FS_LAB)
      else:
        axi.set_yticklabels([])
  key = [Line2D([], [], color='k', lw=1.4), Line2D([], [], color='k', lw=1.1, ls='--'),
         Line2D([], [], color='k', lw=1., ls=':')] + [Line2D([], [], color=c, lw=1.4) for c in cols]
  labs = ['tangential field', r'constant $\epsilon_B$', 'usual model'] + \
         [rf'$T/T_{{\rm dec}}={a:g}$' for a in T_OBS]
  fig.legend(key, labs, loc='lower center', ncol=6, fontsize=FS_LAB - 1, frameon=False, handlelength=1.8,
             columnspacing=1.2, bbox_to_anchor=(0.5, 0.905))
  for ax in axes[-1]:
    ax.set_xlabel(r'$\nu/\nu^{\rm usual}_\mathrm{m}(T_{\rm dec})$', fontsize=FS_LAB)
  for ax in axes.ravel():
    ax.tick_params(which='both', labelsize=FS_TICK)
  return aa.save(fig, out)


if __name__ == '__main__':
  report()
  print(figure())
