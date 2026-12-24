"""Paper I, Sect. 5 (Round 8, 2026-11-12): purely analytic comoving spectra of the reverse-shocked ejecta.

Power-law limits of tab:indices (toroidal frozen field), slow cooling, below the cooling breaks.
An element injected at t'_i = u t'_inj holds N ~ u^(1+kN) electrons per ln u, injected as a power law -p above
gamma_m(t';t'_i) ~ u^zeta, in the field B'(t';t'_i) ~ u^(lB-kB); its synchrotron frequency is ~ u^xnu,
xnu = 2 zeta + lB - kB. Each element radiates with the step emissivity of Eq. (p_nu_step):
p'_syn(B) N (p-1)/(p-1/3) S(nu'/nu'_i), S = x^(1/3) below, x^(-(p-1)/2) above.
The shell is the integral over u in [1/tau_inj, 1]; the usual model puts all the electrons at the minimum and in the
field of the latest element. Both in units of the usual model at nu'_m (latest element), nu' in units of nu'_m.
The shape is kept after the crossing (the elements share the new laws, Eq. restart), so it is the observed shape too.
Observed spectra (author 2026-11-12, J. Granot 2026-11-13): line of sight, nu = 2 Gamma nu'/(1+z), after the crossing
(T/T_dec = 1, 10, 100; injection phases of thick shells and stratified ejecta from Eq. nu_obs_T); constant magnetization of the unshocked ejecta,
B'_i ~ (Gamma_34 n'_i)^(1/2), frozen toroidal field after injection.
Usage: python3 rs_analytic_spectra.py   ->  figures/cooling_distributions/rs_observed_spectra.png
"""
import os
import numpy as np
from fractions import Fraction as Fr

P = 2.5
KEJ = 1.5           # figure value (author's choice 2026-11-12: energy x10 for Gamma_max/Gamma_min = 100)
TAUS = (3., 30.)
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'figures', 'cooling_distributions',
                   'rs_observed_spectra.png')


# Tangential field of the ejecta (author + J. Granot 2026-12-24): 'mass' = one magnetic flux per unit mass in all the ejecta,
# B'/(n'R) constant before and after the shock, so that sigma_4 ~ n'_4 R^2 follows the spreading (thin ~ 1/R, thick constant,
# stratified R^(2-k-2g)) and kappa_B = kappa_n - 1/(1+g), the counterpart of lambda_B = lambda_n - 1/(1+g);
# 'const' = same sigma_4 in all the ejecta (until 2026-12-24). Set by rs_bpl_spectra.use_flux(), or RS_FLUX=const
FLUX = os.environ.get('RS_FLUX', 'mass')
assert FLUX in ('mass', 'const'), f"RS_FLUX={FLUX}: 'mass' or 'const'"


def rows(k):
  g = (3 - k)/(1 + KEJ)
  kB_thin = 2. if FLUX == 'mass' else 1.5
  kB_strat = (2*g + k - 1)/(1 + g) if FLUX == 'mass' else (2*g + k)/(2*(1 + g))
  return {'thin': dict(ln=3*k/5, kN=(1 - k)/2, km=k - 3, lB=(3*k - 5)/5, kB=kB_thin),
          'thick': dict(ln=3*(2 + k)/(2*(6 - k)), kN=(2 - k)/(6 - k), km=-(2 - k)/(6 - k),
                        lB=(3*k - 2)/(2*(6 - k)), kB=(2 + k)/(6 - k)),
          'strat': dict(ln=3*(2*g + k)/(5*(1 + g)), kN=KEJ*g/(1 + g) - 1, km=0.,
                        lB=(6*g + 3*k - 5)/(5*(1 + g)), kB=kB_strat)}


def S_step(x):
  return np.where(x < 1, np.cbrt(x), x**(-(P - 1)/2))


_SF = None


def S_full(x):
  '''one element (power law -p above its minimum) with the exact synchrotron kernel of App. A (kernel_full, same
  p'_syn and nu'_syn as the step emissivity), normalized like S_step: -> x^(1/3) below, (p-1)/(p-1/3)-scaled tail'''
  global _SF
  if _SF is None:
    from cooling_shell_spectrum import kernel_full
    lx = np.linspace(-14., 6., 1001)
    lu = np.linspace(0., 10., 5001)
    u = np.exp(lu)[None, :]
    y = np.exp(lx)[:, None]/u**2
    tab = (P - 1/3)*np.trapezoid(u**(1 - P)*kernel_full(y), lu, axis=1)
    _SF = (lx, np.log(np.maximum(tab, 1e-300)))
  lx, lt = _SF
  l = np.log(x)
  out = np.interp(l, lx, lt)
  hi, lo = l > lx[-1], l < lx[0]          # power-law asymptotes outside the table
  out = np.where(hi, lt[-1] - (P - 1)/2*(l - lx[-1]), out)
  out = np.where(lo, lt[0] + (l - lx[0])/3, out)
  return np.exp(out)


KERNEL = 'full'      # Sect. 5 figure: exact kernel (author 2026-11-13); 'step' = Eq. p_nu_step


def S(x):
  return S_full(x) if KERNEL == 'full' else S_step(x)


def spectrum(r, tau, x):
  zeta = r['ln']/3 - r['km']
  D = r['kB'] - r['lB']
  xnu = 2*zeta - D
  lu = np.linspace(-np.log(tau), 0., 8001)
  u = np.exp(lu)[:, None]
  w = u**(1 + r['kN'])
  L = np.trapezoid(w*u**(-D)*S(x[None, :]/u**xnu), lu, axis=0)
  return L/np.trapezoid(w[:, 0], lu)


def alpha_seg(r):
  zeta = r['ln']/3 - r['km']
  D = r['kB'] - r['lB']
  pSC = 1 - (1 + r['kN'])/zeta
  den = 2*(1 + r['kN']) - (1 - pSC)*D
  return None if abs(den) < 1e-12 else (1 - pSC)*(1 + r['kN'] - D)/den


TITLES = {'thin': 'Thin shell', 'thick': 'Thick shell', 'strat': 'Stratified ejecta'}

# observed breaks along the line of sight (nu = 2 Gamma nu'/(1+z)): d ln nu_m / d ln T, d ln F_max / d ln T
# after the crossing, from the 'after' rows of tab:indices (toroidal frozen field): thin g = 2 (k=0), 1 (k=2); BM
AFTER = {('thin', 0.): (-29/20, -19/20), ('thin', 2.): (-5/3, -1.), ('thick', 0.): (-5/3, -9/8),
         ('thick', 2.): (-2., -5/4)}
AFTER[('strat', 0.)], AFTER[('strat', 2.)] = AFTER[('thick', 0.)], AFTER[('thick', 2.)]   # BM after the crossing
# J. Granot (2026-11-13) + author: anchor at the deceleration radius R_dec (T_dec), focus on T >~ T_dec, injection from
# R_0 << R_dec, constant magnetization of the ejecta. Times in units of T_dec; T_RS/T_dec:
#   thin shell: crossed by T_dec (R_RS <~ R_dec): after-crossing laws from T_dec, tau_inj from gamma_m,i >= sqrt 2
#               (tau_inj = (30/sqrt 2)^(1/(3-k)) for gamma_m,i(R_RS) = 30);
#   thick shell: still crossing at T_dec, T_RS ~ xi T_dec, xi = 10; injection laws of the relativistic RS (Eq. nu_obs_T)
#               until T_RS, then BM; tau_inj(T_dec) = 1e4 (R_0 ~ 1e-3 to 1e-4 R_dec), growing as T^((1+g)/(1+2g));
#   stratified: injecting until T_RS ~ (Gamma_max/Gamma_min)^((1+2g)/g) T_dec ~ 1e3 (k=0), 1e5 (k=2) T_dec >> 100 T_dec.
G = {'thin': lambda k: 0., 'thick': lambda k: (2 - k)/4, 'strat': lambda k: (3 - k)/(1 + KEJ)}
T_RS = {'thin': 1., 'thick': 10., 'strat': np.inf}
TAU_DEC = {('thin', 0.): (30/2**0.5)**(1/3), ('thin', 2.): 30/2**0.5}
T_OBS = (1., 10., 100.)           # T / T_dec


def inj_indices(kd, k):
  """d ln nu_m / d ln T, d ln F_max / d ln T during the injection (Eq. nu_obs_T, m = 2g), d ln tau / d ln T"""
  r, g = rows(k)[kd], G[kd](k)
  m = 2*g
  numi = -(m + (2 + m)*(r['kB'] + 2*r['km']))/(2*(1 + m))
  Fmi = ((2 + m)*(1 + r['kN'] - r['kB']) - m)/(2*(1 + m))
  return numi, Fmi, (1 + g)/(1 + 2*g)


def observed(kd, k, T, nu):
  """F_nu / F_nu,max^usual(T_dec) at nu / nu_m^usual(T_dec); returns (shell, usual)"""
  r = rows(k)[kd]
  if kd == 'thin':
    (a, b), tau = AFTER[(kd, k)], TAU_DEC[(kd, k)]
    lnu, lF = a*np.log(T), b*np.log(T)
  else:
    ai, bi, ci = inj_indices(kd, k)
    Tc = min(T, T_RS[kd])
    lnu, lF, tau = ai*np.log(Tc), bi*np.log(Tc), 1e4*Tc**ci
    if T > T_RS[kd]:
      a, b = AFTER[(kd, k)]
      lnu, lF = lnu + a*np.log(T/Tc), lF + b*np.log(T/Tc)
  x = nu/np.exp(lnu)
  return np.exp(lF)*spectrum(r, tau, x)/PEAK(), np.exp(lF)*S(x)/PEAK()


def PEAK():
  '''peak of one element's spectrum (= the usual model at T_dec) in units of S at x = 1'''
  xx = np.geomspace(1e-3, 1e2, 2001)
  return S(xx).max()


def figure(out=OUT):
  import matplotlib
  matplotlib.use('Agg')
  import matplotlib.pyplot as plt
  from matplotlib.lines import Line2D
  cols = ['#2a78d6', '#eb6834', '#3a9b5c']
  nu = np.geomspace(1e-8, 1e3, 600)
  fig, axes = plt.subplots(4, 3, figsize=(7.2, 6.4), sharex=True,
                           gridspec_kw=dict(height_ratios=[2.2, 1, 2.2, 1], hspace=0.08, wspace=0.27))
  for row, k in enumerate((0., 2.)):
    for col, kd in enumerate(('thin', 'thick', 'strat')):
      ax, axi = axes[2*row, col], axes[2*row + 1, col]
      Ts = T_OBS
      hi = 0.
      for c, T in zip(cols, Ts):
        F, Fu = observed(kd, k, T, nu)
        ax.loglog(nu, F, color=c, lw=1.4)
        ax.loglog(nu, Fu, color=c, lw=0.9, ls='--')
        axi.semilogx(nu, np.gradient(np.log(F), np.log(nu)), color=c, lw=1.)
        hi = max(hi, F.max(), Fu.max())
      ax.set_ylim(hi*1e-5, hi*3)
      for v in (1/3, -(P - 1)/2):
        axi.axhline(v, color='#52514e', lw=0.6, ls=':', zorder=1)
      if col == 2:
        for v, lab in ((1/3, r'$1/3$'), (-(P - 1)/2, r'$-(p-1)/2$')):
          axi.text(1.02, v, lab, transform=axi.get_yaxis_transform(), ha='left', va='center', fontsize=6.5,
                   color='#52514e')
      axi.set_ylim(-1.3, 0.6)
      axi.set_yticks([-1, -0.5, 0, 0.5])
      axi.set_yticklabels(['$-1$', '', '$0$', ''])
      if row == 0:
        ax.set_title(TITLES[kd], fontsize=9)
      if col == 2:
        ax.text(1.04, 0.5, f'$k={k:.0f}$', transform=ax.transAxes, ha='left', va='center', fontsize=9,
                rotation=90)
      if col == 0:
        ax.set_ylabel(r'$F_\nu/F^{\,\rm usual}_{\nu,\max}(T_{\rm dec})$', fontsize=8)
        axi.set_ylabel('index', fontsize=8)
      else:
        axi.set_yticklabels([])
  key = [Line2D([], [], color='k', lw=1.4), Line2D([], [], color='k', lw=0.9, ls='--')] + \
        [Line2D([], [], color=c, lw=1.4) for c in cols]
  labs = ['shell', 'usual model'] + [rf'$T/T_{{\rm dec}}={a:g}$' for a in T_OBS]
  fig.legend(key, labs, loc='upper center', ncol=5, fontsize=7, frameon=False,
             handlelength=1.8, columnspacing=1.5, bbox_to_anchor=(0.5, 0.955))
  for ax in axes[-1]:
    ax.set_xlabel(r'$\nu/\nu^{\rm usual}_\mathrm{m}(T_{\rm dec})$', fontsize=8)
  for ax in axes.ravel():
    ax.tick_params(labelsize=7)
  fig.subplots_adjust(top=0.89)
  os.makedirs(os.path.dirname(out), exist_ok=True)
  fig.savefig(out, dpi=300, bbox_inches='tight')
  return out


def report():
  x = np.array([1e-3, 1e-2, 0.1, 1., 10.])
  for k in (0., 2.):
    for kd, r in rows(k).items():
      for t in TAUS:
        y = spectrum(r, t, x)
        print(f'k={k:.0f} {kd:5s} tau={t:4g}: L/L_usual(nu_m) at nu/nu_m = {x}: {np.round(y, 3)};'
              f' ratio to usual at 10 nu_m {y[-1]/S(x[-1:])[0]:.2f}, alpha_SC={alpha_seg(r)}')


if __name__ == '__main__':
  report()
  print(figure())
