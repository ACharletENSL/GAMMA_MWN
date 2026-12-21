# -*- coding: utf-8 -*-
'''
Paper II vs Paper I, COMOVING (author's item 3, 2026-12-08): the cell-summed electron
distribution and comoving spectral luminosity of the RS-shocked shell, against Paper I's
impulsive shell with the indices measured by paper2_indices.py.

SIMULATION. Every RS cell of the fiducial run, from its measured injection state
(measured_shockfront_states) along its own post-shock history (_load_cell_history), with the
EXACT single-electron solution (Paper I Eq. gma_t): A = (n'/n'_i)^(1/3), I = int A/t'_c1 dt',
dt' = dt/Gamma, so gma_m,M(t') = gma_{m,M},i A/(1 + gma_{m,M},i I), tt_eff = I/A, and the
shape K A^(p-1) gma^-p (1 - gma tt_eff)^(p-2) (Eq. dndgma_full). The emission of each cell is
cut where the rarefaction-wave head reaches it (rarefaction_head_4.npz, R_rf/R_inj).
Snapshots are taken at common LAB times t_s, labelled by tau_s = R/R_0 of the CD cell; the
shell is thin, so all cells sit at R ~ tau_s R_0 (t' common to within the Gamma spread, <6%).

PAPER I. The same 500 elements (same tau_i, same electron number each, so the same kappa_N),
same gma_m,i and B'_i at injection (fitted power laws, exact here), but evolving with the
power laws n' ~ (tau/tau_i)^-ln, B' ~ (tau/tau_i)^-lB, t' = t'_0 tau (coasting): A, I closed
form (Eq. I_plaw). Variants: 'P1' (RF cut per element as the simulation), 'P1_noRF' (no cut:
Paper I proper, after the end of injection), 'P1_trunc' (analytic truncation tau_i <= tau_u(tau),
tau_u = tau_inj (tau/tau_inj)^-q, the power law of paper2_indices).

C SCALING (Granot alpha rescale, sweep_gammacm.compute_alpha_sweep): t', R x alpha,
B'^2 x alpha^-3 => I x alpha^-2, gma_M,i x alpha^(3/4); A, gma_m,i unchanged.
Both models use the same field B'_0 and t'_0, so they share the same physical C; the label is
the simulation's (env.gmacm).

Kernel: syn_emiss_exact (Crusius & Schlickeiser R(x)), per electron
P'_nu' = (sigma_T c gma^2 B'^2/6pi) R(x)/(norm_R (3/2) gma^2 nu'_B), common to both.

Usage: python3 paper2_comoving.py  -> figures/paper1_comparison/comoving_*.png + npz
'''
import os
import numpy as np
import matplotlib.pyplot as plt

from environment import MyEnv, figdir
from IO import get_variable
from phys_constants import c_, me_, sigT_, e_, pi_, norm_R_
from phys_functions import derive_Lorentz
from radiation_cooling import syn_emiss_exact
from cooling_distribution import norm_plaw_distrib
from working_cooling_data import measured_shockfront_states, _load_cell_history
from sweep_gammacm import compute_alpha_sweep

KEY = os.environ.get('P2_KEY', 'cooling_g100')   # P2_KEY=cooling_g100_hires for the hires redo
Z = 4
P = 2.5
LOGC = (-3., 0., 2.)
TAUS = (1.3, 1.8, 2.5, 3.0, 3.5)
NG = 160
NNU = 220
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = figdir('paper1_comparison', KEY)
CSV_IDX = os.path.join(OUT, 'paper1_indices.csv')   # paper2_indices.py


def read_indices(shell='RS'):
  import pandas as pd
  d = pd.read_csv(CSV_IDX, index_col=0)[shell]
  f = lambda k: float(d[k])
  return dict(km=f('km_R'), kB=f('kB_R'), ln=f('el_ln_R'), lB=f('el_lB_R'), q=f('q_ends'),
              tau_inj=f('tau_inj'), tau_rf=f('tau_rf'))


# ---------------------------------------------------------------- simulation elements
def sim_elements(env):
  '''per cell: tau_i, gm_i, gM_i, B_i, and its history (tau, A, Itilde, B) on the fluid clock,
  Itilde = int A B'^2 dt' (cgs), so I = sigT/(6 pi me c) Itilde.'''
  sh = measured_shockfront_states(KEY, Z, env).sort_values('t').reset_index(drop=True)
  rh = np.load(os.path.join(HERE, '..', '..', '..', 'results', KEY, f'rarefaction_head_{Z}.npz'))
  rr = dict(zip(rh['cell_i'].astype(int), rh['rrar_over_R0']))
  x0 = float(sh.x.iloc[0])
  gm = np.asarray(get_variable(sh, 'gma_m', env), float)
  gM = np.asarray(get_variable(sh, 'gma_M', env), float)
  B2i = np.asarray(get_variable(sh, 'B2', env), float)
  els = []
  for j in range(len(sh)):
    k = int(sh.i.iloc[j])
    hist, _, _ = _load_cell_history(KEY, k, 1, env, sh_data=sh)
    if hist is None:
      continue
    t = hist.t.to_numpy(float)
    x = hist.x.to_numpy(float)
    lf = derive_Lorentz(hist.vx.to_numpy(float))
    rho = hist.rho.to_numpy(float)
    B2 = np.asarray(get_variable(hist, 'B2', env), float)
    A = (rho/rho[0])**(1./3.)
    dtp = np.diff(t)/(0.5*(lf[1:] + lf[:-1]))
    It = np.concatenate([[0.], np.cumsum(0.5*(A[1:]*B2[1:] + A[:-1]*B2[:-1])*dtp)])
    rc = rr.get(k, np.inf)
    xr = x/x[0]
    m = (xr > 1.02) & (xr < rc)
    if m.sum() > 5:
      own_ln = -np.polyfit(np.log(xr[m]), np.log(rho[m]/rho[0]), 1)[0]
      own_lB = -0.5*np.polyfit(np.log(xr[m]), np.log(B2[m]/B2[0]), 1)[0]
    else:
      own_ln = own_lB = np.nan
    els.append(dict(k=k, tau_i=x[0]/x0, t=t, tau=x/x0, A=A, It=It, B2=B2, gm=gm[j], gM=gM[j],
                    B2i=B2i[j], rcut=rc, tinj=float(sh.t.iloc[j]), own_ln=own_ln, own_lB=own_lB))
  return els, sh


def sim_state(el, t_s):
  '''(A, I-tilde, B'^2) of a simulation element at lab time t_s (log-linear interpolation)'''
  t = el['t']
  if t_s < t[0] or t_s > t[-1]:
    return None
  A = np.interp(t_s, t, el['A'])
  It = np.interp(t_s, t, el['It'])
  B2 = np.exp(np.interp(t_s, t, np.log(el['B2'])))
  tau = np.interp(t_s, t, el['tau'])
  return A, It, B2, tau


# ---------------------------------------------------------------- spectra
def element_Lnu(nup, gmin, gmax, tteff, B2, A, gmi, gMi):
  '''comoving spectral luminosity per electron (erg/s/Hz) of one element, exact shape'''
  if gmax <= 1.5:
    return np.zeros_like(nup), None
  gmin = max(gmin, 1.)
  nupB = e_*np.sqrt(B2)/(2*pi_*me_*c_)
  pref = sigT_*c_*B2/(6*pi_)/(norm_R_*1.5*nupB)          # x gma^2 cancels with the kernel's
  if gmax/gmin < 1.01:
    g = np.sqrt(gmin*gmax)
    return pref*syn_emiss_exact(g, nup/nupB), (np.array([g]), np.array([1.]))
  g = np.geomspace(gmin, gmax*(1 - 1e-9), NG)
  K = norm_plaw_distrib(gmi, gMi, P)*A**(P - 1)
  w = K*g**(-P)*np.clip(1 - g*tteff, 0, None)**(P - 2)
  nrm = np.trapezoid(w, g)
  if not np.isfinite(nrm) or nrm <= 0:
    return np.zeros_like(nup), None
  w = w/nrm                                               # one electron (number conserved)
  R = syn_emiss_exact(g[None, :], (nup/nupB)[:, None])
  return pref*np.trapezoid(R*w[None, :], g, axis=1), (g, w)


def bounds(gmi, gMi, A, I):
  return gmi*A/(1 + gmi*I), gMi*A/(1 + gMi*I), I/A


def shell_snapshot(els, model, tau_s, alpha, ind, nup, gbins, sh, tp0):
  '''sum over elements of L'_nu' and dN/dln gma at tau_s (CD-cell radius / R_0)'''
  cst = sigT_/(6*pi_*me_*c_)
  L = np.zeros_like(nup)
  F = np.zeros(len(gbins) - 1)
  first = els[0]
  # lab time at which the first (CD) cell reaches tau_s
  t_s = np.interp(tau_s, first['tau'], first['t'])
  for el in els:
    if el['tinj'] > t_s:
      continue
    if model == 'sim':
      if tau_s > el['tau_i']*el['rcut']:
        continue
      st = sim_state(el, t_s)
      if st is None:
        continue
      A, It, B2, _ = st
      I = cst*It/alpha**2
      B2 = B2/alpha**3
    else:
      ti = el['tau_i']
      r = tau_s/ti
      if r < 1:
        continue
      if model == 'P1' and tau_s > ti*el['rcut']:
        continue
      if model == 'P1_trunc':
        tu = ind['tau_inj']*(tau_s/ind['tau_inj'])**(-ind['q']) if tau_s > ind['tau_inj'] else np.inf
        if ti > tu:
          continue
      ln, lB = ind['ln'], ind['lB']
      if model == 'P1_own':
        if tau_s > ti*el['rcut']:
          continue
        if np.isfinite(el['own_ln']):
          ln, lB = el['own_ln'], el['own_lB']
      s = ln/3 + 2*lB - 1
      A = r**(-ln/3)
      B2i = el['B2i']                                     # fitted injection field (power law)
      tci = 1./(cst*B2i)                                  # t'_c1,i
      tpi = tp0*ti
      I = (1 - r**(-s))/s*tpi/tci/alpha**2
      B2 = B2i*r**(-2*lB)/alpha**3
    gMi = el['gM']*alpha**0.75
    gmn, gmx, tte = bounds(el['gm'], gMi, A, I)
    Lnu, dist = element_Lnu(nup, gmn, gmx, tte, B2, A, el['gm'], gMi)
    L += Lnu
    if dist is not None:
      g, w = dist
      if len(g) == 1:
        F[np.clip(np.searchsorted(gbins, g[0]) - 1, 0, len(F) - 1)] += 1.
      else:
        cdf = np.concatenate([[0.], np.cumsum(0.5*(w[1:] + w[:-1])*np.diff(g))])
        F += np.diff(np.interp(gbins, g, cdf, left=0., right=cdf[-1]))
  dlng = np.diff(np.log(gbins))
  return L, F/dlng


def main():
  env = MyEnv(KEY)
  ind = read_indices('RS')
  els, sh = sim_elements(env)
  first = els[0]
  # t'_0 of the first element = R_0/(c Gamma_0), code time units (s)
  lf0 = derive_Lorentz(float(sh.vx.iloc[0]))
  tp0 = float(sh.x.iloc[0])/lf0
  alphas, logC0 = compute_alpha_sweep(KEY, LOGC)
  nuB0 = e_*np.sqrt(first['B2i'])/(2*pi_*me_*c_)
  num0 = nuB0*first['gm']**2*1.5                          # nu'_m,0 (x_syn ~ 3/2 convention)
  os.makedirs(OUT, exist_ok=True)
  res = {}
  models = ('sim', 'P1', 'P1_own', 'P1_noRF', 'P1_trunc')
  for lc, al in zip(LOGC, alphas):
    nup = num0*al**-1.5*np.geomspace(1e-7, 1e3, NNU)       # nu'_m,0 ~ B' ~ alpha^-3/2
    gbins = first['gm']*np.geomspace(1e-5, 10., 90)
    for ts in TAUS:
      for m in models:
        L, F = shell_snapshot(els, m, ts, al, ind, nup, gbins, sh, tp0)
        res[(lc, ts, m)] = (nup/(num0*al**-1.5), L, gbins, F)
    print('logC', lc, 'done')
  np.savez(os.path.join(OUT, 'comoving_snapshots.npz'),
           **{f'{lc}_{ts}_{m}_{q}': v for (lc, ts, m), vals in res.items()
              for q, v in zip(('nu', 'L', 'g', 'F'), vals)})
  plot(res)
  metrics(res)
  return res


def metrics(res):
  '''peak position and height of nu'L'_nu', and the energy-weighted log ratio, model vs sim'''
  import pandas as pd
  rows = []
  for (lc, ts, m), (x, L, g, F) in res.items():
    if m == 'sim':
      continue
    xs, Ls = res[(lc, ts, 'sim')][:2]
    ys, ym = xs*Ls, x*L
    if ys.max() <= 0 or ym.max() <= 0:
      continue
    ok = (ys > 1e-3*ys.max()) & (ym > 0)
    w = ys[ok]/ys[ok].sum()
    rows.append(dict(logC=lc, tau=ts, model=m,
                     dlog_nupk=np.log10(x[np.argmax(ym)]/xs[np.argmax(ys)]),
                     dlog_pk=np.log10(ym.max()/ys.max()),
                     rms_dex=np.sqrt(np.sum(w*np.log10(ym[ok]/ys[ok])**2)),
                     dlog_Lbol=np.log10(np.trapezoid(L, x)/np.trapezoid(Ls, xs))))
  df = pd.DataFrame(rows)
  df.to_csv(os.path.join(OUT, 'comoving_metrics.csv'), index=False)
  with pd.option_context('display.max_rows', 200, 'display.float_format', '{:.3f}'.format):
    print(df.to_string(index=False))


COL = {'sim': 'k', 'P1': 'tab:red', 'P1_own': 'tab:green', 'P1_noRF': 'tab:blue', 'P1_trunc': 'tab:orange'}
LS = {'sim': '-', 'P1': '--', 'P1_own': (0, (1, 1)), 'P1_noRF': ':', 'P1_trunc': '-.'}


def plot(res):
  for what in ('L', 'F'):
    fig, axs = plt.subplots(len(LOGC), len(TAUS), figsize=(3.2*len(TAUS), 2.8*len(LOGC)),
                            sharex='row', sharey='row')
    for i, lc in enumerate(LOGC):
      for j, ts in enumerate(TAUS):
        ax = axs[i, j]
        nrm = None
        for m in ('sim', 'P1', 'P1_own', 'P1_noRF', 'P1_trunc'):
          x, L, g, F = res[(lc, ts, m)]
          if what == 'L':
            y = x*L
            xx = x
          else:
            y = F
            xx = np.sqrt(g[1:]*g[:-1])
          if nrm is None:
            nrm = np.nanmax(y) if np.nanmax(y) > 0 else 1.
          ok = y > 0
          ax.loglog(xx[ok], y[ok]/nrm, color=COL[m], ls=LS[m], lw=1.2, label=m)
        ax.set_ylim(1e-4, 3)
        if i == 0:
          ax.set_title(rf'$R/R_0={ts}$', fontsize=9)
        if j == 0:
          ax.set_ylabel((r"$\nu' L'_{\nu'}$" if what == 'L' else r'$\mathrm{d}N/\mathrm{d}\ln\gamma$')
                        + f'\n$\\log_{{10}}\\mathcal{{C}}={lc:g}$')
        if i == len(LOGC) - 1:
          ax.set_xlabel(r"$\nu'/\nu'_{\rm m,0}$" if what == 'L' else r'$\gamma_{\rm e}$')
    axs[0, 0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, f'comoving_{what}.png'), dpi=140)
    plt.close(fig)


if __name__ == '__main__':
  main()
