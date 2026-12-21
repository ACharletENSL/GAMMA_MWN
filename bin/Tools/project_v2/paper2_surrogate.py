# -*- coding: utf-8 -*-
'''
Paper II vs Paper I, OBSERVER FRAME (author's items 4 and 5, 2026-12-08): the power-law
SURROGATE run. Every RS cell of the fiducial run keeps its measured injection row (time,
radius, width, rho, Gamma, p: the injection laws are the simulation's own), but its post-shock
history is replaced by Paper I's element laws with the indices of paper2_indices.py:

    R = R_i + beta_i c (t - t_i)   (coasting, g = 0),   rho = rho_i r^-ln,   p = p_i r^-2lB,
    dx = dx_i (rho_i/rho) r^-2     (Lagrangian cell: rho R^2 dx Gamma conserved),  r = R/R_i.

Both the simulation and the surrogate histories then go through the SAME production path
(generate_cell_fromHistory + get_Fnu_cell_evolving: cooling, kernel, equal-arrival-time
integration), so differences come from the hydro alone.

Variants (all RS, fiducial, log C = -3, 0, +2):
  sim         simulation histories, per-cell RF cut (the article's method)
  P1          surrogate histories (median element laws), same per-cell RF cut
  sim_sw_inj  simulation, complete-shell switch: every cell stops at R_RS = tau_inj R_0
  sim_sw_rf   simulation, complete-shell switch: every cell stops at R_rf(CD) = tau_rf R_0
Outputs: time-integrated nuF_nu, instantaneous nuF_nu at a few bar{T}, light curve, eps_rad.

Usage: python3 paper2_surrogate.py [ncell_step]   -> figures/paper1_comparison/surrogate_*.npz/png
'''
import os
import sys
import numpy as np
import pandas as pd
from multiprocessing import Pool

from environment import MyEnv, figdir
from obs_functions import obs_arrays
from phys_functions import derive_Lorentz
from working_cooling import get_Fnu_cell_evolving, get_nuFnu, cell_radiated_energy, cell_injected_energy
from working_cooling_data import (measured_shockfront_states, _load_cell_history,
                                  generate_cell_fromHistory)
from sweep_gammacm import compute_alpha_sweep

KEY = os.environ.get('P2_KEY', 'cooling_g100')   # P2_KEY=cooling_g100_hires for the hires redo
Z = 4
LOGC = (-3., 0., 2.)
VARIANTS = ('sim', 'P1', 'sim_sw_inj', 'sim_sw_rf')
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = figdir('paper1_comparison', KEY)
GRID = dict(normed=True, Tmax=60., NT=360, lognu_min=-6.5, lognu_max=3.5, Nnu=180, Tb_min=1e-4)

_G = {}


def _init():
  env = MyEnv(KEY)
  sh = measured_shockfront_states(KEY, Z, env).sort_values('t').reset_index(drop=True)
  rh = np.load(os.path.join(HERE, '..', '..', '..', 'results', KEY, f'rarefaction_head_{Z}.npz'))
  ind = pd.read_csv(os.path.join(OUT, 'paper1_indices.csv'), index_col=0)['RS']
  _G.update(env=env, sh=sh, rr=dict(zip(rh['cell_i'].astype(int), rh['rrar_over_R0'])),
            ln=float(ind['el_ln_R']), lB=float(ind['el_lB_R']),
            tau_inj=float(ind['tau_inj']), tau_rf=float(ind['tau_rf']),
            x0=float(sh.x.iloc[0]))


def surrogate_history(hist, ln, lB, rmax, n=600):
  h0 = hist.iloc[0]
  r = np.geomspace(1., rmax, n)
  x = h0.x*r
  b = float(h0.vx)
  t = h0.t + (x - h0.x)/b
  rho = h0.rho*r**(-ln)
  out = pd.DataFrame(dict(t=t, i=h0.i, x=x, dx=h0.dx*(h0.rho/rho)*r**-2, rho=rho,
                          vx=b, p=h0.p*r**(-2*lB)))
  for c in ('trac', 'Sd'):
    if c in hist:
      out[c] = h0[c]
  out.attrs = dict(hist.attrs)
  return out


def _cell(args):
  k, alphas = args
  env, sh, rr = _G['env'], _G['sh'], _G['rr']
  hist, attrs, _ = _load_cell_history(KEY, k, 1, env, sh_data=sh)
  if hist is None:
    return None
  nub, T, _ = obs_arrays(KEY, **GRID)
  tau_i = float(hist.x.iloc[0])/_G['x0']
  rc = rr.get(k, np.nan)
  res = {}
  for lc, al in zip(LOGC, alphas):
    for v in VARIANTS:
      if v == 'P1':
        h = surrogate_history(hist, _G['ln'], _G['lB'], rc*1.0001)
        ratio = rc
      else:
        h = hist
        ratio = {'sim': rc, 'sim_sw_inj': _G['tau_inj']/tau_i, 'sim_sw_rf': _G['tau_rf']/tau_i}[v]
      if ratio <= 1.0005:
        ratio = 1.0005
      cell, cenv = generate_cell_fromHistory(h, attrs, env, alpha=al, Tmax=GRID['Tmax'],
                                             rar_ratio=ratio)
      if cell is False:
        continue
      nuobs = nub*cenv.nu0
      Tobs = cenv.Ts + (T - 1)*cenv.T0
      nF = get_nuFnu(get_Fnu_cell_evolving, nuobs, Tobs, cell, cenv)
      res[(lc, v)] = (nF, cell_radiated_energy(cell, cenv), cell_injected_energy(cell, cenv))
  return res


def main(step=1, nproc=7):
  _init()
  ks = [int(k) for k in _G['sh'].i.to_numpy()][::step]
  alphas, _ = compute_alpha_sweep(KEY, LOGC)
  nub, T, _ = obs_arrays(KEY, **GRID)
  acc = {(lc, v): [np.zeros((len(T), len(nub))), 0., 0.] for lc in LOGC for v in VARIANTS}
  with Pool(nproc, initializer=_init) as pool:
    for n, r in enumerate(pool.imap_unordered(_cell, [(k, alphas) for k in ks], chunksize=4)):
      if r is None:
        continue
      for key, (nF, Er, Ei) in r.items():
        acc[key][0] += nF
        acc[key][1] += Er
        acc[key][2] += Ei
      if n % 50 == 0:
        print('cells done', n, flush=True)
  os.makedirs(OUT, exist_ok=True)
  np.savez(os.path.join(OUT, f'surrogate_step{step}.npz'), nub=nub, T=T,
           **{f'{lc}_{v}_nF': a[0] for (lc, v), a in acc.items()},
           **{f'{lc}_{v}_E': np.array([a[1], a[2]]) for (lc, v), a in acc.items()})
  for (lc, v), a in acc.items():
    print(f'logC {lc:+.0f} {v:11s} eps_rad = {a[1]/a[2]:.4f}')
  return acc


if __name__ == '__main__':
  main(step=int(sys.argv[1]) if len(sys.argv) > 1 else 1)
