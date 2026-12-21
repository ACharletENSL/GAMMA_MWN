# -*- coding: utf-8 -*-
'''
Paper II, Sect. 3.1: the shocked shells of the simulation read as Paper I shells.

Measures, on the injection states the emission starts from (measured events + fitted states,
working_cooling_data.measured_shockfront_states) and on the post-shock cell histories:
  injection laws (Paper I Eq. inj_plaws), X_i = X_0 tau_i^(+-kappa):
     Ndot(t'_i) ~ tau_i^kN, gamma_m,i ~ tau_i^-km, n'_i ~ tau_i^-kn, B'_i ~ tau_i^-kB
  element laws (Paper I Eq. plaws), between injection and the rarefaction-wave head:
     n' ~ (t'/t'_i)^-ln, B' ~ (t'/t'_i)^-lB, Gamma ~ R^-g
  derived: s, eta, zeta, p_FC, b_FC, b_SC, tau_inj, and the RF truncation tau_u(tau).
Clock: Paper I's t' is the age of a coasting element, t'/t'_i = (R/R_i)^(1+g) (Paper I App. E.1).
Indices are given per ln R (suffix _R) and per ln t' (divided by 1+g). tau = R/R_0 throughout.

Predicted vs measured:
  <gamma_m>/gamma_m,0 = int tau^(kN-km) / int tau^kN over [1, tau_inj]       (Eq. gmam_ave)
  <A B'^2>_0/B0'^2   = int_1^2 tau^(-ln/3-2lB) dtau  (first element, one doubling, Eq. Idyn0)

Usage: python3 paper2_indices.py [key]   -> CSV in the Paper II notes folder (+ printout).
Default key: cooling_g100 (fiducial; author 2026-12-08: build on fiducial, redo on hires later).
'''
import os
import sys
import numpy as np
import pandas as pd

from environment import MyEnv
from IO import get_variable
from phys_functions import derive_Lorentz
from working_cooling_data import measured_shockfront_states, _load_cell_history
from environment import figdir
from field_average import first_element_cooling, shell_mean_gma_m

# outputs per run (2026-12-14, hires redo): figures/<run>/paper1_comparison/, read back by
# paper2_comoving / paper2_surrogate / paper2_bk_overlay. The fiducial CSV of the 12-08 round
# is also archived in notes/v3_build/paper1_restructure_2026-12-08/.
KEY = sys.argv[1] if len(sys.argv) > 1 else os.environ.get('P2_KEY', 'cooling_g100')
P = 2.5


def slope(x, y):
  '''least-squares slope of ln y against ln x, and the local slopes (5th-95th pct)'''
  lx, ly = np.log(x), np.log(y)
  a, c = np.polyfit(lx, ly, 1)
  res = ly - (a*lx + c)
  # local slopes on a smoothed curve (running mean over ~5% of points)
  n = max(5, len(lx)//20)
  ker = np.ones(n)/n
  sx, sy = np.convolve(lx, ker, 'valid'), np.convolve(ly, ker, 'valid')
  loc = np.gradient(sy, sx)
  return a, np.abs(res).max()/np.log(10), np.percentile(loc, 5), np.percentile(loc, 95)


def injection_laws(sh, env):
  sh = sh.sort_values('t').reset_index(drop=True)
  R = sh.x.to_numpy(float)
  tau = R/R[0]
  lf = derive_Lorentz(sh.vx.to_numpy(float))
  gm = np.asarray(get_variable(sh, 'gma_m', env), float)
  n = sh.rho.to_numpy(float)
  B2 = np.asarray(get_variable(sh, 'B2', env), float)
  Ne = n*R**2*sh.dx.to_numpy(float)*lf                     # conserved electron number per cell
  # injection rate per unit t' ~ Ne / dt'_i, dt'_i ~ d(R^(1+g)); take g from Gamma at injection
  g_inj = -slope(tau, lf)[0]
  tp = tau**(1 + g_inj)
  dtp = np.gradient(tp)
  Ndot = Ne/dtp
  m = (tau > 1.0 + 1e-3)                                    # drop the first cell (overshoot, l. 208)
  out = {}
  # kN from the cumulative electron number, N(<tau) ~ tau^(1+kN) - 1 (Eq. Ne_tot): smooth, unlike Ndot
  from scipy.optimize import brentq
  Ncum = np.cumsum(Ne)/Ne.sum()
  def resid(k):
    mod = (tp**(1 + k) - 1)/(tp[-1]**(1 + k) - 1)
    return np.sum((mod - Ncum)*(tp**(1 + k)*np.log(tp)))
  try:
    kN_cum = brentq(resid, -0.95, 3.)
  except ValueError:
    kN_cum = np.nan
  out['kN_cum'] = kN_cum
  mod = (tp**(1 + kN_cum) - 1)/(tp[-1]**(1 + kN_cum) - 1)
  out['kN_cum_maxdev'] = np.abs(mod - Ncum).max()
  for name, arr, sign in (('kN', Ndot, +1), ('km', gm, -1), ('kn', n, -1), ('kB', np.sqrt(B2), -1)):
    a, dev, lo, hi = slope(tau[m], arr[m])
    out[name + '_R'] = sign*a
    out[name + '_R_lo'], out[name + '_R_hi'] = sorted((sign*lo, sign*hi))
    out[name + '_R_maxdev_dex'] = dev
    out[name] = sign*a/(1 + g_inj)
  out['g_inj'] = g_inj
  out['tau_inj'] = tau[-1]
  out['gm_last_over_first'] = gm[-1]/gm[0]
  out['gm_last_over_second'] = gm[-1]/gm[1]
  out['gm_first_over_gm0'] = gm[0]/env.gma_m if hasattr(env, 'gma_m') else np.nan
  out['Ne_spread'] = Ne.max()/Ne.min()
  w = Ne
  out['gm_mean_over_first_meas'] = np.average(gm, weights=w)/gm[0]
  out['gm_mean_over_gm0_meas'] = np.average(gm, weights=w)/env.gma_m
  return out, dict(tau=tau, gm=gm, n=n, B2=B2, Ndot=Ndot, lf=lf, R=R, i=sh.i.to_numpy())


def element_laws(key, z, env, sh, fracs=(0.1, 0.25, 0.5, 0.75, 0.9)):
  '''lambda_n, lambda_B, g of cells between injection and the RF head (rarefaction_head map)'''
  rh = np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..', 'results',
                            key, f'rarefaction_head_{z}.npz'))
  rr = dict(zip(rh['cell_i'].astype(int), rh['rrar_over_R0']))      # R_rf / R_inj per cell
  shs = sh.sort_values('t').reset_index(drop=True)
  rows = []
  for f in fracs:
    j = int(f*(len(shs) - 1))
    k = int(shs.i.iloc[j])
    hist, _, _ = _load_cell_history(key, k, 1, env, sh_data=sh)
    if hist is None:
      continue
    R = hist.x.to_numpy(float)
    Rinj = R[0]
    Rcut = rr.get(k, np.nan)*Rinj
    m = (R > Rinj*1.02) & (R < Rinj + 0.9*(Rcut - Rinj))
    if m.sum() < 10 or Rcut/Rinj < 1.2:
      continue
    x = R[m]/Rinj
    lf = derive_Lorentz(hist.vx.to_numpy(float))[m]
    g = -slope(x, lf)[0]
    lnR = -slope(x, hist.rho.to_numpy(float)[m])[0]
    pR = -slope(x, hist.p.to_numpy(float)[m])[0]
    B2 = np.asarray(get_variable(hist, 'B2', env), float)[m]
    lBR = -0.5*slope(x, B2)[0]
    rows.append(dict(z=z, frac=f, cell=k, tau_i=Rinj/shs.x.iloc[0], Rcut_over_Rinj=Rcut/Rinj,
                     g=g, ln_R=lnR, p_R=pR, lB_R=lBR, ln=lnR/(1 + g), lB=lBR/(1 + g),
                     gamma_hat_implied=pR/lnR))
  # first element, from injection to radius doubling (the window of Eq. Idyn0)
  k = int(shs.i.iloc[0])
  hist, _, _ = _load_cell_history(key, k, 1, env, sh_data=sh)
  R = hist.x.to_numpy(float); x = R/R[0]
  m = x <= 2.
  B2 = np.asarray(get_variable(hist, 'B2', env), float)
  lf = derive_Lorentz(hist.vx.to_numpy(float))
  i2 = np.searchsorted(x, 2.)
  rows.append(dict(z=z, frac=0., cell=k, tau_i=1., Rcut_over_Rinj=rr.get(k, np.nan),
                   g=-np.log(lf[i2]/lf[0])/np.log(x[i2]),
                   ln_R=-np.log(hist.rho.iloc[i2]/hist.rho.iloc[0])/np.log(x[i2]),
                   p_R=-np.log(hist.p.iloc[i2]/hist.p.iloc[0])/np.log(x[i2]),
                   lB_R=-0.5*np.log(B2[i2]/B2[0])/np.log(x[i2]), ln=np.nan, lB=np.nan,
                   gamma_hat_implied=np.nan))
  r = rows[-1]; r['ln'] = r['ln_R']/(1 + r['g']); r['lB'] = r['lB_R']/(1 + r['g'])
  r['gamma_hat_implied'] = r['p_R']/r['ln_R']
  return pd.DataFrame(rows)


def rf_truncation(key, z, sh):
  '''tau_u(tau): injection time of the youngest element not yet reached by the RF head.
  Per cell: cut at tau_cut(tau_i) = tau_i * R_rf/R_inj. tau_u is its inverse (monotone).'''
  rh = np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..', 'results',
                            key, f'rarefaction_head_{z}.npz'))
  rr = dict(zip(rh['cell_i'].astype(int), rh['rrar_over_R0']))
  shs = sh.sort_values('t').reset_index(drop=True)
  tau_i = shs.x.to_numpy(float)/shs.x.iloc[0]
  tau_cut = np.array([ti*rr.get(int(k), np.nan) for ti, k in zip(tau_i, shs.i)])
  ok = np.isfinite(tau_cut)
  tau_i, tau_cut = tau_i[ok], tau_cut[ok]
  # tau_u(tau) on tau in [tau_inj, tau_rf]: fit ln(tau_u) against ln(tau) as a power law
  tinj, trf = tau_i[-1], tau_cut[0]
  # power law through the two ends: tau_u = tau_inj (tau/tau_inj)^-q, q = ln tau_inj / ln(tau_rf/tau_inj)
  q_ends = np.log(tinj)/np.log(trf/tinj)
  m = (tau_i > 1.001) & (tau_i < tinj*0.999)
  q_fit = -np.polyfit(np.log(tau_cut[m]/tinj), np.log(tau_i[m]/tinj), 1)[0]
  # max deviation of the end-to-end power law
  pred = tinj*(tau_cut[m]/tinj)**(-q_ends)
  dev = np.abs(np.log10(pred/tau_i[m])).max()
  return dict(tau_rf=trf, tau_inj_rf=tinj, q_ends=q_ends, q_fit=q_fit, q_ends_maxdev_dex=dev), \
      dict(tau_i=tau_i, tau_cut=tau_cut)


def derived(d, el):
  ln, lB = el['ln'], el['lB']
  kN, km, kB = d['kN'], d['km'], d['kB']
  s = ln/3 + 2*lB - 1
  eta = ln/3 + 2*kB - 1
  zeta = ln/3 - km
  pFC = 1 - 3*(1 + kN)/(ln + 6*kB - 3)
  bFC = 3*(1 + kN - (kB - lB))/(2*ln + 9*kB + 3*lB - 6)
  bSC = 3*(1 + kN - (kB - lB))/(2*(ln - 3*km) - 3*(kB - lB))
  ti = d['tau_inj']
  # predicted <gamma_m> (number weighted) and <A B'^2> over one doubling
  x = np.linspace(1, ti, 4001)
  gm_pred = np.trapezoid(x**(kN - km), x)/np.trapezoid(x**kN, x)
  y = np.linspace(1, 2, 4001)
  AB_pred = np.trapezoid(y**(-ln/3 - 2*lB), y)
  Idyn_over_gbar = (1 - 2**-s)/s                     # Paper I Sect. 2.1, t'_dyn = t'_i
  return dict(s=s, eta=eta, zeta=zeta, p_FC=pFC, b_FC=bFC, b_SC=bSC,
              nu_c_spread=ti**(2*eta - (kB - lB)), nu_m_spread=ti**(2*zeta - (kB - lB)),
              gm_mean_pred=gm_pred, AB2_pred=AB_pred, Idyn_inv_over_gbar_pred=1/Idyn_over_gbar,
              nu_m_inj_index=-kB - 2*km, nu_c_inj_index=3*kB - 2,
              regime_switch_index=2*kB + km - 1)


def main(key=KEY):
  env = MyEnv(key)
  rows, prof = [], {}
  for z, name in ((4, 'RS'), (1, 'FS')):
    sh = measured_shockfront_states(key, z, env)
    inj, prof[name] = injection_laws(sh, env)
    el = element_laws(key, z, env, sh)
    rf, prof[name + '_rf'] = rf_truncation(key, z, sh)
    elm = el.loc[el.frac > 0, ['g', 'ln_R', 'lB_R', 'ln', 'lB', 'gamma_hat_implied']].median()
    el1 = el.loc[el.frac == 0].iloc[0]
    d = dict(run=key, shell=name)
    d.update(inj)
    d.update({'el_' + k: v for k, v in elm.items()})
    d.update(rf)
    inj_c = dict(inj); inj_c['kN'] = inj['kN_cum']
    d.update(derived(inj_c, dict(ln=elm['ln'], lB=elm['lB'])))
    d['el1_ln'], d['el1_lB'], d['el1_g'] = el1['ln'], el1['lB'], el1['g']
    d['AB2_pred_first'] = derived(inj_c, dict(ln=el1['ln'], lB=el1['lB']))['AB2_pred']
    try:
      fe = first_element_cooling(key, z, env)
      d['AB2_meas'] = fe['meanAB_over_own_B2']
      d['tdyn_over_t0'] = fe['tdyn_over_t0']
    except Exception as e:                            # noqa: BLE001
      print('first_element_cooling failed:', e)
    d['gm_mean_meas_fieldavg'] = shell_mean_gma_m(key, z, env)['gma_m_avg']/env.gma_m
    rows.append(d)
    print(f'--- {name}: element laws per cell'); print(el.to_string(index=False))
  df = pd.DataFrame(rows)
  outdir = figdir('paper1_comparison', key)
  os.makedirs(outdir, exist_ok=True)
  out = os.path.join(outdir, 'paper1_indices.csv')
  df.T.to_csv(out, header=[r for r in df.shell])
  with pd.option_context('display.max_rows', 200, 'display.float_format', '{:.4g}'.format):
    print(df.set_index('shell').T)
  print('->', out)
  np.savez(os.path.join(outdir, 'paper1_indices_profiles.npz'),
           **{f'{k}_{q}': v for k, dd in prof.items() for q, v in dd.items()})
  return df, prof


if __name__ == '__main__':
  main()
