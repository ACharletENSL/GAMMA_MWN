# -*- coding: utf-8 -*-
'''
Paper II Fig. bk_evol with Paper I's prediction for nu_m (author's plan, 2026-12-08), fiducial.
zeta < 0 (paper2_indices): the OLDEST element holds the highest gamma_m and sets the injection
break, so nu'_m ~ (t'/t'_0)^-(lB + 2 ln/3) (Paper I Sect. 4.3), with the youngest element
(during the injection) ~ (t'/t'_0)^-(kB + 2 km) for comparison. Along the line of sight of the
CD cell, t'/t'_0 = R/R_0 = 1 + k_los bar{T}, k_los measured (1.35, paper2 notes).
Usage: PYTHONPATH=. python3 paper2_bk_overlay.py -> figures/paper1_comparison/bk_overlay.png + csv
'''
import os
import numpy as np
import pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
import sweep_gammacm as swp
from environment import figdir

KEY, Z, METHOD = os.environ.get('P2_KEY', 'cooling_g100'), 4, 'data_rarcut'
OUT = figdir('paper1_comparison', KEY)
K_LOS = 1.35


def main():
  ind = pd.read_csv(os.path.join(OUT, 'paper1_indices.csv'), index_col=0)['RS']
  i_old = float(ind['el_lB']) + 2*float(ind['el_ln'])/3
  i_young = float(ind['kB']) + 2*float(ind['km'])
  d = swp.method_outdir(METHOD, KEY, Z)
  res = sorted(swp.load_sweep(d), key=lambda q: q['log10ratio'])
  barT_f = swp.exit_onset_barT(KEY, z=Z)
  barT_off = swp.rarefaction_off_barT(KEY, z=Z)
  tracks = swp.route_break_tracks(res, KEY, METHOD, Z, barT_off=barT_off, barT_f=barT_f)
  fig, ax = plt.subplots(figsize=(6, 4.5))
  rows = []
  cols = plt.cm.viridis(np.linspace(0, 1, len(res)))
  for r, tr, c in zip(res, tracks, cols):
    v = tr.get('valid_m', tr['valid']) & swp.above_floor(tr, tr['nu_m'])
    if v.sum() < 5:
      continue
    Tb, nm = tr['barT'][v], tr['nu_m'][v]/swp.NU_RX
    ax.loglog(Tb/barT_f, nm, color=c, lw=1)
    lT, ln_ = np.log(Tb), np.log(nm)
    sl = np.gradient(ln_, lT)
    for x in (0.5, 0.8, 1.0):
      T = x*barT_f
      if Tb.min() < T < Tb.max():
        rows.append(dict(logC=r['log10ratio'], barT_over_f=x, slope_meas=np.interp(np.log(T), lT, sl),
                         slope_old=-i_old*K_LOS*T/(1 + K_LOS*T), slope_young=-i_young*K_LOS*T/(1 + K_LOS*T)))
  T = np.geomspace(1e-2, barT_off[1] if barT_off else 2, 100)
  for idx, ls, lab in ((i_old, '-', 'old'), (i_young, ':', 'young')):
    ax.loglog(T/barT_f, (1 + K_LOS*T)**(-idx), 'k', ls=ls, lw=1.6, label=lab)
  ax.axvline(1., color='gray', ls=':')
  ax.set_xlabel(r'$\bar{T}/\bar{T}_f$'); ax.set_ylabel(r'$\nu_{\rm m}/\nu_{\rm m,0}$')
  ax.legend()
  os.makedirs(OUT, exist_ok=True)
  fig.tight_layout(); fig.savefig(os.path.join(OUT, 'bk_overlay.png'), dpi=150)
  df = pd.DataFrame(rows)
  df.to_csv(os.path.join(OUT, 'bk_overlay_slopes.csv'), index=False)
  print('index old', i_old, 'young', i_young, 'barT_f', barT_f)
  print(df.groupby('barT_over_f')[['slope_meas', 'slope_old', 'slope_young']].describe().T.to_string())


if __name__ == '__main__':
  main()
