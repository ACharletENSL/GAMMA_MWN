# -*- coding: utf-8 -*-
'''
Paper II on the HIRES run (cooling_g100_hires), 2026-12-14: every figure and number that the
article still takes from the 500-cell fiducial. Run on the cluster through hpc/paper2_hires.sh,
one STAGE per job:

  cache     no cell is read (or a handful): dense-sweep figures and numbers, break figures,
            Paper I indices and the bk overlay, hires event radii and times
              - the 9 decade points copied into the _dense caches (41 points per shell)
              - Fig. tint_slope   paper2_dense.plot_fig5(rs_only=True) + its CSV (Band alpha of
                                  RS = band_cut and RS+FS = band_full, eps_rad of each shell)
              - Fig. RS+FS        sweep_shells.plot_shell_effects on the dense pairs, the Band
                                  alphas of the CSV top right, ylim (1e-3, 15) as in the article
              - Figs. spectrum_evolution, bk_evol   replot_breaks.replot_side('data_rarcut', 4)
              - checks_rs_tot.csv, checks_fs.csv   (notes/scripts/results_restructure_checks.py)
              - phi_eps_rad.csv   phi = E_pk/E_m,0 (time-integrated RS) and eps_rad per log C
              - paper1_indices.csv, bk_overlay.png  (paper2_indices, paper2_bk_overlay)
              - events.json       crossing radii/times, RF radii at the CD, phase-snapshot times
  rs_cells  every RS cell, staged (STAGE_SHELL=4): paper2_comoving, paper2_surrogate (every
            SURR_STEP-th cell), late-energy and relic-tail checks of the 12-08 round
  dumps     whole-domain dumps, no cell staging: Fig. snapshots (hydro_phases), Fig. cells_hydro
            (prerar_model.plot_article), density-smoothing roughness check

Outputs: figures/hires/paper2_hires/ (this module), figures/hires/paper2_dense/ (Figs.
tint_slope, RS+FS), figures/hires/gammacm_sweep_data_rarcut_fc3/ (Figs. spectrum_evolution,
bk_evol), figures/hires/paper1_comparison/ (Paper I comparison), figures/hires/hydro_phases/,
figures/hires/prerar_model/.
'''
import os
import sys
import glob
import json
import shutil
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')

KEY = 'cooling_g100_hires'
os.environ['P2_KEY'] = KEY            # read at import by paper2_comoving/surrogate/bk_overlay
os.environ['REPLOT_KEY'] = KEY        # read at import by replot_breaks

from environment import figdir, GAMMA_dir, MyEnv     # noqa: E402

OUT = figdir('paper2_hires', KEY)
NPROC = int(os.environ.get('GAMMACM_NPROC', os.cpu_count() or 1))
SURR_STEP = int(os.environ.get('SURR_STEP', 10))     # 1000 of the 10 000 RS cells
HIRES_DET_SCALE = 30                                   # rarefaction detector window x30 for cells_hydro (see stage_dumps)
KEEP = ('cls', 'x_pk', 'nu_lo_fit', 'nu_hi_fit', 'C_over_pk', 'C_over_fit', 'pk_over_hi_fit',
        'a_lo', 'lo_conv', 'a_mid', 'C_shell')


def _say(*a):
  print('[paper2_hires]', *a, flush=True)


# ---------------------------------------------------------------------------------------
# stage: cache
# ---------------------------------------------------------------------------------------
def fill_dense():
  '''The decade points into the _dense caches, as the fiducial's (paper2_dense docstring).'''
  import sweep_gammacm as swp
  for z in (4, 1):
    src = os.path.join(swp.method_outdir('data_rarcut', KEY, z), 'cache')
    dst = os.path.join(swp.method_outdir('data_rarcut', KEY, z).rstrip('/') + '_dense', 'cache')
    n = 0
    for f in glob.glob(os.path.join(src, 'point_logr=*.npz')):
      g = os.path.join(dst, os.path.basename(f))
      if not os.path.exists(g):
        shutil.copy2(f, g)
        n += 1
    _say(f'z={z}: {n} decade points copied, {len(glob.glob(os.path.join(dst, "*.npz")))} in {dst}')


def dense_figures():
  import paper2_dense as pd2
  import sweep_shells as ssh
  pairs, eps = pd2.shell_pairs(KEY)
  f5, tab = pd2.plot_fig5(pairs, eps, key=KEY, rs_only=True)
  # Fig. RS+FS: the raw shell pairs of the dense folders (same patch as shell_pairs)
  od = ssh.method_outdir
  ssh.method_outdir = lambda m, k=None, z=4: od(m, k, z).rstrip('/') + pd2.SUFFIX
  try:
    P = list(ssh.load_shell_pairs(KEY, pd2.METHOD))
  finally:
    ssh.method_outdir = od
  t = tab.assign(lr=tab.logr.round(6)).set_index('lr')
  alphas = {lr: (float(t.loc[lr, 'band_cut']), float(t.loc[lr, 'band_full']))
            for lr, _ in ssh.EFFECT_PANELS if lr in t.index}
  _say('RS+FS Band alphas', alphas)
  ssh.plot_shell_effects(P, outdir=figdir(pd2.OUTDIR_NAME, KEY), ylim=(1e-3, 15.), alphas=alphas)
  return tab


def break_figures():
  import replot_breaks as rb
  assert rb.KEY == KEY, rb.KEY
  rb.replot_side('data_rarcut', 4, nproc=NPROC)


def _rows(ss, r, z, tag):
  return [dict(shell=tag, kind=m['kind'], logr=m['logr'], **{k: m.get(k, np.nan) for k in KEEP})
          for m in ss.measure_point(r, z)]


def checks():
  '''notes/scripts/results_restructure_checks.py on the hires dense sweep.'''
  import sweep_gammacm as swp
  import spectrum_shape as ss
  import paper2_dense as pd2
  res_rs = {round(r['log10ratio'], 6): r for r in swp.load_sweep(pd2.dense_dir(4, KEY))}
  pairs, _ = pd2.shell_pairs(KEY)
  rows = []
  for rs, tot in pairs:
    full = res_rs[round(rs['log10ratio'], 6)]
    assert np.allclose(full['nuFnu'], rs['nuFnu'])
    rows += _rows(ss, full, 4, 'RS')
    rows += _rows(ss, dict(full, nuFnu=tot['nuFnu']), 4, 'RS+FS')
  t = pd.DataFrame(rows)
  t.to_csv(os.path.join(OUT, 'checks_rs_tot.csv'), index=False, float_format='%.5g')
  rows = []
  for r in sorted(swp.load_sweep(pd2.dense_dir(1, KEY)), key=lambda r: r['log10ratio']):
    rows += _rows(ss, r, 1, 'FS')
  pd.DataFrame(rows).to_csv(os.path.join(OUT, 'checks_fs.csv'), index=False, float_format='%.5g')
  # phi and eps_rad per log C, as notes/scripts/microphys_2026-12-10.py builds them
  flu = t[(t.shell == 'RS') & (t.kind == 'fluence')].assign(logr=lambda d: d.logr.round(3))
  er = pd.DataFrame([dict(logr=round(r['log10ratio'], 3), eps_rad=r['E_rad']/r['E_inj'])
                     for r in res_rs.values()])
  tab = pd.merge(er, flu[['logr', 'x_pk']], on='logr').sort_values('logr')
  tab.rename(columns={'logr': 'logC', 'x_pk': 'phi'}).to_csv(
      os.path.join(OUT, 'phi_eps_rad.csv'), index=False, float_format='%.5g')
  _say('checks written')


def paper1_indices():
  import paper2_indices as p2i
  p2i.main(KEY)
  import paper2_bk_overlay as bko
  assert bko.KEY == KEY
  bko.main()


def events():
  '''Crossing and RF radii/times of the hires run, and the phase-snapshot times of
  hydro_phases.PHASE_SNAPS_RF moved to the hires events (code units: light-seconds, s).'''
  from working_cooling_data import measured_shockfront_states
  import hydro_phases as hp
  env = MyEnv(KEY)
  ev = {}
  for z, nm in ((4, 'RS'), (1, 'FS')):
    sh = measured_shockfront_states(KEY, z, env).sort_values('t').reset_index(drop=True)
    R0 = float(sh.x.iloc[0])
    rh = np.load(os.path.join(GAMMA_dir, 'results', KEY, f'rarefaction_head_{z}.npz'))
    rr = dict(zip(rh['cell_i'].astype(int), rh['rrar_over_R0']))
    first = sh.iloc[0]                            # the CD cell, shocked first
    r_cd = float(rr[int(first.i)])
    t_cd = float(first.t + (r_cd*R0 - first.x)/first.vx)
    finite = np.isfinite(rh['rrar_over_R0'])
    ev[nm] = dict(R0=R0, t_cross=float(sh.t.iloc[-1]), R_cross_R0=float(sh.x.iloc[-1]/R0),
                  cd_cell=int(first.i), R_rf_cd_R0=r_cd, t_rf_cd=t_cd,
                  rrar_min=float(rh['rrar_over_R0'][finite].min()),
                  n_rrar_inf=int((~finite).sum()), n_cells=int(len(sh)))
  fid = dict(hp.PHASE_SNAPS_RF)
  snaps = [(0., fid[0.]), (2.0e4, fid[2.0e4])]
  t_rs, t_fs = ev['RS']['t_cross'], ev['FS']['t_cross']
  t_mid = 4.2e4 if t_rs < 4.2e4 < t_fs else round(0.5*(t_rs + t_fs), -3)
  snaps.append((t_mid, fid[4.2e4]))
  t_both = 5.0e4 if t_fs < 5.0e4 < min(ev['RS']['t_rf_cd'], ev['FS']['t_rf_cd']) \
      else round(t_fs + 0.3*(min(ev['RS']['t_rf_cd'], ev['FS']['t_rf_cd']) - t_fs), -3)
  snaps.append((t_both, fid[5.0e4]))
  # the two arrivals at the CD, rounded UP to 1e3 s so the head has arrived in the dump
  for nm, tag in sorted((('FS', fid[6.2e4]), ('RS', fid[7.6e4])), key=lambda q: ev[q[0]]['t_rf_cd']):
    snaps.append((float(np.ceil(ev[nm]['t_rf_cd']/1e3)*1e3), tag))
  ev['phase_snaps_rf'] = snaps
  with open(os.path.join(OUT, 'events.json'), 'w') as fh:
    json.dump(ev, fh, indent=1)
  _say(json.dumps(ev, indent=1))
  return ev


def stage_cache():
  steps = (fill_dense, dense_figures, checks, break_figures, paper1_indices, events)
  only = os.environ.get('P2H_ONLY')
  for f in steps:
    if only and f.__name__ not in only.split(','):
      continue
    _say('---', f.__name__)
    f()


# ---------------------------------------------------------------------------------------
# stage: rs_cells
# ---------------------------------------------------------------------------------------
def late_energy_and_relic(ev):
  '''notes/scripts/rf_late_energy_check.py and relic_tail_check.py with the hires radii
  (tau up to tau_rf of the RS CD cell; "late" after the S1 head reaches the CD).'''
  import paper2_comoving as pc
  from phys_functions import derive_Lorentz
  from sweep_gammacm import compute_alpha_sweep
  env = MyEnv(pc.KEY)
  ind = pc.read_indices('RS')
  els, sh = pc.sim_elements(env)
  first = els[0]
  lf0 = derive_Lorentz(float(sh.vx.iloc[0]))
  tp0 = float(sh.x.iloc[0])/lf0
  nuB0 = pc.e_*np.sqrt(first['B2i'])/(2*pc.pi_*pc.me_*pc.c_)
  num0 = nuB0*first['gm']**2*1.5
  tau_rf, tau_s1 = ev['RS']['R_rf_cd_R0'], ev['FS']['R_rf_cd_R0']
  lines = [f'tau_rf (RS CD) = {tau_rf:.3f}, S1 head at the CD = {tau_s1:.3f}']
  alphas, _ = compute_alpha_sweep(pc.KEY, pc.LOGC)
  taus = np.concatenate([np.linspace(1.01, tau_s1 - 0.11, 30), np.linspace(tau_s1 - 0.06, tau_rf, 14)])
  for lc, al in zip(pc.LOGC, alphas):
    nup = num0*al**-1.5*np.geomspace(1e-9, 1e4, 160)
    gb = first['gm']*np.geomspace(1e-5, 10., 20)
    E = {}
    for m in ('sim', 'P1'):
      Lb = np.array([np.trapezoid(pc.shell_snapshot(els, m, ts, al, ind, nup, gb, sh, tp0)[0], nup)
                     for ts in taus])
      late = taus >= tau_s1
      E[m] = (np.trapezoid(Lb, taus), np.trapezoid(Lb[late], taus[late]))
    lines.append(f'logC {lc:+.0f}: E_P1/E_sim = {E["P1"][0]/E["sim"][0]:.3f}; fraction after '
                 f'tau = {tau_s1:.2f}: sim {E["sim"][1]/E["sim"][0]:.4f}, P1 {E["P1"][1]/E["P1"][0]:.4f}')
    _say(lines[-1])
  lines.append('relic tail: local index of the comoving nuL_nu, sim vs P1_noRF')
  for lc in (-2., -1.5):
    al = compute_alpha_sweep(pc.KEY, [lc])[0][0]
    nup = num0*al**-1.5*np.geomspace(1e-10, 1e2, 300)
    gb = first['gm']*np.geomspace(1e-5, 10., 30)
    for ts in (2.0, 2.5, 3.0, round(tau_s1, 2)):
      for m in ('sim', 'P1_noRF'):
        L, _ = pc.shell_snapshot(els, m, ts, al, ind, nup, gb, sh, tp0)
        y = nup*L
        ok = y > 1e-7*y.max()
        lx = np.log10(nup[ok]/(num0*al**-1.5))
        a = np.gradient(np.log10(y[ok]), lx)
        grid = np.arange(np.ceil(lx.min()), np.floor(lx.max()) + 1, 0.5)
        lines.append(f'{lc} {ts} {m.ljust(8)} ' + ' '.join('%+.1f:%.2f' % (g, np.interp(g, lx, a))
                                                          for g in grid))
  with open(os.path.join(OUT, 'late_energy_relic_tail.txt'), 'w') as fh:
    fh.write('\n'.join(lines) + '\n')


def stage_rs_cells():
  with open(os.path.join(OUT, 'events.json')) as fh:
    ev = json.load(fh)
  only = os.environ.get('P2H_ONLY', 'comoving,surrogate,late')
  if 'comoving' in only:
    _say('--- paper2_comoving')
    import paper2_comoving as pc
    assert pc.KEY == KEY
    pc.main()
  if 'surrogate' in only:
    _say(f'--- paper2_surrogate, every {SURR_STEP}th cell')
    import paper2_surrogate as ps
    assert ps.KEY == KEY
    ps.main(step=SURR_STEP, nproc=NPROC)
  if 'late' in only:
    _say('--- late energy and relic tail')
    late_energy_and_relic(ev)


# ---------------------------------------------------------------------------------------
# stage: dumps
# ---------------------------------------------------------------------------------------
def snap_cache():
  '''results/<key>/snap_times.npz from run_data_4.csv (one row per dump), so prerar_model.
  _snap_index does not open all 153 224 dumps to read their times. Dumps missing from
  run_data are read directly.'''
  import re
  rdir = os.path.join(GAMMA_dir, 'results', KEY)
  its = np.array(sorted(int(re.findall(r'phys(\d+)\.out', f)[0])
                        for f in glob.glob(os.path.join(rdir, 'phys*.out'))))
  rd = pd.read_csv(os.path.join(rdir, 'run_data_4.csv'), usecols=['it', 't'])
  tmap = dict(zip(rd.it.astype(int), rd.t))
  ts = np.empty(len(its))
  miss = 0
  for n, it in enumerate(its):
    if it in tmap:
      ts[n] = tmap[it]
    else:
      miss += 1
      with open(os.path.join(rdir, f'phys{it:010d}.out')) as fh:
        fh.readline()
        ts[n] = float(fh.readline().split()[0])
  # spot check against the headers
  for it in its[:: max(1, len(its)//5)]:
    with open(os.path.join(rdir, f'phys{it:010d}.out')) as fh:
      fh.readline()
      t_h = float(fh.readline().split()[0])
    assert np.isclose(t_h, ts[np.searchsorted(its, it)], rtol=1e-9), (it, t_h)
  np.savez(os.path.join(rdir, 'snap_times.npz'), its=its, ts=ts)
  _say(f'snap_times.npz: {len(its)} dumps, {miss} read from their headers')
  return its, ts


def roughness(its, ts, tmax=1.0e5, stride=50):
  '''Density smoothing must not fire before the RF reaches the CD (v1_build plan, last
  section): median |d ln rho| between neighbouring cells of each shell, every stride-th dump.'''
  rdir = os.path.join(GAMMA_dir, 'results', KEY)
  rows = []
  sel = np.nonzero(ts <= tmax)[0][::stride]
  for n in sel:
    d = pd.read_csv(os.path.join(rdir, f'phys{its[n]:010d}.out'), sep=' ', usecols=['x', 'rho', 'trac'])
    r = dict(it=int(its[n]), t=float(ts[n]))
    for tv, name in ((1, 'S4'), (2, 'S1')):
      g = d[np.round(d.trac) == tv].sort_values('x')
      r[name] = float(np.median(np.abs(np.diff(np.log(g.rho.values)))))
    rows.append(r)
  df = pd.DataFrame(rows)
  df.to_csv(os.path.join(OUT, 'roughness_hires.csv'), index=False)
  _say('roughness max', df[['S4', 'S1']].max().to_dict(), '> 0.05:', (df[['S4', 'S1']] > 0.05).sum().to_dict())


def stage_dumps():
  with open(os.path.join(OUT, 'events.json')) as fh:
    ev = json.load(fh)
  only = os.environ.get('P2H_ONLY', 'snaps,phases,cells,rough')
  its, ts = snap_cache()
  if 'phases' in only:
    import hydro_phases as hp
    snaps = tuple((float(t), tag) for t, tag in ev['phase_snaps_rf'])
    _say('phase snapshots at', snaps)
    hp.plot_phase_snapshots(KEY, snaps, outdir=figdir('hydro_phases', KEY), suffix='_rf')
  if 'cells' in only:
    import functools
    import prerar_model as pm
    import prerar_cell_evolution as pce
    import working_cooling_data as wcd
    # The crash detector's look-ahead window and persistence are counted in ROWS (15 and 3),
    # tuned on 500-cell histories. Hires histories hold ~45x more rows, so 15 rows span a tiny
    # d ln R and dump-to-dump noise triggers it at injection: on 2026-12-15 every cell within
    # +-40 of the 25% and 75% targets was declined 'short' (dex ~ 1e-4). Scaling both by 30
    # (2026-12-15 scan) gives hand-overs at R = 3.1, 2.9, 2.7 R0 for the 25/50/75% cells,
    # those of the fiducial figure. Only this figure call is patched.
    pce.rarefaction_handover = functools.partial(wcd.rarefaction_handover,
                                                 window=15*HIRES_DET_SCALE, persist=3*HIRES_DET_SCALE)
    R_max = float(np.ceil((ev['RS']['R_rf_cd_R0'] + 0.05)*10.)/10.)   # fiducial 3.82 -> 3.9
    _say('cells_hydro R_max =', R_max)
    pm.plot_article(test_key=KEY, xunit='R0', R_max=R_max, outdir=figdir('prerar_model', KEY))
  if 'rough' in only:
    roughness(its, ts)


if __name__ == '__main__':      # the guard is required: the route pool uses forkserver
  os.makedirs(OUT, exist_ok=True)
  stage = sys.argv[1] if len(sys.argv) > 1 else 'cache'
  {'cache': stage_cache, 'rs_cells': stage_rs_cells, 'dumps': stage_dumps}[stage]()
  _say('done', stage)
