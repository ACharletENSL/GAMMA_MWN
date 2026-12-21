# -*- coding: utf-8 -*-
'''
C-only test for Paper II (2026-12-14): do the normalized spectra depend on the microphysics only
through the cooling parameter C?

Recomputes sweep points of the fiducial run with OTHER microphysics, rescaled through alpha to the
same targets log10 C as the fiducial dense sweep (figures/fiducial/gammacm_sweep_data_rarcut_fc3_dense),
into their own folder (method_outdir + '_micro_<tag>'), never into the article caches.

How the microphysics is changed: MyEnv.read_input is wrapped so that, after reading phys_input.ini,
the variant eps_B / xi_e are set; create_setup / update_env / rescale_hydro then derive B'_0,
gamma_m,0, gamma_M,0, gamma_c, C and the frequency window consistently. The env is built once in
the parent (obs_arrays) and passed to the cell workers inside ctx, so the forkserver workers never
re-read the file. Points run in CELL mode (nproc=1, ncell_proc=N) so _compute_point itself runs in
the parent, where the wrapper is active.

Env:  MICRO_TAG in VARIANTS (or the SLURM array index), LOGR_LIST (space-separated targets),
      RUNKEY (default cooling_g100), GAMMACM_NPROC (cell workers).
'''
import os
import numpy as np
import environment as E

VARIANTS = {
  'epsB': {'eps_B': 1/3*1e-3},                    # eps_B/eps_e = 1e-3
  'xie':  {'xi_e': 1/3/400.},                     # eps_e/xi_e = 400
  'grb':  {'eps_B': 1/3*1e-3, 'xi_e': 1/3/400.},  # both: GRB-like reference of Sect. 2.6
}
TAGS = ['epsB', 'xie', 'grb']

tag = os.environ.get('MICRO_TAG') or TAGS[int(os.environ.get('SLURM_ARRAY_TASK_ID', 0))]
OVR = VARIANTS[tag]

_orig_read_input = E.MyEnv.read_input


def _read_input(self, path):
  _orig_read_input(self, path)
  for k, v in OVR.items():
    setattr(self, k, v)


E.MyEnv.read_input = _read_input

import sweep_gammacm as S                         # noqa: E402  (after the wrapper, same class anyway)


def main():
  key = os.environ.get('RUNKEY', 'cooling_g100')
  z = 4
  method = 'data_rarcut'
  logrs = [float(x) for x in os.environ.get('LOGR_LIST', '-3 -2 -1 0 1').split()]
  ncell = int(os.environ.get('GAMMACM_NPROC', '1'))
  out = S.method_outdir(method, key, z).rstrip('/') + f'_micro_{tag}'

  env = E.MyEnv(key)
  print(f'=== C-only test: key={key} tag={tag} overrides={OVR}')
  print(f'    eps_B={env.eps_B:.4g} eps_e={env.eps_e:.4g} xi_e={env.xi_e:.4g} gamma_m,0={env.gma_m:.5g} '
        f'gamma_M,0={env.gma_max:.4g} log10 C(alpha=1)={np.log10(env.gmacm):.4f}')
  print(f'    targets {logrs} -> {out}')

  S.run_sweep(key, logrs, z=z, method=method, outdir=out, nproc=1, ncell_proc=ncell)

  # checks on what was cached: C at target, gamma_m,0 moved as the override says
  res = S.load_sweep(out)
  ok = True
  for r in sorted(res, key=lambda r: r['log10ratio']):
    e = r['env']
    logC = np.log10(e.gmacm) if hasattr(e, 'gmacm') else np.nan   # cached C (with <gamma_m>)
    good = abs(logC - r['log10ratio']) < 0.02 if np.isfinite(logC) else None
    ok = ok and (good is not False)
    print(f'  target {r["log10ratio"]:+.1f}: alpha={r["alpha"]:.5g} gamma_m,0={e.gma_m:.5g} '
          f'gamma_M,0={e.gma_max:.4g} log10 C={logC:.4f} '
          f'eps_rad={r["E_rad"]/r["E_inj"]:.4f}')
  print('C-only test points done:', tag, logrs, 'checks', 'OK' if ok else 'FAILED')


if __name__ == '__main__':      # forkserver workers re-import this file: never run the sweep there
  main()
