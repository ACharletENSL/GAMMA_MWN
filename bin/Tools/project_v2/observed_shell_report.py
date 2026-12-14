# -*- coding: utf-8 -*-
# @Author: acharlet

'''Numbers of Paper I, Sect. 4 and App. C in the observed frame (observed_shell_spectrum.py), p = 2.5 reference shells.'''

import numpy as np
import observed_shell_spectrum as o
import cooling_shell_panels as csp

P = csp.P
LEV = {'FC': (('c,ad', 'low', .25), ('c', 'fr', -1./6.), ('m,f', 'mi', -.875)),
       'SC': (('m,f', 'mi', -.21), ('c', 'b', -1.))}


def cross(U, L, b):
  '''log10 U where the local index falls through b'''
  s = np.diff(np.log(L))/np.diff(np.log(U)); lm = .5*(np.log10(U[1:]) + np.log10(U[:-1]))
  i = np.flatnonzero((s[:-1] > b) & (s[1:] <= b))
  return np.nan if not i.size else lm[i[0]] + (s[i[0]] - b)/(s[i[0]] - s[i[0] + 1])*(lm[i[0] + 1] - lm[i[0]])


def los(U, x, reg, fin):
  g, f = csp.f_exact(x, reg, fin)
  return csp.spectrum(g, f, U)


def breaks():
  print('-- continuous injection: observed / line-of-sight break (index mid-points), level ratio, max index change')
  for reg in ('FC', 'SC'):
    U = np.geomspace(1., 1e20, 161) if reg == 'SC' else np.geomspace(1e-2, 1e16, 145)
    for x in (4., 16., 31.) if reg == 'FC' else (4., 16., 31., 101.):
      L, L0 = o.observed(U, x, reg, False), los(U, x, reg, False)
      m = (U < 1e19) & (L0 > 1e-12)
      d = (csp.slope(U, L) - csp.slope(U, L0))[m]
      print(f'  {reg} tau={x:g}:', ', '.join(f'nu_{n} x{10**(cross(U, L, b) - cross(U, L0, b)):.2f}' for n, _, b in LEV[reg]),
            f'; L/L_los {np.min((L/L0)[m]):.2f}-{np.max((L/L0)[m]):.2f}; index {d.min():+.2f} {d.max():+.2f}')


def late_breaks():
  print('-- the same at late times, away from t_tr and from gma_M (deep fast cooling; gma_M,0 = 1e22)')
  lc, gM = dict(csp.LC), csp.GMM0
  try:
    csp.LC.update(FC=-9., SC=2.); csp.GMM0 = 1e22
    for reg in ('FC', 'SC'):
      for x in (4., 16., 100., 1000.):
        _, br = csp.bpl_pieces(x, reg, False)
        out = []
        for n, k, b in LEV[reg]:
          U = br[k]**2*np.geomspace(1e-5, 1e5, 121)
          out.append(f"nu_{n} x{10**(cross(U, o.observed(U, x, reg, False), b) - cross(U, los(U, x, reg, False), b)):.2f}")
        print(f'  {reg} tau={x:g}:', ', '.join(out))
  finally:
    csp.LC.update(lc); csp.GMM0 = gM


def convergence():
  print('-- fast cooling: where the observed index is within 0.05 of b_FC = 1/6 (continuous, before t_tr)')
  keep = csp.LC['FC']
  csp.LC['FC'] = -6.                              # deep fast cooling: t_tr at 330 t'_0
  try:
    for x in (3., 5., 7., 9., 12., 20., 50.):
      _, br = csp.bpl_pieces(x, 'FC', False)
      lo, hi = np.log10(br['low']**2), np.log10(br['fr']**2)
      U = 10**np.linspace(lo - 1., hi + 1., 160)
      out = []
      for L in (o.observed(U, x, 'FC', False), los(U, x, 'FC', False)):
        s = csp.slope(U, L); q = np.log10(U)[np.abs(s - 1./6.) < .05]
        out.append(f'{q.max() - q.min():.2f} dec, up to {hi - q.max():.2f} dec below nu_c' if q.size else 'never')
      print(f'  tau={x:g}: nu_c/nu_c,ad = 10^{hi - lo:.1f}; observed {out[0]}; line of sight {out[1]}')
    print("-- after an impulsive injection of duration D (in t'_0), observed at tau: decades within 0.05 of 1/6")
    kd = csp.DINJ
    for D in (1., 3., 6., 10., 20.):
      csp.DINJ = D
      for q_ in (1.5, 10., 100.):
        x = q_*(1. + D)
        _, br = csp.bpl_pieces(x, 'FC', True)
        lo, hi = np.log10(br['low']**2), np.log10(br['hi']**2)
        U = 10**np.linspace(lo - 1., hi + 2., 160)
        s = csp.slope(U, o.observed(U, x, 'FC', True)); sel = np.log10(U)[np.abs(s - 1./6.) < .05]
        print(f'  D={D:g} tau={x:g}: nu_c,f/nu_c,ad=10^{hi - lo:.1f}, {np.ptp(sel):.2f} dec' if sel.size else f'  D={D:g} tau={x:g}: none')
    csp.DINJ = kd
  finally:
    csp.LC['FC'] = keep


def impulsive():
  print('-- impulsive injection: L_nu over the line-of-sight estimate, and width of the b_HL segment')
  for reg, k in (('FC', 'hi'), ('SC', 'adf')):
    for t in (3., 15., 100.):
      x = 1. + t
      _, br = csp.bpl_pieces(x, reg, True)
      _, bf = csp.bpl_pieces(1. + csp.DINJ, reg, False)
      u0 = br[k]**2; ue = bf['fr' if reg == 'FC' else 'mi']**2*(x/2.)**(5/3 - 1.)
      U = u0*np.array([1e-3, 1., 10., 100.])
      r = o.observed(U, x, reg, True)/los(U, x, reg, True)
      print(f"  {reg} dt'={t:g}: L/L_los at nu_X x 1e-3, 1, 10, 100 =", np.array2string(r, precision=3), f'; b_HL range 10^{np.log10(ue/u0):.1f}')


def split():
  print("-- old electrons (by age when they radiate) in the observed spectrum at dt' = 3 t'_0, continuous")
  x = 4.
  for reg in ('FC', 'SC'):
    _, br = csp.bpl_pieces(x, reg, False)
    U = np.geomspace(1e-2, 1e19, 400)
    L, Lo = o.observed(U, x, reg, False), o.observed(U, x, reg, False, part='old')
    f = Lo/L
    kc = br['fr' if reg == 'FC' else 'b']**2
    print(f"  {reg}: old fraction at nu^1/3 {f[0]:.2f}, at nu_c/100 {np.interp(np.log(kc/100), np.log(U), f):.2f}, nu_c/10 "
          f"{np.interp(np.log(kc/10), np.log(U), f):.2f}, at nu_c {np.interp(np.log(kc), np.log(U), f):.3f}, at the peak {f[np.argmax(L)]:.2f};"
          f" half at {np.log10(U[np.argmax(f < .5)]/kc):.1f} dex from nu_c")


def accuracy():
  print('-- broken power-law distribution in the integral (step emissivity) over the full result')
  for reg, fin, ts in (('FC', False, (3., 15.)), ('FC', True, (3., 15., 100.)), ('SC', False, (3., 15.)), ('SC', True, (3., 15., 100.))):
    for t in ts:
      x = 1. + t
      U = np.geomspace(1e-1, 1e19, 150)
      L = o.observed(U, x, reg, fin); Lb = o.observed(U, x, reg, fin, bpl=True); Ls = o.observed(U, x, reg, fin, full=False)
      m = L > 1e-9
      r, q = (Lb/L)[m], (Ls/L)[m]
      print(f"  {reg} {'imp ' if fin else 'cont'} dt'={t:g}: BPL/full {r.min():.2f}-{r.max():.2f} (median {np.median(r):.2f}); step/full {q.min():.2f}-{q.max():.2f}")


def grid():
  '''App. C.3: broken power law / numerically integrated distribution, both in the integral with the step
  emissivity, p = 2.2-3, kappa_N = -1/2 - 1, kappa_m = 0 - 0.3; breaks at their line-of-sight positions'''
  print('-- accuracy grid (observed frame, step emissivity)')
  keep = (csp.LAWS, csp.P, dict(csp.LC), csp.GMM0)
  rows = {'FC': [], 'SC': []}
  try:
    csp.GMM0 = 1e16
    for p in (2.2, 2.5, 3.):
      for kN in (-.5, 0., 1.):
        for km in (0., .3):
          csp.P, csp.LAWS = p, csp.csi.ShellLaws(lam_N=kN, lam_m=km)
          csp.LC.update(FC=-6., SC=2.)
          for reg, xs in (('FC', (4., 12., 40.)), ('SC', (4., 12., 40.))):
            for x in xs:
              _, br = csp.bpl_pieces(x, reg, False)
              c, m = br['fr' if reg == 'FC' else 'b']**2, br['mi']**2
              U = np.concatenate([c*np.array([1e-2, .1, .3, 1., 3., 10., 100.]), m*np.array([1e-2, 1., 100.])])
              i = np.argsort(U); L = np.empty_like(U); Lb = np.empty_like(U)
              L[i] = o.observed(U[i], x, reg, False, full=False)
              Lb[i] = o.observed(U[i], x, reg, False, bpl=True)
              rows[reg].append(Lb/L)
    for reg in rows:
      r = np.array(rows[reg])
      for n, j in (('nu_c/100', 0), ('nu_c/10', 1), ('0.3 nu_c', 2), ('nu_c', 3), ('3 nu_c', 4), ('10 nu_c', 5), ('100 nu_c', 6),
                   ('nu_m,f/100', 7), ('nu_m,f', 8), ('100 nu_m,f', 9)):
        print(f'  {reg} {n}: {r[:, j].min():.2f}-{r[:, j].max():.2f}')
      print(f'  {reg} max around nu_c: {r[:, :7].max(1).min():.2f}-{r[:, :7].max(1).max():.2f}')
  finally:
    csp.LAWS, csp.P, csp.GMM0 = keep[0], keep[1], keep[3]; csp.LC.update(keep[2])


def adiabatic():
  print('-- slow cooling, kappa_N = -0.8, b_SC = 0.15: index within 0.05 of it')
  keep = (csp.LAWS, dict(csp.LC), csp.GMM0)
  try:
    csp.LAWS, csp.GMM0 = csp.csi.ShellLaws(lam_N=-.8), 1e30
    for x in (1e2, 1e3, 1e4, 1e5):
      _, br = csp.bpl_pieces(x, 'SC', False)
      lo, hi = np.log10(br['low']**2), np.log10(br['mi']**2)
      U = 10**np.linspace(lo - 1, hi + 1, 140)
      for nm, L in (('observed', o.observed(U, x, 'SC', False)), ('line of sight', los(U, x, 'SC', False))):
        s = csp.slope(U, L); q = np.log10(U)[np.abs(s - .15) < .05]
        print(f'  tau={x:g} nu_m,f/nu_m,ad=10^{hi - lo:.1f} {nm}: ' + (f'{np.ptp(q):.2f} dec, up to {hi - q.max():.1f} below nu_m,f' if q.size else 'none'))
  finally:
    csp.LAWS, csp.GMM0 = keep[0], keep[2]


if __name__ == '__main__':
  for f in (breaks, late_breaks, convergence, impulsive, split, accuracy, grid, adiabatic):
    f()
