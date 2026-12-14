# -*- coding: utf-8 -*-
# @Author: acharlet

'''
Paper I, Sect. 4 (observed frame, J. Granot's comments of 2026-12-11): the isotropic equivalent
luminosity L_nu(T) of a radially thin shell whose elements share Gamma ~ R^-g, from the
shell-integrated distribution f_e(t') of cooling_shell_panels.

THE INTEGRAL. The shell is seen along the line of sight at R_l at the time T, and at y = R/R_l at
higher latitudes, with the Doppler factor 2 Gamma/Ttilde, Ttilde = [2g + y^-(1+2g)]/(1+2g):

    L_nu(T) = 2 int dln y (Gamma/Ttilde^2) L'_nu'(t'(y)),   nu' = (1+z) nu Ttilde/(2 Gamma),

with t' ~ R^(1+g). This is the flux formula of Charlet et al. 2025 for their g = Gamma/Gamma_sh = 1
and Gamma_sh^2 ~ R^-m, m = 2g, with F_nu = (1+z) L_nu/(4 pi d_L^2).

UNITS: abscissa U = nu/nu_syn(gma_e = 1), nu_syn(gma_e) = 2 Gamma nu'_syn/(1+z) at R_l; ordinate
L_nu/(Gamma p'_syn N_e), Gamma, p'_syn and N_e at R_l (the LINE-OF-SIGHT values, tau = t'/t'_0 there).
In these units the line-of-sight estimate L_nu = Gamma L'_nu' is cooling_shell_panels.spectrum.

SEGMENTS. A segment of index b whose line-of-sight flux varies as T^a keeps its slope for a > b - 2,
and its level is multiplied by seg_const(b, a, g) = 2 int dln y y^((1+2g) a) Ttilde^(b-2), i.e.
2/(2 - b + a) for g = 0. For a < b - 2 the high latitudes dominate.
'''

import os
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
  os.environ.setdefault(_v, '1')
import numpy as np
from multiprocessing import get_context

import cooling_shell_integrated as csi
import cooling_shell_spectrum as css
import cooling_shell_panels as csp

NPROC = 6                                       # standing rule: never more than 6
LAM_B = csp.LAWS.lam_B
S = csp.LAWS.Lam                                # freezing index (coasting reference: comoving = radial)


def Ttilde(y, g=0.):
  return (2.*g + y**(-(1. + 2.*g)))/(1. + 2.*g)


def nodes(x, xend=np.inf, n=6, per_dec=2.5):
  '''Gauss-Legendre nodes and weights in ln x' on [1, x] (x' = t'/t'_0 at emission), in panels geometric
  in x' - 1 and, after the end of the injection, in x' - xend'''
  def panels(a, b, d0):
    if b <= a:
      return np.array([a])
    k = max(int(np.ceil(np.log10((b - a)/(d0*a))*per_dec)), 1)
    return np.concatenate([[a], a + np.geomspace(d0*a, b - a, k + 1)])
  e = panels(1., min(x, xend), 1e-3*min(1., min(x, xend) - 1.))
  if x > xend:
    e = np.concatenate([e, panels(xend, x, 1e-7)[1:]])
  e = np.log(np.maximum.accumulate(e))
  # panels wider than a fifth of a decade are split
  e = np.unique(np.concatenate([np.linspace(a, b, max(int(np.ceil((b - a)/.46)), 1) + 1)
                                for a, b in zip(e[:-1], e[1:]) if b > a]))
  t, w = np.polynomial.legendre.leggauss(n)
  h = .5*np.diff(e)[:, None]
  return np.exp((.5*(e[1:] + e[:-1])[:, None] + h*t[None, :]).ravel()), (h*w[None, :]).ravel()


def _dist(xp, regime, finite, part):
  '''(gma, f_e) at xp; part = all | old | young, split by the age of the electrons when they radiate'''
  if part == 'all':
    return csp.f_exact(xp, regime, finite)
  g, f, fo, fy = csp.old_young(xp, regime) if xp > 1. + 1./abs(S) + 1e-6 else (None,)*4
  if g is None:                                 # no element is old yet
    g, f = csp.f_exact(xp, regime, False)
    fo, fy = 0.*f, f
  return g, fo if part == 'old' else fy


def _one(job):
  xp, x, w, y, g, regime, finite, part, full, bpl, U = job
  finp = finite and xp > 1. + csp.DINJ
  Tt = Ttilde(y, g)
  # U is in units of nu'_syn(gma_e = 1) at x; the field at xp is stronger by (x/xp)^lam_B
  up = U*Tt*y**g*(xp/x)**LAM_B
  if bpl:
    pieces, _ = csp.bpl_pieces(xp, regime, finp)
    L = css.pl_spectrum(np.sqrt(up), pieces)
  else:
    gm, f = _dist(xp, regime, finite, part)
    L = csp.spectrum(gm, f, up, full)
  dinj = csp.DINJ if finite else np.inf
  N = csi.injected_number(xp, dinj, csp.LAWS)/csi.injected_number(x, dinj, csp.LAWS)
  return 2.*w/(1. + g)*y**(-g)/Tt**2*(xp/x)**(-LAM_B)*N*L


def observed(U, x, regime, finite, g=0., part='all', full=True, bpl=False, pool=None, **kw):
  '''L_nu/(Gamma p'_syn N_e) at U for the line of sight at x = t'/t'_0. dln y = dln x'/(1+g).'''
  xp, w = nodes(x, 1. + csp.DINJ if finite else np.inf, **kw)
  y = (xp/x)**(1./(1. + g))
  jobs = [(a, x, b, c, g, regime, finite, part, full, bpl, U) for a, b, c in zip(xp, w, y)]
  if pool is None:
    with get_context('fork').Pool(NPROC) as p:
      return np.sum(p.map(_one, jobs, chunksize=2), axis=0)
  return np.sum(pool.map(_one, jobs, chunksize=2), axis=0)


def seg_const(b, a, g=0., n=40001):
  '''2 int_0^1 dln y y^((1+2g) a) Ttilde^(b-2); inf where the high latitudes dominate'''
  if a <= b - 2.:
    return np.inf
  if g == 0.:
    return 2./(2. - b + a)
  k = (1. + 2.*g)*(a - b + 2.)
  ly = np.linspace(-40./k, 0., n)
  y = np.exp(ly)
  return 2.*np.trapezoid(y**((1. + 2.*g)*a)*Ttilde(y, g)**(b - 2.), ly)


def break_shift(b1, a1, b2, a2, g=0.):
  '''displacement of the intersection of two observed segments (b1 below, b2 above)'''
  return (seg_const(b1, a1, g)/seg_const(b2, a2, g))**(1./(b2 - b1))


def b_HL(lam_B, lam_n, g=0.):
  '''index of the high-latitude segment swept by the breaks of the last electrons after the injection'''
  return (2. + 3.*g - (1. + g)*lam_B)/((1. + g)*(1. - lam_B - 2.*lam_n/3.))
