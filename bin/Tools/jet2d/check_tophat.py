"""
Hydro checks of a TopHatWind run (src/Initial/Jets/TopHatWind.cpp): cold top-hat shell,
E_iso = 1e53 erg, Gamma0 = 200, theta_j = 0.1, Delta0 = c * 1 s, R0 = 1e12 cm, wind A_* = 1.

  python check_tophat.py <run_dir> [<figdir>]

<run_dir> holds results/Last/phys*.out (text2d: t nact j i x y dx dy dlx dly rho vx vy p D sx sy
tau trac Sd), x in light-seconds, t in s, rho in rho0' (the shell's initial comoving density),
p in rho0' c^2.

Per dump, on the axis track (j = 0):
  R_FS  outer edge of the outermost shocked cell (p > 1e3 eta rho_w c^2 or Gamma > 1.05)
  R_CD  outer edge of the outermost ejecta cell (tracer > 0.5)
  R_RS  inner edge of the RS front cell (innermost ejecta cell with p/rho > 100 Theta0)
  f_un  unshocked fraction of the ejecta rest mass on the axis (inside the RS front; half the
        front cell), kept monotonic: 0 once crossed
  G3    rest-mass-weighted Gamma of the ejecta the RS has passed, minus the N_FRONT cells at
        the front (CHECK_NFRONT, default 2); after crossing, of ALL the ejecta.
  G2    rest-mass-weighted Gamma of the shocked wind
Expected (thick shell in a wind, constant n4/n1 = rho0 R0^2/A = 1.48e4): Gamma at the contact
flat while the RS crosses: 96.5 if the shocked layers were uniform (planar), 107.1 with the
shocked wind on the BM76 k = 2 profile (Granot 2012); then Gamma ~ R^-1/2 (BM, k = 2).
Jumps use the Kumar & Granot (2003) adiabatic index (4 + 1/G_rel)/3. shock_profile() adds,
per dump, the states behind the RS, at the CD and behind the FS with their RH residuals.
Also: total energy (lab, minus rest mass) over the box vs the initial; spread across the
core tracks (theta < theta_j - 0.03) of R_FS and G3; polar-ish maps of Gamma and log rho.
"""
import os, sys, glob
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# physical set-up (as in TopHatWind.cpp)
c = 2.99792458e10
Eiso, G0, thj, T, Astar, R0 = 1e53, 200., 0.1, 1., 1., 1e12
A = 5e11*Astar
Theta0, eta_w = 5e-5, 1e-5
P_FLOOR = 1e-16                    # rho0' c^2 units: GAMMA's pressure floor
D0 = c*T
h0 = 2.5*Theta0 + np.sqrt(2.25*Theta0**2 + 1.)
rho0 = Eiso/(4*np.pi*R0**2*D0*c**2*(G0**2*h0 - Theta0 - G0))
R_dec = Eiso/(4*np.pi*A*c**2*G0**2)
F_CONTRAST = rho0*R0**2/A          # comoving n4/n1, constant in r (both densities ~ r^-2)
N_FRONT = int(os.environ.get('CHECK_NFRONT', 2))   # RS-front cells left out of Gamma_3 (see track_stats)


# ---- analytic references ---------------------------------------------------------------------
# Shock jumps with the Kumar & Granot (2003, eq 6) adiabatic index ghat = (4 + 1/G_rel)/3 for an
# initially cold upstream (Rahaman+2024; = Uhm 2011 eqs 24-25 for the Mathews EOS):
#   n_down/n_up = 4 G_rel,   p_down = (4/3)(G_rel^2 - 1) n_up m c^2.
def G_rel(Ga, Gb):
    return Ga*Gb*(1. - np.sqrt(1. - 1./Ga**2)*np.sqrt(1. - 1./Gb**2))


def kg03_jump(Gr):
    return 4.*Gr, 4./3.*(Gr**2 - 1.)


def contact_gamma(f=F_CONTRAST, G4=G0, a=1.):
    """Gamma at the contact from p(behind RS) = p(CD): f (G34^2 - 1) = a G^2 (wind side).
    a = 1 with G^2 -> G^2 - 1: planar uniform shocked wind (Sari & Piran 1995);
    a = 0.571: the shocked wind follows Blandford-McKee (1976) k = 2 with constant Gamma_CD,
    p_CD = (4/3) a Gamma_CD^2 rho1 c^2 (Granot 2012, sec. 4.1, eqs 20-24)."""
    from scipy.optimize import brentq
    if a == 1.:
        return brentq(lambda G: (G**2 - 1.) - f*(G_rel(G4, G)**2 - 1.), 1.0001, G4*(1 - 1e-9))
    return brentq(lambda G: a*G**2 - f*(G_rel(G4, G)**2 - 1.), 1.0001, G4*(1 - 1e-9))


def planar_crossing_radius(G3, G4=G0, D=D0):
    """Sari & Piran (1995) eq 4 with the KG03 compression n3 = 4 G34 n4: lab time for the RS to
    cross a shell of lab width D (no spreading), R = c t."""
    b4, b3 = np.sqrt(1 - 1/G4**2), np.sqrt(1 - 1/G3**2)
    n3n4 = 4.*G_rel(G4, G3)
    t = D/(c*(b4 - b3))*(1. - G4/(G3*n3n4))
    return c*t


G3_an = contact_gamma()                       # planar: 96.5
G_CD_BM = contact_gamma(a=0.571)              # BM76 shocked wind: 107.1
R_cross_an = planar_crossing_radius(G3_an)
BM_GCD_GFS, BM_PCD_PFS = 1.06, 0.645          # Granot 2012 eqs 20-24 (chi_CD = 1.77)


def shock_profile(e, n_skip=2):
    """Axis-track states on both sides of the RS, at the CD and behind the FS, with the KG03
    Rankine-Hugoniot prediction at each shock. The FS is the steepest Gamma drop ahead of the
    CD (the outermost 'hot' cell sits well ahead of it in the disturbed upstream)."""
    e = e.sort_values('x').reset_index(drop=True)
    ej = e[e.ej]
    hotej = ej[ej.p/ej.rho > 100*Theta0]
    if len(hotej) < n_skip + 3 or len(ej) == 0:
        return {}
    irs, icd = hotej.index.min(), ej.index.max()
    w = e.loc[icd+1:]
    if len(w) < 4:
        return {}
    jfs = w.index[np.argmax(-np.diff(np.r_[w.G.values, 1.0]))]
    up4 = e.loc[max(irs-4, 0):irs-1]
    rs = e.loc[irs+n_skip:irs+n_skip+2]; cdl = e.loc[icd-2:icd]; cdr = e.loc[icd+1:icd+3]
    fs = e.loc[max(jfs-3, icd+1):jfs-1]
    n1 = A/(e.x[jfs]*c)**2/rho0
    G4u, n4u = up4.G.mean(), up4.rho.mean()
    n3p, p3p = kg03_jump(G_rel(G4u, rs.G.mean()))
    n2p, p2p = kg03_jump(fs.G.mean())
    return dict(G_RS=rs.G.mean(), p_RS=rs.p.mean(), G_CD=0.5*(cdl.G.mean() + cdr.G.mean()),
                p_CD=0.5*(cdl.p.mean() + cdr.p.mean()), G_FS=fs.G.mean(), p_FS=fs.p.mean(),
                RH_RS_p=rs.p.mean()/(p3p*n4u) - 1., RH_RS_n=rs.rho.mean()/(n3p*n4u) - 1.,
                RH_FS_p=fs.p.mean()/(p2p*n1) - 1., RH_FS_n=fs.rho.mean()/(n2p*n1) - 1.,
                f_meas=n4u/(A/(e.x[irs]*c)**2/rho0), w_FS=(e.x[jfs] - e.x[icd]))


def dumps(run):
    return sorted(glob.glob(os.path.join(run, 'results', 'Last', 'phys*.out')))


def load(f):
    d = pd.read_csv(f, sep=' ')
    pure1d = 'j' not in d.columns              # text1d dump (pure 1D build): t nact i x dx dlx rho vx p D sx tau trac Sd
    if pure1d:
        d['j'] = 0; d['y'] = 0.; d['dy'] = 0.; d['vy'] = 0.; d['sy'] = 0.
    d['G'] = 1./np.sqrt(1. - d.vx**2 - d.vy**2)
    rw = A/(d.x*c)**2/rho0
    # shocked: p > 1e3 p_wind or Gamma > 1.05 (1.5 p_wind is passed by numerical heating of the
    # upstream ~20 R/(2 Gamma^2) ahead of the FS: the wind's p = 1e-5 rho c^2 is tiny)
    d['hot'] = (d.p > 1e3*eta_w*rw) | (d.G > 1.05)
    d['ej'] = d.trac > 0.5
    d['shej'] = d.ej & (d.p/d.rho > 100*Theta0)
    # cell volume (ls^3), full sphere factor 2 pi over phi; pure 1D: the whole sphere
    shell = (d.x + d.dx/2)**3 - (d.x - d.dx/2)**3
    d['dV'] = 4*np.pi/3*shell if pure1d else 2*np.pi/3*shell*(np.cos(d.y - d.dy/2) - np.cos(d.y + d.dy/2))
    d.attrs['pure1d'] = pure1d
    return d


def track_stats(e, n_front=N_FRONT):
    """One track. The reverse-shock front is the innermost ejecta cell hotter than 100 Theta0.
    Ejecta OUTSIDE it have been shocked whatever their present temperature (they cool
    adiabatically: a temperature cut drops them again, which made Gamma_3 jump around 6e15 cm).
    The n_front innermost of them are excluded from Gamma_3: a cell the RS is still crossing
    averages shocked (~100) and unshocked (200) flow, and counting it raised Gamma_3 by a tooth
    each time the RS entered a new cell (spacing R_cross/N_sh, ~25% at first)."""
    e = e.sort_values('x')
    out = dict(n=len(e))
    hot = e[e.hot]
    out['R_FS'] = (hot.x + hot.dx/2).max() if len(hot) else np.nan
    ej = e[e.ej]
    m = ej.D*ej.dV
    M = m.sum()
    out['R_CD'] = (ej.x + ej.dx/2).max() if len(ej) else np.nan
    out['Gej'] = np.average(ej.G, weights=m) if M > 0 else np.nan
    # Gamma at the contact: mean of the outermost ejecta cell and the next (wind) cell. The
    # shocked layers are not uniform (Gamma falls from ~115 behind the RS to ~107 at the CD, and
    # the hot wind ramps down to ~1 ahead), so Gamma_3 and Gamma_2 as mass averages differ by ~9%
    # while Gamma is continuous across the CD; this is the value the jump conditions predict.
    if len(ej):
        icd = e.index.get_loc(ej.index[-1])
        out['G_CD'] = e.G.iloc[icd:icd+2].mean() if icd + 1 < len(e) else np.nan
    else:
        out['G_CD'] = np.nan
    hotej = ej[ej.p/ej.rho > 100*Theta0]
    if len(hotej) and M > 0:
        xf = hotej.x.min()                                  # centre of the RS front cell
        front = ej[ej.x == xf]
        out['R_RS'] = (front.x - front.dx/2).iloc[0]
        un = ej.x < xf
        out['f_un'] = (m[un].sum() + 0.5*m[ej.x == xf].sum())/M
        behind = ej[ej.x > xf]                              # passed by the RS
        sh = behind.iloc[max(n_front - 1, 0):] if n_front > 0 else ej[ej.x >= xf]
        out['G3'] = np.average(sh.G, weights=sh.D*sh.dV) if len(sh) else np.nan
    else:
        out['R_RS'] = np.nan
        out['f_un'] = 1. if M > 0 else np.nan
        out['G3'] = np.nan
    sw = e[e.hot & ~e.ej]
    out['G2'] = np.average(sw.G, weights=sw.D*sw.dV) if len(sw) else np.nan
    out['Gmax'] = e.G.max()
    return out


def series(run, n_front=N_FRONT):
    rows = []
    for f in dumps(run):
        d = load(f)
        t = d.t.iloc[0]
        a = track_stats(d[d.j == 0], n_front)
        core = [track_stats(e, n_front) for j, e in d.groupby('j') if e.y.iloc[0] < thj - 0.03]
        cs = pd.DataFrame(core)
        E = (d.tau*d.dV).sum()*rho0*c**2*c**3
        sp = {f'sp_{k}': v for k, v in shock_profile(d[d.j == 0]).items()}
        rows.append(dict(t=t, **a, **sp, E=E, ncell=len(d),
                         core_dRFS=(cs.R_FS.max() - cs.R_FS.min())/a['R_FS'] if len(cs) else np.nan,
                         core_dGej=(cs.Gej.max() - cs.Gej.min())/np.nanmean(cs.Gej) if len(cs) and cs.Gej.notna().any() else np.nan))
    s = pd.DataFrame(rows)
    # crossing is irreversible: once the axis ejecta have all been passed by the RS they stay
    # shocked (the front detection is meaningless afterwards, the gas having cooled), and from
    # then on Gamma_3 is the rest-mass-weighted Gamma of ALL the ejecta
    s['f_un_raw'] = s.f_un
    s['f_un'] = s.f_un.cummin()
    s['crossed'] = s.f_un < 0.01
    s['G3_pre'] = s.G3
    s.loc[s.crossed, 'G3'] = s.Gej[s.crossed]
    return s


def _noise_dump(e, t, sol):
    """Scatter of one track's dump (e: that track's cells, t: lab time) about the self-similar
    solution, quadratic trend in the similarity coordinate removed. Returns a dict (see noise_1d)."""
    import rs_selfsimilar as ss
    n4f = lambda r: (R0/c/r)**2
    n1f = lambda r: A/(r*c)**2/rho0
    e = e.sort_values('x').reset_index(drop=True)
    ej = e[e.ej]; xcd = (ej.x + ej.dx/2).max()
    y = (e.x - xcd)*2*sol['GCD']**2/t
    an = ss.profiles(sol, t, n4f, n1f, npt=3000)
    row = {}
    for reg, key, lo, hi in (('ej', 'shocked ejecta', an['shocked ejecta'][0][0]*0.85, -0.01),
                             ('w', 'shocked wind', 0.01, an['shocked wind'][0][-1]*0.92)):
        yy, rr, GG, pp = an[key]; o = np.argsort(yy)
        m = ((y > lo) & (y < hi)).values
        if m.sum() < 6: continue
        ym = y[m].values
        for q, a in (('rho', rr), ('p', pp), ('G', GG)):
            v = e[q].values[m]/np.interp(ym, yy[o], a[o]) - 1
            if reg == 'w' and q == 'p':
                row['w_pbias_FS'] = np.mean(np.array_split(v, 3)[2])     # smooth offset next to the FS
            v = v - np.polyval(np.polyfit(ym, v, 2), ym)
            row[f'{reg}_{q}'] = np.std(v)
            if reg == 'w' and q == 'rho':
                th = np.array_split(v, 3)
                row['w_rho_CD'], row['w_rho_mid'], row['w_rho_FS'] = (np.std(x) for x in th)
        row[f'{reg}_n'] = int(m.sum())
        row[f'{reg}_dxspread'] = np.std(e.dx.values[m]/np.median(e.dx.values[m]))
    return row


def _sol():
    import rs_selfsimilar as ss
    sol = ss.solve_thick(G0, F_CONTRAST); sol['G4'] = G0
    return sol


def noise_1d(run, R_list=(1e13, 1e14, 3e14, 6e14), track=None):
    """Cell-to-cell noise on one track (default: the first) against the self-similar solution:
    residual sim/analytic - 1 in the shocked wind and shocked ejecta, minus a quadratic trend in the
    similarity coordinate (so the number measures scatter, not a smooth offset). Also the scatter in
    thirds of the shocked wind (CD -> FS) and the spread of cell sizes there. Returns a dict per R."""
    sol = _sol()
    fs = dumps(run); ts = np.array([float(open(f).readlines()[1].split()[0]) for f in fs])
    out = {}
    for Rq in R_list:
        k = np.argmin(abs(ts*c - Rq))
        if abs(ts[k]*c/Rq - 1) > 0.3: continue
        d = load(fs[k])
        out[ts[k]*c] = _noise_dump(d[d.j == (d.j.min() if track is None else track)], ts[k], sol)
    return out


def noise_window(run, Rmin=3e13, Rmax=1.05e14, ndump=18, track=None):
    """noise_1d averaged over ~ndump dumps with Rmin < c t < Rmax (one dump is a noisy estimate:
    its rho scatter varies by ~+-0.006 between dumps). Returns (mean dict, std dict, n dumps)."""
    sol = _sol()
    fs = dumps(run); ts = np.array([float(open(f).readlines()[1].split()[0]) for f in fs])
    sel = [i for i in range(len(fs)) if Rmin < ts[i]*c < Rmax]
    sel = sel[::max(1, len(sel)//ndump)]
    rows = []
    for i in sel:
        d = load(fs[i])
        rows.append(_noise_dump(d[d.j == (d.j.min() if track is None else track)], ts[i], sol))
    keys = sorted({k for r in rows for k in r})
    mean = {k: np.nanmean([r.get(k, np.nan) for r in rows]) for k in keys}
    std = {k: np.nanstd([r.get(k, np.nan) for r in rows]) for k in keys}
    return mean, std, len(rows)


def noise_table(runs, **kw):
    """One line per run: dump-averaged shocked-wind scatter, its FS third, the FS pressure offset,
    and the cost from the GAMMA_TIMING lines and run_info.txt wall time."""
    print(f"{'run':18s} n_wind  rho(+-sd over dumps)  p      G       rho_FS3  pbias_FS3 | ejecta rho  | wall    ms/it  ncell")
    for run in runs:
        try:
            m, s, n = noise_window(run, **kw)
        except Exception as ex:
            print(f'{run:18s} failed: {ex}'); continue
        wall = ms = nc = ''
        info = os.path.join(run, 'run_info.txt')
        if os.path.exists(info):
            w = [l for l in open(info) if 'wall=' in l]
            if w: wall = w[-1].split('wall=')[1].strip()
        log = os.path.join(run, 'run.log')
        if os.path.exists(log):
            L = [l for l in open(log) if l.startswith('timing')]
            if L:
                f_ = L[-1].split()
                ms, nc = f_[f_.index('ms/it') - 1], f_[f_.index('ncell') + 1]
        print(f"{run:18s} {m.get('w_n', 0):5.0f}  {m.get('w_rho', np.nan):.4f} +- {s.get('w_rho', np.nan):.4f} ({n:2d})  "
              f"{m.get('w_p', np.nan):.4f} {m.get('w_G', np.nan):.5f} {m.get('w_rho_FS', np.nan):.4f}   {m.get('w_pbias_FS', np.nan):+.3f}    | "
              f"{m.get('ej_rho', np.nan):.4f}      | {wall:>7s} {ms:>6s} {nc:>5s}")


def noise_report(run, **kw):
    r = noise_1d(run, **kw)
    print(f'{run}: cell-to-cell scatter about the self-similar solution (quadratic trend removed)')
    for R, row in r.items():
        print(f"  R={R:.1e}: WIND n={row.get('w_n', 0):3d} rho {row.get('w_rho', np.nan):.3f} p {row.get('w_p', np.nan):.3f} "
              f"G {row.get('w_G', np.nan):.4f} (rho CD/mid/FS {row.get('w_rho_CD', np.nan):.3f}/{row.get('w_rho_mid', np.nan):.3f}/"
              f"{row.get('w_rho_FS', np.nan):.3f}, dx spread {row.get('w_dxspread', np.nan):.2f}) | EJECTA n={row.get('ej_n', 0):3d} "
              f"rho {row.get('ej_rho', np.nan):.3f} p {row.get('ej_p', np.nan):.3f} G {row.get('ej_G', np.nan):.4f}")
    log = os.path.join(run, 'run.log')
    if os.path.exists(log):
        L = [l for l in open(log) if l.startswith('timing')]
        if L: print('  last timing:', L[-1].strip()[:160])
    return r


def track_coherence(run, th_core=None, every=1, R_list=(1e14, 3e14, 6e14)):
    """Track-to-track numerical noise in the core (theta < th_core, default theta_j - 0.03).
    Per dump: spread of the active cell counts, largest radial face offset between neighbouring
    tracks in cell sizes (only when the counts agree), max relative density spread across tracks
    (counts agreeing) and the first track whose count departs from track 0. At the radii R_list:
    shocked-wind density residual against the self-similar solution (rs_selfsimilar), per track
    and theta-averaged, with the adjacent-track correlation."""
    import rs_selfsimilar as ss
    th_core = thj - 0.03 if th_core is None else th_core
    fs = dumps(run)
    ts = np.array([float(open(f).readlines()[1].split()[0]) for f in fs])
    print(f'{run}: core tracks theta < {th_core:.3f}')
    print('   t [s]    R [cm]   | cells/track  | max face offset/dx | max rho spread | first track to differ')
    first_div = None
    for k in range(0, len(fs), every):
        d = load(fs[k]); t = ts[k]
        core = sorted(j for j in d.j.unique() if d[d.j == j].y.iloc[0] < th_core)
        E = {j: d[d.j == j].sort_values('x') for j in core}
        na = np.array([len(E[j]) for j in core])
        diff = [j for j in core if len(E[j]) != len(E[core[0]])]
        if len(diff) == 0:
            fa = np.array([np.r_[(E[j].x - E[j].dx/2).values, (E[j].x + E[j].dx/2).values[-1]] for j in core])
            dxr = np.r_[E[core[0]].dx.values, E[core[0]].dx.values[-1]]
            off = np.max(np.abs(np.diff(fa, axis=0))/dxr) if len(core) > 1 else 0.
            rho = np.array([E[j].rho.values for j in core])
            spr = np.max((rho.max(0) - rho.min(0))/rho.mean(0))
            print(f'  {t:9.1f} {t*c:.2e} | {na.min():4d}        | {off:.2e}           | {spr:.2e}       | -')
        else:
            if first_div is None: first_div = (t, diff[0])
            print(f'  {t:9.1f} {t*c:.2e} | {na.min():4d}-{na.max():<4d}   | (counts differ)    |                | j={diff[0]} ({len(diff)} of {len(core)})')
    if first_div:
        print(f'  first divergence: t = {first_div[0]:.1f} s (R = {first_div[0]*c:.2e} cm), track {first_div[1]}')
    else:
        print('  core tracks kept identical cell counts throughout')
    sol = ss.solve_thick(G0, F_CONTRAST); sol['G4'] = G0
    n4f = lambda r: (R0/c/r)**2
    n1f = lambda r: A/(r*c)**2/rho0
    for Rq in R_list:
        k = np.argmin(abs(ts*c - Rq))
        if abs(ts[k]*c/Rq - 1) > 0.3: continue
        d = load(fs[k]); t = ts[k]
        an = ss.profiles(sol, t, n4f, n1f, npt=2000); yy, rr, GG, pp = an['shocked wind']; o = np.argsort(yy)
        core = sorted(j for j in d.j.unique() if d[d.j == j].y.iloc[0] < th_core)
        yg = np.linspace(0.05, 0.36, 200); res = []; std = []
        for j in core:
            e = d[d.j == j].sort_values('x'); ej = e[e.ej]
            if not len(ej): continue
            xcd = (ej.x + ej.dx/2).max(); y = (e.x - xcd)*2*sol['GCD']**2/t
            m = (y > 0.02) & (y < 0.39)
            r_ = e.rho[m].values/np.interp(y[m], yy[o], rr[o]) - 1
            std.append(np.std(r_)); res.append(np.interp(yg, y[m].values, r_))
        R_ = np.array(res)
        cadj = np.nanmean([np.corrcoef(R_[i], R_[i+1])[0, 1] for i in range(len(R_)-1)]) if len(R_) > 1 else np.nan
        print(f'  R={t*c:.2e}: shocked-wind density residual std per track {np.mean(std):.3f} (min {np.min(std):.3f}, max {np.max(std):.3f}); '
              f'theta-averaged {np.std(R_.mean(0)):.3f}; adjacent-track corr {cadj:+.2f}; {len(std)} tracks')


def bm_wind(chi, Gsh2, n1):
    """Blandford & McKee (1976) k = 2 (m = 3 - k = 1) profiles behind a shock of Lorentz factor
    Gamma_sh^2 = Gsh2 in an upstream of comoving density n1 (rho0' units at the shock radius):
    Gamma^2 = Gsh2/(2 chi), p = (2/3) n1 Gsh2 chi^-3/2, n' = 2 sqrt2 n1 Gamma_sh chi^-1 (h = chi^-3/2, g = chi^-1),
    chi = (1 + 4 Gsh2)(1 - r/(c t)) = 1 + 4 Gsh2 (1 - r/R_sh) (chi = 1 at the shock, R_sh = c t (1 - 1/(4 Gsh2))."""
    chi = np.maximum(chi, 1.)
    return dict(G=np.sqrt(0.5*Gsh2/chi + 1.), p=2/3*n1*Gsh2*chi**-1.5, rho=2*np.sqrt(2)*n1*np.sqrt(Gsh2)/chi)


def _fs_bm(e):
    """Forward shock for the BM comparison: the steepest Gamma drop ahead of the CD (as in
    shock_profile). After crossing the outermost 'hot' cell is a large, partly swept upstream cell
    (Gamma ~ 3, up to ~1e-3 R wide while the shocked layer is ~R/4Gamma^2), so it cannot set R_sh.
    Returns (index of the last downstream cell, R_sh in ls = its outer edge, Gamma_sh^2 = 2 x the
    peak Gamma of the 5 cells behind it: the last downstream cell is already part of the smeared
    shock, and averaging it in biased Gamma_sh^2 ~10% low)."""
    icd = e.index[e.ej].max()
    w = e.loc[icd+1:]
    jfs = w.index[np.argmax(-np.diff(np.r_[w.G.values, 1.0]))]
    Gd = e.G.loc[max(jfs-4, icd+1):jfs].max()
    return jfs, e.x[jfs] + e.dx[jfs]/2, 2*Gd**2


def _detrended_scatter(x, v):
    """std of v about a quadratic in x (cell-to-cell scatter, smooth offset removed)"""
    return np.std(v - np.polyval(np.polyfit(x, v, 2), x)) if len(x) > 6 else np.nan


def long1d(run, figdir, ndump=40):
    """Long-term checks on one track (a 1D run, or the axis of a 2D one), from the coasting shell
    through RS crossing to deceleration, on ~ndump log-spaced dumps:
      stability    energy drift, cell count, Gamma of the unshocked shell (should stay Gamma_0) and
                   its density against the coasting rho0' (R0/r)^2, the wind ahead of the FS left
                   at rest (max Gamma - 1, max p/p_wind, max |rho/rho_wind - 1| beyond the FS cell)
      crossing     (R < 0.8 R_cross, measured) sim/self-similar - 1 behind the RS, at the CD, behind
                   the FS (rs_selfsimilar.profiles) and the detrended shocked-wind scatter
      decelerating (R > 1.5 R_cross) BM76 k = 2: E_eff/E_iso from Gamma behind the FS
                   (Gamma_sh^2 = 9 E/(8 pi A c^2 R)), then the profile shape sim/BM - 1 in chi bins
                   with Gamma_sh set by the measured FS, and the detrended scatter of ln rho, ln p
                   against ln chi
    Writes long1d_<run>.png (time series) and long1d_bm_<run>.png (BM profiles after crossing)."""
    import rs_selfsimilar as ss
    os.makedirs(figdir, exist_ok=True)
    sol = _sol()
    n4f = lambda r: (R0/c/r)**2
    n1f = lambda r: A/(r*c)**2/rho0
    fs = dumps(run); ts = np.array([float(open(f).readlines()[1].split()[0]) for f in fs])
    sel = np.unique(np.searchsorted(ts, np.logspace(np.log10(ts[1]), np.log10(ts[-1]), ndump)).clip(0, len(ts)-1))
    rows = []
    E0 = (load(fs[0]).eval('tau*dV')).sum()
    for k in sel:
        d = load(fs[k]); t = ts[k]
        e = d[d.j == d.j.min()].sort_values('x').reset_index(drop=True)
        st = track_stats(e)
        r = dict(_k=k, t=t, R=st['R_FS']*c, ncell=len(d), dE=(d.tau*d.dV).sum()/E0 - 1, f_un=st.get('f_un', np.nan))
        # unshocked shell (tail cell and RS front cell left out), before crossing only
        if np.isfinite(st.get('R_RS', np.nan)) and st.get('f_un', 0) > 0.01:
            un = e[e.ej & (e.x + e.dx/2 < st['R_RS'])]
            un = un.iloc[1:-1] if len(un) > 4 else un.iloc[0:0]
            if len(un):
                r['shell_G'] = np.median(un.G)/G0 - 1
                r['shell_rho'] = np.median(un.rho/((R0/c)/un.x)**2) - 1
        # wind ahead of the FS cell
        if e.hot.any():
            up = e.loc[e.index[e.hot].max()+2:]
            if len(up):
                rw = A/(up.x*c)**2/rho0
                r['up_G'] = (up.G - 1).max()
                r['up_p'] = (up.p/np.maximum(eta_w*rw, P_FLOOR)).max()      # the floor overtakes p_w ~ r^-2 late
                r['up_rho'] = np.abs(up.rho/rw - 1).max()
        rows.append(r)
    s = pd.DataFrame(rows)
    s['f_un'] = s.f_un.cummin()
    crossed = s[s.f_un < 0.01]
    Rx = crossed.R.iloc[0] if len(crossed) else np.inf
    for q in ('shell_G', 'shell_rho'):
        if q in s: s.loc[s.f_un < 0.01, q] = np.nan
    for i, r in s.iterrows():
        d = load(fs[int(r._k)]); t = r.t
        e = d[d.j == d.j.min()].sort_values('x').reset_index(drop=True)
        if r.R < 0.8*Rx and r.f_un < 0.95:
            an = ss.profiles(sol, t, n4f, n1f, npt=2000)
            sp = shock_profile(e)
            if sp:
                a3, a2 = an['shocked ejecta'], an['shocked wind']
                for key, val in (('G_RS', a3[2][0]), ('G_CD', a3[2][-1]), ('G_FS', a2[2][-1]),
                                 ('p_RS', a3[3][0]), ('p_CD', a3[3][-1]), ('p_FS', a2[3][-1])):
                    s.loc[i, 'ss_' + key] = sp[key]/val - 1
            try:
                nd = _noise_dump(e, t, sol)
                s.loc[i, 'scatter_rho'] = nd.get('w_rho', np.nan)
                s.loc[i, 'scatter_p'] = nd.get('w_p', np.nan)
            except Exception:
                pass
        elif r.R > 1.5*Rx:
            jfs, Rsh, Gsh2 = _fs_bm(e)
            n1 = A/(Rsh*c)**2/rho0
            s.loc[i, 'bm_Eeff'] = Gsh2/(9*Eiso/(8*np.pi*A*c**2*Rsh*c))
            s.loc[i, 'R_sh/R_hot'] = Rsh*c/r.R
            chi = 1 + 4*Gsh2*(1 - e.x/Rsh)
            sw = e[(~e.ej) & e.hot & (chi > 1.2)]
            ch = chi[sw.index]
            bm = bm_wind(ch.values, Gsh2, n1)
            for lo, hi in ((1.2, 3), (3, 10), (10, 100)):
                m = ((ch >= lo) & (ch < hi)).values
                for q in ('G', 'p', 'rho'):
                    s.loc[i, f'bm_{q}_{lo:g}'] = np.median(sw[q].values[m]/bm[q][m]) - 1 if m.sum() else np.nan
            chi_cd = chi[e.index[e.ej].max()] if e.ej.any() else np.inf
            s.loc[i, 'chi_CD'] = chi_cd
            # scatter away from the CD, whose density wall is structure (memory of the crossing), not noise
            m = (ch < chi_cd/1.5).values
            lc = np.log(ch.values[m])
            s.loc[i, 'scatter_rho'] = _detrended_scatter(lc, np.log(sw.rho.values[m]))
            s.loc[i, 'scatter_p'] = _detrended_scatter(lc, np.log(sw.p.values[m]))
    pd.set_option('display.width', 250); pd.set_option('display.max_columns', 40)
    f3 = lambda x: f'{x:.3g}'
    print(f'{run}: measured crossing R_x = {Rx:.3e} cm; {len(s)} dumps')
    cols = ['R', 'ncell', 'dE', 'f_un', 'shell_G', 'shell_rho', 'up_G', 'up_p', 'up_rho', 'scatter_rho', 'scatter_p']
    print(s[[k for k in cols if k in s]].to_string(index=False, float_format=f3))
    ssc = [k for k in s if k.startswith('ss_')]
    if ssc:
        print('crossing phase: sim/self-similar - 1')
        print(s[['R'] + ssc].dropna().to_string(index=False, float_format=f3))
    if 'bm_Eeff' in s:
        bmc = [k for k in s if k.startswith('bm_')] + ['chi_CD']
        print('deceleration: BM76 k=2 (E_eff/E_iso from Gamma behind the FS; shape sim/BM - 1 with the measured Gamma_sh)')
        print(s[['R'] + bmc].dropna(subset=['bm_Eeff']).to_string(index=False, float_format=f3))

    name = os.path.basename(run.rstrip('/'))
    fig, ax = plt.subplots(2, 3, figsize=(15, 7))
    R = s.R
    ax[0, 0].semilogx(R, s.dE, 'k.-'); ax[0, 0].set_ylabel('E/E0 - 1')
    ax[0, 1].semilogx(R, s.ncell, 'k.-'); ax[0, 1].set_ylabel('cells')
    for q, lab in (('shell_G', r'$\Gamma/\Gamma_0-1$'), ('shell_rho', r"$\rho'/\rho'_{coast}-1$")):
        if q in s: ax[0, 2].semilogx(R, s[q], '.-', label=lab)
    ax[0, 2].legend(fontsize=7); ax[0, 2].set_ylabel('unshocked shell')
    for q, lab in (('up_G', r'max $\Gamma-1$'), ('up_p', r'max $p/p_w$'), ('up_rho', r'max $|\rho/\rho_w-1|$')):
        if q in s: ax[1, 0].loglog(R, np.maximum(s[q], 1e-12), '.-', label=lab)
    ax[1, 0].legend(fontsize=7); ax[1, 0].set_ylabel('wind ahead of the FS')
    for q in ssc:
        ax[1, 1].semilogx(R, s[q], '.-', label=q[3:])
    for q in ('bm_G_1.2', 'bm_p_1.2', 'bm_rho_1.2'):
        if q in s: ax[1, 1].semilogx(R, s[q], 'x--', label=q)
    if 'bm_Eeff' in s: ax[1, 1].semilogx(R, s.bm_Eeff - 1, 'k+--', label='E_eff/E_iso - 1')
    ax[1, 1].axhline(0, c='0.6', lw=0.5); ax[1, 1].set_ylim(-0.5, 0.5); ax[1, 1].legend(fontsize=6, ncol=2)
    ax[1, 1].set_ylabel('sim/analytic - 1 (self-similar | BM76)')
    for q in ('scatter_rho', 'scatter_p'):
        if q in s: ax[1, 2].semilogx(R, s[q], '.-', label=q)
    ax[1, 2].legend(fontsize=7); ax[1, 2].set_ylabel('shocked-wind detrended scatter')
    for a in ax.flat:
        if np.isfinite(Rx): a.axvline(Rx, c='r', lw=0.6, ls=':')
        a.set_xlabel(r'$R_{FS}$ [cm]')
    fig.tight_layout(); fn = os.path.join(figdir, f'long1d_{name}.png'); fig.savefig(fn, dpi=130); plt.close(fig)
    print('figure:', os.path.abspath(fn))
    late = s[s.R > 1.5*Rx]
    if len(late):
        pick = late.iloc[np.unique(np.linspace(0, len(late)-1, 4).astype(int))]
        fig, ax = plt.subplots(1, 3, figsize=(15, 4))
        for _, r in pick.iterrows():
            d = load(fs[int(r._k)]); e = d[d.j == d.j.min()].sort_values('x').reset_index(drop=True)
            jfs, Rsh, Gsh2 = _fs_bm(e)
            chi = 1 + 4*Gsh2*(1 - e.x/Rsh); n1 = A/(Rsh*c)**2/rho0
            m = (chi > 0.3) & (chi < 1e3)
            cc = np.logspace(0, 3, 200); bm = bm_wind(cc, Gsh2, n1)
            for a, q in zip(ax, ('G', 'p', 'rho')):
                l, = a.loglog(chi[m], e[q][m], '.', ms=3, label=f'R={r.R:.2e}')
                a.loglog(cc, bm[q], '-', c=l.get_color(), lw=0.8)
                if e.ej.any(): a.axvline(chi[e.index[e.ej].max()], c=l.get_color(), lw=0.5, ls=':')
        for a, q in zip(ax, (r'$\Gamma$', r"$p/\rho_0' c^2$", r"$\rho'/\rho_0'$")):
            a.set_xlabel(r'$\chi$ (BM76, $\Gamma_{sh}$ from the measured FS)'); a.set_ylabel(q)
        ax[0].legend(fontsize=7); ax[0].set_title('points: simulation, lines: BM76 k=2, dotted: CD', fontsize=8)
        fig.tight_layout(); fn = os.path.join(figdir, f'long1d_bm_{name}.png'); fig.savefig(fn, dpi=130); plt.close(fig)
        print('figure:', os.path.abspath(fn))
    return s


def front_resolution(e, t, q=None, R_x=7.9e14):
    """Forward-shock front and the observer-time resolution of emission computed from the cells
    behind it (one track, e sorted by x). No emission is computed: only onset times.
    A shocked-wind cell k (counted from the outermost hot cell inward, lab mass m_k, mass m_cum
    outside it, total swept wind mass M) was swept when the shock was at r_on = R (1 - m_cum/M)
    (swept mass ~ r in a wind); it holds the wind from r_on - dr_on to r_on with
    dr_on/r_on = m_k/(M - m_cum). Its onset spans dT/T = q dr_on/r_on in observer time on the
    axis (T = t - R/c), q = dlnT/dlnR = 1 while Gamma_sh is constant (crossing), 2 once
    Gamma_sh^2 ~ 1/R (BM, k = 2). That is the time resolution a lightcurve built from that cell
    can have. Also the smeared front: the 'ramp' from the steepest Gamma drop (the shock) to the
    outer edge of the outermost hot cell, in R, in units of the CD-FS width, and its number of cells."""
    Rc = (e.x[e.hot].max() + e.dx[e.hot].iloc[-1]/2)*c if e.hot.any() else np.nan
    if q is None:
        q = 1. if Rc < R_x else (2. if Rc > 1.5*R_x else 1.5)
    icd = e.index[e.ej].max()
    ihot = e.index[e.hot].max()
    w = e.loc[icd+1:]
    jfs = w.index[np.argmax(-np.diff(np.r_[w.G.values, 1.0]))]
    Gd = e.G.loc[max(jfs-4, icd+1):jfs].max()
    x_sh = e.x[jfs] + e.dx[jfs]/2
    x_hot = e.x[ihot] + e.dx[ihot]/2
    x_cd = e.x[icd] + e.dx[icd]/2
    sw = e.loc[icd+1:ihot].iloc[::-1]                  # shocked wind, front first
    m = (sw.D*sw.dV).values
    M = m.sum()
    mcum = np.cumsum(m) - m                            # mass outside each cell
    rel = m/(M - mcum)                                 # dr_on/r_on
    r_on = 1 - (mcum + m/2)/M                          # r_on/R
    rec = r_on > 0.5
    Gsh2 = 2*Gd**2
    T = Rc/(2*q*Gsh2*c)                                # R/(2 Gsh^2 c) coasting, R/(4 Gsh^2 c) BM k=2
    nb = min(len(sw), ihot - jfs + 3)
    return dict(R=Rc, q=q, T=T, Gd=Gd, ramp_R=(x_hot - x_sh)/(x_hot), ramp_layer=(x_hot - x_sh)/(x_sh - x_cd),
                n_ramp=ihot - jfs, n_wind=len(sw), dT_ramp=q*(x_hot - x_sh)/x_hot,
                dT_front=q*rel[:nb].max(), dT_med=q*np.median(rel[rec]), dT_max=q*rel[rec].max(),
                n_recent=int(rec.sum()), per_dex=rec.sum()/(q*np.log10(2.)))


def front_table(runs, R_list=(3e13, 1e14, 3e14, 3e15, 1e16), nd=5):
    """front_resolution averaged over nd dumps around each R, per run, plus the cost."""
    print('dT/T = observer-time span of one cell\'s onset (q dr_on/r_on); "front" = worst of the cells from the shock to the outermost hot one,')
    print('"recent" = cells swept in the last factor 2 in radius (median, max, cells per decade of T); ramp = smeared shock (steepest drop -> outer hot edge)')
    for run in runs:
        fs = dumps(run)
        if not fs: print(f'{run}: no dumps'); continue
        ts = np.array([float(open(f).readlines()[1].split()[0]) for f in fs])
        info = os.path.join(run, 'run_info.txt'); wall = ''
        if os.path.exists(info):
            ww = [l for l in open(info) if 'wall=' in l]
            if ww: wall = ww[-1].split('wall=')[1].strip()
        print(f'== {run}  (wall {wall})')
        print('     R [cm]  q  T_obs [s]  Gamma_d | ramp/R    ramp/layer n_ramp | dT/T: ramp    front   recent med/max   | cells: wind recent  /dex')
        for Rq in R_list:
            k = np.argmin(abs(ts*c - Rq))
            if abs(ts[k]*c/Rq - 1) > 0.3: continue
            rows = []
            for kk in range(max(k - nd//2, 0), min(k + nd//2 + 1, len(fs))):
                d = load(fs[kk]); e = d[d.j == d.j.min()].sort_values('x').reset_index(drop=True)
                try: rows.append(front_resolution(e, ts[kk]))
                except Exception: pass
            if not rows: continue
            a = pd.DataFrame(rows).mean()
            print(f'  {a.R:.2e} {a.q:3.1f} {a["T"]:9.3g} {a.Gd:7.1f} | {a.ramp_R:.2e} {a.ramp_layer:9.3f} {a.n_ramp:5.1f}  | {a.dT_ramp:.1e} {a.dT_front:.1e}  {a.dT_med:.1e}/{a.dT_max:.1e} | {a.n_wind:5.0f} {a.n_recent:5.0f} {a.per_dex:5.0f}')


def compare(runA, runB, figdir, R_list=(1e13, 1e14, 3e14, 6e14, 3e15, 1e16, 1.5e16)):
    """Two runs of the same set-up (e.g. pure 1D vs the one-track 2D run) on the axis track.
    Global quantities: series() of both, B interpolated in log t onto A's dump times; relative
    differences at the radii of R_list. Crossing radius and post-crossing dlnG2/dlnR of each.
    Profiles: at each radius of R_list, Gamma, rho' and p of both runs on a common grid in r/R_FS
    over the shocked region (RS front, or the ejecta tail after crossing, to the FS); median and
    max |A/B - 1|. One overlay figure (A points, B line) at 4 of the radii."""
    sA, sB = series(runA), series(runB)
    for s in (sA, sB):
        s['R_FS_cm'] = s.R_FS*c
        s['E_rel'] = s.E/s.E.iloc[0] - 1
    keys = ['R_FS', 'R_CD', 'R_RS', 'f_un', 'G_CD', 'G3', 'G2', 'Gmax']
    lt = np.log(sB.t.values)
    print(f'compare {runA} (A) vs {runB} (B): A/B - 1 at matched lab time (E: E/E0 - 1 of each)')
    print('     R [cm]  ' + ' '.join(f'{k:>9s}' for k in keys) + '    E_A        E_B       ncell A/B')
    for Rq in R_list:
        i = np.argmin(abs(sA.R_FS_cm - Rq))
        if abs(sA.R_FS_cm.iloc[i]/Rq - 1) > 0.3: continue
        row = []
        for k in keys:
            b = np.interp(np.log(sA.t.iloc[i]), lt, sB[k].values)
            a = sA[k].iloc[i]
            row.append(a/b - 1 if b != 0 and np.isfinite(a) and np.isfinite(b) else np.nan)
        nb = np.interp(np.log(sA.t.iloc[i]), lt, sB.ncell.values)
        Eb = np.interp(np.log(sA.t.iloc[i]), lt, sB.E_rel.values)
        print(f'  {sA.R_FS_cm.iloc[i]:.2e}  ' + ' '.join(f'{v:+9.2e}' for v in row) + f'  {sA.E_rel.iloc[i]:+.2e}  {Eb:+.2e}  {sA.ncell.iloc[i]:.0f}/{nb:.0f}')
    for lab, s in (('A', sA), ('B', sB)):
        cr = s[s.crossed]
        Rx = cr.R_FS_cm.iloc[0] if len(cr) else np.nan
        post = s[s.R_FS_cm > 1.5*Rx]
        sl = np.polyfit(np.log(post.R_FS_cm), np.log(post.G2**2), 1)[0] if len(post) > 3 else np.nan
        pre = s[(s.f_un > 0.2) & (s.f_un < 0.8)]
        print(f'  {lab}: crossing R_FS = {Rx:.4e} cm, Gamma_CD while crossing {pre.G_CD.median():.2f}, '
              f'dlnG2^2/dlnR after 1.5 R_x {sl:+.4f}, max |E/E0-1| {np.max(np.abs(s.E_rel)):.2e}')
    # profiles
    fA, fB = dumps(runA), dumps(runB)
    tA = np.array([float(open(f).readlines()[1].split()[0]) for f in fA])
    tB = np.array([float(open(f).readlines()[1].split()[0]) for f in fB])
    print('profiles on the shocked region, |A/B - 1| median / max  (B interpolated at A\'s r/R_FS; dumps at matched t)')
    show = []
    for Rq in R_list:
        i = np.argmin(abs(tA*c - Rq)); k = np.argmin(abs(tB - tA[i]))
        if abs(tA[i]*c/Rq - 1) > 0.3: continue
        eA = load(fA[i]); eA = eA[eA.j == eA.j.min()].sort_values('x').reset_index(drop=True)
        eB = load(fB[k]); eB = eB[eB.j == eB.j.min()].sort_values('x').reset_index(drop=True)
        out = []
        for e in (eA, eB):
            jfs, xfs, _ = _fs_bm(e)
            shej = e[e.shej]
            xin = shej.x.min() if len(shej) else e[e.ej].x.min()
            out.append((e, xfs, xin))
        (eA, xA, inA), (eB, xB, inB) = out
        lo = max(inA/xA, inB/xB); m = (eA.x/xA > lo) & (eA.x/xA < 1 - 2*eA.dx/xA)
        res = []
        for col in ('G', 'rho', 'p'):
            b = np.interp(eA.x[m]/xA, eB.x/xB, eB[col])
            r = abs(eA[col][m]/b - 1)
            res.append((np.median(r), np.max(r)))
        print(f'  R={tA[i]*c:.2e} (dt/t {tB[k]/tA[i]-1:+.1e}, R_FS A/B-1 {xA/xB*tB[k]/tA[i]-1:+.1e}, {m.sum()} cells): ' +
              '  '.join(f'{n} {a:.1e}/{b:.1e}' for n, (a, b) in zip(('Gamma', "rho'", 'p'), res)))
        show.append((tA[i], eA, xA, eB, xB, lo))
    if figdir and show:
        os.makedirs(figdir, exist_ok=True)
        sel = show[1::max(1, len(show)//4)][:4] if len(show) > 4 else show
        fig, ax = plt.subplots(3, len(sel), figsize=(3.6*len(sel), 8), squeeze=False)
        for k_, (t, eA, xA, eB, xB, lo) in enumerate(sel):
            for r_, (col, lab) in enumerate((('G', r'$\Gamma$'), ('rho', r"$\rho'/\rho_0'$"), ('p', r"$p/\rho_0' c^2$"))):
                a_ = ax[r_, k_]
                wB = (eB.x/xB > lo - 0.3*(1 - lo)) & (eB.x/xB < 1 + 0.3*(1 - lo))
                wA = (eA.x/xA > lo - 0.3*(1 - lo)) & (eA.x/xA < 1 + 0.3*(1 - lo))
                a_.plot(eB.x[wB]/xB, eB[col][wB], '-', c='0.5', lw=1.2, label=runB)
                a_.plot(eA.x[wA]/xA, eA[col][wA], 'o', ms=2, c='k', label=runA)
                a_.set_yscale('log'); a_.set_ylabel(lab)
            ax[2, k_].set_xlabel(r'$r/R_{\rm FS}$')
            ax[0, k_].text(0.03, 0.05, f'R = {t*c:.1e} cm', transform=ax[0, k_].transAxes, fontsize=8)
        ax[0, 0].legend(frameon=False, fontsize=7)
        fig.tight_layout(); fn = os.path.join(figdir, f'compare_{os.path.basename(runA.rstrip("/"))}_{os.path.basename(runB.rstrip("/"))}.png')
        fig.savefig(fn, dpi=140); plt.close(fig)
        print('figure:', os.path.abspath(fn))


def maps(run, figdir, nshow=4):
    fs = dumps(run)
    idx = np.unique(np.linspace(0, len(fs)-1, nshow+1).astype(int))
    pick = [fs[k] for k in (idx[1:] if len(idx) > 1 else idx)]
    fig, ax = plt.subplots(2, len(pick), figsize=(3.4*len(pick), 6), squeeze=False)
    for k, f in enumerate(pick):
        d = load(f); t = d.t.iloc[0]
        a = track_stats(d[d.j == 0]); Rf = a['R_FS']
        G2 = a['G2'] if np.isfinite(a['G2']) else G0
        w = Rf/(2*G2**2)                     # shocked-wind layer scale R/(2 Gamma^2)
        e0 = d[d.j == 0]
        ytail = min((Rf - (e0.x - e0.dx/2).min())/w, 60.)
        y = (d.x - Rf)/w
        s = d[(y > -1.1*ytail) & (y < 3.)]
        ys = (s.x - Rf)/w
        for row, (q, lab, kw) in enumerate((('G', r'$\Gamma$', dict(cmap='viridis')),
                                            ('rho', r'$\log_{10}\rho/\rho_0$', dict(cmap='magma')))):
            v = s.G if q == 'G' else np.log10(s.rho)
            sc = ax[row, k].scatter(s.y, ys, c=v, s=6, marker='s', lw=0, **kw)
            ax[row, k].axvline(thj, c='k', lw=0.6, ls=':')
            plt.colorbar(sc, ax=ax[row, k], label=lab)
            ax[row, k].set_xlabel(r'$\theta$')
            ax[row, k].set_ylabel(r'$(r - R_{FS})\,2\Gamma_2^2/R_{FS}$')
        ax[0, k].set_title(f't = {t:.3g} s, R_FS = {Rf*c:.3g} cm', fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(figdir, 'maps.png'), dpi=150)


def main(run, figdir):
    os.makedirs(figdir, exist_ok=True)
    s = series(run)
    s['R_FS_cm'] = s.R_FS*c
    with pd.option_context('display.width', 220, 'display.max_columns', 30):
        cols = ['t', 'R_FS_cm', 'R_CD', 'R_RS', 'f_un', 'G3', 'G_CD', 'G2', 'Gmax', 'E', 'ncell', 'core_dRFS', 'core_dGej']
        print(s[cols].iloc[::max(1, len(s)//20)].to_string(index=False, float_format=lambda v: f'{v:.4g}'))
    print(f'\nR_dec (thin) = {R_dec:.3e} cm; analytic: G3 = {G3_an}, R_cross = {R_cross_an:.2e} cm')
    E_ref = Eiso if load(dumps(run)[0]).attrs['pure1d'] else Eiso*(1-np.cos(thj))/2
    print(f'energy: E(t0) = {s.E.iloc[0]:.4e} erg (expected {E_ref:.4e}: E_iso in pure 1D, Eiso(1-cos th_j)/2 in 2D);'
          f' max |E/E0 - 1| = {np.max(np.abs(s.E/s.E.iloc[0] - 1)):.2e}')
    cr = s[s.crossed]
    if len(cr):
        tc, Rc = cr.t.iloc[0], cr.R_FS_cm.iloc[0]
        print(f'RS crossing (axis, unshocked ejecta < 1%): t = {tc:.4e} s, R_FS = {Rc:.3e} cm '
              f'({Rc/R_cross_an:.2f} x analytic)')
        pre = s[(s.f_un > 0.2) & (s.f_un < 0.8)]
        if len(pre):
            print(f'while crossing (20-80% unshocked): Gamma at the contact median {pre.G_CD.median():.1f} '
                  f'(range {pre.G_CD.min():.1f}-{pre.G_CD.max():.1f}); G3 {pre.G3.median():.1f}, G2 {pre.G2.median():.1f} '
                  f'| planar (KG03 jumps) {G3_an:.1f}, BM76 shocked wind (Granot 2012) {G_CD_BM:.1f}')
            q = pre.dropna(subset=['sp_p_RS'])
            if len(q):
                med = lambda x: np.nanmedian(x)
                print(f'  structure (3-cell means): Gamma behind RS / CD / behind FS = {med(q.sp_G_RS):.1f} / {med(q.sp_G_CD):.1f} / {med(q.sp_G_FS):.1f}; '
                      f'p_CD/p_RS = {med(q.sp_p_CD/q.sp_p_RS):.3f}, p_FS/p_RS = {med(q.sp_p_FS/q.sp_p_RS):.3f}')
                print(f'  vs BM76 shocked wind: Gamma_CD/Gamma_FS = {med(q.sp_G_CD/q.sp_G_FS):.3f} (1.06), p_CD/p_FS = {med(q.sp_p_CD/q.sp_p_FS):.3f} ({BM_PCD_PFS})')
                print(f'  Rankine-Hugoniot (KG03) residuals, median: RS p {med(q.sp_RH_RS_p):+.3f} n {med(q.sp_RH_RS_n):+.3f}; '
                      f'FS p {med(q.sp_RH_FS_p):+.3f} n {med(q.sp_RH_FS_n):+.3f}; f measured {med(q.sp_f_meas):.4g} (setup {F_CONTRAST:.4g})')
        post = s[s.R_FS_cm > 1.5*Rc]
        if len(post) > 3:
            sl = np.polyfit(np.log(post.R_FS_cm), np.log(post.Gmax), 1)[0]
            ok = post.G2.notna()
            sl2 = np.polyfit(np.log(post.R_FS_cm[ok]), np.log(post.G2[ok]), 1)[0] if ok.sum() > 3 else np.nan
            print(f'after crossing (R > 1.5 R_cross, {post.R_FS_cm.iloc[0]:.2e}-{post.R_FS_cm.iloc[-1]:.2e} cm): '
                  f'dlnG2/dlnR = {sl2:.3f}, dlnGmax/dlnR = {sl:.3f} (BM wind: -0.5)')
    else:
        print(f'RS has not crossed by the last dump (f_un = {s.f_un.iloc[-1]:.3f} at R_FS = {s.R_FS_cm.iloc[-1]:.3e} cm)')
    print(f'core tracks (theta < {thj-0.03:.2f}): max spread of R_FS {np.nanmax(s.core_dRFS):.2e}, of the ejecta Gamma {np.nanmax(s.core_dGej):.2e}')

    fig, ax = plt.subplots(1, 4, figsize=(17, 3.6))
    ax[0].loglog(s.R_FS_cm, s.Gmax, label=r'max $\Gamma$ (axis)')
    ax[0].loglog(s.R_FS_cm, s.G3, label=r'$\Gamma_3$ (shocked ejecta; all ejecta once crossed)')
    ax[0].loglog(s.R_FS_cm, s.G2, label=r'$\Gamma_2$ (shocked wind)')
    pre = ~s.crossed
    ax[0].loglog(s.R_FS_cm[pre], s.G_CD[pre], 'k--', lw=0.9, label=r'$\Gamma$ at the contact')
    ax[0].axhline(G3_an, c='k', ls=':', lw=0.8)
    ax[0].axhline(G_CD_BM, c='C4', ls=':', lw=0.8)
    ax[0].axvline(R_cross_an, c='k', ls='--', lw=0.8)
    rr = np.logspace(np.log10(R_cross_an), np.log10(s.R_FS_cm.max()), 20)
    ax[0].loglog(rr, G3_an*(rr/R_cross_an)**-0.5, 'k-', lw=0.6, label=r'$\propto R^{-1/2}$')
    ax[0].set_xlabel(r'$R_{FS}$ [cm]'); ax[0].set_ylabel(r'$\Gamma$'); ax[0].legend(frameon=False, fontsize=7)
    ax[1].semilogx(s.R_FS_cm, s.f_un)
    ax[1].axvline(R_cross_an, c='k', ls='--', lw=0.8)
    if s.crossed.any():
        Rc_sim = s.R_FS_cm[s.crossed].iloc[0]
        for a_ in ax[:2]: a_.axvline(Rc_sim, c='C3', ls='-', lw=0.8, alpha=0.6)
    ax[1].set_xlabel(r'$R_{FS}$ [cm]'); ax[1].set_ylabel('unshocked ejecta fraction (axis)')
    ax[2].semilogx(s.t, s.E/s.E.iloc[0] - 1)
    ax[2].set_xlabel('t [s]'); ax[2].set_ylabel(r'$E/E_0 - 1$ (box)')
    q = s[~s.crossed].dropna(subset=['sp_p_RS'])
    if len(q):
        ax[3].semilogx(q.R_FS_cm, q.sp_p_CD/q.sp_p_RS, label=r'$p_{CD}/p_{RS}$')
        ax[3].semilogx(q.R_FS_cm, q.sp_p_FS/q.sp_p_RS, label=r'$p_{FS}/p_{RS}$')
        ax[3].semilogx(q.R_FS_cm, q.sp_p_CD/q.sp_p_FS, label=r'$p_{CD}/p_{FS}$')
        ax[3].semilogx(q.R_FS_cm, q.sp_G_CD/q.sp_G_FS, label=r'$\Gamma_{CD}/\Gamma_{FS}$')
        ax[3].axhline(BM_PCD_PFS, c='C2', ls=':', lw=0.8); ax[3].axhline(BM_GCD_GFS, c='C3', ls=':', lw=0.8)
        ax[3].axhline(1., c='k', lw=0.5)
        ax[3].set_xlabel(r'$R_{FS}$ [cm]'); ax[3].set_ylabel('shocked-region structure (axis)')
        ax[3].legend(frameon=False, fontsize=7)
    fig.tight_layout(); fig.savefig(os.path.join(figdir, 'tophat_axis.png'), dpi=150)
    maps(run, figdir)
    s.to_csv(os.path.join(figdir, 'tophat_series.csv'), index=False)
    print('figures in', os.path.abspath(figdir))


if __name__ == '__main__':
    if len(sys.argv) > 2 and sys.argv[1] == 'noise':           # check_tophat.py noise <run> [<run> ...]
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        Rw = [float(x) for x in os.environ.get('CHECK_NOISE_R', '3e13,1.05e14').split(',')]
        noise_table(sys.argv[2:], Rmin=Rw[0], Rmax=Rw[1])
        raise SystemExit
    if len(sys.argv) > 2 and sys.argv[1] == 'front':           # check_tophat.py front <run> [<run> ...]
        Rl = [float(x) for x in os.environ.get('CHECK_FRONT_R', '3e13,1e14,3e14,3e15,1e16').split(',')]
        front_table(sys.argv[2:], R_list=Rl)
        raise SystemExit
    if len(sys.argv) > 3 and sys.argv[1] == 'compare':         # check_tophat.py compare <runA> <runB> [figdir]
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        compare(sys.argv[2], sys.argv[3], sys.argv[4] if len(sys.argv) > 4 else None)
        raise SystemExit
    if len(sys.argv) > 2 and sys.argv[1] == 'long1d':          # check_tophat.py long1d <run> [figdir]
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        long1d(sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else os.path.join(sys.argv[2], 'figs'))
        raise SystemExit
    if len(sys.argv) > 2 and sys.argv[1] == 'coherence':       # check_tophat.py coherence <run> [th_core] [every]
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        track_coherence(sys.argv[2], float(sys.argv[3]) if len(sys.argv) > 3 else None, int(sys.argv[4]) if len(sys.argv) > 4 else 1)
        raise SystemExit
    run = sys.argv[1]
    main(run, sys.argv[2] if len(sys.argv) > 2 else os.path.join(run, 'figs'))
