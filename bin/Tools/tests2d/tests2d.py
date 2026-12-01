"""
Analysis of the 2D validation runs (hpc/tests2d): GAMMA paper (Ayache+2022) Sect. 3.2-3.3
plus a Blandford-McKee wedge on the axis.

  python tests2d.py isen   <figdir> [--angle deg] <run_N20> ...  L1 vs exact, planar isentropic wave
  python tests2d.py st     <figdir> <run> [<run> ...]          2D Riemann problem: map + x<->y mirror
  python tests2d.py bm     <figdir> <run_wedge> [<run_1track>] BM wedge: track spread, Gamma(t), R(t)
  python tests2d.py regress <run_a> <run_b>                    same problem, two codes: final-state diff
  python tests2d.py ident  <run_a> <run_b>                     byte comparison of every dump

A <run> is a run directory holding results/Last/phys*.out (text2d columns
t nact j i x y dx dy dlx dly rho vx vy p D sx sy tau trac Sd).
"""
import os, sys, glob, filecmp
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


# ----------------------------------------------------------------------------- I/O
def dumps(run):
    return sorted(glob.glob(os.path.join(run, 'results', 'Last', 'phys*.out')))


def load(path):
    df = pd.read_csv(path, sep=' ')
    df['lfac'] = 1. / np.sqrt(1. - df.vx**2 - df.vy**2)
    return df


def last(run):
    d = dumps(run)
    if not d:
        sys.exit(f'no dumps in {run}')
    return load(d[-1])


def to_grid(df, q, n, box):
    """cell-centre values of q -> n x n uniform grid over box (linear, nearest at the rim)"""
    from scipy.interpolate import griddata
    x0, x1, y0, y1 = box
    gx, gy = np.meshgrid(np.linspace(x0, x1, n), np.linspace(y0, y1, n))
    pts = np.c_[df.x, df.y]
    g = griddata(pts, df[q].values, (gx, gy), method='linear')
    bad = ~np.isfinite(g)
    if bad.any():
        g[bad] = griddata(pts, df[q].values, (gx[bad], gy[bad]), method='nearest')
    return gx, gy, g


# ----------------------------------------------------------------------------- isentropic
# isen2D_planar.cpp: rho_ref=1, p_ref=100, v_ref=0, alpha=1, L=0.3, gamma=5/3, angle=pi/4,
# simple wave with J- uniform: every C+ characteristic is a straight line carrying rho.
ISEN = dict(G=5./3., rho=1., p=100., alpha=1., L=0.3, angle=np.pi/4., box=(-1., 1., -1., 1.))
PAPER_T2 = {20: 1.94e-2, 50: 3.50e-3, 100: 9.31e-4, 300: 1.16e-4}


def isen_exact(s, t, P=ISEN, n0=400001):
    G, L = P['G'], P['L']
    K = P['p'] / P['rho']**G
    g1 = np.sqrt(G - 1.)
    cs = lambda r: np.sqrt(G*K*r**(G-1) / (1. + G/(G-1.)*K*r**(G-1)))
    Jm = lambda v, c: .5*np.log((1+v)/(1-v)) - np.log((g1+c)/(g1-c))/g1
    Jref = Jm(0., cs(P['rho']))
    s0 = np.linspace(-L, L, n0)
    r0 = P['rho']*(1. + P['alpha']*((s0/L)**2 - 1.)**4)
    c = cs(r0)
    T = np.exp(2*Jref)*((g1+c)/(g1-c))**(2./g1)
    v = (T-1.)/(T+1.)
    lam = (v+c)/(1.+v*c)
    st = s0 + lam*t
    assert np.all(np.diff(st) > 0), 'characteristics crossed: shock formed'
    out = np.full_like(s, P['rho'], dtype=float)
    m = (s > st[0]) & (s < st[-1])
    out[m] = np.interp(s[m], st, r0)
    return out


def cmd_isen(figdir, runs):
    P = ISEN
    x0, x1, y0, y1 = P['box']
    rows = []
    for run in runs:
        df = last(run)
        t = df.t.iloc[0]
        m = (df.x > x0) & (df.x < x1) & (df.y > y0) & (df.y < y1)
        d = df[m]
        s = d.x*np.cos(P['angle']) + d.y*np.sin(P['angle'])
        ex = isen_exact(s.values, t)
        dA = d.dx*d.dy
        L1 = np.sum(np.abs(d.rho - ex)*dA) / np.sum(dA)
        rows.append(dict(run=os.path.basename(run.rstrip('/')), path=run, t=t, ncell=len(df), L1=L1, dx=np.median(d.dx)))
    tab = pd.DataFrame(rows).sort_values('dx', ascending=False).reset_index(drop=True)
    tab['N_paper'] = np.rint(1.35/tab.dx).astype(int)
    tab['rate'] = np.r_[np.nan, np.diff(np.log(tab.L1))/np.diff(np.log(tab.dx))]
    tab['L1_paper'] = [PAPER_T2.get(n, np.nan) for n in tab.N_paper]
    print(tab.drop(columns='path').to_string(index=False, float_format=lambda v: f'{v:.3e}'))
    os.makedirs(figdir, exist_ok=True)
    fig, ax = plt.subplots(figsize=(4.5, 3.5))
    ax.loglog(tab.N_paper, tab.L1, 'o-', label='this run (planar)')
    pk = sorted(PAPER_T2)
    ax.loglog(pk, [PAPER_T2[k] for k in pk], 's--', label='paper Table 2')
    n = np.array(pk, float)
    ax.loglog(n, PAPER_T2[20]*(n/20)**-2, 'k:', lw=0.8, label=r'$\propto N^{-2}$')
    ax.set_xlabel('N (cells per 1.35)'); ax.set_ylabel(r'L1($\rho$)'); ax.legend(frameon=False)
    fig.tight_layout(); fn = os.path.join(figdir, 'isen_L1.png'); fig.savefig(fn, dpi=150)
    # profile along the propagation direction for the finest run
    df = last(tab.path.iloc[-1])
    t = df.t.iloc[0]
    s = (df.x*np.cos(P['angle']) + df.y*np.sin(P['angle'])).values
    yeff = (-df.x*np.sin(P['angle']) + df.y*np.cos(P['angle'])).values
    m = np.abs(yeff) < 0.05
    ss = np.linspace(-1.2, 1.5, 2000)
    fig, ax = plt.subplots(figsize=(4.5, 3.2))
    ax.plot(s[m], df.rho.values[m], '.', ms=2, label=f'sim, t={t:.3f}')
    ax.plot(ss, isen_exact(ss, t), 'k-', lw=0.8, label='exact')
    ax.set_xlabel(r'$x_{\rm eff}$'); ax.set_ylabel(r'$\rho$'); ax.legend(frameon=False)
    fig.tight_layout(); fig.savefig(os.path.join(figdir, 'isen_profile.png'), dpi=150)
    print('figures in', os.path.abspath(figdir))
    return tab


# ----------------------------------------------------------------------------- Riemann 2D
def cmd_st(figdir, runs):
    os.makedirs(figdir, exist_ok=True)
    fig, axs = plt.subplots(1, len(runs), figsize=(4.2*len(runs), 3.8), squeeze=False)
    for ax, run in zip(axs[0], runs):
        df = last(run)
        gx, gy, g = to_grid(df, 'rho', 600, (-1, 1, -1, 1))
        mir = np.mean(np.abs(g - g.T)) / np.mean(g)
        print(f'{os.path.basename(run.rstrip("/"))}: t={df.t.iloc[0]:.4f} ncell={len(df)} '
              f'mirror L1(rho(x,y)-rho(y,x))/<rho> = {mir:.3e}  rho in [{df.rho.min():.3e}, {df.rho.max():.3e}]')
        im = ax.imshow(np.log10(g), origin='lower', extent=(-1, 1, -1, 1), cmap='viridis')
        ax.set_title(os.path.basename(run.rstrip('/')), fontsize=8)
        fig.colorbar(im, ax=ax, label=r'$\log_{10}\rho$')
    fig.tight_layout(); fig.savefig(os.path.join(figdir, 'st2d_rho.png'), dpi=150)
    print('figures in', os.path.abspath(figdir))


# ----------------------------------------------------------------------------- BM wedge
# BMwedge.cpp: E=1e53 erg, n=1, k=0; x in light-seconds, t in s.
BM = dict(E=1e53, n=1., mp=1.67262192e-24, c=2.99792458e10, k=0.)


def bm_lfacsh2(t, P=BM):
    return P['E']*(17.-4.*P['k'])/(8.*np.pi*P['n']*P['mp']*P['c']**5*t**3)


def bm_track_stats(df):
    """per track: shock radius (outer edge of the pressure-peak cell: the BM pressure peaks at the
    shock; the outermost hot cell measured the size of the upstream cell instead) and peak Gamma"""
    out = []
    for j, d in df.groupby('j'):
        d = d.sort_values('i')
        k = d.p.values.argmax()
        rsh = d.x.values[k] + d.dx.values[k]/2.
        out.append(dict(j=j, nact=len(d), Rsh=rsh, Gmax=d.lfac.max(), th=d.y.iloc[0]))
    return pd.DataFrame(out)


def track_spread(df):
    """max over i of (max_j - min_j)/mean_j for rho, p, lfac, and max |vy|; tracks must share nact"""
    na = df.groupby('j').size()
    if na.nunique() != 1:
        return dict(same_nact=False, nact_range=(na.min(), na.max()))
    res = dict(same_nact=True)
    for q in ('rho', 'p', 'lfac', 'x'):
        a = df.pivot(index='i', columns='j', values=q).values
        res[q] = np.max((a.max(1) - a.min(1)) / np.abs(a.mean(1)))
    res['max|vy|'] = np.abs(df.vy).max()
    return res


P_E = BM['n']*BM['mp']*BM['c']**5      # tau [n mp c^2] * volume [ls^3] -> erg


def bm_profile_fig(figdir, run, nshow=4):
    """track-0 Gamma, p and D vs chi at a few dumps, against BM (1976)"""
    fs = dumps(run)
    pick = [fs[k] for k in np.unique(np.linspace(0, len(fs)-1, nshow).astype(int))]
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.4))
    for f in pick:
        df = load(f); d = df[df.j == df.j.min()].sort_values('x'); t = d.t.iloc[0]
        G2 = bm_lfacsh2(t); chi = (1 + 8*G2)*(1 - d.x/t)
        m = chi > 0.5
        an = dict(lfac=np.sqrt(np.maximum(0.5*G2/np.maximum(chi, 1), 0) + 1),
                  p=2/3*G2*np.maximum(chi, 1)**(-17/12), D=2*G2*np.maximum(chi, 1)**(-7/4))
        sim = dict(lfac=d.lfac, p=d.p, D=d.D)
        for a, q in zip(ax, ('lfac', 'p', 'D')):
            l, = a.loglog(chi[m], sim[q][m], '.', ms=3, label=f't={t:.3e}')
            cc = np.logspace(0, np.log10(chi[m].max()), 200)
            a.loglog(cc, np.interp(cc, chi[m][::-1], an[q][m][::-1]), '-', c=l.get_color(), lw=0.7)
    for a, q in zip(ax, (r'$\Gamma$', r'$p$', r'$D$')):
        a.set_xlabel(r'$\chi$ (BM similarity variable)'); a.set_ylabel(q)
    ax[0].legend(frameon=False, fontsize=7)
    fig.tight_layout(); fig.savefig(os.path.join(figdir, 'bm_profile.png'), dpi=150)


def bm_series(run):
    rows = []
    for f in dumps(run):
        df = load(f)
        st = bm_track_stats(df)
        sp = track_spread(df)
        d0 = df[df.j == df.j.min()]
        E0 = np.sum(d0.tau*((d0.x+d0.dx/2)**3 - (d0.x-d0.dx/2)**3))*4*np.pi/3*P_E   # isotropic equiv., erg
        rows.append(dict(t=df.t.iloc[0], Rsh0=st.Rsh.iloc[0], G0=st.Gmax.iloc[0], E0=E0, n0=len(d0),
                         Rsh_spread=(st.Rsh.max()-st.Rsh.min()), G_spread=(st.Gmax.max()-st.Gmax.min())/st.Gmax.mean(),
                         **{f'sp_{k}': v for k, v in sp.items() if k not in ('nact_range',)}))
    return pd.DataFrame(rows)


def cmd_bm(figdir, run, ref=None):
    os.makedirs(figdir, exist_ok=True)
    s = bm_series(run)
    G_an = np.sqrt(bm_lfacsh2(s.t)/2.)
    R_an = s.t*(1. - 1./(1. + 8.*bm_lfacsh2(s.t)))
    width = s.t/(2.*bm_lfacsh2(s.t))          # ~ BM shell width R/Gamma_sh^2 (light-seconds)
    s['G0/G_an'] = s.G0/G_an
    s['(R0-R_an)/width'] = (s.Rsh0 - R_an)/width
    sl = np.gradient(np.log(s.G0), np.log(s.t))
    s['dlnG/dlnt'] = sl
    with pd.option_context('display.width', 200, 'display.max_columns', 30):
        print(s.iloc[::max(1, len(s)//12)].to_string(index=False, float_format=lambda v: f'{v:.3e}'))
    ok = s['sp_same_nact'].astype(bool)
    print(f'\n{run}: {len(s)} dumps; tracks share nact in {ok.sum()}/{len(s)}')
    for q in ('rho', 'p', 'lfac', 'x'):
        c = f'sp_{q}'
        if c in s and ok.any():
            print(f'  max over dumps of track spread {q:5s}: {np.nanmax(s.loc[ok, c]):.3e}')
    if 'sp_max|vy|' in s:
        print(f'  max |vy| over all dumps: {np.nanmax(s["sp_max|vy|"]):.3e}')
    print(f'  energy (track 0): E(t0) = {s.E0.iloc[0]:.4e} erg (BM: {BM["E"]:.1e}); drift max |E/E(t0)-1| = {np.max(np.abs(s.E0/s.E0.iloc[0]-1)):.2e}'
          f'; cells on track 0: {s.n0.min()}..{s.n0.max()}')
    bm_profile_fig(figdir, run)
    late = s.t > s.t.iloc[0]*1.5
    fit = np.polyfit(np.log(s.t[late]), np.log(s.G0[late]), 1)[0] if late.sum() > 2 else np.nan
    print(f'  fitted dlnG/dlnt (t > 1.5 t0): {fit:.3f}  (BM: -1.5; peak Gamma is a single-cell max, so its pointwise derivative is noise)')
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.4))
    ax[0].loglog(s.t, s.G0, label='track 0'); ax[0].loglog(s.t, G_an, 'k--', lw=0.8, label=r'BM $\Gamma_{sh}/\sqrt{2}$')
    ax[1].semilogx(s.t, s['(R0-R_an)/width'], label='track 0')
    if ref is not None:
        r = bm_series(ref)
        ax[0].loglog(r.t, r.G0, ':', label='1 track')
        ax[1].semilogx(r.t, (r.Rsh0 - r.t*(1-1/(1+8*bm_lfacsh2(r.t))))/(r.t/(2*bm_lfacsh2(r.t))), ':', label='1 track')
        # compare at common times
        G1 = np.interp(np.log(s.t), np.log(r.t), r.G0)
        R1 = np.interp(np.log(s.t), np.log(r.t), r.Rsh0)
        print(f'  vs 1-track run: max |G0/G0_1trk - 1| = {np.max(np.abs(s.G0/G1-1)):.3e}, '
              f'max |R0-R0_1trk|/width = {np.max(np.abs(s.Rsh0-R1)/width):.3e}')
    ax[0].set_xlabel('t [s]'); ax[0].set_ylabel(r'peak $\Gamma$'); ax[0].legend(frameon=False)
    ax[1].set_xlabel('t [s]'); ax[1].set_ylabel(r'$(R_{sh}-R_{BM})/(R/2\Gamma_{sh}^2)$'); ax[1].legend(frameon=False)
    if ok.any():
        for q in ('rho', 'p', 'lfac'):
            ax[2].loglog(s.t[ok], np.maximum(s.loc[ok, f'sp_{q}'], 1e-17), label=q)
    ax[2].set_xlabel('t [s]'); ax[2].set_ylabel('max track spread'); ax[2].legend(frameon=False)
    fig.tight_layout(); fig.savefig(os.path.join(figdir, 'bmwedge.png'), dpi=150)
    df = last(run)
    st = bm_track_stats(df)
    fig, ax = plt.subplots(figsize=(4.5, 3.2))
    ax.plot(st.th, st.Gmax/st.Gmax.mean() - 1, 'o-', ms=3)
    ax.set_xlabel(r'$\theta$ (track centre)'); ax.set_ylabel(r'peak $\Gamma$ / mean $-1$ (final)')
    fig.tight_layout(); fig.savefig(os.path.join(figdir, 'bmwedge_theta.png'), dpi=150)
    print('figures in', os.path.abspath(figdir))
    return s


# ----------------------------------------------------------------------------- regression
def cmd_regress(a, b):
    A, B = last(a), last(b)
    x0, x1, y0, y1 = A.x.min(), A.x.max(), A.y.min(), A.y.max()
    print(f'{a}: t={A.t.iloc[0]:.6f} ncell={len(A)} | {b}: t={B.t.iloc[0]:.6f} ncell={len(B)}')
    for q in ('rho', 'p', 'lfac'):
        _, _, ga = to_grid(A, q, 400, (x0, x1, y0, y1))
        _, _, gb = to_grid(B, q, 400, (x0, x1, y0, y1))
        print(f'  {q:5s}: mean|a-b|/<a> = {np.mean(np.abs(ga-gb))/np.mean(np.abs(ga)):.3e}  '
              f'max|a-b|/a = {np.max(np.abs(ga-gb)/np.abs(ga)):.3e}')


def cmd_ident(a, b):
    da, db = dumps(a), dumps(b)
    na, nb = [os.path.basename(f) for f in da], [os.path.basename(f) for f in db]
    print(f'{a}: {len(da)} dumps | {b}: {len(db)} dumps | same names: {na == nb}')
    bad = [n for n in sorted(set(na) & set(nb)) if not filecmp.cmp(os.path.join(a, 'results/Last', n),
                                                                     os.path.join(b, 'results/Last', n), shallow=False)]
    print('IDENTICAL' if (na == nb and not bad) else f'DIFFER: {len(bad)} files differ, e.g. {bad[:3]}')
    return na == nb and not bad


if __name__ == '__main__':
    cmd, args = sys.argv[1], sys.argv[2:]
    if cmd == 'isen':
        if len(args) > 2 and args[1] == '--angle':
            ISEN['angle'] = float(args[2])*np.pi/180.
            args = [args[0]] + args[3:]
        cmd_isen(args[0], args[1:])
    elif cmd == 'st':
        cmd_st(args[0], args[1:])
    elif cmd == 'bm':
        cmd_bm(args[0], args[1], args[2] if len(args) > 2 else None)
    elif cmd == 'regress':
        cmd_regress(*args)
    elif cmd == 'ident':
        cmd_ident(*args)
    else:
        sys.exit(__doc__)
