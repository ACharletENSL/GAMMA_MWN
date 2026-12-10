"""
Figures of the 1D TopHatWind note (~/Science/ARCO/GAMMA_jet/tophat1d, outside the repository): a cold shell (E_iso = 1e53 erg, Gamma_0 = 200,
Delta_0 = c x 1 s, R_0 = 1e12 cm) coasting into an A_* = 1 wind, followed from the first contact
to Blandford-McKee deceleration in one run.

  python tophat1d_figures.py <run> <outdir>

Writes to <outdir>:
  fig_ic.pdf        initial conditions (Gamma, rho', p across the shell and the wind buffer)
  fig_evolution.pdf Gamma at the contact and behind the FS, unshocked ejecta fraction, energy, vs R
  fig_crossing.pdf  profiles while the RS crosses vs the self-similar thick-shell solution
                    (rs_selfsimilar: NS06 formalism with KG03 jumps, BM76 k = 2 shocked wind)
  fig_bm.pdf        profiles after crossing vs BM76 k = 2 (measured Gamma_sh, and E_iso)
and prints every number the note quotes from these figures.
Reuses check_tophat (load, dumps, track_stats, shock_profile, bm_wind, _fs_bm) and
rs_selfsimilar (solve_thick, profiles). Colours: shocked ejecta red, shocked wind blue.
"""
import os, sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import check_tophat as ct
import rs_selfsimilar as ss

COL_RS, COL_FS, COL_SIM = '#d62728', '#1f77b4', '0.15'
plt.rcParams.update({'font.size': 8.5, 'axes.labelsize': 9, 'legend.fontsize': 7.5, 'xtick.direction': 'in',
                     'ytick.direction': 'in', 'xtick.top': True, 'ytick.right': True, 'savefig.bbox': 'tight',
                     'mathtext.fontset': 'cm', 'font.family': 'serif'})
c = ct.c
R0l = ct.R0/c                                         # light-seconds
n4f = lambda r: (R0l/r)**2                            # shell comoving density, rho0' units (r in ls)
n1f = lambda r: ct.A/(r*c)**2/ct.rho0                 # wind density, rho0' units


def axis_track(f):
    d = ct.load(f)
    return d[d.j == d.j.min()].sort_values('x').reset_index(drop=True), float(d.t.iloc[0])


def sci(x):
    m, e = f'{x:.1e}'.split('e')
    return rf'$R = {m}\times10^{{{int(e)}}}\,\mathrm{{cm}}$'


def nearest(ts, R):
    return int(np.argmin(abs(ts*c - R)))


# ---------------------------------------------------------------------------- initial conditions
def fig_ic(run, out):
    e, t = axis_track(ct.dumps(run)[0])
    x = (e.x*c - ct.R0)/ct.D0
    fig, ax = plt.subplots(1, 3, figsize=(7.1, 2.1))
    for a_, col, lab in zip(ax, ('G', 'rho', 'p'), (r'$\Gamma$', r"$\rho'/\rho'_0$", r"$p/\rho'_0c^2$")):
        a_.step(x, e[col], where='mid', c=COL_SIM, lw=1)
        a_.set_xlabel(r'$(r - R_0)/\Delta_0$'); a_.set_ylabel(lab)
        a_.axvline(1, c='0.6', lw=0.6, ls=':')
        if col != 'G': a_.set_yscale('log')
    ax[0].set_ylim(-10, 215)
    ax[0].text(0.5, 190, 'shell', ha='center', va='top'); ax[0].text(1.85, 20, 'wind', ha='center')
    fig.tight_layout(w_pad=1.2); fig.savefig(os.path.join(out, 'fig_ic.pdf')); plt.close(fig)
    print(f'IC: t0 = {t:.4f} s, {len(e)} cells ({(e.trac > 0.5).sum()} shell), r from {e.x.min()*c - e.dx.iloc[0]*c/2:.4e} '
          f'to {(e.x + e.dx/2).max()*c:.4e} cm; rho_w(R0)/rho0\' = {n1f(R0l):.3e}, p_w/p_shell at R0 = '
          f'{ct.eta_w*n1f(R0l)/(ct.Theta0*1.):.2e}')


# ---------------------------------------------------------------------------- global evolution
def evolution(run):
    rows = []
    E0 = None
    for f in ct.dumps(run):
        e, t = axis_track(f)
        st = ct.track_stats(e)
        E = (e.tau*e.dV).sum()
        E0 = E if E0 is None else E0
        r = dict(t=t, f_un=st['f_un'], G_CD=st['G_CD'], dE=E/E0 - 1, n=len(e))
        if (e.hot & ~e.ej).sum() > 3:
            jfs, Rsh, Gsh2 = ct._fs_bm(e)
            r.update(R=Rsh*c, G_FS=np.sqrt(Gsh2/2))
        else:
            r.update(R=np.nan, G_FS=np.nan)
        rows.append(r)
    import pandas as pd
    s = pd.DataFrame(rows)
    s['f_un'] = s.f_un.cummin()
    return s


def fig_evolution(run, out, snaps):
    s = evolution(run)
    sol = ct._sol()
    b = lambda G: np.sqrt(1 - 1/G**2)
    t0 = s.t.iloc[0]
    tx = t0 + ct.D0/(c*(b(ct.G0) - sol['bRS']))         # analytic crossing (constant RS speed)
    Rx_sim = s.R[s.f_un < 0.01].iloc[0]
    G_FS_ss = sol['GCD']/sol['GCD_GFSdown']
    fig, ax = plt.subplots(1, 3, figsize=(7.1, 2.5), sharex=True)
    m = s.R.notna()
    # Gamma
    a_ = ax[0]
    a_.loglog(s.R[m], s.G_CD[m], '.', ms=2.5, c=COL_RS, label=r'$\Gamma_{\rm CD}$')
    a_.loglog(s.R[m], s.G_FS[m], '.', ms=2.5, c=COL_FS, label=r'$\Gamma$ behind the FS')
    Rcr = np.array([1e12, c*tx])
    a_.plot(Rcr, [sol['GCD']]*2, '-', c=COL_RS, lw=0.9)
    a_.plot(Rcr, [G_FS_ss]*2, '-', c=COL_FS, lw=0.9)
    Rb = np.logspace(np.log10(c*tx), 16.3, 50)
    a_.plot(Rb, np.sqrt(9*ct.Eiso/(8*np.pi*ct.A*c**2*Rb)/2), '--', c=COL_FS, lw=0.9, label=r'BM76, $E_{\rm iso}$')
    a_.axhline(ct.G0, c='0.5', lw=0.7, ls=':')
    a_.text(1.3e12, ct.G0*1.06, r'$\Gamma_0$', color='0.4')
    a_.set_ylabel(r'$\Gamma$'); a_.set_ylim(25, 260)
    a_.legend(frameon=False, loc='lower left')
    # unshocked fraction
    a_ = ax[1]
    a_.semilogx(s.R[m], s.f_un[m], '.', ms=2.5, c=COL_SIM)
    tt = np.linspace(t0, tx, 200)
    a_.plot(c*tt, 1 - (tt - t0)/(tx - t0), '-', c=COL_RS, lw=0.9)
    a_.set_ylabel(r'$f_{\rm un}$'); a_.set_ylim(-0.03, 1.05)
    # energy
    a_ = ax[2]
    a_.loglog(s.R[m], np.maximum(-s.dE[m], 1e-9), '.', ms=2.5, c=COL_SIM)
    a_.set_ylabel(r'$1 - E/E_0$')
    a_.set_ylim(1e-8, 3e-2)
    for a_ in ax:
        a_.axvline(Rx_sim, c='0.6', lw=0.6, ls=':')
        for R in snaps: a_.axvline(R, ymin=0.96, ymax=1, c='k', lw=0.8)
        a_.set_xlim(1e12, 2e16); a_.set_xlabel(r'$R_{\rm FS}$ [cm]')
    fig.tight_layout(w_pad=1.0); fig.savefig(os.path.join(out, 'fig_evolution.pdf')); plt.close(fig)
    pre = s[(s.f_un > 0.2) & (s.f_un < 0.8)]
    post = s[s.R > 1.5*Rx_sim]
    sl = np.polyfit(np.log(post.R), np.log(post.G_FS**2), 1)[0]
    late = s[s.R > s.R.max()/2]
    sl_late = np.polyfit(np.log(late.R), np.log(late.G_FS**2), 1)[0]
    print(f'  local dln Gamma_FS^2/dlnR over the last factor 2 in R ({late.R.min():.2e}-{late.R.max():.2e} cm): {sl_late:+.3f}')
    i_last = s.index[-1]
    print(f'evolution: crossing (f_un < 1%) at R_FS = {Rx_sim:.4e} cm, analytic c t_x = {c*tx:.4e} cm '
          f'({Rx_sim/(c*tx) - 1:+.4f}); planar {ct.R_cross_an:.3e}')
    print(f'  while crossing (20-80% unshocked): Gamma_CD {pre.G_CD.median():.2f} (self-similar {sol["GCD"]:.2f}), '
          f'Gamma behind FS {pre.G_FS.median():.2f} ({G_FS_ss:.2f})')
    print(f'  after 1.5 R_x: dln Gamma_FS^2/dlnR = {sl:+.4f} (BM76 -1); Gamma behind FS at {s.R[i_last]:.3e} cm '
          f'{s.G_FS[i_last]:.2f} vs E_iso BM {np.sqrt(9*ct.Eiso/(8*np.pi*ct.A*c**2*s.R[i_last])/2):.2f}')
    for Rq in (1e13, 1e14, 6e14, 1.5*Rx_sim, 1.5e16):
        k = int(np.nanargmin(abs(s.R - Rq)))
        print(f'  energy at R = {s.R[k]:.2e}: E/E0 - 1 = {s.dE[k]:+.2e}, cells {s.n[k]}')
    return Rx_sim


# ---------------------------------------------------------------------------- crossing phase
def fig_crossing(run, out, R_list):
    sol = ct._sol()
    pl = ss.solve_thick(ct.G0, ct.F_CONTRAST, uniform=True)
    fs = ct.dumps(run); ts = np.array([float(open(f).readlines()[1].split()[0]) for f in fs])
    fig, ax = plt.subplots(3, len(R_list), figsize=(7.1, 5.6), squeeze=False)
    b = lambda G: np.sqrt(1 - 1/G**2)
    for k, Rq in enumerate(R_list):
        e, t = axis_track(fs[nearest(ts, Rq)])
        xcd = (e[e.ej].x + e[e.ej].dx/2).max()
        y = (e.x - xcd)*2*sol['GCD']**2/t
        an = ss.profiles(sol, t, n4f, n1f, npt=600)
        yRS, yFS = an['shocked ejecta'][0][0], an['shocked wind'][0][-1]
        win = (y > 2.2*yRS) & (y < 1.8*yFS)
        yRSp = (b(pl['GRS']) - b(pl['G3']))*2*sol['GCD']**2
        yFSp = (np.sqrt(1 - 0.5/pl['G3']**2) - b(pl['G3']))*2*sol['GCD']**2
        n4, n1 = n4f(t), n1f(t)
        planar = dict(rho=(4*pl['G34']*n4, 4*pl['G3']*n1), G=(pl['G3'], pl['G3']),
                      p=(pl['P3n4']*n4, 4/3*(pl['G3']**2 - 1)*n1))
        for row, (col, lab) in enumerate((('rho', r"$\rho'/\rho'_0$"), ('G', r'$\Gamma$'), ('p', r"$p/\rho'_0c^2$"))):
            a_ = ax[row, k]
            for reg, (yy, rho, G, p) in an.items():
                v = dict(rho=rho, G=G, p=p)[col]
                cc = {'shocked ejecta': COL_RS, 'shocked wind': COL_FS}.get(reg, '0.45')
                if reg in ('shell', 'wind'): yy = np.array([2.2*yRS, yRS]) if reg == 'shell' else np.array([yFS, 1.8*yFS])
                a_.plot(yy, v, '-', c=cc, lw=1.1, zorder=1)
            va, vb = planar[col]
            a_.plot([yRSp, 0], [va, va], '--', c='0.35', lw=0.7, zorder=1)
            a_.plot([0, yFSp], [vb, vb], '--', c='0.35', lw=0.7, zorder=1)
            a_.plot(y[win], e[col][win], 'o', ms=1.6, mfc='none', mew=0.5, c=COL_SIM, zorder=2)
            a_.set_yscale('linear' if col == 'G' else 'log'); a_.set_xlim(2.2*yRS, 1.8*yFS)
            if k == 0: a_.set_ylabel(lab)
        ax[2, k].set_xlabel(r'$(r - r_{\rm CD})\,2\Gamma_{\rm CD}^2/t$')
        ax[0, k].text(0.96, 0.94, sci(t*c), transform=ax[0, k].transAxes, ha='right', va='top')
        ax[1, k].set_ylim(80, 230)
        sh = win & (e.p/e.rho > 10*ct.Theta0)                    # shocked layers
        ax[0, k].set_ylim(e.rho[win].min()/3, 30*e.rho[sh].max())
        ax[2, k].set_ylim(e.p[sh].min()/30, 3*e.p[sh].max())
        sp = ct.shock_profile(e)
        a3, a2 = an['shocked ejecta'], an['shocked wind']
        nsw = ((~e.ej) & e.hot).sum(); nse = (e.ej & (e.p/e.rho > 100*ct.Theta0)).sum()
        if not sp:
            print(f'crossing R={t*c:.2e} cm: shocked layers too thin for the 3-cell probes; cells: shocked ejecta {nse}, shocked wind {nsw}')
            continue
        print(f'crossing R={t*c:.2e} cm: sim/self-similar - 1: Gamma RS {sp["G_RS"]/a3[2][0]-1:+.3f} CD {sp["G_CD"]/a3[2][-1]-1:+.3f} '
              f'FS {sp["G_FS"]/a2[2][-1]-1:+.3f}; p RS {sp["p_RS"]/a3[3][0]-1:+.3f} CD {sp["p_CD"]/a3[3][-1]-1:+.3f} FS {sp["p_FS"]/a2[3][-1]-1:+.3f}; '
              f'cells: shocked ejecta {nse}, shocked wind {nsw}')
    fig.tight_layout(h_pad=0.4, w_pad=0.6); fig.savefig(os.path.join(out, 'fig_crossing.pdf')); plt.close(fig)
    print(f'self-similar: Gamma_34 {sol["G34"]:.4f}, behind RS {sol["G3"]:.2f}, CD {sol["GCD"]:.2f}, behind FS '
          f'{sol["GCD"]/sol["GCD_GFSdown"]:.2f}, p_CD/p_RS {sol["pCD_pRS"]:.3f}, p_FS/p_RS {sol["pFS_pRS"]:.3f}; '
          f'planar: Gamma_3 {pl["G3"]:.2f}')


# ---------------------------------------------------------------------------- deceleration
def fig_bm(run, out, R_list):
    fs = ct.dumps(run); ts = np.array([float(open(f).readlines()[1].split()[0]) for f in fs])
    fig, ax = plt.subplots(3, len(R_list), figsize=(7.1, 5.6), squeeze=False)
    for k, Rq in enumerate(R_list):
        e, t = axis_track(fs[nearest(ts, Rq)])
        jfs, Rsh, Gsh2 = ct._fs_bm(e)
        n1 = n1f(Rsh)
        GshE2 = 9*ct.Eiso/(8*np.pi*ct.A*c**2*Rsh*c)
        chi = 1 + 4*Gsh2*(1 - e.x/Rsh)
        chiE = 1 + 4*GshE2*(1 - e.x/Rsh)
        icd = e.index[e.ej].max()
        chi_cd = chi[icd] - 0.5*(chi[icd] - chi[icd + 1])
        sw = (~e.ej) & (e.index <= jfs) & (chi >= 1)
        ej = e.ej & (chi < 60)
        xs = np.logspace(0, np.log10(60), 200)
        bm = ct.bm_wind(xs, Gsh2, n1)
        bmE = ct.bm_wind(1 + GshE2/Gsh2*(xs - 1), GshE2, n1)     # same r, Gamma_sh from E_iso
        for row, (col, lab) in enumerate((('rho', r"$\rho'/\rho'_0$"), ('G', r'$\Gamma$'), ('p', r"$p/\rho'_0c^2$"))):
            a_ = ax[row, k]
            a_.plot(xs, bm[col], '-', c=COL_FS, lw=1.1, zorder=1)
            a_.plot(xs, bmE[col], '--', c=COL_FS, lw=0.8, zorder=1)
            a_.plot(chi[sw], e[col][sw], 'o', ms=1.6, mfc='none', mew=0.5, c=COL_SIM, zorder=2)
            a_.plot(chi[ej], e[col][ej], 'o', ms=1.6, mfc='none', mew=0.5, c=COL_RS, zorder=2)
            a_.axvline(chi_cd, c='0.6', lw=0.6, ls=':')
            a_.set_xscale('log'); a_.set_yscale('linear' if col == 'G' else 'log'); a_.set_xlim(0.9, 60)
            if k == 0: a_.set_ylabel(lab)
        ax[2, k].set_xlabel(r'$\chi = 1 + 4\Gamma_{\rm sh}^2(1 - r/R_{\rm sh})$')
        ax[0, k].text(0.96, 0.94, sci(Rsh*c), transform=ax[0, k].transAxes, ha='right', va='top')
        for row, col in enumerate(('rho', 'G', 'p')):
            v = e[col][sw]
            ax[row, k].set_ylim((v.min()/3, v.max()*10) if col != 'G' else (0, 1.1*v.max()))
        # shape residuals in chi bins (measured Gamma_sh)
        res = []
        for lo, hi in ((1.2, 3.), (3., 10.)):
            mm = sw & (chi > lo) & (chi < hi)
            if mm.sum() > 2:
                bb = ct.bm_wind(chi[mm].values, Gsh2, n1)
                res.append(f'chi {lo:g}-{hi:g}: ' + ' '.join(f'{q} {np.median(e[q][mm]/bb[q]) - 1:+.3f}' for q in ('G', 'p', 'rho')))
        print(f'BM R={Rsh*c:.3e} cm: E_eff/E_iso = {Gsh2/GshE2:.3f}, Gamma_sh {np.sqrt(Gsh2):.1f} (E_iso {np.sqrt(GshE2):.1f}), '
              f'chi_CD {chi_cd:.2f}, shocked-wind cells {sw.sum()}; ' + '; '.join(res))
    fig.tight_layout(h_pad=0.4, w_pad=0.6); fig.savefig(os.path.join(out, 'fig_bm.pdf')); plt.close(fig)


if __name__ == '__main__':
    run, out = sys.argv[1], sys.argv[2]
    os.makedirs(out, exist_ok=True)
    R_cross = (1e13, 1e14, 3e14, 6e14)
    fig_ic(run, out)
    Rx = fig_evolution(run, out, snaps=R_cross + (1.3e15, 3e15, 1e16, 1.5e16))
    fig_crossing(run, out, R_cross)
    fig_bm(run, out, (1.3e15, 3e15, 1e16, 1.5e16))
    print('figures in', os.path.abspath(out))
