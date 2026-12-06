"""
Self-similar structure of the reverse- and forward-shocked regions of a cold relativistic shell
coasting at a single Lorentz factor Gamma_4 into a medium rho_1 = b r^-k, while the reverse shock
crosses it (thick shell: Gamma_CD and both shock Lorentz factors constant, i.e. m = 0).

Formalism: Nakamura & Shigeyama (2006, ApJ 645, 431; NS06), adapted.
  * Shocked ejecta (region 3): NS06 eqs (25)-(27) for F(xi), G(xi), H(xi) with
        P = P_3 F,  gamma^2 = q Gamma_RS^2 G,  rho' = rho'_3 H  (rho' = rho gamma, fixed frame),
        xi = [1 + 2 (m+1) Gamma_RS^2] (1 - r/t),  RS at xi = 1, CD where q G xi = 1.
    Rest mass is kept (I = rho/P). Their right-hand sides are written for homologous ejecta,
    rho_e = a gamma_e^-n t^-3; they encode only how P and rho' scale in time at fixed xi:
        P ~ t^-qP, rho' ~ t^-qR  ->  RHS(25) = [-2 qP - (alpha + I) m] q G,
                                     RHS(26) = [2 (alpha - 1) qP + alpha m - 4 alpha] q G,
                                     RHS(27) = (2 qR - 4) q G,
    which reduce to NS06's for qP = 3 - m n/2, qR = 3 + m/2 - m n/2. Coasting shell with
    rho_4 = K r^-2: m = 0, qP = qR = 2.
  * Reverse-shock boundary: NS06 assume homologous upstream ejecta (gamma_e^2 = (m+1) Gamma_RS^2,
    their eqs 14-17), which forces a near-Newtonian RS and vanishes (x = 1) for m = 0. Here the
    upstream is the cold shell at Gamma_4 and the jump uses the Kumar & Granot (2003, eq 6)
    adiabatic index ghat = (4 + 1/Gamma_34)/3 (as in Rahaman+2024):
        n_3 = 4 Gamma_34 n_4,  P_3 = (4/3)(Gamma_34^2 - 1) n_4 m c^2,
    alpha = ghat/(ghat - 1), and the RS speed from the mass flux n_4 Gamma_4 (b_4 - b_RS) =
    n_3 gamma_3 (b_3 - b_RS).
  * Shocked medium (region 2): NS06 eqs (34)-(36) = Blandford & McKee (1976), ultrarelativistic.
  * Contact: velocity (NS06 eq 38) and pressure continuity -> one equation for Gamma_34.

Independent check: region 3 is also integrated with equations derived directly (BM-style variable
chi = 2 Gamma_c^2 (1 - r/t), m = 0; see eqs_direct) -- the two must agree.

  python rs_selfsimilar.py            # validation + the TopHatWind case
"""
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

c = 2.99792458e10


# ------------------------------------------------------------------------------- region 3
def region3(q, alpha, I1, m=0., qP=2., qR=2., eps=1e-7):
    """Integrate NS06 (25)-(27) from the RS (xi = 1, F = G = H = 1) to the CD (q G xi = 1).
    I = rho/P = I1 * H / (F sqrt(G)). Returns xi_c, F_c, G_c, H_c and the dense solution."""
    def rhs(xi, y):
        lF, lG, lH = y
        F, G, H = np.exp(lF), np.exp(lG), np.exp(lH)
        I = I1*H/(F*np.sqrt(G))
        a = alpha
        qG = q*G
        # A x = b with x = (dlnF, dlnG)
        A = np.array([[2*(m+1)*(1 + qG*xi), -(m+1)*(a + I)*(1 - qG*xi)],
                      [2*(a - 1)*(m+1)*(1 - qG*xi), -a*(m+1)*(1 + qG*xi)]])
        b = np.array([(-2*qP - (a + I)*m)*qG, (2*(a - 1)*qP + a*m - 4*a)*qG])
        dF, dG = np.linalg.solve(A, b)
        dH = (2*(m+1)*dG + (2*qR - 4)*qG)/(2*(m+1)*(1 - qG*xi))
        return [dF, dG, dH]

    def at_cd(xi, y):
        return q*np.exp(y[1])*xi - 1 - eps
    at_cd.terminal = True
    direction = -1. if q > 1 else 1.
    sol = solve_ivp(rhs, [1., direction*10.], [0., 0., 0.], events=at_cd, rtol=1e-10, atol=1e-12,
                    dense_output=True, max_step=1e-3)
    xc = sol.t_events[0][0]
    yc = sol.y_events[0][0]
    return dict(xi_c=xc, F_c=np.exp(yc[0]), G_c=np.exp(yc[1]), H_c=np.exp(yc[2]), sol=sol)


def eqs_direct(G0c, chi_rs, alpha, nu_rs, phi_rs, eps=1e-7):
    """Independent m = 0 derivation (variables chi = 2 Gamma_c^2 (1 - r/t), G = gamma^2/Gamma_c^2,
    p = t^-2 phi, n = t^-2 nu, w = nu + alpha phi, D = 1/G - chi):
        continuity  D (G'/2G + nu'/nu) - G'/G^2 = 0
        entropy     2 (ghat - 1) + D (phi'/phi - ghat nu'/nu) = 0
        momentum    w D G'/(2G) - 2 phi - phi' (1/G + chi) = 0
    Integrated from the RS (chi_rs, G0c) to the CD (D = 0). Returns G_c/G_rs, phi_c/phi_rs."""
    gh = alpha/(alpha - 1)

    def rhs(chi, y):
        G, nu, phi = y
        D = 1/G - chi
        w = nu + alpha*phi
        # nu'/nu = G' k1 with k1 = (1/G^2 - D/(2G))/D ; phi'/phi = gh G' k1 - 2(gh-1)/D
        k1 = (1/G**2 - D/(2*G))/D
        # momentum: w D G'/(2G) - 2 phi - phi (gh G' k1 - 2(gh-1)/D)(1/G + chi) = 0
        coef = w*D/(2*G) - phi*gh*k1*(1/G + chi)
        rhs0 = 2*phi - phi*2*(gh - 1)/D*(1/G + chi)
        dG = rhs0/coef
        return [dG, nu*dG*k1, phi*(gh*dG*k1 - 2*(gh - 1)/D)]

    D0 = 1/G0c - chi_rs
    direction = -1. if D0 < 0 else 1.

    def at_cd(chi, y):                       # stop just before the CD (D = 0 is singular)
        return 1/y[0] - chi - np.sign(D0)*eps*chi
    at_cd.terminal = True
    sol = solve_ivp(rhs, [chi_rs, chi_rs*(1 + direction*10)], [G0c, nu_rs, phi_rs], events=at_cd,
                    rtol=1e-10, atol=1e-14, max_step=chi_rs*1e-3)
    yc = sol.y_events[0][0]
    return dict(chi_c=sol.t_events[0][0], G_ratio=yc[0]/G0c, phi_ratio=yc[2]/phi_rs)


# ------------------------------------------------------------------------------- region 2
def region2(m=0., k=2., eps=1e-7):
    """NS06 (34)-(36) = BM76 from the FS (chi = 1, f = g = h = 1) to the CD (g chi = 2)."""
    def rhs(chi, y):
        lf, lg, lh = y
        g = np.exp(lg)
        den = (m+1)*(4 - 8*g*chi + g**2*chi**2)
        dlf = g*(4*(2*(m - 1) + k) - (m + k - 4)*g*chi)/den     # BM76 impulsive check: -17/12 at the FS
        dlg = g*((7*m + 3*k - 4) - (m + 2)*g*chi)/den
        dlh = g*(2*(9*m + 5*k - 8) - 2*(5*m + 4*k - 6)*g*chi + (m + k - 2)*g**2*chi**2)/(den*(2 - g*chi))
        return [dlf, dlg, dlh]

    def at_cd(chi, y):
        return np.exp(y[1])*chi - 2 + eps
    at_cd.terminal = True
    sol = solve_ivp(rhs, [1., 50.], [0., 0., 0.], events=at_cd, rtol=1e-10, atol=1e-12,
                    dense_output=True, max_step=1e-3)
    xc = sol.t_events[0][0]; yc = sol.y_events[0][0]
    return dict(chi_c=xc, f_c=np.exp(yc[0]), g_c=np.exp(yc[1]), h_c=np.exp(yc[2]), sol=sol)


# ------------------------------------------------------------------------------- the RS jump
def rs_state(G4, G34):
    """Downstream of the RS for a cold shell at G4 and relative Lorentz factor G34 (KG03 jumps)."""
    b4, b34 = np.sqrt(1 - 1/G4**2), np.sqrt(1 - 1/G34**2)
    b3 = (b4 - b34)/(1 - b4*b34)
    G3 = 1/np.sqrt(1 - b3**2)
    n3n4 = 4*G34
    P3n4 = 4/3*(G34**2 - 1)
    bRS = (G4*b4 - n3n4*G3*b3)/(G4 - n3n4*G3)
    GRS = 1/np.sqrt(1 - bRS**2)
    ghat = (4 + 1/G34)/3
    return dict(G3=G3, b3=b3, bRS=bRS, GRS=GRS, q=(G3/GRS)**2, n3n4=n3n4, P3n4=P3n4,
                ghat=ghat, alpha=ghat/(ghat - 1), I1=n3n4/P3n4)


def solve_thick(G4, f, k=2., uniform=False):
    """Self-similar thick-shell solution (m = 0) for a cold shell (Gamma_4, n_4 = f n_1 at the
    same radius) in rho_1 ~ r^-k (k = 2: f constant). uniform=True: planar uniform layers."""
    R2 = region2(0., k)

    def mismatch(lG34):
        G34 = 1 + np.exp(lG34)
        s = rs_state(G4, G34)
        if uniform:
            GCD2, PCD_ej = s['G3']**2, s['P3n4']*f
            PCD_amb = 4/3*(s['G3']**2 - 1)       # uniform shocked medium, n1 units
            return np.log(PCD_ej/PCD_amb)
        r3 = region3(s['q'], s['alpha'], s['I1'])
        GCD2 = s['q']*s['GRS']**2*r3['G_c']               # gamma_CD^2
        GFS2 = 2*GCD2/R2['g_c']                           # NS06 eq 31 at the CD
        PCD_ej = s['P3n4']*f*r3['F_c']                    # n1 m c^2 units
        PCD_amb = 2/3*GFS2*R2['f_c']                      # NS06 eq 30
        return np.log(PCD_ej/PCD_amb)

    lG34 = brentq(mismatch, np.log(1e-3), np.log(2.))       # Gamma_34 in (1.001, 3)
    G34 = 1 + np.exp(lG34)
    s = rs_state(G4, G34)
    out = dict(G34=G34, **{k_: v for k_, v in s.items()})
    if uniform:
        out.update(GCD=s['G3'], GFS=np.sqrt(2)*s['G3'], R2=None, R3=None)
        return out
    r3 = region3(s['q'], s['alpha'], s['I1'])
    GCD = np.sqrt(s['q']*r3['G_c'])*s['GRS']
    out.update(GCD=GCD, GFS=np.sqrt(2/R2['g_c'])*GCD, R2=R2, R3=r3,
               pCD_pRS=r3['F_c'], pFS_pRS=1/R2['f_c']*r3['F_c'],
               GCD_GRSdown=np.sqrt(r3['G_c']), GCD_GFSdown=np.sqrt(R2['g_c']/1.)*1.)
    # Gamma just behind the FS: gamma_1^2 = Gamma_FS^2/2  -> Gamma_CD/gamma_FS,down = sqrt(g_c)
    out['GCD_GFSdown'] = np.sqrt(R2['g_c'])
    return out


# ------------------------------------------------------------------------------- main
def ns06_case(n, k=2., ghat=5/3):
    """NS06 sec. 4 validation: homologous ejecta rho_e ~ gamma_e^-n t^-3, ghat = 5/3."""
    m = (6 - 2*k)/(n + 2)
    a = ghat/(ghat - 1)
    xq = brentq(lambda x: a*x**3 + (a - 2)*np.sqrt(m + 1)*x**2 - (a - 2)*x - a*np.sqrt(m + 1), 1 + 1e-9, np.sqrt(m + 1))
    q = xq**2
    # NS06 eqs 15-17: rho_2 = rho'_2/gamma_2, gamma_e/gamma_2 = sqrt((m+1)/q)
    rho2 = m*q/((m + 1)*(q - 1))*np.sqrt((m + 1)/q)
    P2 = m/(a*(q - 1) + 2)*(1 - np.sqrt(q/(m + 1)))
    r3 = region3(q, a, rho2/P2, m=m, qP=3 - m*n/2, qR=3 + m/2 - m*n/2)
    r2 = region2(m, k)
    return dict(m=m, q=q, xi_c=r3['xi_c'], F_c=r3['F_c'], G_c=r3['G_c'], f_c=r2['f_c'], g_c=r2['g_c'])


# ------------------------------------------------------------------------------- profiles
def profiles(sol, t, n4_of_r, n1_of_r, npt=400):
    """Analytic radial profiles at lab time t (units of the caller: lengths and t in light-seconds
    with c = 1, densities via n4_of_r / n1_of_r, pressure in the same density units x c^2).
    Position: y = (r - r_CD) 2 Gamma_CD^2 / t (similarity coordinate, CD at 0, shell at y < 0).
    Returns dict region -> (y, rho_comoving, Gamma, p)."""
    G4, GRS, GFS, GCD = sol['G4'], sol['GRS'], sol['GFS'], sol['GCD']
    R3, R2 = sol['R3'], sol['R2']
    r = t                                             # all shocked radii ~ c t (leading order)
    n4, n1 = n4_of_r(r), n1_of_r(r)
    out = {}
    # region 3: xi from 1 (RS) to xi_c (CD)
    xi = np.linspace(1., R3['xi_c'], npt)
    lF, lG, lH = R3['sol'].sol(xi)
    F, G, H = np.exp(lF), np.exp(lG), np.exp(lH)
    gam = sol['G3']*np.sqrt(G)
    P = sol['P3n4']*n4*F
    rhop = sol['n3n4']*n4*sol['G3']*H                 # fixed-frame rho' at the RS = n3 gamma3
    y3 = (GCD**2/GRS**2)*(R3['xi_c'] - xi)            # 2 G_CD^2 (xi_c - xi)/(1 + 2 G_RS^2)
    out['shocked ejecta'] = (y3, rhop/gam, gam, P)
    # region 2: chi from chi_c (CD) to 1 (FS)
    chi = np.linspace(R2['chi_c'], 1., npt)
    lf, lg, lh = R2['sol'].sol(chi)
    f, g, h = np.exp(lf), np.exp(lg), np.exp(lh)
    gam2 = GFS*np.sqrt(g/2)
    out['shocked wind'] = ((GCD**2/GFS**2)*(R2['chi_c'] - chi), 2*n1*GFS**2*h/gam2, gam2, 2/3*n1*GFS**2*f)
    yRS, yFS = out['shocked ejecta'][0][0], out['shocked wind'][0][-1]
    out['shell'] = (np.array([yRS - 3*abs(yRS), yRS]), np.full(2, n4), np.full(2, G4), np.full(2, np.nan))
    out['wind'] = (np.array([yFS, yFS + 3*abs(yRS)]), np.full(2, n1), np.ones(2), np.full(2, np.nan))
    return out


def snapshots(run, figdir, R_list=(1e14, 3e14, 6e14)):
    """Analytic (lines) vs simulation (points) on the axis track of a TopHatWind run: comoving
    density, Gamma and pressure across shell -> RS -> shocked ejecta -> CD -> shocked wind -> FS
    -> wind, in y = (r - r_CD) 2 Gamma_CD^2/t. Planar uniform layers dashed. Prints residuals
    (simulation/analytic - 1) behind the RS, at the CD and behind the FS."""
    import os, sys
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import check_tophat as ct
    os.makedirs(figdir, exist_ok=True)
    sol = solve_thick(ct.G0, ct.F_CONTRAST); sol['G4'] = ct.G0
    pl = solve_thick(ct.G0, ct.F_CONTRAST, uniform=True)
    R0l = ct.R0/ct.c
    n4_of_r = lambda r: (R0l/r)**2                   # rho0 units, r in light-seconds
    n1_of_r = lambda r: ct.A/(r*ct.c)**2/ct.rho0
    fs = ct.dumps(run)
    ts = np.array([float(open(f).readlines()[1].split()[0]) for f in fs])
    fig, ax = plt.subplots(3, len(R_list), figsize=(4.2*len(R_list), 9), squeeze=False)
    print(f'{run}: self-similar Gamma_CD = {sol["GCD"]:.2f}, behind RS {sol["G3"]:.2f}, Gamma_FS(shock) = {sol["GFS"]:.2f}; planar {pl["G3"]:.2f}')
    for k, Rq in enumerate(R_list):
        i = np.argmin(abs(ts*ct.c - Rq)); d = ct.load(fs[i]); t = ts[i]
        e = d[d.j == d.j.min()].sort_values('x').reset_index(drop=True)
        ej = e[e.ej]; xcd = (ej.x + ej.dx/2).max()
        y_sim = (e.x - xcd)*2*sol['GCD']**2/t
        an = profiles(sol, t, n4_of_r, n1_of_r)
        # planar: uniform layers between RS and FS moving at the planar speeds
        b = lambda G: np.sqrt(1 - 1/G**2)
        yRSp = (b(pl['GRS']) - b(pl['G3']))*2*sol['GCD']**2
        yFSp = (np.sqrt(1 - 0.5/pl['G3']**2) - b(pl['G3']))*2*sol['GCD']**2   # Gamma_FS^2 = 2 G3^2
        n4, n1 = n4_of_r(t), n1_of_r(t)
        planar = dict(rho=((yRSp, 0), 4*pl['G34']*n4, (0, yFSp), 4*pl['G3']*n1),
                      G=((yRSp, 0), pl['G3'], (0, yFSp), pl['G3']),
                      p=((yRSp, 0), pl['P3n4']*n4, (0, yFSp), 4/3*(pl['G3']**2 - 1)*n1))
        win = (y_sim > 1.6*an['shocked ejecta'][0][0]) & (y_sim < 3*an['shocked wind'][0][-1])
        for row, (key, col, lab) in enumerate((('rho', 'rho', r"comoving $\rho/\rho_0'$"), ('G', 'G', r'$\Gamma$'), ('p', 'p', r"$p/\rho_0' c^2$"))):
            a_ = ax[row, k]
            a_.plot(y_sim[win], e[col][win], 'o', ms=2.5, c='0.3', label='simulation (axis)')
            for reg, (yy, rho, G, p) in an.items():
                v = dict(rho=rho, G=G, p=p)[key]
                a_.plot(yy, v, '-', lw=1.3, c=dict(shell='C0', wind='C0').get(reg, 'C3'),
                        label='self-similar' if reg == 'shocked ejecta' else None)
            ya, va, yb, vb = planar[key]
            a_.plot(ya, [va, va], 'k--', lw=0.8, label='planar uniform' if row == 0 else None)
            a_.plot(yb, [vb, vb], 'k--', lw=0.8)
            a_.axvline(0, c='0.6', lw=0.5)
            a_.set_yscale('log'); a_.set_ylabel(lab)
            a_.set_xlabel(r'$(r - r_{CD})\,2\Gamma_{CD}^2/t$')
        ax[0, k].set_title(f't = {t:.3g} s, R = {t*ct.c:.2e} cm', fontsize=9)
        # residuals at RS (downstream), CD, FS (downstream)
        sp = ct.shock_profile(e.assign(ej=e.trac > 0.5))
        if sp:
            a3, a2 = an['shocked ejecta'], an['shocked wind']
            print(f'  R={t*ct.c:.2e}: sim/analytic - 1: Gamma RS {sp["G_RS"]/a3[2][0]-1:+.3f}, CD {sp["G_CD"]/a3[2][-1]-1:+.3f}, FS {sp["G_FS"]/a2[2][-1]-1:+.3f}; '
                  f'p RS {sp["p_RS"]/a3[3][0]-1:+.3f}, CD {sp["p_CD"]/a3[3][-1]-1:+.3f}, FS {sp["p_FS"]/a2[3][-1]-1:+.3f}; '
                  f'widths: RS-CD sim {(xcd - e.x[e.index[e.ej & (e.p/e.rho > 100*ct.Theta0)].min()])*2*sol["GCD"]**2/t:.3f} vs {-a3[0][0]:.3f}, '
                  f'CD-FS sim {sp["w_FS"]*2*sol["GCD"]**2/t:.3f} vs {a2[0][-1]:.3f}')
    ax[0, 0].legend(frameon=False, fontsize=7)
    fig.tight_layout(); fn = os.path.join(figdir, 'selfsimilar_snapshots.png'); fig.savefig(fn, dpi=150)
    print('figure:', os.path.abspath(fn))


if __name__ == '__main__':
    import sys as _sys
    if len(_sys.argv) > 2 and _sys.argv[1] == 'snap':
        snapshots(_sys.argv[2], _sys.argv[3] if len(_sys.argv) > 3 else 'figs_selfsimilar')
        raise SystemExit
    print('== NS06 validation (their sec. 4: (xi_c ; f_c, g_c, F_c, G_c))')
    for n, ref in ((1.1, (0.95, 0.18, 0.47, 2.1, 0.98)), (2.6, (0.97, 0.32, 0.70, 2.0, 0.98))):
        r = ns06_case(n)
        print(f'  n={n}: m={r["m"]:.3f} q={r["q"]:.3f}  xi_c={r["xi_c"]:.3f} f_c={r["f_c"]:.3f} g_c={r["g_c"]:.3f} '
              f'F_c={r["F_c"]:.3f} G_c={r["G_c"]:.3f}   | NS06: {ref}')
    r2 = region2(0., 2.)
    print(f'== BM76 k=2, m=0 shocked medium: chi_c={r2["chi_c"]:.4f} f_c={r2["f_c"]:.4f} g_c={r2["g_c"]:.4f} '
          f'-> a = f_c/g_c = {r2["f_c"]/r2["g_c"]:.4f}, Gamma_CD/gamma_FS = sqrt(g_c) = {np.sqrt(r2["g_c"]):.4f} '
          f'| Granot 2012: chi_c 1.77, a 0.571')

    # TopHatWind: E_iso 1e53, Gamma_4 200, Delta_0 = c 1 s, A_* = 1, R0 = 1e12; f = rho0 R0^2 / A
    import os, sys
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import check_tophat as ct
    G4, f = ct.G0, ct.F_CONTRAST
    print(f'== TopHatWind: Gamma_4 = {G4}, f = n4/n1 = {f:.5g}, k = 2')
    for lab, uni in (('planar uniform layers', True), ('self-similar (this work)', False)):
        s = solve_thick(G4, f, uniform=uni)
        b4 = np.sqrt(1 - 1/G4**2)
        t_x = ct.D0/(c*(b4 - s['bRS']))
        line = (f'  {lab:28s}: Gamma_34 = {s["G34"]:.4f} (ghat_3 = {s["ghat"]:.4f}), Gamma behind RS = {s["G3"]:.2f}, '
                f'Gamma_CD = {s["GCD"]:.2f}, Gamma_RS(shock) = {s["GRS"]:.2f}, R_cross = c t = {c*t_x:.3e} cm')
        print(line)
        if not uni:
            print(f'      p_CD/p_RS = {s["pCD_pRS"]:.3f}, p_FS/p_RS = {s["pFS_pRS"]:.3f}, '
                  f'Gamma_CD/gamma_FS = {s["GCD_GFSdown"]:.3f}, xi_c = {s["R3"]["xi_c"]:.4f}, q = {s["q"]:.4f}')
            # independent derivation of region 3 (m = 0)
            d = eqs_direct(1.0, s['q'], s['alpha'], s['n3n4']*s['G3'] / s['G3'], s['P3n4'])
            print(f'      direct derivation: Gamma_CD^2/Gamma_RS,down^2 = {d["G_ratio"]:.5f} (NS06-form {s["R3"]["G_c"]:.5f}), '
                  f'p_CD/p_RS = {d["phi_ratio"]:.5f} (NS06-form {s["R3"]["F_c"]:.5f})')
    print('  simulation (jet12_lo axis): Gamma behind RS 114.9, Gamma_CD 107.4, behind FS 98.8; '
          'p_CD/p_RS 1.265, p_FS/p_RS 1.717; R_cross 7.95e14 cm')
