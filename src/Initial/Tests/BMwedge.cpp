/*
  2D validation: Blandford-McKee blast wave (E = 1e53 erg, n = 1 cm^-3, k = 0) in a spherical
  (r, theta) wedge that INCLUDES the axis, theta in [0, pi/32]. A spherically symmetric flow
  must stay identical in every track (well-balancing of the p cot(theta) source against the
  theta flux of pressure), match the single-track run GAMMA_NTH=1 and follow BM:
  Gamma behind the shock ~ t^-3/2.

  Set-up follows the GAMMA paper (Ayache+2022) Sect. 3.4 and upstream Tests/BM1D.cpp:
  Gamma0 = 100 behind the shock (t0 ~ 4.36e6 s), end at 8.81e6 s.

  Initial state: RESOLVED and CONSERVATIVE. Downstream [R_sh - 50 R/G_sh^2, R_sh] in NDN uniform
  cells (default 1000: dr = 0.05 R/G_sh^2, chi = 1 -> 1.4 across the first cell), upstream
  [R_sh, R_sh + 50 R/G_sh^2] in NUP cells; the shock sits on a cell face. Each downstream cell
  gets the volume average of the CONSERVED variables (D, S, tau) over NSUB sub-bins, inverted to
  primitives -- the old file averaged rho, beta and p separately, which at Gamma0 = 1000 and
  dr = R/2G_sh^2 left the initial state 27.5% short of the BM energy.

  Regrid: the paper's score (Sect. 5.2, used for its BM test, Sect. 3.4)
      S = dr/(r_out dth_reg) * Gamma^(3/2),   split S > 3, merge S < 0.1,
  with S x UPFAC (10) in the UPN (10) cells ahead of the shock so the medium the shock is about
  to sweep is refined. dth_reg = pi/2000 (paper) is a fixed radial-resolution scale, the same
  for any Nth, so the 1-track and wedge runs share the radial criterion. Fixed target: no
  feedback through the cell count (the old domain/nact target collapsed every track), and
  r_out is the cell's OWN track (Grid::regrid runs tracks in parallel; reading another
  track there is a race). Runaway regrid (CIRC_REGRID_ disabled), as in the paper's jet.

  Optional upstream cap (GAMMA_FUP > 0, default 0 = OFF): within GAMMA_UPL (20) shell widths
  w = R/Gamma_sh^2 ahead of the shock, upstream cells split above f_up w and never merge.
  Tested 2026-12-01 on 1 track to t_end: no gain. Paper score alone: dlnG/dlnt = -1.525,
  shock radius within 0.026 (R/2G_sh^2), Gamma(chi)/BM = 1.01-1.03 for chi = 1.5-100, energy
  drift 2e-3, ~1.9e4 its; f_up = 0.5 / 0.25 gave the same profile and noisier peak-Gamma
  slopes (-1.45 / -1.39). The tail (chi > 100) departs from BM by the Lagrangian inner face.

  Boundaries: inner face Lagrangian (contact speed), outer face at 1.05 c (paper Sect. 3.5).

  Environment: GAMMA_NTH (32), GAMMA_LFAC0 (100), GAMMA_NDN (1000), GAMMA_NUP (100),
  GAMMA_NSUB (64), GAMMA_NMAX (4000), GAMMA_UPFAC (10), GAMMA_UPN (10), GAMMA_DTHREG (pi/2000),
  GAMMA_TEND (8.81e6), GAMMA_ITMAX, GAMMA_DPD (dumps per decade of t, 100), GAMMA_FUP (0), GAMMA_UPL (20).
*/
#include "../../environment.h"
#include "../../grid.h"
#include "../../constants.h"
#include "../../simu.h"

static int    envInt(const char *k, int d){ const char *s = getenv(k); return s ? atoi(s) : d; }
static double envDbl(const char *k, double d){ const char *s = getenv(k); return s ? atof(s) : d; }

static int    Nth     = envInt("GAMMA_NTH", 32);
static double lfac0   = envDbl("GAMMA_LFAC0", 100.);    // fluid Gamma behind the shock at t0
static int    Ndn     = envInt("GAMMA_NDN", 1000);
static int    Nup     = envInt("GAMMA_NUP", 100);
static int    Nsub    = envInt("GAMMA_NSUB", 64);
static int    Nmax    = envInt("GAMMA_NMAX", 4000);
static double upfac   = envDbl("GAMMA_UPFAC", 10.);
static int    upn     = envInt("GAMMA_UPN", 10);
static double dth_reg = envDbl("GAMMA_DTHREG", PI/2000.);
static double t_end   = envDbl("GAMMA_TEND", 8.81e6);
static long   ITMAX   = envInt("GAMMA_ITMAX", 2000000000);
static double dpd     = envDbl("GAMMA_DPD", 100.);
static double f_up    = envDbl("GAMMA_FUP", 0.);       // upstream dr <= f_up R/G_sh^2 near the shock (0: paper only)
static double upL     = envDbl("GAMMA_UPL", 20.);      // ... within upL R/G_sh^2 ahead of it

static double split_S = 3.;
static double merge_S = 0.1;

// medium and blast
static double n_ext   = 1.;            // cm^-3
static double eta     = 1.e-5;         // p/(rho c^2) of the medium
static double Etot    = 1.e53;         // erg
static double th_simu = PI/32.;
static double th_min  = 0.;

// normalisation: density to the medium, lengths in light-seconds
static double rhoNorm = n_ext*mp_;
static double lNorm   = c_;
static double vNorm   = c_;
static double pNorm   = rhoNorm*vNorm*vNorm;

// BM (1976) at t0 set by Gamma0: Gamma_sh^2 = 2 Gamma0^2, E = 8 pi n mp c^5 t^3 Gamma_sh^2 / 17
static double G2sh0   = 2.*lfac0*lfac0;
static double tstart  = pow(Etot*17./(8.*PI*n_ext*mp_*pow(c_,5.)*G2sh0), 1./3.);
static double RShock  = c_*tstart*(1. - 1./(1. + 8.*G2sh0));       // cm
static double width0  = RShock/G2sh0;                               // cm, R/Gamma_sh^2

// BM primitives (normalised) at radius r (cm), time t (s); outside the shock: the medium
static void calcBM(double r, double t, double *rho, double *v, double *p){
  double G2  = Etot*17./(8.*PI*n_ext*mp_*pow(c_,5.)*pow(t,3.));
  double chi = (1. + 8.*G2)*(1. - r/(c_*t));
  if (chi < 1.){ *rho = 1.; *v = 0.; *p = eta; return; }
  double ha  = 1. + eta*GAMMA_/(GAMMA_-1.);
  double pf  = 2./3.*G2*ha;                    // units of rho_ext c^2
  double lf2 = 0.5*G2/chi + 1.;
  double D   = 2.*G2*pow(chi, -7./4.);
  *p   = pf*pow(chi, -17./12.);
  *rho = D/sqrt(lf2);
  *v   = sqrt(1. - 1./lf2);
}

// (D, S, E = tau + D) -> (rho, v, p) for the ideal gas, 1D radial: bisection on p
static void cons2primIC(double D, double S, double E, double *rho, double *v, double *p){
  double g = GAMMA_;
  double lo = 0., hi = E;
  for (int n = 0; n < 200; ++n){
    double pm = 0.5*(lo + hi);
    double vm = S/(E + pm);
    double r  = D*sqrt(1. - vm*vm);
    double pn = (g-1.)/g*((E + pm)*(1. - vm*vm) - r);
    if (pn > pm) lo = pm; else hi = pm;
  }
  *p = 0.5*(lo + hi);
  *v = S/(E + *p);
  *rho = D*sqrt(1. - (*v)*(*v));
}


void loadParams(s_par *par){

  par->tini      = tstart;
  par->ncell[x_] = Ndn + Nup;
  par->ncell[y_] = Nth;
  par->nmax      = (Nmax > Ndn + Nup + 50) ? Nmax : Ndn + Nup + 50;
  par->ngst      = 2;

  normalizeConstants(rhoNorm, vNorm, lNorm);

  if (worldrank == 0){
    printf("BMwedge: Gamma0=%.1f t0=%.6e s R_sh=%.6e ls width R/G_sh^2=%.3f ls; Ndn=%d (dr=%.3e width) "
      "Nup=%d Nth=%d nmax=%d; regrid S=dr/(r_out*%.3e)*G^1.5 in [%.2f,%.2f], x%.0f in %d cells ahead; t_end=%.3e; f_up=%.2f within %.0f widths\n",
      lfac0, tstart, RShock/lNorm, width0/lNorm, Ndn, 50./Ndn, Nup, Nth, par->nmax, dth_reg,
      merge_S, split_S, upfac, upn, t_end, f_up, upL);
  }

}


int Grid::initialGeometry(){

  double Rs  = RShock/lNorm;
  double w   = width0/lNorm;
  double ddn = 50.*w/Ndn;
  double dup = 50.*w/Nup;
  double dth = (th_simu - th_min)/ncell[y_];

  for (int j = 0; j < ncell[y_]; ++j){
    for (int i = 0; i < ncell[x_]; ++i){
      Cell *c = &Cinit[j][i];
      double r, dr;
      if (i < Ndn){ dr = ddn; r = Rs - 50.*w + (i+0.5)*ddn; }
      else        { dr = dup; r = Rs + (i-Ndn+0.5)*dup; }
      c->G.x[x_]  = r;
      c->G.dx[x_] = dr;
      c->G.x[y_]  = th_min + (j+0.5)*dth;
      c->G.dx[y_] = dth;
      c->computeAllGeom();
    }
  }
  return 0;

}


int Grid::initialValues(){

  if (GAMMA_ != 4./3.){ printf("WARNING - Set GAMMA_ to 4./3.\n"); }
  if (VI != 1.){ printf("WARNING - Set VI to 1.\n"); }

  double g = GAMMA_;
  for (int j = 0; j < ncell[F1]; ++j){
    for (int i = 0; i < ncell[MV]; ++i){
      Cell *c = &Cinit[j][i];
      double r  = c->G.x[x_];             // ls
      double dr = c->G.dx[x_];
      double rho, v, p;
      if (i >= Ndn){                      // upstream: exact medium
        rho = 1.; v = 0.; p = eta;
      }
      else {                              // volume average of D, S, tau over Nsub bins
        double sD = 0., sS = 0., sE = 0., sV = 0.;
        for (int n = 0; n < Nsub; ++n){
          double rl = r - dr/2. + n*dr/Nsub, rr = rl + dr/Nsub;
          double rm = 0.5*(rl + rr);
          double dV = rr*rr*rr - rl*rl*rl;
          double br, bv, bp;
          calcBM(rm*lNorm, tstart, &br, &bv, &bp);
          double lf2 = 1./(1. - bv*bv);
          double h   = 1. + g/(g-1.)*bp/br;
          sD += br*sqrt(lf2)*dV;
          sS += br*h*lf2*bv*dV;
          sE += (br*h*lf2 - bp)*dV;
          sV += dV;
        }
        cons2primIC(sD/sV, sS/sV, sE/sV, &rho, &v, &p);
      }
      c->S.prim[RHO] = rho;
      c->S.prim[VV1] = v;
      c->S.prim[VV2] = 0.;
      c->S.prim[PPP] = p;
      c->S.prim[TR1] = (i < Ndn) ? 2. : 1.;
    }
  }
  return 0;

}


void Grid::userKinematics(int it, double t){

  UNUSED(it);
  UNUSED(t);
  // outer face (and its ghost face) at 1.05 c; all others at the contact speed
  for (int j = 0; j < nde_nax[F1]; ++j){
    for (int n = 0; n < ngst; ++n){
      Itot[j][ntrack[j]-2-n].v = 1.05;
    }
  }

}


void Cell::userSourceTerms(double dt){

  UNUSED(dt);

}


void Grid::userBoundaries(int it, double t){

  UNUSED(it);
  UNUSED(t);

}


int Grid::checkCellForRegrid(int j, int i){

  // reads track j only (see header)
  Cell *c    = &Ctot[j][i];
  double rout = Ctot[j][iRbnd[j]-1].G.x[r_];
  double S    = c->G.dx[r_]/(rout*dth_reg)*pow(c->S.lfac(), 1.5);

  // shock = outermost cell with p above the medium's; refine the upn cells ahead of it
  int iS = iLbnd[j]+1;
  for (int ii = iRbnd[j]-1; ii > iLbnd[j]; --ii){
    if (Ctot[j][ii].S.prim[PPP] > 1.5*eta){ iS = ii; break; }
  }
  int dist = i - iS;
  if (dist > 0 and dist <= upn) S *= upfac;

  // upstream resolution tied to the shell width w = R/Gamma_sh^2 = r/(2 Gamma_max^2) (f_up > 0):
  // the shock sweeps upstream cells at ~c, so their size sets both dt (~CFL dr/c) and how much
  // the front smears. Within upL shell widths ahead of the shock: split above f_up w, never
  // merge. w grows as t^4, so the cost stays bounded (~ 2 Gamma_sh0^2/(3 CFL f_up) its).
  if (f_up > 0. and dist > 0){
    double Gm = 1.;
    for (int ii = iS; ii >= iS-5 and ii > iLbnd[j]; --ii){ Gm = fmax(Gm, Ctot[j][ii].S.lfac()); }
    double rS = Ctot[j][iS].G.x[r_] + Ctot[j][iS].G.dx[r_]/2.;
    double w  = rS/(2.*Gm*Gm);
    if (c->G.x[r_] - rS < upL*w){
      if (c->G.dx[r_] > f_up*w) return(split_);
      if (S > split_S) return(split_);
      return(skip_);
    }
  }

  if (S > split_S) return(split_);
  if (S < merge_S) return(merge_);
  return(skip_);

}


void Cell::user_regridVal(double *res){

  // only used by CIRC_REGRID_ (disabled): the same score without the shock factor
  *res = G.dx[r_]/(G.x[r_]*dth_reg)*pow(S.lfac(), 1.5);

}


void FluidState::cons2prim_user(double *rho, double *p, double *uu){

  UNUSED(rho);
  UNUSED(p);
  UNUSED(uu);

}


void Simu::dataDump(){

  static double t_next = 0.;
  if (t_next == 0.) t_next = tstart*pow(10., 1./dpd);
  if (t >= t_next){
    grid.printCols(it, t);
    while (t_next <= t) t_next *= pow(10., 1./dpd);
  }

}


void Simu::runInfo(){

  if ((worldrank == 0) and (it%100 == 0)){ printf("it: %ld time: %le dt: %le\n", it, t, dt); fflush(stdout); }

}


void Simu::evalEnd(){

  if (t > t_end or it >= ITMAX){ grid.printCols(it, t); stop = true; }

}
