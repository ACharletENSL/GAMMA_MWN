/*
  2D (r, theta) top-hat impulsive jet in a wind: cold shell coasting at Gamma0 into
  rho = A r^-2, followed through reverse-shock crossing to the start of deceleration.
  Hydrodynamic set-up test for the very early afterglow (rise during the coasting phase).
  Author A. Charlet (with Claude), 2026-12.

  Physics (CGS, set below): E_iso = 1e53 erg, theta_j = 0.1, Gamma0 = 200, T = 1 s
  (Delta0 = cT), A_* = 1, R0 = 1e12 cm. Thick shell: T > t_dec(thin) = 0.19 s; rho4'/rho1 =
  R_dec/Delta0 = 1.5e4 is constant in a wind, so Gamma3 ~ 96.5 (Gamma34 ~ 1.28) holds until
  the reverse shock crosses at R ~ 5.4e14 cm; then Gamma ~ R^-1/2 (BM, k = 2).

  Grid. Every theta track starts with the same radial cells: Nsh uniform cells over the shell
  [R0, R0+Delta0], then Nahead cells of wind out to R0+Delta0+f_ahead*R0. Tracks with
  theta < theta_j hold the shell, the others are wind only. Interfaces move with the contact
  speed (VI = 1) except the outer face of every track, pushed at vOut = 1.05 c (as in
  Jet.cpp): the buffer ahead of the forward shock grows as 0.05 c t, and wind enters through
  that face from ghost cells reset to the exact A r^-2 profile (userBoundaries). The inner
  face of EVERY track moves at the axis track's Lagrangian tail speed (~beta0), so all tracks
  share r_in(t) and r_out(t). (Leaving the wind tracks' inner face static at R0, as first done,
  made them extend below the jet tracks' tail, where the theta coupling met the jet tracks'
  Gamma=200 ghost cells: dt collapsed to ~1e-8 s by t ~ 50-110 s; 2d.cpp keeps ghost-active
  theta pairs, which the BM wedge needs, so a common r_in is what prevents it here.) The wind swept by the inner face leaves through it.

  Regrid (checkCellForRegrid): ejecta (tracer > 0.5) keep Lagrangian cells of the initial size
  dr0 = Delta0/Nsh (split > 3 dr0, merge < 0.15 dr0). The wind -- unshocked, shocked by the FS,
  and lateral -- uses the GAMMA paper's score (Ayache+2022 Sect. 5.2), validated here on the
  BM wedge (Tests/BMwedge.cpp: Gamma(chi) within 1-4% of BM): S = dr/(r_out dth_reg) Gamma^1.5
  in [0.1, 3]. The paper also multiplies S by upfac = 10 in the upn = 10 cells ahead of the
  forward shock; here upfac defaults to 1 (off). The refined upstream cells are merged several
  times just behind the FS, where the gradients are steepest, and each merge leaves a density
  error. The 1D shocked-wind density scatter is 4.9% at upfac 10 and 2.0% at upfac 1. In 2D the
  merges seed track-to-track mesh misalignment: the per-track scatter falls from 14% to ~1% at
  50 tracks. Crossing radius, Gamma_CD and the deceleration slope are unchanged, and the run is
  ~40% cheaper. The upstream cells about to be swept set dt (~ CFL dr/c), so dt grows ~ r.
  The wind merge threshold is 0.03, not the paper's 0.1. A strong relativistic shock divides a
  swept cell's score by 4 Gamma^1/2 (lab compression 4 Gamma^2, S ~ dr Gamma^1.5): ~40 at Gamma
  ~ 100, so cells split at S ~ 1.5-3 come out at ~0.04-0.075, and at 0.1 every one of them is
  merged right behind the FS. Each merge widens the range of onset radii a cell carries: in 1D
  the observer-time span of a shocked-wind cell's onset (dT/T = q dr_on/r_on) is 2.5% (crossing)
  and 4-5% (BM) at 0.1, and 0.25% / 0.5% at 0.03. At 0.03 the newest cells are as fine as the
  smeared FS allows (q x its width / R). The noise is unchanged and p_FS is closer to the
  self-similar value. The shocked wind keeps ~4x the cells (~1000 at 1.5e16 cm), so the run
  costs ~3.4x more. At 0.01 the newest cells gain nothing and the run costs 9.6x.

  Builds for both GAMMA paths: 2D (r, theta; DIMENSIONS 2d, GEOMETRY spherical) and pure 1D
  (DIMENSIONS 1d, GEOMETRY spherical1D: the shell is the whole sphere, no theta; GAMMA_NTH and
  GAMMA_THMAX are ignored). The grid accessors below hide the [j] track index of the 2D path.

  Environment (runtime): GAMMA_NSH, GAMMA_NAHEAD, GAMMA_NTH, GAMMA_THMAX (0.2), GAMMA_NMAX, GAMMA_DTHREG (pi/2000),
  GAMMA_UPFAC (1; paper 10), GAMMA_UPN (10), GAMMA_UPDN (0, off), GAMMA_FRONT_SD (0), GAMMA_SPLIT_W (3), GAMMA_MERGE_W (0.03; paper 0.1), GAMMA_SPLIT_EJ (3),
  GAMMA_MERGE_EJ (0.15), GAMMA_TEND (lab s), GAMMA_ITMAX, GAMMA_DLOGT (dump spacing
  in log10 t).
*/

#include "../../environment.h"
#include "../../grid.h"
#include "../../constants.h"
#include "../../simu.h"

#if EOS_ != TAUB_EOS_
  #warning "TopHatWind assumes the Taub-Mathews EOS (h of the cold shell below)"
#endif

// grid accessors: track j of the 2D path, the single track of the 1D one
#if NUM_D == 1
  #define CT(j,i)  Ctot[i]
  #define CI(j,i)  Cinit[i]
  #define IT(j,i)  Itot[i]
  #define ILB(j)   iLbnd
  #define IRB(j)   iRbnd
  #define NTRK(j)  ntrack
  #define NJ_TOT   1
  #define NJ_INIT  1
  #define J_AXIS   0
#else
  #define CT(j,i)  Ctot[j][i]
  #define CI(j,i)  Cinit[j][i]
  #define IT(j,i)  Itot[j][i]
  #define ILB(j)   iLbnd[j]
  #define IRB(j)   iRbnd[j]
  #define NTRK(j)  ntrack[j]
  #define NJ_TOT   nde_nax[F1]
  #define NJ_INIT  ncell[F1]
  #define J_AXIS   (jLbnd+1)
#endif

static int    envInt(const char *k, int d){ const char *s = getenv(k); return s ? atoi(s) : d; }
static double envDbl(const char *k, double d){ const char *s = getenv(k); return s ? atof(s) : d; }

// ---- physical parameters (CGS) --------------------------------------------------------
static double Eiso    = 1.e53;          // erg, isotropic-equivalent kinetic energy
static double Gam0    = 200.;           // shell Lorentz factor
static double th_j    = 0.1;            // rad, top-hat half-opening angle
static double T_eng   = 1.;             // s, shell duration: Delta0 = c T
static double A_star  = 1.;
static double A_w     = 5.e11*A_star;   // g/cm, rho_wind = A_w r^-2
static double R0      = 1.e12;          // cm, shell inner edge at t0 = R0/c
static double Theta0  = 5.e-5;          // shell p/(rho c^2) (cold)
static double eta_w   = 1.e-5;          // wind  p/(rho c^2) (cold)
static double th_max  = envDbl("GAMMA_THMAX", 0.2); // rad, theta extent of the box (GAMMA_NTH=1 GAMMA_THMAX=0.01: one jet track, i.e. 1D)

// ---- grid and run ---------------------------------------------------------------------
static int    Nsh     = envInt("GAMMA_NSH", 300);
static int    Nahead  = envInt("GAMMA_NAHEAD", 20);
static int    Nth     = envInt("GAMMA_NTH", 200);
static int    Nmax    = envInt("GAMMA_NMAX", 1500);
static double f_ahead = 0.05;           // initial wind buffer ahead of the shell, units of R0
static double vOut    = 1.05;           // outer-face velocity (c)
static double dth_reg = envDbl("GAMMA_DTHREG", PI/2000.);  // radial-resolution scale of the regrid score (paper)
static double upfac   = envDbl("GAMMA_UPFAC", 1.);   // score factor in the upn cells ahead of the FS (paper: 10; 1 = off, see header)
static int    upn     = envInt("GAMMA_UPN", 10);
// Refinement layer BEHIND the FS (off by default, GAMMA_UPDN = 0). A cell swept by a strong
// relativistic shock comes out with its score divided by 4 Gamma^1/2 (lab compression 4 Gamma^2,
// score ~ dr Gamma^1.5), so every swept cell lands below the merge threshold and is merged several
// times right behind the front, where the gradients are steepest: that merge cascade is the
// shocked-wind noise (more of it with upfac > 1). With updn > 0 the updn shocked cells behind the
// front get S x (upfac 4 Gamma^1/2)^w, w falling linearly from 1 at the front to 0 updn cells
// back: a freshly shocked cell keeps its Lagrangian size and the merges spread over the layer.
static int    updn    = envInt("GAMMA_UPDN", 0);
// front used for the upn/updn zones: 0 = outermost 'hot' cell (p > 1e3 p_w or Gamma > 1.05; the
// outer end of the smeared shock), 1 = outermost cell flagged by GAMMA's shock detector (Sd).
static int    front_sd = envInt("GAMMA_FRONT_SD", 0);
// regrid bands: wind score S in [merge_w, split_w] (paper [0.1, 3]; merge 0.03 here so the cells
// swept by the FS are not merged behind it, see header), ejecta dr/target in [merge_ej, split_ej]
static double split_w  = envDbl("GAMMA_SPLIT_W", 3.);
static double merge_w  = envDbl("GAMMA_MERGE_W", 0.03);
static double split_ej = envDbl("GAMMA_SPLIT_EJ", 3.);
static double merge_ej = envDbl("GAMMA_MERGE_EJ", 0.15);
static double f_zone  = 0.1;            // the paper's score applies within f_zone r of the track's outer edge
static double f_wc    = 0.05;           // deeper, static wind: dr in [0.5, 2] f_wc r
static double f_vac   = 1.e-4;          // inner ghosts: density x f_vac, cold (~vacuum behind the shell)
#include <vector>
static std::vector<int> iS_track;       // per-track forward-shock index, refreshed at each regrid sweep
static double t_end   = envDbl("GAMMA_TEND", 5.e5);  // lab s (R ~ 1.5e16 cm: RS crosses at ~2.7e4 s, then ~1 decade of deceleration)
static long   ITMAX   = envInt("GAMMA_ITMAX", 2000000000);
static double dlogt   = envDbl("GAMMA_DLOGT", 0.02); // dump spacing in log10(t)

// ---- derived --------------------------------------------------------------------------
static double D0      = c_*T_eng;                                   // cm
static double beta0   = sqrt(1. - 1./(Gam0*Gam0));
static double h0      = 2.5*Theta0 + sqrt(2.25*Theta0*Theta0 + 1.);  // Taub-Mathews enthalpy
// lab kinetic energy density of the cold shell: rho' c^2 (Gam0^2 h0 - Theta0 - Gam0); with
// rho' = rho0 (R0/r)^2 over [R0, R0+D0] the shell carries exactly Eiso (isotropic equiv.)
static double rho0    = Eiso/(4.*PI*R0*R0*D0*c_*c_*(Gam0*Gam0*h0 - Theta0 - Gam0));

// normalisation: density to the shell's initial comoving density, lengths in light-seconds
static double rhoNorm = rho0;
static double lNorm   = c_;
static double vNorm   = c_;
static double pNorm   = rhoNorm*vNorm*vNorm;

static double dr0     = D0/Nsh/lNorm;                                // ls, shell cell size

static void windState(double r_ls, double *rho, double *p){
  double r = r_ls*lNorm;
  double rw = A_w/(r*r);
  *rho = rw/rhoNorm;
  *p   = eta_w*rw*c_*c_/pNorm;
}


void loadParams(s_par *par){

  par->tini      = R0/c_;                 // s
  par->ncell[x_] = Nsh + Nahead;
  #if NUM_D == 2
    par->ncell[y_] = Nth;
  #endif
  par->nmax      = Nmax;
  par->ngst      = 2;

  normalizeConstants(rhoNorm, vNorm, lNorm);

  if (worldrank == 0){
    double nj = NUM_D == 2 ? th_j/th_max*Nth : 1.;
    printf("TopHatWind: E=%.3e G0=%.1f th_j=%.3f T=%.3f s A*=%.2f R0=%.3e cm\n",
      Eiso, Gam0, th_j, T_eng, A_star, R0);
    printf("  rho0'=%.4e g/cm3, rho_w(R0)=%.4e, dr0=%.3e cm, Nsh=%d Nahead=%d Nth=%d Nmax=%d; regrid dth_reg=%.3e x%.0f in %d cells ahead\n",
      rho0, A_w/(R0*R0), dr0*lNorm, Nsh, Nahead, Nth, Nmax, dth_reg, upfac, upn);
    printf("  t0=%.4e s, t_end=%.4e s, jet tracks = %.3f (edge %s a track boundary)\n",
      R0/c_, t_end, nj, fabs(nj - round(nj)) < 1e-9 ? "on" : "NOT on");
  }

}


int Grid::initialGeometry(){

  double R0l  = R0/lNorm;
  double D0l  = D0/lNorm;
  double dra  = f_ahead*R0l/Nahead;
  #if NUM_D == 2
    double dth = th_max/ncell[y_];
  #endif

  for (int j = 0; j < NJ_INIT; ++j){
    for (int i = 0; i < ncell[x_]; ++i){
      Cell *c = &CI(j,i);
      double r, dr;
      if (i < Nsh){ dr = dr0; r = R0l + (i+0.5)*dr0; }
      else        { dr = dra; r = R0l + D0l + (i-Nsh+0.5)*dra; }
      c->G.x[x_]  = r;
      c->G.dx[x_] = dr;
      #if NUM_D == 2
        c->G.x[y_]  = (j+0.5)*dth;
        c->G.dx[y_] = dth;
      #endif
      c->computeAllGeom();
    }
  }
  return 0;

}


int Grid::initialValues(){

  if (VI != 1.){ printf("WARNING - TopHatWind expects VI = 1\n"); }
  iS_track.assign(NJ_TOT, -1);          // serial here; regrid then writes entry j from track j only

  for (int j = 0; j < NJ_INIT; ++j){
    for (int i = 0; i < ncell[MV]; ++i){
      Cell *c = &CI(j,i);
      double r  = c->G.x[x_];               // ls
      #if NUM_D == 2
        double th = c->G.x[y_];
      #else
        double th = 0.;                     // 1D: the whole sphere is jet
      #endif
      if (i < Nsh and th < th_j){
        double R0l = R0/lNorm;
        double rho = (R0l/r)*(R0l/r);       // rho'/rho0, normalised
        c->S.prim[RHO] = rho;
        c->S.prim[VV1] = beta0;
        c->S.prim[VV2] = 0.;
        c->S.prim[PPP] = Theta0*rho;        // p/(rho0 c^2)
        c->S.prim[TR1] = 1.;
      }
      else{
        double rho, p;
        windState(r, &rho, &p);
        c->S.prim[RHO] = rho;
        c->S.prim[VV1] = 0.;
        c->S.prim[VV2] = 0.;
        c->S.prim[PPP] = p;
        c->S.prim[TR1] = 0.;
      }
    }
  }
  return 0;

}


void Grid::userKinematics(int it, double t){

  UNUSED(it);
  UNUSED(t);

  // outer face (and its ghost face) of every track pushed at vOut; inner face (and its ghost
  // face) of every track at the FLUID velocity of the axis track's first active cell, so all
  // tracks share r_in(t) and r_out(t) and their radial domains overlap exactly. (With the wind
  // tracks' inner face left at R0 they extended below the jet tracks' tail and met their
  // ghosts.) Not the face's contact speed: against the ~vacuum inner ghosts that is the
  // backward vacuum front of the hot tail, ~-c in the lab -- the domain then stretched back
  // to r ~ 900 ls by t ~ 9e4 s, filled with rho ~ 1e-26 cells, saturated nmax and crashed
  // cons2prim (jet11). Material slower than the face leaves through it. Wind swept by the
  // face leaves too; cells shrinking there merge at ~f_wc r/2. All other faces keep the
  // contact speed. Single MPI rank assumed (the axis track is local). Interface::lfac is
  // never read.
  int ja = J_AXIS;
  UNUSED(ja);                           // 1D: the accessors drop the track index
  double u1  = CT(ja,ILB(ja)+1).S.prim[UU1];
  double vIn = u1/sqrt(1. + u1*u1);
  for (int j = 0; j < NJ_TOT; ++j){
    for (int n = 0; n < ngst; ++n){
      IT(j,NTRK(j)-2-n).v = vOut;
      IT(j,n).v = vIn;
    }
  }

}


void Cell::userSourceTerms(double dt){

  UNUSED(dt);

}


void Grid::userBoundaries(int it, double t){

  UNUSED(it);
  UNUSED(t);

  // outer ghosts: the exact unperturbed wind at their radius (the default outflow copy
  // would feed the last cell's density in through the moving outer face).
  // inner ghosts: ~vacuum -- the first cell's velocity, 1e-4 of its density, cold
  // (p = Theta0 rho). Behind the shell is ~vacuum. A plain copy of a HOT tail (once the
  // reverse shock reaches it) is a piston doing p v work on the domain (+23% of the box
  // energy by t = 5e4 s, jet5_vlo); capping only its pressure still let the copy STREAM IN
  // wherever a track's fluid outran the common inner face (the axis tail's speed): x16 in
  // energy after crossing at 50 tracks (jet9_lo).
  for (int j = 0; j < NJ_TOT; ++j){
    for (int i = IRB(j); i < NTRK(j); ++i){
      Cell *c = &CT(j,i);
      double rho, p;
      windState(c->G.x[r_], &rho, &p);
      c->S.prim[RHO] = rho;
      c->S.prim[UU1] = 0.;
      c->S.prim[UU2] = 0.;
      c->S.prim[PPP] = p;
      c->S.prim[TR1] = 0.;
      c->S.prim2cons(c->G.x[r_]);
      c->S.state2flux(c->G.x[r_]);
    }
    for (int i = 0; i <= ILB(j); ++i){
      Cell *c = &CT(j,i);
      c->S.prim[RHO] *= f_vac;
      c->S.prim[PPP]  = Theta0*c->S.prim[RHO];
      c->S.prim2cons(c->G.x[r_]);
      c->S.state2flux(c->G.x[r_]);
    }
  }

}


int Grid::checkCellForRegrid(int j, int i){

  // reads track j only: Grid::regrid runs the tracks in parallel
  Cell *c   = &CT(j,i);
  double dr = c->G.dx[r_];

  // forward shock of track j, once per regrid sweep (the first active cell opens the sweep)
  if (i == ILB(j)+1){
    int iS = -1;
    double rout_ = CT(j,IRB(j)-1).G.x[r_];
    for (int ii = IRB(j)-1; ii > ILB(j) and rout_ - CT(j,ii).G.x[r_] < f_zone*CT(j,ii).G.x[r_]; --ii){
      double rwi, pwi;
      windState(CT(j,ii).G.x[r_], &rwi, &pwi);
      // a real shock: the wind's p = 1e-5 rho c^2 is so low that numerical heating of the
      // upstream (merges of slightly moving cells) passes 1.5 p_w ~20 R/(2G^2) ahead of the FS
      #if SHOCK_DETECTION_ == ENABLED_
        if (front_sd){ if (CT(j,ii).isShocked){ iS = ii; break; } else continue; }
      #endif
      if (CT(j,ii).S.prim[PPP] > 1.e3*pwi or CT(j,ii).S.lfac() > 1.05){ iS = ii; break; }
    }
    iS_track[j] = iS;
  }

  // ejecta: target max(dr0, r_out dth_reg / Gamma^1.5). While the shell coasts the paper's term
  // is far below dr0 (~2e-5 ls at R0, where it alone would ask ~5e4 cells across the shell), so
  // the ejecta keep their initial Lagrangian size dr0; once the shell decelerates after RS
  // crossing it takes over, as for the BM wedge -- a fixed dr0 then pinned dt at the tail
  // (dt/t fell ~100x after crossing).
  if (c->S.prim[TR1] > 0.5){
    double rout_e = CT(j,IRB(j)-1).G.x[r_];
    double tgt = fmax(dr0, rout_e*dth_reg/pow(c->S.lfac(), 1.5));
    if (dr > split_ej*tgt) return(split_);
    if (dr < merge_ej*tgt) return(merge_);
    return(skip_);
  }

  // wind: the GAMMA paper's score (Ayache+2022 Sect. 5.2; validated on the BM wedge, BMwedge.cpp)
  //   S = dr/(r_out dth_reg) Gamma^1.5,  split S > 3, merge S < merge_w (0.03; paper 0.1),  S x upfac (default 1) in the upn
  //   cells ahead of the forward shock (outermost cell with p > 1e3 p_wind or Gamma > 1.05).
  // Its scale is r_out, so on wind-only tracks (inner face static at R0) it would keep ~4000
  // static cells per track; the paper's jet domain is a thin shell. So it applies to shocked
  // wind and to the zone within f_zone r of the outer edge (jet head, FS, the upstream it is
  // about to sweep, and the lateral wind next to the head); the deeper static wind gets ~f_wc r.
  double r    = c->G.x[r_];
  double rout = CT(j,IRB(j)-1).G.x[r_];
  double rw, pw;
  windState(r, &rw, &pw);
  bool hot = (c->S.prim[PPP] > 1.5*pw) or (c->S.lfac() > 1.001);
  if (not hot and rout - r > f_zone*r){
    if (dr > 2.*f_wc*r)  return(split_);
    if (dr < 0.5*f_wc*r) return(merge_);
    return(skip_);
  }

  int iS = iS_track[j];

  double S = dr/(rout*dth_reg)*pow(c->S.lfac(), 1.5);
  if (iS >= 0 and i > iS and i - iS <= upn) S *= upfac;
  if (updn > 0 and iS >= 0 and i <= iS and iS - i < updn and hot){
    double w = 1. - double(iS - i)/updn;
    S *= pow(upfac*4.*sqrt(c->S.lfac()), w);
  }

  if (S > split_w) return(split_);
  if (S < merge_w) return(merge_);
  return(skip_);

}


void Cell::user_regridVal(double *res){

  // only used by CIRC_REGRID_ (disabled)
  *res = G.dx[r_]/(G.x[r_]*dth_reg)*pow(S.lfac(), 1.5);

}


void FluidState::cons2prim_user(double *rho, double *p, double *uu){

  UNUSED(rho);
  UNUSED(p);
  UNUSED(uu);

}


void Simu::dataDump(){

  // log-spaced in lab time (the initial state is written by Simu::run, the last by evalEnd)
  static double t_next = 0.;
  if (t_next == 0.) t_next = par.tini*pow(10., dlogt);
  if (t >= t_next){
    grid.printCols(it, t);
    while (t_next <= t) t_next *= pow(10., dlogt);
  }

}


void Simu::runInfo(){

  if ((worldrank == 0) and (it%100 == 0)){
    printf("it: %ld time: %le dt: %le\n", it, t, dt);
    fflush(stdout);
  }

}


void Simu::evalEnd(){

  if (t >= t_end or it >= ITMAX){ grid.printCols(it, t); stop = true; }

}
