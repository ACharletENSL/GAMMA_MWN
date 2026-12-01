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
  face is Lagrangian (jet tracks: the shell tail; wind tracks: static at R0) -- prescribing it
  at beta0 in wind tracks would sweep through static cells at ~c, and update_dt has no
  limit on a cell collapsing under its own moving face.

  Regrid targets are scale-free (checkCellForRegrid): ejecta (tracer > 0.5) dr0 = Delta0/Nsh;
  shocked wind r/N_fs; unshocked wind f_w r within f_zone r of the track's outer edge (where
  the shell is) and f_wc r further behind (wind tracks only carry static wind there).

  Environment (runtime): GAMMA_NSH, GAMMA_NAHEAD, GAMMA_NTH, GAMMA_NMAX, GAMMA_NFS,
  GAMMA_TEND (lab s), GAMMA_ITMAX, GAMMA_DLOGT (dump spacing in log10 t).
*/

#include "../../environment.h"
#include "../../grid.h"
#include "../../constants.h"
#include "../../simu.h"

#if EOS_ != TAUB_EOS_
  #warning "TopHatWind assumes the Taub-Mathews EOS (h of the cold shell below)"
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
static double th_max  = 0.2;            // rad, theta extent of the box

// ---- grid and run ---------------------------------------------------------------------
static int    Nsh     = envInt("GAMMA_NSH", 300);
static int    Nahead  = envInt("GAMMA_NAHEAD", 20);
static int    Nth     = envInt("GAMMA_NTH", 200);
static int    Nmax    = envInt("GAMMA_NMAX", 800);
static double f_ahead = 0.05;           // initial wind buffer ahead of the shell, units of R0
static double vOut    = 1.05;           // outer-face velocity (c)
static double f_w     = 2.5e-3;         // unshocked wind near the front: target dr/r
static double f_wc    = 0.05;           // unshocked wind far behind the front: target dr/r
static double f_zone  = 0.1;            // "near the front": R_out - r < f_zone r
static double N_fs    = envDbl("GAMMA_NFS", 1.e6);   // shocked wind: target dr = r/N_fs
static double t_end   = envDbl("GAMMA_TEND", 5.e4);  // lab s (R ~ 1.5e15 cm ~ 3 R_cross)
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
  par->ncell[y_] = Nth;
  par->nmax      = Nmax;
  par->ngst      = 2;

  normalizeConstants(rhoNorm, vNorm, lNorm);

  if (worldrank == 0){
    double nj = th_j/th_max*Nth;
    printf("TopHatWind: E=%.3e G0=%.1f th_j=%.3f T=%.3f s A*=%.2f R0=%.3e cm\n",
      Eiso, Gam0, th_j, T_eng, A_star, R0);
    printf("  rho0'=%.4e g/cm3, rho_w(R0)=%.4e, dr0=%.3e cm, Nsh=%d Nahead=%d Nth=%d Nmax=%d N_fs=%.2e\n",
      rho0, A_w/(R0*R0), dr0*lNorm, Nsh, Nahead, Nth, Nmax, N_fs);
    printf("  t0=%.4e s, t_end=%.4e s, jet tracks = %.3f (edge %s a track boundary)\n",
      R0/c_, t_end, nj, fabs(nj - round(nj)) < 1e-9 ? "on" : "NOT on");
  }

}


int Grid::initialGeometry(){

  double R0l  = R0/lNorm;
  double D0l  = D0/lNorm;
  double dra  = f_ahead*R0l/Nahead;
  double dth  = th_max/ncell[y_];

  for (int j = 0; j < ncell[y_]; ++j){
    for (int i = 0; i < ncell[x_]; ++i){
      Cell *c = &Cinit[j][i];
      double r, dr;
      if (i < Nsh){ dr = dr0; r = R0l + (i+0.5)*dr0; }
      else        { dr = dra; r = R0l + D0l + (i-Nsh+0.5)*dra; }
      c->G.x[x_]  = r;
      c->G.dx[x_] = dr;
      c->G.x[y_]  = (j+0.5)*dth;
      c->G.dx[y_] = dth;
      c->computeAllGeom();
    }
  }
  return 0;

}


int Grid::initialValues(){

  if (VI != 1.){ printf("WARNING - TopHatWind expects VI = 1\n"); }

  for (int j = 0; j < ncell[F1]; ++j){
    for (int i = 0; i < ncell[MV]; ++i){
      Cell *c = &Cinit[j][i];
      double r  = c->G.x[x_];               // ls
      double th = c->G.x[y_];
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

  // outer face (and its ghost face) of every track pushed at vOut; all other faces keep
  // the contact speed set by updateKinematics. Interface::lfac is never read.
  for (int j = 0; j < nde_nax[F1]; ++j){
    for (int n = 0; n < ngst; ++n){
      int iR = ntrack[j]-2-n;
      Itot[j][iR].v = vOut;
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
  // would feed the last cell's density in through the moving outer face). Inner ghosts
  // keep the default outflow copy.
  for (int j = 0; j < nde_nax[F1]; ++j){
    for (int i = iRbnd[j]; i < ntrack[j]; ++i){
      Cell *c = &Ctot[j][i];
      double rho, p;
      windState(c->G.x[r_], &rho, &p);
      c->S.prim[RHO] = rho;
      c->S.prim[UU1] = 0.;
      c->S.prim[UU2] = 0.;
      c->S.prim[PPP] = p;
      c->S.prim[TR1] = 0.;
    }
  }

}


int Grid::checkCellForRegrid(int j, int i){

  Cell *c   = &Ctot[j][i];
  double r  = c->G.x[r_];
  double dr = c->G.dx[r_];
  Cell *co  = &Ctot[j][iRbnd[j]-1];
  double Rout = co->G.x[r_] + co->G.dx[r_]/2.;

  double target, fsplit, fmerge;
  if (c->S.prim[TR1] > 0.5){            // ejecta (RS-compressed by ~3.9 in the lab)
    target = dr0;   fsplit = 3.;  fmerge = 0.15;
  }
  else if (c->S.lfac() > 1.01){         // shocked wind
    target = r/N_fs; fsplit = 3.; fmerge = 0.3;
  }
  else {                                // unshocked wind
    target = (Rout - r < f_zone*r) ? f_w*r : f_wc*r;
    fsplit = 2.;  fmerge = 0.25;
  }

  if (dr > fsplit*target) return(split_);
  if (dr < fmerge*target) return(merge_);
  return(skip_);

}


void Cell::user_regridVal(double *res){

  UNUSED(*res);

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
