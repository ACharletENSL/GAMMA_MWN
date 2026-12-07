/*
* @Author: Eliot Ayache
* @Date:   2020-06-11 13:38:45
* @Last Modified by:   Eliot Ayache
* @Last Modified time: 2021-04-12 13:58:37
*/
#include "simu.h"
#include "mpisetup.h"
#include "environment.h"
#include "constants.h"
#include <omp.h>

Simu::Simu(){

  stop = false;
  t = 0;
  it = 0;

}


Simu::~Simu(){}


void Simu::initialise(){

  loadParams(&par);
  t = par.tini;
  grid.initialise(par);
  grid.initialGeometry();
  grid.initialValues();
  mpi_distribute(&grid);
  grid.prepForRun();

  #if LOCAL_SYNCHROTRON_ == ENABLED_
    grid.apply(&Cell::radiation_initGammas);
  #endif

}


// GAMMA_TIMING=N (opt-in): every N iterations print the wall time per phase since the last
// print, the active cell count, theta-neighbour pairs per cell (2D) and the mean dt. Off: no timer
// calls, behaviour unchanged.
static void timingReport(Grid &grid, long it, double t, const double *tw, double dtsum, long nwin){
  long ncell = 0, npair = 0;
  #if NUM_D == 2
    for (int j = grid.jLbnd+1; j <= grid.jRbnd-1; ++j){
      for (int i = grid.iLbnd[j]+1; i <= grid.iRbnd[j]-1; ++i){
        ncell++;
        npair += grid.Ctot[j][i].neigh[F1][1].size();
      }
    }
  #endif
  double tot = tw[0] + tw[1] + tw[2] + tw[3] + tw[4];
  printf("timing: it %ld t %le | %.3f ms/it | regrid %.1f%% ghosts+prep %.1f%% dt %.1f%% evolve %.1f%% io %.1f%% | "
    "ncell %ld theta_pairs/cell %.3f | mean dt %le | coherent families %d (largest %d)\n", it, t, 1e3*tot/nwin,
    100*tw[0]/tot, 100*tw[1]/tot, 100*tw[2]/tot, 100*tw[3]/tot, 100*tw[4]/tot, ncell, ncell ? (double) npair/ncell : 0.,
    dtsum/nwin, grid.coh_nfam, grid.coh_maxfam);
  fflush(stdout);
}


void Simu::run(){

  grid.updateGhosts(it, t);
  grid.printCols(it, t);

  static const long tim = getenv("GAMMA_TIMING") ? atol(getenv("GAMMA_TIMING")) : 0;
  double tw[5] = {0, 0, 0, 0, 0}, dtsum = 0., w0 = 0.;
  long nwin = 0;

  while (!stop){

    if (tim) w0 = omp_get_wtime();
    grid.regrid();
    if (tim){ double w = omp_get_wtime(); tw[0] += w - w0; w0 = w; }

    #if SHOCK_DETECTION_ == ENABLED_
      grid.apply(&Cell::resetShock);
    #endif

    grid.updateGhosts(it, t);
    grid.prepForUpdate(it, t);

    #if SHOCK_DETECTION_ == ENABLED_
      grid.apply(&Cell::detectShock);
    #endif
    if (tim){ double w = omp_get_wtime(); tw[1] += w - w0; w0 = w; }

    dt = CFL_ * grid.collect_dt();
    if (tim){ double w = omp_get_wtime(); tw[2] += w - w0; w0 = w; }

    grid.evolve(it, t, dt);
    if (tim){ double w = omp_get_wtime(); tw[3] += w - w0; w0 = w; }

    t += dt;
    it++;

    #if LOCAL_SYNCHROTRON_ == ENABLED_
      grid.apply(&Cell::radiation_injectParticles);
    #endif

    dataDump();
    runInfo();
    evalEnd();

    if (tim){
      tw[4] += omp_get_wtime() - w0; dtsum += dt; nwin++;
      if (it % tim == 0 and worldrank == 0){
        timingReport(grid, it, t, tw, dtsum, nwin);
        for (int k = 0; k < 5; ++k) tw[k] = 0.;
        dtsum = 0.; nwin = 0;
      }
    }

  }

}
