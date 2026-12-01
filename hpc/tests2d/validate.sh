#!/bin/bash
# Build and submit the 2D validation matrix (GAMMA paper Sect. 3.2-3.3 + BM wedge on the axis)
# for a baseline code and a fixed code, both running the SAME initial-condition files.
#
#   hpc/tests2d/validate.sh <base_ref> <fix_ref> [<mid_ref>]      (run from $G2D/repo)
#
# Builds land in $G2D/build/<test>_<label>, runs in $G2D/runs/<run>, slurm logs in $G2D/logs.
# <mid_ref> (optional): an intermediate code, run on the cheap paper-isentropic problem only,
# to attribute the base->fix change between commits.
set -euo pipefail
[ $# -ge 2 ] || { sed -n 2,10p "$0"; exit 2; }
base=$1; fix=$2; mid=${3:-}
G2D=${G2D:-$HOME/work/GAMMA_2D}; export G2D
HERE=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$G2D/logs"

CART="cartesian rel_cart IDEAL_EOS_ (5./3.) 0.2"
SPH="spherical rel_sph IDEAL_EOS_ (4./3.) 0.2"     # BM.cpp asks for an ideal 4/3 gas

build(){  # ref label
  local ref=$1 lab=$2
  MAKE_J=8 "$HERE/build.sh" "$ref" "isen_$lab"  Tests/isen2D        $CART "$fix" | tail -1
  MAKE_J=8 "$HERE/build.sh" "$ref" "isenP_$lab" Tests/isen2D_planar $CART "$fix" | tail -1
  MAKE_J=8 "$HERE/build.sh" "$ref" "st_$lab"    Tests/2DST          $CART "$fix" | tail -1
  MAKE_J=8 "$HERE/build.sh" "$ref" "bm_$lab"    Tests/BMwedge       $SPH  "$fix" | tail -1
}
build "$base" base
build "$fix"  fix
[ -n "$mid" ] && MAKE_J=8 "$HERE/build.sh" "$mid" isen_mid Tests/isen2D $CART "$fix" | tail -1

sub(){  # ncpu tag run VAR=VAL...
  local nc=$1 tag=$2 run=$3; shift 3
  sbatch --parsable --cpus-per-task="$nc" -J "$run" -o "$G2D/logs/$run.out" \
         "$HERE/run.sbatch" "$tag" "$run" "$@" | sed "s/$/ $run/"
}

for lab in base fix; do
  # paper isentropic (as shipped): determinism at 1/8/64 threads + base-vs-fix regression
  for nt in 1 8 64; do sub $nt isen_$lab isen_${lab}_N100_t$nt GAMMA_N=100; done
  # planar isentropic: L1 convergence vs exact (paper Table 2 resolutions + 200)
  for n in 20 50 100 200 300; do sub 32 isenP_$lab isenP_${lab}_N$n GAMMA_N=$n; done
  # 2D Riemann problem: paper resolution, plus a small grid for determinism
  sub 32 st_$lab st_${lab}_N300 GAMMA_N=300
  for nt in 1 8; do sub $nt st_$lab st_${lab}_N100_t$nt GAMMA_N=100; done
  # BM wedge on the axis: 32 tracks vs 1 track, full runs; determinism on the first 2000 its
  sub 32 bm_$lab bm_${lab}_nth32 GAMMA_NTH=32
  sub 4  bm_$lab bm_${lab}_nth1  GAMMA_NTH=1
  for nt in 1 8; do sub $nt bm_$lab bm_${lab}_nth32_it2000_t$nt GAMMA_NTH=32 GAMMA_ITMAX=2000; done
done
# control: the planar wave aligned with the moving direction (fixed code only)
for n in 50 100 200; do sub 32 isenP_fix isenP_fix_A0_N$n GAMMA_N=$n GAMMA_ANGLE=0; done
[ -n "$mid" ] && sub 1 isen_mid isen_mid_N100_t1 GAMMA_N=100
echo "submitted; squeue -u $USER"
