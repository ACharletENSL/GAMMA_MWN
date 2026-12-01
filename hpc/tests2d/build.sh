#!/bin/bash
# Build a 2D GAMMA binary from a git ref, without touching any working tree.
#
#   hpc/tests2d/build.sh <ref> <tag> <INITIAL> <GEOMETRY> <HYDRO> <EOS> <GAMMA_> <CFL_> [<tests_ref>]
#
# e.g. build.sh jet2d-base isen_base Tests/isen2D cartesian rel_cart IDEAL_EOS_ '(5./3.)' 0.2
#
# The tree at <ref> is exported (git archive) into $G2D/build/<tag>; the 2D configuration
# (NUM_D 2, DIMENSIONS 2d, IO text2d, the geometry/hydro/EOS/CFL given) is applied to
# THAT copy only, so the branch keeps the 1D Makefile/environment.h that setup.py drives.
# make -B always: the Makefile tracks no header dependencies.
# <tests_ref>: take src/Initial from that ref instead, so a baseline code (<ref>) runs
# exactly the same initial-condition files as the fixed one.
set -euo pipefail
[ $# -eq 8 ] || [ $# -eq 9 ] || { sed -n 2,14p "$0"; exit 2; }
ref=$1; tag=$2; init=$3; geom=$4; hydro=$5; eos=$6; gma=$7; cfl=$8; tref=${9:-}

G2D=${G2D:-$HOME/work/GAMMA_2D}
REPO=$G2D/repo
B=$G2D/build/$tag
rm -rf "$B"; mkdir -p "$B"
git -C "$REPO" archive "$ref" | tar -x -C "$B"
rev=$(git -C "$REPO" rev-parse --short "$ref")
if [ -n "$tref" ]; then
  rm -rf "$B/src/Initial"
  git -C "$REPO" archive "$tref" src/Initial | tar -x -C "$B"
  rev="$rev+tests@$(git -C "$REPO" rev-parse --short "$tref")"
fi

cd "$B"
sed -i -E \
  -e "s|^(INITIAL *= *).*|\1$init|" \
  -e "s|^(GEOMETRY *= *).*|\1$geom|" \
  -e "s|^(HYDRO *= *).*|\1$hydro|" \
  -e "s|^(DIMENSIONS *= *).*|\12d|" \
  -e "s|^(IO *= *).*|\1text2d|" Makefile
sed -i -E \
  -e "s|^(#define NUM_D +)[0-9]+|\12|" \
  -e "s|^(#define GAMMA_ +).*|\1$gma|" \
  -e "s|^(#define EOS_ +)[A-Z_]+|\1$eos|" \
  -e "s|^(#define CFL_ +)[0-9.eE+-]+|\1$cfl|" src/environment.h

{ echo "ref=$ref rev=$rev tag=$tag"; grep -E '^(INITIAL|GEOMETRY|HYDRO|DIMENSIONS|IO|TIMESTEP|SOLVER) ' Makefile;
  grep -E '^#define (NUM_D|GAMMA_|EOS_|CFL_|SPATIAL_RECONSTRUCTION_|SHOCK_DETECTION_|LOCAL_SYNCHROTRON_) ' src/environment.h; } > build_info.txt
cat build_info.txt

mkdir -p bin
make -B -j${MAKE_J:-8} > make.log 2>&1 || { tail -40 make.log; echo "BUILD FAILED: $tag"; exit 1; }
grep -c -i warning make.log | sed 's/^/warnings: /'
echo "BUILT $B/bin/GAMMA ($rev)"
