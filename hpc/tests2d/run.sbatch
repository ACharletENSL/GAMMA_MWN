#!/bin/bash
#SBATCH --job-name="g2d"
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --mem=24G
#SBATCH --no-requeue
#SBATCH --exclude=gpu[1-4,6-8]
# ^ gpu nodes are QoS-preempted (cancelled, not requeued, under --no-requeue): never queue there
#
# One 2D GAMMA run in its own directory:
#   sbatch --cpus-per-task=<nt> -J <run> -o <log> hpc/tests2d/run.sbatch <tag> <run> [VAR=VAL ...]
# Copies $G2D/build/<tag>/bin/GAMMA to $G2D/runs/<run>/bin/ (GAMMA chdirs to its own bin/
# and writes ../results/Last), exports the VAR=VAL pairs (GAMMA_N, GAMMA_NTH, ...) and runs
# it with OMP_NUM_THREADS = cpus-per-task, one MPI rank (mpirun --bind-to none: a bare
# srun cannot launch this OpenMPI, and default binding pins every thread to one core).
set -euo pipefail
tag=$1; run=$2; shift 2
G2D=${G2D:-$HOME/work/GAMMA_2D}
R=$G2D/runs/$run
rm -rf "$R"; mkdir -p "$R/bin" "$R/results/Last"
cp "$G2D/build/$tag/bin/GAMMA" "$R/bin/"
cp "$G2D/build/$tag/build_info.txt" "$R/"
for kv in "$@"; do export "$kv"; done
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1}
export OMP_PROC_BIND=close OMP_PLACES=cores
{ echo "run=$run tag=$tag omp=$OMP_NUM_THREADS node=$(hostname) $*"; date; } > "$R/run_info.txt"
cd "$R"
start=$(date +%s)
rc=0
mpirun -n 1 --bind-to none ./bin/GAMMA -w > run.log 2>&1 || rc=$?
echo "exit=$rc wall=$(( $(date +%s) - start ))s" >> run_info.txt
tail -2 run.log
exit $rc
