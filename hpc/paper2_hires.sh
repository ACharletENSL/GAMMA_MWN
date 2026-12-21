#!/bin/bash
#SBATCH --job-name="p2hires"
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=56
#SBATCH --mem=150G
#SBATCH --no-requeue
#SBATCH --output=slurm-%j.out
#SBATCH --exclude=gpu[1-4,6-8]
# ^ gpu nodes are QoS-preempted (cancelled, not requeued, under --no-requeue): never queue there
#
# Paper II on the hires run (2026-12-14): project_v2/paper2_hires.py, one STAGE per job.
#   cache     no cell staging (a handful of cells read over NFS):
#               sbatch --export=ALL,STAGE=cache,STAGE_CELLS=link --cpus-per-task=16 --mem=60G hpc/paper2_hires.sh
#   rs_cells  every RS cell, one staged copy of shell 4 (165 GiB) read by every step:
#               sbatch --export=ALL,STAGE=rs_cells,STAGE_SHELL=4 hpc/paper2_hires.sh
#   dumps     whole-domain dumps (symlinked), no cell staging:
#               sbatch --export=ALL,STAGE=dumps,STAGE_CELLS=link --cpus-per-task=8 --mem=60G hpc/paper2_hires.sh
# P2H_ONLY=<comma list> restricts a stage to some of its steps (see the module).
set -u
export MPLBACKEND=Agg
export GAMMACM_NPROC=${SLURM_CPUS_PER_TASK:-1}
KEY=cooling_g100_hires
STAGE=${STAGE:?set STAGE=cache|rs_cells|dumps}

STAGE_WORK="${SLURM_SUBMIT_DIR:-$PWD}"
. "$STAGE_WORK/hpc/stage.sh"
stage_open "p2hires.$STAGE"
stage_analysis_in "$KEY" || exit 2
stage_analysis_cd || exit 1

echo "=== paper2_hires stage=$STAGE on ${SLURM_CPUS_PER_TASK:-1} cpus ==="
python3 -u paper2_hires.py "$STAGE"
rc=$?
stage_analysis_out "$KEY"
exit $rc
