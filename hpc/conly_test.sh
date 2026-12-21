#!/bin/bash
#SBATCH --job-name="conly"
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=56
#SBATCH --mem=150G
#SBATCH --no-requeue
#SBATCH --output=slurm-%A_%a.out
#SBATCH --exclude=gpu[1-4,6-8]
# ^ gpu nodes are QoS-preempted (cancelled, not requeued, under --no-requeue): never queue there
#
# Paper II C-only test (2026-12-14): sweep points of RUNKEY (RS shell) recomputed with other
# microphysics (project_v2/conly_test.py, VARIANTS), rescaled to the same targets log10 C as the
# fiducial dense sweep, into method_outdir + '_micro_<tag>'. One array task per variant:
#   sbatch --array=0-2 --export=ALL,RUNKEY=cooling_g100,LOGR_LIST="-3 -2 -1 0 1" hpc/conly_test.sh
# or a single check:
#   sbatch --export=ALL,RUNKEY=cooling_g100,MICRO_TAG=epsB,LOGR_LIST="0" hpc/conly_test.sh
# Staging as in sweep_dense.sh: one staged copy of the RS cells, read once per point.
set -u
export MPLBACKEND=Agg
export GAMMACM_NPROC=${SLURM_CPUS_PER_TASK:-1}
export ZSH=4
T=${SLURM_ARRAY_TASK_ID:-0}

STAGE_WORK="${SLURM_SUBMIT_DIR:-$PWD}"
. "$STAGE_WORK/hpc/stage.sh"
export STAGE_SHELL="${ZSH}"
stage_open "conly.$RUNKEY.${MICRO_TAG:-t$T}"
stage_analysis_in "$RUNKEY" || exit 2
stage_analysis_cd || exit 1

python3 -u conly_test.py
rc=$?
stage_analysis_out "$RUNKEY"
exit $rc
