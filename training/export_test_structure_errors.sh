#!/bin/bash
#SBATCH --job-name=bfactor-viz
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --gres=gpu:l40s:1
#SBATCH --constraint=lovelace
#SBATCH --output=reports/pymol-error-%j.out

# Follow repository guidance in BYU_ORC_AGENTS.md for BYU ORC Slurm jobs.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

data_root="${BFAC_DATA_ROOT:?Set BFAC_DATA_ROOT to the B-factor dataset root}"
conda_bin="${CONDA_BIN:?Set CONDA_BIN to the Conda executable}"
env_path="${BFAC_ENV_PATH:?Set BFAC_ENV_PATH to the B-factor Conda environment}"
data_path="$data_root/processed/pdb_2021aug02_bfactor_quarter"
checkpoint="${BFAC_CHECKPOINT:?Set BFAC_CHECKPOINT to best_validation.pt}"
output_path="$SLURM_SUBMIT_DIR/reports/pymol_error_structures_${SLURM_JOB_ID}"

test -s "$data_path/list.csv"
test -s "$checkpoint"
test ! -e "$output_path"
"$conda_bin" run --no-capture-output -p "$env_path" python training/export_test_structure_errors.py \
    --data "$data_path" \
    --checkpoint "$checkpoint" \
    --output "$output_path" \
    --count 10 \
    --seed 20261216

test "$(find "$output_path" -maxdepth 1 -type f -name '*_abs_error.pdb' | wc -l)" -eq 10
test -s "$output_path/summary.csv"
test -s "$output_path/per_residue_errors.csv"
test -s "$output_path/view_errors.pml"
test -s "${output_path}.zip"
echo "PASS: exported 10 held-out test structures with absolute prediction error in the PDB B-factor field"
