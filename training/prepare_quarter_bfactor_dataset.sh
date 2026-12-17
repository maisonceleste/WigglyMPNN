#!/bin/bash
#SBATCH --job-name=bfactor-quarter
#SBATCH --nodes=4
#SBATCH --ntasks=4
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=bfactor-quarter-%j.out

# Follow repository guidance in BYU_ORC_AGENTS.md for BYU ORC Slurm jobs.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

data_root="${BFAC_DATA_ROOT:?Set BFAC_DATA_ROOT to the B-factor dataset root}"
raw_root="$data_root/raw/pdb_2021aug02"
processed_dir="$data_root/processed/pdb_2021aug02_bfactor_quarter"
conda_bin="${CONDA_BIN:?Set CONDA_BIN to the Conda executable}"
env_path="${BFAC_ENV_PATH:?Set BFAC_ENV_PATH to the B-factor Conda environment}"
export CONDA_BIN="$conda_bin"
export ENV_PATH="$env_path"
export RAW_ROOT="$raw_root"
export PROCESSED_DIR="$processed_dir"

test -d "$raw_root/pdb"
test -s "$raw_root/list.csv"
test ! -e "$processed_dir"
mkdir -p "$(dirname "$processed_dir")"

echo "Preparing deterministic random 25% PDB sample (seed 20261213)"
"$conda_bin" run --no-capture-output -p "$env_path" python training/preprocess_b_factors.py \
    --input "$raw_root" \
    --output "$processed_dir" \
    --prepare-sample \
    --fraction 0.25 \
    --seed 20261213

echo "Processing sampled PDB entries across four nodes"
srun --nodes=4 --ntasks=4 --ntasks-per-node=1 --cpus-per-task="$SLURM_CPUS_PER_TASK" \
    bash -c '"$CONDA_BIN" run --no-capture-output -p "$ENV_PATH" python training/preprocess_b_factors.py \
        --input "$RAW_ROOT" --output "$PROCESSED_DIR" \
        --shard-rank "$SLURM_PROCID" --num-shards 4'

echo "Auditing sampled output and effective train/validation/test splits"
"$conda_bin" run --no-capture-output -p "$env_path" python training/audit_bfactor_data.py "$processed_dir"
echo "PASS: quarter-sampled dataset is ready at $processed_dir; full archive and extracted source were retained"
