#!/bin/bash
#SBATCH --job-name=bfactor-gpu-smoke
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --gres=gpu:1
#SBATCH --constraint=lovelace
#SBATCH --output=bfactor-gpu-smoke-%j.out

# Follow repository guidance in BYU_ORC_AGENTS.md for BYU ORC Slurm jobs.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"

data_root="${BFAC_DATA_ROOT:?Set BFAC_DATA_ROOT to the B-factor dataset root}"
conda_bin="${CONDA_BIN:?Set CONDA_BIN to the Conda executable}"
env_path="${BFAC_ENV_PATH:?Set BFAC_ENV_PATH to the B-factor Conda environment}"
data_path="$data_root/processed/pdb_2021aug02_bfactor_quarter"
output_path="$data_root/gpu-smoke-${SLURM_JOB_ID}"

test -s "$data_path/list.csv"
test ! -e "$output_path"
"$conda_bin" run --no-capture-output -p "$env_path" python -c \
    'import torch; assert torch.cuda.is_available(), "CUDA is unavailable"; capability = torch.cuda.get_device_capability(0); assert capability >= (7, 5), f"GPU compute capability {capability} is unsupported by this PyTorch build"; print("GPU:", torch.cuda.get_device_name(0), "compute capability:", capability)'

"$conda_bin" run --no-capture-output -p "$env_path" python training/bfactor_training.py \
    --path_for_training_data "$data_path" \
    --path_for_outputs "$output_path" \
    --num_epochs 1 \
    --save_model_every_n_epochs 1 \
    --reload_data_every_n_epochs 1 \
    --num_examples_per_epoch 40 \
    --batch_size 1000 \
    --max_protein_length 1000 \
    --hidden_dim 32 \
    --num_encoder_layers 1 \
    --num_decoder_layers 1 \
    --num_neighbors 16

test -s "$output_path/log.txt"
test -s "$output_path/model_weights/epoch_last.pt"
test -s "$output_path/test_metrics.txt"
echo "PASS: one-epoch B-factor training smoke test completed with CUDA on $(hostname)"
