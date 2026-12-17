#!/bin/bash
#SBATCH --job-name=bfactor-train
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=20:00:00
#SBATCH --gres=gpu:h200:1
#SBATCH --constraint=hopper
#SBATCH --output=bfactor-training-%j.out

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
output_path="$data_root/training-100ep-${SLURM_JOB_ID}"

test -s "$data_path/list.csv"
test ! -e "$output_path"
"$conda_bin" run --no-capture-output -p "$env_path" python -c \
    'import torch; assert torch.cuda.is_available(), "CUDA is unavailable"; capability = torch.cuda.get_device_capability(0); assert capability >= (7, 5), f"GPU compute capability {capability} is unsupported by this PyTorch build"; print("GPU:", torch.cuda.get_device_name(0), "compute capability:", capability)'

"$conda_bin" run --no-capture-output -p "$env_path" python training/bfactor_training.py \
    --path_for_training_data "$data_path" \
    --path_for_outputs "$output_path" \
    --num_epochs 100 \
    --save_model_every_n_epochs 10 \
    --reload_data_every_n_epochs 10 \
    --num_examples_per_epoch 1000000 \
    --batch_size 10000 \
    --max_protein_length 10000 \
    --hidden_dim 128 \
    --num_encoder_layers 3 \
    --num_decoder_layers 3 \
    --num_neighbors 48

test -s "$output_path/log.txt"
test -s "$output_path/model_weights/epoch_last.pt"
test -s "$output_path/model_weights/best_validation.pt"
test -s "$output_path/test_metrics.txt"
echo "PASS: 100-epoch B-factor training completed with CUDA on $(hostname)"
