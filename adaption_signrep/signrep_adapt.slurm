#!/bin/bash
#SBATCH --job-name=signrep_adapt
#SBATCH --partition=gpu-1xA100
#SBATCH --cpus-per-task=10
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH --output=logs/signrep_adapt_%j.out

source ~/.bashrc
conda activate vjepa2-312

python adaption_signrep/signrep_adapt.py \
    --video-dir l1_256 \
    --pose-dir /hpchome/baptiste26/data/RUV/L1_signers/pose \
    --stats prior_stats_train.npz \
    --train-list l1_train.txt \
    --out-dir runs_signrep/test \
    --val-every 100 \
    --max-steps-this-job 200