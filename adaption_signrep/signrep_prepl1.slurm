#!/bin/bash
#SBATCH --job-name=prep_l1
#SBATCH --partition=128cpu_256mem
#SBATCH --cpus-per-task=4
#SBATCH --time=02:00:00
#SBATCH --array=0-19
#SBATCH --output=logs/prep_l1_%A_%a.out

source ~/.bashrc
conda activate vjepa2-312

python adaption_signrep/signrep_prepl1.py \
    --video-dir /hpchome/baptiste26/data/RUV/L1_signers/cropped \
    --out-dir l1_256 \
    --pose-dir /hpchome/baptiste26/data/RUV/L1_signers/pose \
    --task-id $SLURM_ARRAY_TASK_ID \
    --num-tasks 20