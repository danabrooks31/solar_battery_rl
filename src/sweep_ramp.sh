#!/bin/bash
# AI attribution: written with Claude (Anthropic) as a tutor; see ATTRIBUTION.md.
#SBATCH --job-name=ppo_ramp
#SBATCH --partition=compsci
#SBATCH --account=users
#SBATCH --array=0-5
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=02:30:00
#SBATCH --output=logs/ramp_%A_%a.out

WEIGHTS=(0.5 1.0)
SEEDS=(0 1 2)

i=$SLURM_ARRAY_TASK_ID
RW=${WEIGHTS[$((i / 3))]}
SEED=${SEEDS[$((i % 3))]}

export OMP_NUM_THREADS=1
source .venv/bin/activate
echo "task $i: ramp_weight=$RW seed=$SEED"
python -u src/train_ppo.py --episodes 50 --residual --scale 0.1 --lr 1e-4 --log-std-init -2.5 --lr-decay --reward costcarbonramp --ramp-weight $RW --seed $SEED