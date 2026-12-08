#!/bin/bash
# AI attribution: written with Claude (Anthropic) as a tutor; see ATTRIBUTION.md.
#SBATCH --job-name=ppo_sweep
#SBATCH --partition=compsci
#SBATCH --account=users
#SBATCH --array=0-17
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=01:00:00
#SBATCH --output=logs/sweep_%A_%a.out

STDS=(-2.0 -2.5 -3.0)
SCALES=(0.1 0.2)
SEEDS=(0 1 2)

i=$SLURM_ARRAY_TASK_ID
STD=${STDS[$((i / 6))]}
SCALE=${SCALES[$(((i / 3) % 2))]}
SEED=${SEEDS[$((i % 3))]}

export OMP_NUM_THREADS=1
source .venv/bin/activate
echo "task $i: std=$STD scale=$SCALE seed=$SEED"
python src/train_ppo.py --episodes 50 --residual --scale $SCALE --lr 1e-4 --log-std-init $STD --lr-decay --seed $SEED