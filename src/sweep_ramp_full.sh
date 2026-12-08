#!/bin/bash
# AI attribution: written with Claude (Anthropic) as a tutor; see ATTRIBUTION.md.
#SBATCH --job-name=ramp_full
#SBATCH --partition=compsci
#SBATCH --account=users
#SBATCH --array=0-11
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=02:30:00
#SBATCH --output=logs/rampfull_%A_%a.out

COMBOS=("-2.0 0.1" "-3.0 0.1" "-2.0 0.2" "-3.0 0.2")
SEEDS=(0 1 2)

i=$SLURM_ARRAY_TASK_ID
read STD SCALE <<< "${COMBOS[$((i / 3))]}"
SEED=${SEEDS[$((i % 3))]}

export OMP_NUM_THREADS=1
source .venv/bin/activate
echo "task $i: std=$STD scale=$SCALE seed=$SEED ramp_weight=0.5"
python -u src/train_ppo.py --episodes 50 --residual --scale $SCALE --lr 1e-4 --log-std-init $STD --lr-decay --reward costcarbonramp --ramp-weight 0.5 --seed $SEED