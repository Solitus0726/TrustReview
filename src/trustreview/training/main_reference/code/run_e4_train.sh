#!/usr/bin/env bash
set -euo pipefail

DATASET="$1"
SEED="$2"
JOB_DIR="$3"
shift 3

export LD_LIBRARY_PATH="/opt/conda/envs/e4/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}"
export PYTHONUNBUFFERED=1

mkdir -p "$JOB_DIR/saves"
ln -sfn /workspace/trustreview/src/trustreview/training/main_reference/data "$JOB_DIR/data"
ln -sfn /workspace/trustreview/src/trustreview/training/main_reference/legacy/configs "$JOB_DIR/configs"
cd "$JOB_DIR"

exec /opt/conda/envs/e4/bin/python /workspace/trustreview/src/trustreview/training/main_reference/legacy/main.py \
  -m MECCH -t node_classification -d "$DATASET" -g 0 \
  --seed "$SEED" --context_encoder mean --residual true --split_by_paper \
  --edge_weight ones --edge_feature none \
  --edge_feature_cols z,gap_q1,halfsim_q1,gap_q3,halfsim_q3 \
  --hidden_dim 64 --n_layers 2 --dropout 0.5 --weight_decay 0.001 \
  --batch_size 128 --lr 0.005 --max_mp_length 4 --layer_norm true \
  --metapath_fusion conv --n_epochs 500 --patience 50 "$@"
