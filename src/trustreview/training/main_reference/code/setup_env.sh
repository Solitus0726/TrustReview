#!/usr/bin/env bash
set -euo pipefail

# setup_env.sh assumes Miniconda is installed at /opt/conda and the e4
# environment already exists. The two large local files must be copied into
# /opt/wheels_e4 before this script is run:
#   torch-1.10.2+cu113-cp38-cp38-linux_x86_64.whl
#   cudatoolkit-11.3.1-h2bc3f7f_2.conda
source /opt/conda/etc/profile.d/conda.sh
conda activate e4

python -m pip install --no-index --no-deps /opt/wheels_e4/torch-1.10.2+cu113-cp38-cp38-linux_x86_64.whl
python -m pip install "numpy==1.21.6" "scipy==1.10.1" "pandas==1.5.3" \
  "scikit-learn==1.3.2" "tqdm==4.66.5"

# DGL 0.7.2 CUDA 11.3 is installed from the dglteam channel via the NJU mirror.
conda install -y -n e4 --override-channels \
  -c https://mirrors.nju.edu.cn/anaconda/cloud/dglteam -c defaults \
  dgl-cuda11.3=0.7.2
conda install -y -n e4 --offline /opt/wheels_e4/cudatoolkit-11.3.1-h2bc3f7f_2.conda

# DGL's conda package contains the PyTorch 1.10.0 tensor adapter; its loader
# looks for the 1.10.2 filename. Restore the pinned NumPy and add the adapter link.
python -m pip install --force-reinstall --no-deps numpy==1.21.6
DGL_DIR=/opt/conda/envs/e4/lib/python3.8/site-packages/dgl/tensoradapter/pytorch
ln -sf libtensoradapter_pytorch_1.10.0.so "$DGL_DIR/libtensoradapter_pytorch_1.10.2.so"

python /workspace/trustreview/src/trustreview/training/main_reference/code/check_env.py
