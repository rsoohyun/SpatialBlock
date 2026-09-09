#!/bin/bash

# conda create -n spatialblock-sft-full python==3.10 -y
# conda activate spatialblock-sft-full

pip install --upgrade pip
pip install torch==2.8.0 torchvision==0.23.0 torchaudio==2.8.0 --index-url https://download.pytorch.org/whl/cu128

pip install accelerate
pip install wandb
pip install deepspeed
pip install transformers==4.57.6
pip install trl==1.3.0
pip install qwen_vl_utils torchvision
pip uninstall -y flash-attn
PIP_NO_CACHE_DIR=1
pip install flash-attn \
  --no-build-isolation \
  --no-binary=flash-attn
pip install peft
