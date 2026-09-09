#!/bin/bash

# conda create -n spatialblock-rl python==3.12 -y
# conda activate spatialblock-rl

pip install "numpy<2.0" "pyarrow>=15.0.0" "grpcio>=1.62.1"
pip install pandas tensordict vllm==0.11.0 torchdata transformers[hf_xet]==4.57.1 accelerate datasets matplotlib peft hf-transfer ray[default] codetiming hydra-core pylatexenc qwen-vl-utils wandb liger-kernel mathruler pytest yapf py-spy pre-commit ruff
pip install https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.3/flash_attn-2.8.3+cu12torch2.8cxx11abiTRUE-cp312-cp312-linux_x86_64.whl
pip install torch==2.8.0 torchvision==0.23.0 torchaudio==2.8.0 --index-url https://download.pytorch.org/whl/cu128

pip install flash-attn --no-build-isolation
