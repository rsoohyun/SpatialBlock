#!/bin/bash

# conda create -n spatialblock-sft-lora python==3.10 -y
# conda activate spatialblock-sft-lora

pip install --upgrade pip
pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124

pip install accelerate==1.9.0
pip install wandb==0.21.0
pip install transformers==4.57.1
pip install trl==0.19.1
pip install "datasets>=4.2.0,<4.4.0"
pip install peft==0.16.0
pip install bitsandbytes==0.46.1
pip install xformers==0.0.29.post2
pip install qwen-vl-utils==0.0.11
pip install pillow==11.0.0
pip install hf_xet==1.1.5
pip install unsloth==2025.11.3
pip install unsloth_zoo==2025.11.4
