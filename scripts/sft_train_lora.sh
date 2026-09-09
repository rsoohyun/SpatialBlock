#!/bin/bash

model_path="unsloth/Qwen2.5-VL-3B-Instruct"
dataset_path="rsoohyun/SpatialBlock-15k"

export EXP_NAME="Qwen2.5-VL-3B-Instruct@lora_SFT"

export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=0
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

python src/sft_train_lora.py \
    --output_dir ./results/checkpoints/${EXP_NAME} \
    --model_name_or_path $model_path \
    --dataset_name $dataset_path \
    --answer_style sentence \
    --lora_r 8 \
    --lora_alpha 8 \
    --lora_dropout 0.05 \
    --batch_size 8 \
    --accum_size 1 \
    --lr 1e-4 \
    --scheduler linear \
    --warmup 0.1 \
    --num_epochs 1 \
    --seed 42


adapter_path="./results/checkpoints/${EXP_NAME}"
output_path="./results/checkpoints/${EXP_NAME}-merged"

python src/sft_merge_lora.py \
    --adapter_dir $adapter_path \
    --output_dir $output_path
