#!/bin/bash

model_path="Qwen/Qwen2.5-VL-3B-Instruct"
dataset_path="rsoohyun/SpatialBlock-15k"

export EXP_NAME="Qwen2.5-VL-3B-Instruct@full_SFT"

export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=0
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export NCCL_P2P_DISABLE=1

torchrun --nproc_per_node="1" \
    --nnodes="1" \
    --node_rank="0" \
    --master_addr="127.0.0.1" \
    --master_port="12345" \
    src/sft_train_full.py \
    --output_dir ./results/checkpoints/${EXP_NAME} \
    --run_name $EXP_NAME \
    --model_name_or_path $model_path \
    --dataset_name $dataset_path \
    --answer_style letter \
    --per_device_train_batch_size 16 \
    --gradient_accumulation_steps 1 \
    --learning_rate 1e-5 \
    --logging_steps 1 \
    --bf16 true \
    --gradient_checkpointing true \
    --lr_scheduler_type cosine \
    --warmup_ratio 0.1 \
    --deepspeed ./configs/deepspeed/zero3.json \
    --num_train_epochs 1 \
    --save_steps 200 \
    --save_only_model true \
    --seed 42
