#!/bin/bash

set -x

export PYTHONUNBUFFERED=1

export CUDA_DEVICE_MAX_CONNECTIONS=1
export VLLM_ALLREDUCE_USE_SYMM_MEM=0

MODEL_PATH="./results/checkpoints/Qwen2.5-VL-3B-Instruct@lora_SFT-merged"
EXP_NAME=Qwen2.5-VL-3B-Instruct@lora-GRPO

CUDA_VISIBLE_DEVICES=0,1 python3 -m src.verl.trainer.main \
    config=./configs/EasyR1/config.yaml \
    data.train_files=rsoohyun/SpatialBlock-15k@train \
    data.val_files=rsoohyun/SpatialBlock-15k@test \
    data.format_prompt=./src/format_prompt/rl_cot.jinja \
    data.data_type=Q1+Q2+Q3 \
    worker.actor.model.model_path=${MODEL_PATH} \
    worker.reward.reward_function=./src/reward_function/rl_reward.py:compute_score \
    worker.actor.fsdp.torch_dtype=bf16 \
    worker.actor.optim.strategy=adamw_bf16 \
    trainer.experiment_name=${EXP_NAME}\
    trainer.project_name=${EXP_NAME} \
    trainer.n_gpus_per_node=2 \
    trainer.total_epochs=1
