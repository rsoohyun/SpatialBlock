<div align="center">

# SpatialBlock: Enhancing Spatial Intelligence in LVLMs via Synthetic Block-Stacking Problem

<p>
<a href="https://arxiv.org/abs/2609.07064"><img src="https://img.shields.io/badge/Paper-arXiv-b31b1b.svg?logo=arxiv&logoColor=white" alt="Paper"></a>
<a href="https://huggingface.co/rsoohyun/SpatialBlock-3B-direct"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Model-SpatialBlock--3B--direct-6f42c1.svg" alt="Model: SpatialBlock-3B-direct"></a>
<a href="https://huggingface.co/rsoohyun/SpatialBlock-3B-reason"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Model-SpatialBlock--3B--reason-6f42c1.svg" alt="Model: SpatialBlock-3B-reason"></a>
<a href="https://huggingface.co/datasets/rsoohyun/SpatialBlock-15k"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Data-SpatialBlock--15k-fcd34d.svg" alt="Data: SpatialBlock-15k"></a>
</p>

</div>

Large vision-language models describe what a scene contains well, yet still
struggle to reconstruct the 3D structure behind a 2D image and reason about it —
*spatial intelligence*. 
**SpatialBlock** takes the route human spatial cognition develops along — block
play. We train LVLMs on **SpatialBlock-15k**, a fully synthetic, scalable set of
15,000 block-stacking problems spanning 3D-to-2D projection, viewpoint
transformation and structural combination, extended with controlled color cues so
that models learn to anchor their reasoning on task-relevant blocks. Two training
strategies are released: a **direct** model that predicts the answer immediately,
and a **reason** model that thinks before answering. Despite training only on
synthetic data at a small scale, both transfer to real-scene spatial benchmarks.


* **Direct model** — `src/sft_train_full.py`, full fine-tuning with TRL + DeepSpeed, single GPU
* **Reason model** — `src/sft_train_lora.py`, LoRA initialization with Unsloth, followed by GRPO
* **Demo** — `src/demo.py`, run any SpatialBlock model on your own images and text

---

## 📰 News

* **[2026-09]** Paper released.
* **[2026-09]** [`SpatialBlock-15k`](https://huggingface.co/datasets/rsoohyun/SpatialBlock-15k) and the SpatialBlock checkpoints released on 🤗 Hugging Face.
* **[2026-09]** Training code released.

---

## ⚙️ Setup

```bash
git clone https://github.com/rsoohyun/SpatialBlock.git
cd SpatialBlock

# Full fine-tuning (direct model)
conda create -n spatialblock-sft-full python==3.10 -y
conda activate spatialblock-sft-full
bash setup/setup_sft_full.sh

# LoRA fine-tuning (reason model initialization)
conda create -n spatialblock-sft-lora python==3.10 -y
conda activate spatialblock-sft-lora
bash setup/setup_sft_lora.sh

# RL (reason model)
conda create -n spatialblock-rl python==3.12 -y
conda activate spatialblock-rl
bash setup/setup_rl.sh
```


## 🧩 Data

Training pulls [`rsoohyun/SpatialBlock-15k`](https://huggingface.co/datasets/rsoohyun/SpatialBlock-15k)
from the Hub — 15,000 train / 600 test multiple-choice questions over rendered
3D block structures:

| `question_type` | task | 
| --- | --- | 
| `Q1` | 3D-to-2D projection — how the structure appears from a given viewing direction |
| `Q2` | viewpoint transformation — how the structure appears after a rotation or camera move |
| `Q3` | structural combination — which structure results from combining two structures |

Every run trains on the full set. 


## 🚀 Training

### Direct Model

```bash
conda activate spatialblock-sft-full
bash scripts/sft_train_full.sh
```

### Reason Model

```bash
# LoRA initialization
conda activate spatialblock-sft-lora
bash scripts/sft_train_lora.sh

# RL training
conda activate spatialblock-rl
bash scripts/rl_train.sh
```

## 🤖 Models

Released checkpoints on 🤗 Hugging Face:

| checkpoint | base model |
| --- | --- |
| [`rsoohyun/SpatialBlock-3B-direct`](https://huggingface.co/rsoohyun/SpatialBlock-3B-direct) | Qwen2.5-VL-3B-Instruct |
| [`rsoohyun/SpatialBlock-3B-reason`](https://huggingface.co/rsoohyun/SpatialBlock-3B-reason) | Qwen2.5-VL-3B-Instruct |
| [`rsoohyun/SpatialBlock-7B-direct`](https://huggingface.co/rsoohyun/SpatialBlock-7B-direct) | Qwen2.5-VL-7B-Instruct |
| [`rsoohyun/SpatialBlock-7B-reason`](https://huggingface.co/rsoohyun/SpatialBlock-7B-reason) | Qwen2.5-VL-7B-Instruct |
| [`rsoohyun/SpatialBlock-4B-direct`](https://huggingface.co/rsoohyun/SpatialBlock-4B-direct) | Qwen3-VL-4B-Instruct |
| [`rsoohyun/SpatialBlock-4B-reason`](https://huggingface.co/rsoohyun/SpatialBlock-4B-reason) | Qwen3-VL-4B-Instruct |

You can try these models through `src/demo.py`.
```bash
bash scripts/demo.sh
```

---

## 🙏 Acknowledgement

This work builds on a lot of open source. Thanks to the
[Qwen2.5-VL](https://github.com/QwenLM/Qwen2.5-VL) and
[Qwen3-VL](https://github.com/QwenLM/Qwen3-VL) teams for the base models,
to [TRL](https://github.com/huggingface/trl),
[Transformers](https://github.com/huggingface/transformers),
[Datasets](https://github.com/huggingface/datasets),
[Accelerate](https://github.com/huggingface/accelerate) and
[DeepSpeed](https://github.com/deepspeedai/DeepSpeed) for the training stack,
to [Unsloth](https://github.com/unslothai/unsloth) for making single-GPU
LoRA practical, and to [EasyR1](https://github.com/hiyouga/EasyR1) and
[verl](https://github.com/volcengine/verl), on which our RL stage is built.

---

## 📄 License

Released under the [Apache License 2.0](LICENSE). `src/verl/` is derived from
[EasyR1](https://github.com/hiyouga/EasyR1) / [verl](https://github.com/volcengine/verl),
also Apache 2.0; the original copyright headers are kept in those files.

---

## 📝 Citation

```bibtex
@misc{ryu2026spatialblockenhancingspatialintelligence,
      title={SpatialBlock: Enhancing Spatial Intelligence in LVLMs via Synthetic Block-Stacking Problem}, 
      author={Soohyun Ryu and Sohee Kim and Eunho Yang},
      year={2026},
      eprint={2609.07064},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2609.07064}, 
}
```
