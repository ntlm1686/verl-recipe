#!/usr/bin/env bash
set -euo pipefail

# Adjust these if needed.
MODEL_PATH="Qwen/Qwen2.5-7B-Instruct"
TRAIN_FILES="/home/csgrad/jli433/Code/verl/data/oppo/ultrafeedback_binarized_train_prefs.parquet"
PROMPT_KEY="prompt"
TEACHER_IP="127.0.0.1"
TEACHER_PORT="15555"

# vLLM settings tuned for limited free memory.
GPU_MEMORY_UTILIZATION="0.25"
LOAD_FORMAT="auto"

NODES=1
PP=1
TP=2
EP=1
ETP=1
INFER_TP=1

export VLLM_USE_V1=1
export VLLM_ENABLE_V1_MULTIPROCESSING=0

CUDA_VISIBLE_DEVICES=1,2,3,4,5,6,7 python -m recipe.gkd.main_gkd \
  --config-path=config \
  --config-name=on_policy_distill_trainer \
  actor_rollout_ref.model.path="${MODEL_PATH}" \
  data.train_files="${TRAIN_FILES}" \
  data.prompt_key="${PROMPT_KEY}" \
  data.custom_cls.path="recipe/gkd/tokenized_rl_dataset.py" \
  data.custom_cls.name="TokenizedRLHFDataset" \
  data.prompt_key=prompt \
  data.train_batch_size=64 \
  data.max_prompt_length=256 \
  data.max_response_length=1024 \
  data.filter_overlong_prompts=True \
  data.filter_overlong_prompts_workers=64 \
  data.truncation='error' \
  data.trust_remote_code=True \
  +teacher.server_ip=127.0.0.1 \
  +teacher.server_port=15555 \
  actor_rollout_ref.model.trust_remote_code=True \
  actor_rollout_ref.actor.megatron.sequence_parallel=False \
  +actor_rollout_ref.actor.megatron.override_transformer_config.sequence_parallel=False \
  actor_rollout_ref.actor.optim.lr=1e-6 \
  +actor_rollout_ref.actor.ppo_mini_batch_size=64 \
  +actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1 \
  +actor_rollout_ref.actor.use_kl_loss=False \
  +actor_rollout_ref.actor.router_replay.mode='disabled' \
  actor_rollout_ref.actor.use_torch_compile=False \
  +actor_rollout_ref.rollout.n=1 \
  actor_rollout_ref.rollout.name=vllm \
  actor_rollout_ref.rollout.mode=async \
  actor_rollout_ref.rollout.gpu_memory_utilization=0.3 \
  actor_rollout_ref.model.enable_gradient_checkpointing=True \
  actor_rollout_ref.rollout.temperature=1.0 \
  actor_rollout_ref.rollout.top_p=0.99 \
  actor_rollout_ref.rollout.top_k=-1 \
  actor_rollout_ref.rollout.tensor_model_parallel_size=$INFER_TP \
  actor_rollout_ref.rollout.load_format='auto' \
  +algorithm.use_kl_in_reward=False \
  trainer.logger=['console'] \
  trainer.project_name='verl_examples' \
  trainer.experiment_name='qwen-distill' \
  trainer.n_gpus_per_node=4 \
  trainer.nnodes=$NODES \
  rollout.n_gpus_per_node=2 \
  rollout.nnodes=$NODES \
  trainer.save_freq=200 \
  actor_rollout_ref.actor.megatron.pipeline_model_parallel_size=$PP \
  actor_rollout_ref.actor.megatron.tensor_model_parallel_size=$TP \
  actor_rollout_ref.actor.megatron.expert_model_parallel_size=$EP \
  actor_rollout_ref.actor.megatron.expert_tensor_parallel_size=$ETP \
  trainer.val_before_train=False \
  trainer.total_training_steps=1000 \
  trainer.total_epochs=1 $@
