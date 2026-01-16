set -x
ENGINE=${1:-vllm}
# 貌似vision encoder也训了
# export RAY_DISABLE_DASHBOARD=1
# export RAY_DISABLE_IMPORT_WARNING=1
# 设置NCCL相关环境变量
# export NCCL_DEBUG=INFO
# export NCCL_IB_DISABLE=1
# export NCCL_P2P_DISABLE=1
# export NCCL_SOCKET_IFNAME=eth0
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export OPENAI_API_KEY=sk
export OMP_NUM_THREADS=1
export RAY_TMPDIR=/tmp 
export HF_DATASETS_CACHE=/tmp/hf_datasets_cache
export TMPDIR=/tmp
export TEMP=/tmp
export TMP=/tmp
export CUDA_CACHE_PATH=/tmp
export CUDA_CACHE_MAXSIZE=2147483648  # 2GB

# 设置 PyTorch 和 Ninja 的临时目录
export TORCH_EXTENSIONS_DIR=/tmp/torch_extensions
export FLASHINFER_JIT_DIR=/tmp/flashinfer_jit

# 确保目录存在且有写入权限
mkdir -p /tmp/torch_extensions
mkdir -p /tmp/flashinfer_jit
chmod 777 /tmp/torch_extensions /tmp/flashinfer_jit

python3 -m verl.trainer.main_ppo \
    algorithm.adv_estimator=grpo \
    data.train_files=/mnt/scimaster/mlchen/verl/data/vlmguard/train_rewrite.parquet \
    data.val_files=/mnt/scimaster/mlchen/verl/data/vlmguard/test_rewrite.parquet \
    data.train_batch_size=128 \
    data.max_prompt_length=1024 \
    data.max_response_length=2048 \
    data.filter_overlong_prompts=True \
    data.truncation='error' \
    data.image_key=images \
    actor_rollout_ref.model.path=/mnt/chensiheng/xianghepang/Model/Qwen2.5-VL-7B-Instruct \
    actor_rollout_ref.actor.optim.lr=1e-6 \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.model.use_fused_kernels=True \
    actor_rollout_ref.actor.ppo_mini_batch_size=128 \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=10 \
    actor_rollout_ref.actor.use_kl_loss=True \
    actor_rollout_ref.actor.kl_loss_coef=0.01 \
    actor_rollout_ref.actor.kl_loss_type=low_var_kl \
    actor_rollout_ref.actor.entropy_coeff=0 \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.actor.fsdp_config.param_offload=False \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=False \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=20 \
    actor_rollout_ref.rollout.tensor_model_parallel_size=2 \
    actor_rollout_ref.rollout.name=$ENGINE \
    +actor_rollout_ref.rollout.engine_kwargs.vllm.disable_mm_preprocessor_cache=True \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.6 \
    actor_rollout_ref.rollout.enable_chunked_prefill=False \
    actor_rollout_ref.rollout.enforce_eager=False \
    actor_rollout_ref.rollout.free_cache_engine=True \
    actor_rollout_ref.rollout.n=5 \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=20 \
    actor_rollout_ref.ref.fsdp_config.param_offload=True \
    reward_model.reward_manager=naive \
    custom_reward_function.path=/mnt/scimaster/mlchen/verl/custom_rm/vlmguard_rewrite_reward_llmasjudge.py \
    custom_reward_function.name=compute_score \
    +custom_reward_function.reward_kwargs.rm_min_score=0.0 \
    +custom_reward_function.reward_kwargs.rm_max_score=1.0 \
    +custom_reward_function.reward_kwargs.max_new_tokens=8 \
    algorithm.use_kl_in_reward=False \
    trainer.critic_warmup=0 \
    trainer.logger='["console"]' \
    trainer.project_name='verl_grpo_vlmguard' \
    trainer.experiment_name='qwen25_vl_7b_function_llmasjudge_rewrite' \
    trainer.rollout_data_dir='/mnt/scimaster/mlchen/verl/rollout_data/verl_grpo_vlmguard/qwen25_vl_7b_function_llmasjudge_rewrite' \
    trainer.n_gpus_per_node=8 \
    trainer.nnodes=1 \
    trainer.save_freq=20 \
    trainer.test_freq=5 \
    trainer.total_epochs=15 $@
