#!/bin/bash
trap - ERR; set +eE +o pipefail
# O3 controlled order experiment: one training run of the patched TimeZero code on the fixed 2.5K subset.
# usage (as a 4-GPU batch job): o3_train.sh <sft|grpo> <VF|QF|MIX> <seed> [max_steps] [ds]
#   ds = <base>[+flag...]   base: zero3 (default) | zero3_offload (TimeZero's json, params + optimizer on the CPU)
#                                 | zero3_optoff (generated: optimizer state + step on the CPU, bf16 params on the GPUs)
#   flags, grpo only, same training algorithm (patch_tz_fast.py; they run the TimeZero_o3fast copy that
#   o3_prepare.sh makes; override with O3_FAST_W):
#     fast    O3_FAST=1: vision tower once per 8-sequence group, lm_head logits only at the positions used
#     prefix  O3_FAST_PREFIX=1 (implies fast): the shared prompt is pre-filled once per group in generation
#     prof    O3_PROFILE=1: per-phase wall times and peak GPU memory per micro-step ([o3prof] lines)
#     check   O3_FAST_CHECK=1 (implies fast): first step prints fast-vs-original differences ([o3check] lines)
#     mt      OMP_NUM_THREADS=${O3_OMP:-16} per rank (torchrun's default is 1): CPU Adam and the CPU-side gradient
#             ops of the offload configs run multi-threaded; element-wise, so results do not depend on it
#   e.g. o3_train.sh grpo MIX 1 10 zero3+fast+prof ; without flags everything is as before
#   sft : TimeZero sft.py, answer-only template (= our common template), answer-only loss, lr 1e-5, 1 epoch
#   grpo: TimeZero grpo_video.py, same answer-only template, rewards IoU + <answer> format, TRL defaults
#         (lr 1e-6, beta 0.04), 8 generations, 1 epoch
# Both: per-device batch 1, grad accum 2, 4 GPUs (8 samples per step), bf16, flash-attn 2, gradient checkpointing.
#   sftqa: non-grounding control = sft with everything identical except the data: 2,500 STAR QA examples
#          ($R/o3qa, make_qa_subset.py) through the TimeZero_o3qa copy (patch_tz.py --qa, O3_TEMPLATE=qa)
MODE=$1; ORDER=$2; SEED=$3; MAXS=${4:-}; DS=${5:-zero3}
R=$(cd "${VTG_ROOT:?set VTG_ROOT}" && pwd) || exit 1
mkdir -p "$R/logs"
C=$(cd "$(dirname "$0")" && pwd)
W=$R/ext/TimeZero_o3; D=$R/o3/data; PY=${PYTHON:-python3}; TPL=answer
[ "$MODE" = sftqa ] && { W=$R/ext/TimeZero_o3qa; D=$R/o3qa; TPL=qa; }
DSB=${DS%%+*}; DSF=${DS#"$DSB"}
has(){ case "$DSF+" in *+$1+*) return 0;; esac; return 1; }
for f in $(echo "$DSF" | tr '+' ' '); do
  case $f in fast|prefix|prof|check|mt) ;; *) echo "o3_train: unknown ds flag '$f' in '$DS'"; exit 2;; esac; done
if has fast || has prefix || has prof || has check; then
  [ "$MODE" = grpo ] || { echo "o3_train: ds flags '$DSF' are for grpo only"; exit 2; }
  W=${O3_FAST_W:-$R/ext/TimeZero_o3fast}
  grep -q O3F_FAST $W/src/open_r1/trainer/grpo_trainer_video.py 2>/dev/null \
    || { echo "o3_train: no fast-patched copy at $W (run o3_prepare.sh)"; exit 2; }
  has fast && export O3_FAST=1
  has prefix && export O3_FAST=1 O3_FAST_PREFIX=1
  has check && export O3_FAST=1 O3_FAST_CHECK=1
  has prof && export O3_PROFILE=1
fi
has mt && export OMP_NUM_THREADS=${O3_OMP:-16}
BASE=$R/models/Qwen2.5-VL-7B-Instruct
TAG=${MODE}_${ORDER}_s${SEED}${MAXS:+_smoke$MAXS}
OUT=$R/o3/ckpt/$TAG; mkdir -p $OUT $R/o3/ds
export PYTHONPATH=$W:$PYTHONPATH O3_ORDER=$ORDER O3_TEMPLATE=$TPL O3_SFT_LOSS=answer
export FORCE_QWENVL_VIDEO_READER=decord WANDB_MODE=disabled DEBUG_MODE=false TOKENIZERS_PARALLELISM=false
# zero3_offload JIT-builds DeepSpeed's CPU Adam; the local nvcc is CUDA 13 and torch is cu124, so skip DeepSpeed's
# version check (the op is host C++ code) and keep the build cache on the persistent disk
export DS_SKIP_CUDA_CHECK=1 CUDA_HOME="${CUDA_HOME:-$(dirname $(dirname $(command -v nvcc)))}" TORCH_EXTENSIONS_DIR=$R/cache/torch_ext
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
NP=$(echo ${CUDA_VISIBLE_DEVICES:-0,1,2,3} | tr ',' '\n' | wc -l)
# DeepSpeed: TimeZero ships ZeRO-3 with CPU offload; plain ZeRO-3 is the same optimisation without the CPU round trip;
# zero3_optoff keeps only the optimizer offload (same CPU Adam step, parameters never leave the GPUs)
$PY - "$W/scripts/zero3_offload.json" "$R/o3/ds" <<'EOF'
import copy, json, sys
src = json.load(open(sys.argv[1]))
def write(name, drop):
    c = copy.deepcopy(src); z = c['zero_optimization']
    for k in drop:
        z.pop(k, None)
    json.dump(c, open(f'{sys.argv[2]}/{name}.json', 'w'), indent=1)
write('zero3', ('offload_optimizer', 'offload_param'))
write('zero3_optoff', ('offload_param',))
EOF
case $DSB in
  zero3) DSJ=$R/o3/ds/zero3.json ;;
  zero3_offload) DSJ=$W/scripts/zero3_offload.json ;;
  zero3_optoff) DSJ=$R/o3/ds/zero3_optoff.json ;;
  *) echo "o3_train: unknown ds '$DSB'"; exit 2 ;;
esac
COMMON="--output_dir $OUT --model_name_or_path $BASE --preprocessed_data_path $D/pre_maxpix_3584
  --train_data_path $D/train_2500.json --eval_data_path $D/eval_tiny.json --video_folder $R/datasets/charades_sta/Charades_v1_480
  --dataset_name charades --per_device_train_batch_size 1 --gradient_accumulation_steps 2 --num_train_epochs 1
  --bf16 --torch_dtype bfloat16 --gradient_checkpointing true --attn_implementation flash_attention_2
  --logging_steps 1 --report_to none --seed $SEED --data_seed $SEED --save_strategy no --deepspeed $DSJ ${MAXS:+--max_steps $MAXS}"
echo "O3 $TAG start $(date -u +%FT%TZ) gpus=$CUDA_VISIBLE_DEVICES np=$NP ds=$DS${DSF:+ code=$W fast=${O3_FAST:-0} prefix=${O3_FAST_PREFIX:-0} omp=${OMP_NUM_THREADS:-torchrun default}}"
cd $W
PORT=$((20000 + RANDOM % 20000))
if [ "$MODE" = sft ] || [ "$MODE" = sftqa ]; then
  $PY -m torch.distributed.run --nproc_per_node $NP --master_port $PORT src/open_r1/sft.py $COMMON \
    --learning_rate 1e-5 --lr_scheduler_type cosine --warmup_ratio 0.05
else
  $PY -m torch.distributed.run --nproc_per_node $NP --master_port $PORT src/open_r1/grpo_video.py $COMMON \
    --max_prompt_length 8192 --max_completion_length 64 --num_generations 8
fi
rc=$?
# the evaluator needs the processor files next to the weights
for f in preprocessor_config.json chat_template.json tokenizer.json tokenizer_config.json vocab.json merges.txt generation_config.json; do
  [ -f $OUT/$f ] || cp $BASE/$f $OUT/ 2>/dev/null; done
echo "O3 $TAG end $(date -u +%FT%TZ) rc=$rc"
exit $rc
