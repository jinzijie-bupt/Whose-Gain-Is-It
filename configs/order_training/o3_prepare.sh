#!/bin/bash
trap - ERR; set +eE +o pipefail
# O3 preparation (CPU only): patched TimeZero working copy, fixed 2.5K training subset, TimeZero preprocessing.
R=$(cd "${VTG_ROOT:?set VTG_ROOT}" && pwd) || exit 1
mkdir -p "$R/logs"
C=$(cd "$(dirname "$0")" && pwd)
X=$R/ext; W=$X/TimeZero_o3; D=$R/o3/data; LOG=$R/logs/o3_prepare.log; PY=${PYTHON:-python3}
L(){ echo "[$(date -u +%FT%TZ)] $*" | tee -a "$LOG"; }
mkdir -p $D
if [ ! -d $W ]; then
  cp -r $X/TimeZero $W && (cd $W && git rev-parse HEAD > O3_BASE_COMMIT) && $PY $C/patch_tz.py $W >> "$LOG" 2>&1 || { L "patch FAILED"; exit 1; }
  (cd $W && git diff --stat >> "$LOG"; git diff > $R/o3/timezero_o3.patch) 2>/dev/null
fi
$PY $C/make_subset.py $W/Charades/charades_annotation/train.json $R/datasets/charades_sta/Charades_v1_480 $D >> "$LOG" 2>&1
L "$(tail -1 $LOG)"
export FORCE_QWENVL_VIDEO_READER=decord
cd $W && $PY preprocess_dataset.py --model_name $R/models/Qwen2.5-VL-7B-Instruct --dataset charades \
  --train_data_path $D/train_2500.json --eval_data_path $D/eval_tiny.json --video_folder $R/datasets/charades_sta/Charades_v1_480 \
  --max_pix_size 3584 --min_pix_size 16 --num_workers 24 --output_dir $D/pre_maxpix_3584 >> "$LOG" 2>&1
L "preprocessed: train $(ls $D/pre_maxpix_3584/train | wc -l) eval $(ls $D/pre_maxpix_3584/eval | wc -l) size $(du -sh $D/pre_maxpix_3584 | cut -f1)"
L "o3_prepare done"
set -e
if [ ! -d "$X/TimeZero_o3fast" ]; then
  cp -r "$W" "$X/TimeZero_o3fast"
  "$PY" "$C/patch_tz_fast.py" "$X/TimeZero_o3fast"
fi
