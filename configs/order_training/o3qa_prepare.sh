#!/bin/bash
set -e
R=$(cd "${VTG_ROOT:?set VTG_ROOT}" && pwd)
C=$(cd "$(dirname "$0")" && pwd)
X=$R/ext; W=$X/TimeZero_o3qa; Q=$R/o3qa; O3D=$R/o3/data; LOG=$R/logs/o3qa_prepare.log
PY=${PYTHON:-python3}; N="nice -n 10"; NEWV=850
VD=$R/datasets/charades_sta/Charades_v1_480; MODEL=$R/models/Qwen2.5-VL-7B-Instruct
L(){ echo "[$(date -u +%FT%TZ)] $*" | tee -a "$LOG"; }
mkdir -p "$R/logs"
for f in split_file.json STAR_val.json STAR_train.json; do
  test -s "$Q/raw/$f" || { echo "Provide $Q/raw/$f"; exit 1; }
done
test -s "$O3D/train_2500.json" || { echo "Run o3_prepare.sh first"; exit 1; }
export CUDA_VISIBLE_DEVICES= FORCE_QWENVL_VIDEO_READER=decord TOKENIZERS_PARALLELISM=false
if [ ! -d "$W" ]; then
  cp -r "$X/TimeZero" "$W"
  "$PY" "$C/patch_tz.py" "$W" --qa
fi
# 3. QA examples
if [ ! -s $Q/train_2500.json ]; then
  $N $PY -I $C/make_qa_subset.py $Q/raw $X/TimeZero_o3/Charades/charades_annotation/train.json \
    $R/datasets/charades_sta/anno/charades_sta_test.txt $O3D/train_2500.json $VD $Q --new-videos $NEWV --tokenizer $MODEL >> "$LOG" 2>&1 \
    || { L "make_qa_subset FAILED"; exit 1; }
  L "$(tail -1 $LOG)"
fi

# 4. preprocess the videos that are not in the O3 subset (+ 3 O3 videos as a check), same parameters as o3_prepare.sh
NV=$($PY -c "import json;print(len(json.load(open('$Q/prep_new_videos.json'))))")
if [ "$(ls $Q/pre_videos/train 2>/dev/null | wc -l)" != "$NV" ]; then
  $PY -c "import json;d=json.load(open('$O3D/train_2500.json'));k=sorted(d)[:3];json.dump({v:{'duration':d[v]['duration'],'timestamps':d[v]['timestamps'][:1],'sentences':d[v]['sentences'][:1]} for v in k},open('$Q/prep_verify.json','w'))"
  L "preprocessing $NV new videos (24 workers, nice 10)"
  cd $W && $N $PY preprocess_dataset.py --model_name $MODEL --dataset charades \
    --train_data_path $Q/prep_new_videos.json --eval_data_path $Q/prep_verify.json --video_folder $VD \
    --max_pix_size 3584 --min_pix_size 16 --num_workers 24 --output_dir $Q/pre_videos >> "$LOG" 2>&1
  [ "$(ls $Q/pre_videos/train | wc -l)" = "$NV" ] || { L "preprocess incomplete: $(ls $Q/pre_videos/train | wc -l)/$NV"; exit 1; }
fi
L "new video tensors: $(ls $Q/pre_videos/train | wc -l), disk $(du -sh $Q/pre_videos | cut -f1)"
$N $PY $C/qa_cache.py verify $O3D/pre_maxpix_3584 $Q/pre_videos >> "$LOG" 2>&1 || { L "tensor check FAILED"; exit 1; }
L "$(tail -1 $LOG)"

# 5. per-example dirs (hard links; no new data)
$PY $C/qa_cache.py link $O3D/pre_maxpix_3584 $Q/pre_videos $Q $Q/pre_maxpix_3584 >> "$LOG" 2>&1 || { L "link FAILED"; exit 1; }
L "$(tail -1 $LOG); train dirs $(ls $Q/pre_maxpix_3584/train | wc -l), eval dirs $(ls $Q/pre_maxpix_3584/eval | wc -l)"

# 6. CPU dry run of the patched SFT data path (control, then the same code on the grounding data as a reference)
cd $W
O3_ORDER=VF O3_TEMPLATE=qa O3_SFT_LOSS=answer $N $PY $C/check_qa_collate.py $W $MODEL $Q/train_2500.json $Q/eval_tiny.json \
  $VD $Q/pre_maxpix_3584 2 > $Q/check_collate_qa.txt 2>&1 || { L "collate check (qa) FAILED, see $Q/check_collate_qa.txt"; exit 1; }
O3_ORDER=VF O3_TEMPLATE=answer O3_SFT_LOSS=answer $N $PY $C/check_qa_collate.py $W $MODEL $O3D/train_2500.json $O3D/eval_tiny.json \
  $VD $O3D/pre_maxpix_3584 1 > $Q/check_collate_grounding.txt 2>&1 || { L "collate check (grounding) FAILED"; exit 1; }
L "collate checks: $Q/check_collate_qa.txt, $Q/check_collate_grounding.txt"
L "o3qa_prepare done"
