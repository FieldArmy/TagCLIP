#!/bin/bash
cd ~/djp_experiment/TagCLIP || exit 1
P=/home/yf805/miniconda3/envs/tagclip/bin/python
IMG="$HOME/djp_experiment/datasets/VOCdevkit/VOC2007/JPEGImages/"
MODEL="$HOME/djp_experiment/pretrained_models/clip/ViT-B-16.pt"
SPLIT=./imageset/voc2007/test_cls.txt
OUT=results_ablation
mkdir -p "$OUT"

run() {
  local name="$1"; shift
  echo "===== $name START $(date '+%H:%M:%S') ====="
  CUDA_VISIBLE_DEVICES=0 "$P" classify.py --img_root "$IMG" --split_file "$SPLIT" --model_path "$MODEL" --dataset voc2007 "$@" > "$OUT/$name.txt" 2>&1
  echo "===== $name DONE $(date '+%H:%M:%S') ====="
}

run full
run no_dmar --no_dmar
run no_cwr --no_cwr
run patch_only --no_dmar --no_cwr
echo "===== ALL DONE ====="
