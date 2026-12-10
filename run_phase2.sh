#!/bin/bash
cd ~/djp_experiment/TagCLIP || exit 1
P=/home/yf805/miniconda3/envs/tagclip/bin/python
IMG="$HOME/djp_experiment/datasets/VOCdevkit/VOC2007/JPEGImages/"
MODEL="$HOME/djp_experiment/pretrained_models/clip/ViT-B-16.pt"
SPLIT=./imageset/voc2007/test_cls.txt
OUT=results_phase2
mkdir -p "$OUT"

run() {
  local name="$1"; shift
  echo "===== $name START $(date '+%H:%M:%S') ====="
  CUDA_VISIBLE_DEVICES=0 "$P" classify.py --img_root "$IMG" --split_file "$SPLIT" --model_path "$MODEL" --dataset voc2007 "$@" > "$OUT/$name.txt" 2>&1
  echo "===== $name DONE $(date '+%H:%M:%S') ====="
}

# 聚合策略（layer_start 保持默认 8）
run agg_mean --agg mean
run agg_topk10 --agg topk --topk 10
run agg_topk20 --agg topk --topk 20
run agg_topk50 --agg topk --topk 50
# 层选择（agg 保持默认 max）
run layer0 --layer_start 0
run layer4 --layer_start 4
run layer6 --layer_start 6
run layer10 --layer_start 10
echo "===== ALL DONE ====="
