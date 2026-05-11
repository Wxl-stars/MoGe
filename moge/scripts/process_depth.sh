#!/bin/bash

# 检查是否传入参数
if [ -z "$1" ]; then
  echo "Usage: $0 <integer>"
  exit 1
fi

# 获取输入整数
N=$1
echo "total gpus "$N""


# # 检查输入是否为正整数
# if ! [[ "$N" =~ ^[0-9]+$ ]]; then
#   echo "Error: Argument must be a positive integer."
#   exit 1
# fi


# 遍历小于 N 的所有整数，并行运行 Python 脚本
for i in $(seq 0 $((N-1))); do
    echo "Launching process for GPU $i"
    CUDA_VISIBLE_DEVICES=$i python moge/scripts/process_depth_nuscenes.py \
        --rank_id "$i" \
        --world_size "$N" &  # 将当前整数传递给 Python 脚本
done

# for i in $(seq 0 $((N-1))); do
#     echo "Launching process for GPU $i"
#     CUDA_VISIBLE_DEVICES=$i python moge/scripts/process_depth.py \
#         --data_root /data/projs/dggt/data/waymo/processed/train \
#         --split_file /data/projs/dggt/data/waymo_train_list_tmp.txt \
#         --rgb_dir_name images \
#         --rank_id "$i" \
#         --world_size "$N" &  # 将当前整数传递给 Python 脚本
# done

# for i in $(seq 0 $((N-1))); do
#     echo "Launching process for GPU $i"
#     CUDA_VISIBLE_DEVICES=$i python moge/scripts/process_depth.py \
#         --data_root /data/projs/dggt/data/waymo/processed/train \
#         --split_file /data/projs/dggt/data/waymo_train_list_tmp.txt \
#         --rgb_dir_name images_4 \
#         --rank_id "$i" \
#         --world_size "$N" &  # 将当前整数传递给 Python 脚本
# done

# python moge/scripts/process_depth.py \
#     --data_root /data/projs/dggt/data/waymo/processed/train \
#     --split_file /data/projs/dggt/data/waymo_train_list_tmp.txt \
#     --rgb_dir_name images 