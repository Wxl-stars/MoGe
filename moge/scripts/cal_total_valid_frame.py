import os
import refile
from loguru import logger
from glob import glob

data_root = "/mnt/dongchengrui/wxl/data/waymo/processed/train/"
split_file = "/data/projs/dggt/data/waymo_train_list_full.txt"
# file_prefix = "dense_depth_4"
file_prefix = "dense_depth"

logger.info(f"Preparing data list: {split_file}...")
lines = open(split_file, "r").readlines()[:]
scene_ids_list = [line.strip().split(",")[0] for line in lines]

res_info = dict()
for scene_path in scene_ids_list:
    res_info[scene_path] = dict()
    scene_path_full = os.path.join(data_root, scene_path)
    depth_dir = os.path.join(scene_path_full, file_prefix)
    depth_list = sorted(glob(os.path.join(depth_dir, "*.png")))
    for depth_path in depth_list:
        depth_name = depth_path.split("/")[-1]
        frame_id = depth_name[:3]
        cam_id = depth_name[4]
        if frame_id not in res_info[scene_path]:
            res_info[scene_path][frame_id] = []
        res_info[scene_path][frame_id].append(cam_id)
                
total_frames = 0
valid_frames = 0
total_info = dict()

for scene_path, scene_data in res_info.items():
    total_frames += len(scene_data.keys())
    for frame_id, frame_data in scene_data.items():
        if len(frame_data) == 5:
            valid_frames += 1
        frame_data = sorted(frame_data)
        frame_key = "".join(frame_data)
        if frame_key not in total_info:
            total_info[frame_key] = 0
        else:
            total_info[frame_key] += 1
print(f"total_frames: {total_frames}")
print(f"valid_frames: {valid_frames}")

def custom_sort_key(key):
    """
    返回一个元组 (key的长度, key本身)
    这样可以先按长度排序，长度相同再按字母顺序排序
    """
    return (len(key), key)
sorted_keys = sorted(total_info.keys(), key=custom_sort_key)[::-1]
# frame_keys = sorted(list(total_info.keys()))[::-1]
for k in sorted_keys:
    print(f"{k} : {total_info[k]}")

import IPython; IPython.embed()