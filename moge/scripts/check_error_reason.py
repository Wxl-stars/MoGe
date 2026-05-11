from tqdm import tqdm
from pathlib import Path
import sys
if (_package_root := str(Path(__file__).absolute().parents[2])) not in sys.path:
    sys.path.insert(0, _package_root)

THRES = {
    "valid_points_ratio_thres": 0.7,
    "abs_rel_thres": 0.15,
    "delta_acc_thres": 0.90,
    "valid_lidar_points_thres": 150,
    "lidar_depth_spatial_variance_thres": 1.5,
    "align_scale_range": (0.5, 2.0),
    "align_shift_range": (-10.0, 10.0),
}

error_file_path = "/data/projs/MoGe/error_dense_depth.txt"
with open(error_file_path, "r") as f:
    lines = f.readlines()
print(f"error_file_path: {error_file_path}")

parsed_data_list = []
error_cam_res = {
    "0": 0,
    "1": 0,
    "2": 0,
    "3": 0,
    "4": 0,
}
for line in lines:
    if line.startswith("/mnt/dongchengrui/wxl/data/waymo/processed/train"):
       img_path, value_part = line.split(": ", 1) 
       cam_id = img_path.split("_")[-1][0]
       error_cam_res[cam_id] += 1
       value_strings = value_part.strip().split(" ")
       values = []
       for v in value_strings:
           if v[0] == "[":
               values.append(float(v[1:-1]))
           else:
               values.append(float(v))
       data_dict = {
           'img_path': img_path,
           'overlap_ratio': values[0],
           'abs_rel': values[1],
           'delta_acc': values[2],
           'valid_lidar_points': values[3],
           'spatial_var': values[4],
           'scale': values[5],
           'shift': values[6]
        }
       parsed_data_list.append(data_dict)

for k, v in error_cam_res.items():
    print(f"error cam {k}: {v}")
       
res_dict = {
    "valid_points_ratio < 0.7": 0,
    "abs_rel > 0.15": 0,
    "delta_acc < 0.90": 0,
    "valid_lidar_points < 150": 0,
    "lidar_depth_spatial_variance < 1.5": 0,
    "align_scale < 0.5": 0,
    "align_scale > 2.0": 0,
    "align_shift < -10": 0,
    "align_shift > 10": 0
}

res_data = {
    "valid_points_ratio < 0.7": [],
    "abs_rel > 0.15": [],
    "delta_acc < 0.90": [],
    "valid_lidar_points < 150": [],
    "lidar_depth_spatial_variance < 1.5": [],
    "align_scale < 0.5": [],
    "align_scale > 2.0": [],
    "align_shift < -10": [],
    "align_shift > 10": [],
}

for data in tqdm(parsed_data_list, desc="Analyzing Error Reasons"):
    if data['overlap_ratio'] < THRES['valid_points_ratio_thres']:
        res_dict["valid_points_ratio < 0.7"] += 1
        res_data["valid_points_ratio < 0.7"].append((data['img_path'], data['overlap_ratio']))
    if data['abs_rel'] > THRES['abs_rel_thres']:
        res_dict["abs_rel > 0.15"] += 1
        res_data["abs_rel > 0.15"].append((data['img_path'], data['abs_rel']))
    if data['delta_acc'] < THRES['delta_acc_thres']:
        res_dict["delta_acc < 0.90"] += 1
        res_data["delta_acc < 0.90"].append((data['img_path'], data['delta_acc']))
    if data['valid_lidar_points'] < THRES['valid_lidar_points_thres']:
        res_dict["valid_lidar_points < 150"] += 1
        res_data["valid_lidar_points < 150"].append((data['img_path'], data['valid_lidar_points']))
    if data['spatial_var'] < THRES['lidar_depth_spatial_variance_thres']:
        res_dict["lidar_depth_spatial_variance < 1.5"] += 1
        res_data["lidar_depth_spatial_variance < 1.5"].append((data['img_path'], data['spatial_var']))
    if data['scale'] < THRES['align_scale_range'][0]:
        res_dict["align_scale < 0.5"] += 1
        res_data["align_scale < 0.5"].append((data['img_path'], data['scale']))
    if data['scale'] > THRES['align_scale_range'][1]:
        res_dict["align_scale > 2.0"] += 1
        res_data["align_scale > 2.0"].append((data['img_path'], data['scale']))
    if data['shift'] < THRES['align_shift_range'][0]:
        res_dict["align_shift < -10"] += 1
        res_data["align_shift < -10"].append((data['img_path'], data['shift']))
    if data['shift'] > THRES['align_shift_range'][1]:
        res_dict["align_shift > 10"] += 1
        res_data["align_shift > 10"].append((data['img_path'], data['shift']))

for k, v in res_dict.items():
    print(f"{k}: {v}")
    

json_path = "/data/projs/MoGe/error_reason_analysis_images_4.json"
import json
res_data["overview"] = res_dict
with open(json_path, "w") as f:
    json.dump(res_data, f, indent=4)
    
import IPython; IPython.embed()

import cv2
import random
import torch
import numpy as np
from moge.model.v2 import MoGeModel # Let's try MoGe-2
from moge.scripts.process_depth import porject_points_to_depth,visualize_sparse_depth, visualize_dense_depth, get_moge_dense_depth, absolute_relative_error, delta_accuracy
from moge.utils.alignment import align_depth_affine


# check_key = "lidar_depth_spatial_variance < 1.5"
check_key = "delta_acc < 0.90"
check_key = "align_shift > 10"
check_key = "align_scale < 0.5"
idx = random.randint(0, len(res_data[check_key]) - 1)
img_path, value = res_data[check_key][idx]
img = cv2.imread(img_path)
cv2.putText(img, f"{check_key} -> {value}", (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 255), 2)
cv2.imwrite("test.png", img)

img = cv2.imread(img_path)
depth_map = porject_points_to_depth(img_path, 1)
x_coords = depth_map[:, 0]
y_coords = depth_map[:, 1]
cv2.putText(img, f"np.var(x_coords) -> {np.var(x_coords[x_coords > 0])}", (10, 100), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 255), 2)
cv2.putText(img, f"np.var(y_coords) -> {np.var(y_coords[y_coords > 0])}", (10, 150), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 255), 2)
visualize_sparse_depth(depth_map, img, "test_depth.png")
valid_mask = depth_map > 0

# spatial variance
v_coords, u_coords = np.where(depth_map > 0)
print(np.var(u_coords), np.var(v_coords))

valid_points = np.column_stack((u_coords, v_coords))
centroid = np.mean(valid_points, axis=0) # 返回 [mean_u, mean_v]

# 4. 坐标去中心化：每个点坐标减去质心
points_centered = valid_points - centroid

# 5. 计算空间分布方差
# 方法一：直接计算方差（NumPy的var函数默认计算的是样本方差，即除以N）
variance_u = np.var(points_centered[:, 0]) # u方向（宽度）的方差
variance_v = np.var(points_centered[:, 1]) # v方向（高度）的方差
spatial_variance = (variance_u, variance_v)
print(spatial_variance)

# check dense depth
device = torch.device("cuda")
model = MoGeModel.from_pretrained("Ruicheng/moge-2-vitl-normal").to(device)
image = cv2.imread(img_path)
depth_map = porject_points_to_depth(img_path, 1)
# Load the model from huggingface hub (or load from local).
moge_points, moge_depth, moge_mask, moge_intrinsics = get_moge_dense_depth(image, model, device)
visualize_sparse_depth(depth_map, image, "test_sparse_depth.png")
visualize_dense_depth(moge_depth, image, "test_dense_depth.png")
valid_mask = (depth_map > 0) & moge_mask & np.isfinite(depth_map) & np.isfinite(moge_depth)
scale, shift = align_depth_affine(
    torch.tensor(moge_depth[valid_mask], device=device)[None, ...], 
    torch.tensor(depth_map[valid_mask], device=device)[None, ...], 
    1 / torch.tensor(depth_map[valid_mask], device=device)[None, ...]
)
scale = scale.cpu().numpy()
shift = shift.cpu().numpy()
moge_aligned_depth = moge_depth * scale + shift
visualize_dense_depth(moge_aligned_depth, image, "test_dense_depth_aligned.png")
cv2.putText(img, f"scale: {scale[0]:.3f}, shift: {shift[0]:.3f}", (10, 200), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 255), 2)
abs_rel = absolute_relative_error(depth_map, moge_depth, moge_mask)
delta_acc = delta_accuracy(depth_map, moge_depth, moge_mask, delta=1.35)
abs_rel_aligned = absolute_relative_error(depth_map, moge_aligned_depth, moge_mask)
delta_acc_aligned = delta_accuracy(depth_map, moge_aligned_depth, moge_mask, delta=1.35)
cv2.putText(img, f"abs_rel: {abs_rel:.3f}, delta_acc: {delta_acc:.3f}", (10, 250), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 255), 2)
cv2.putText(img, f"abs_rel_aligned: {abs_rel_aligned:.3f}, delta_acc_aligned: {delta_acc_aligned:.3f}", (10, 300), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 255), 2)
cv2.imwrite("test_with_metrics.png", img)