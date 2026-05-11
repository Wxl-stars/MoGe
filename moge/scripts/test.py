import cv2
import os
import torch
import sys
import numpy as np
from pathlib import Path
# from moge.model.v1 import MoGeModel
if (_package_root := str(Path(__file__).absolute().parents[2])) not in sys.path:
    sys.path.insert(0, _package_root)
from moge.model.v2 import MoGeModel # Let's try MoGe-2

from PIL import Image
from matplotlib import cm


ORIGINAL_SIZE = {
    "0": (1280, 1920),
    "1": (1280, 1920),
    "2": (1280, 1920),
    "3": (886, 1920),
    "4": (886, 1920),
}
OPENCV2DATASET = np.array([[0, 0, 1, 0], [-1, 0, 0, 0], [0, -1, 0, 0], [0, 0, 0, 1]])

def vis_depth(img, depth_map, img_path, check_res_dir="./check_moge_depth"):
    # 1. 归一化深度图
    depth_normalized = (depth_map - depth_map.min()) / (depth_map.max() - depth_map.min() + 1e-8)
    # depth_normalized = depth_map.copy()
    # 2. 将深度图转换为彩色图
    cmap = cm.get_cmap("plasma")
    depth_colored = (cmap(depth_normalized)[:, :, :3] * 255).astype(np.uint8)[..., ::-1]

    # 3. 叠加深度图和原始图像
    for i in range(depth_colored.shape[0]):
        for j in range(depth_colored.shape[1]):
            if depth_map[i, j] != 0:
                cv2.circle(img, (j, i), 1, depth_colored[i, j].tolist(), -1)
    cv2.imwrite(f"{check_res_dir}/{img_path.split('/')[-1]}", img)  # 转回 BGR 保存



device = torch.device("cuda")

# Load the model from huggingface hub (or load from local).
model = MoGeModel.from_pretrained("Ruicheng/moge-2-vitl-normal").to(device)

# Read the input image and convert to tensor (3, H, W) with RGB values normalized to [0, 1]'
img_path = "/data/projs/dggt/data/waymo/processed/train/segment-9985243312780923024_3049_720_3069_720_with_camera_labels/images/000_0.jpg"
input_image = cv2.cvtColor(cv2.imread(img_path), cv2.COLOR_BGR2RGB)                       
input_image = torch.tensor(input_image / 255, dtype=torch.float32, device=device).permute(2, 0, 1)    

# Infer 
output = model.infer(input_image)
"""
`output` has keys "points", "depth", "mask", "normal" (optional) and "intrinsics",
The maps are in the same size as the input image. 
{
    "points": (H, W, 3),    # point map in OpenCV camera coordinate system (x right, y down, z forward). For MoGe-2, the point map is in metric scale.
    "depth": (H, W),        # depth map
    "normal": (H, W, 3)     # normal map in OpenCV camera coordinate system. (available for MoGe-2-normal)
    "mask": (H, W),         # a binary mask for valid pixels. 
    "intrinsics": (3, 3),   # normalized camera intrinsics
}
"""
points, depth, mask, intrinsics = output['points'].cpu().numpy(), output['depth'].cpu().numpy(), output['mask'].cpu().numpy(), output['intrinsics'].cpu().numpy()

import IPython; IPython.embed()

scene_path = os.path.dirname(os.path.dirname(img_path))
frame_id = int(img_path.split('/')[-1].split('_')[0])
cam_id = int(img_path.split('/')[-1].split('_')[1].split('.')[0])
pc_path = f"{scene_path}/lidar/{str(frame_id).zfill(3)}.bin"
downsample_factor = 1
point_cloud = np.fromfile(pc_path, dtype=np.float32).reshape(-1, 6)
points = point_cloud[:, 3:6].astype(np.float32)
# 读取内参
intrinsics = np.loadtxt(
    f"{scene_path}/intrinsics/{str(cam_id)}.txt",
    dtype=np.float32,
)
fx, fy, cx, cy = intrinsics[:4]
intrinsics = np.array(
    [
        [fx, 0, cx, 0],
        [0, fy, cy, 0],
        [0, 0, 1, 0],
        [0, 0, 0, 1],
    ],
    dtype=np.float32,
)
# 读取外参
extrinsic = np.loadtxt(
    f"{scene_path}/extrinsics/{str(cam_id)}.txt",
    dtype=np.float32,
)
world_to_cam = np.linalg.inv(extrinsic @ OPENCV2DATASET)
target_size = (
    ORIGINAL_SIZE[str(cam_id)][0] // downsample_factor,
    ORIGINAL_SIZE[str(cam_id)][1] // downsample_factor,
)
_intrinsics = intrinsics.copy()
_intrinsics[0, 0] /= ORIGINAL_SIZE[str(cam_id)][1] / target_size[1]
_intrinsics[1, 1] /= ORIGINAL_SIZE[str(cam_id)][0] / target_size[0]
_intrinsics[0, 2] /= ORIGINAL_SIZE[str(cam_id)][1] / target_size[1]
_intrinsics[1, 2] /= ORIGINAL_SIZE[str(cam_id)][0] / target_size[0]
lidar2img = _intrinsics @ world_to_cam
points_2d = (np.dot(lidar2img[:3, :3], points.T) + lidar2img[:3, 3:4]).T
depth_2d = points_2d[:, 2]
cam_coords = points_2d[:, :2] / (depth_2d[:, None] + 1e-6)
valid_mask = (
    (cam_coords[:, 0] >= 0)
    & (cam_coords[:, 0] < target_size[1])
    & (cam_coords[:, 1] >= 0)
    & (cam_coords[:, 1] < target_size[0])
    & (depth_2d > 0)
)
# Get valid depth points and corresponding coordinates
valid_cam_coords = cam_coords[valid_mask]
depth_image = np.zeros(target_size)
# Convert coordinates to integer indices
x_indices = valid_cam_coords[:, 0].astype(np.int16)
y_indices = valid_cam_coords[:, 1].astype(np.int16)

# Fill the depth image
depth_image[y_indices, x_indices] = depth_2d[valid_mask]
#! 这里在干什么
try:
    low_depth_percentile = np.percentile(depth_image[depth_image != 0], 2.0)
    high_depth_percentile = np.percentile(depth_image[depth_image != 0], 98.0)
    depth_image[depth_image < low_depth_percentile] = 0
    depth_image[depth_image > high_depth_percentile] = 0
except:
    print("depth map all zero! write to error")

# Save the depth image
depth_float16 = depth_image.astype(np.float32)
# depth_uint16 = depth_float16.view(np.uint16)
# depth_map = depth_uint16


# 可视化深度图
depth = np.where(np.isinf(depth), 0, depth)
depth_normalized = cv2.normalize(depth, None, 0, 255, cv2.NORM_MINMAX)
depth_uint8 = np.uint8(depth_normalized)
depth_colored_jet = cv2.applyColorMap(depth_uint8, cv2.COLORMAP_PLASMA)
image = cv2.imread(img_path)
res = np.concatenate([image, depth_colored_jet], axis=1)
cv2.imwrite("check_depth_map.png", res)  # 转回