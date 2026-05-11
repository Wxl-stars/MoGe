import cv2
import os
import torch
import sys
import numpy as np
import random
from glob import glob
from pathlib import Path
# from moge.model.v1 import MoGeModel
if (_package_root := str(Path(__file__).absolute().parents[2])) not in sys.path:
    sys.path.insert(0, _package_root)
from moge.model.v2 import MoGeModel # Let's try MoGe-2

from PIL import Image
from matplotlib import cm
from tqdm import tqdm
from loguru import logger

from moge.utils.alignment import align_depth_affine


ORIGINAL_SIZE = {
    "0": (1280, 1920),
    "1": (1280, 1920),
    "2": (1280, 1920),
    "3": (886, 1920),
    "4": (886, 1920),
}
OPENCV2DATASET = np.array([[0, 0, 1, 0], [-1, 0, 0, 0], [0, -1, 0, 0], [0, 0, 0, 1]])

THRES = {
    "valid_points_ratio_thres": 0.7,
    "abs_rel_thres": 0.15,
    "delta_acc_thres": 0.90,
    "valid_lidar_points_thres": 150,
    "lidar_depth_spatial_variance_thres": 1.0,
    "align_scale_range": (0.5, 2.0),
    "align_shift_range": (-10.0, 10.0),
}

def save_16bit_png_depth(depth_array: np.ndarray, filename: str):
    """
    Saves a float32 depth array (H, W) as a 16-bit PNG file.

    Implementation detail:
      - Converts float32 to float16 to preserve the bit representation
      - Reinterprets the float16 bits as uint16 values
      - Uses PIL to save with 'I;16' mode (16-bit)

    Args:
        depth_array (np.ndarray):
            Float32 depth array of shape (H, W)
        filename (str):
            Output file path for the 16-bit PNG
    """
    # Convert to float16 while preserving bit representation
    depth_float16 = depth_array.astype(np.float16)
    # Reinterpret the float16 bits as uint16
    depth_uint16 = depth_float16.view(np.uint16)
    image = Image.fromarray(depth_uint16, mode="I;16")
    image.save(filename)

def visualize_dense_depth(depth, image, depth_path):
    depth = np.where(np.isinf(depth), 0, depth)
    depth_normalized = cv2.normalize(depth, None, 0, 255, cv2.NORM_MINMAX)
    depth_uint8 = np.uint8(depth_normalized)
    depth_colored_jet = cv2.applyColorMap(depth_uint8, cv2.COLORMAP_PLASMA)
    # image = cv2.imread(img_path)
    res = np.concatenate([image, depth_colored_jet], axis=1)
    cv2.imwrite(depth_path, res)  # 转回
    
def visualize_sparse_depth(depth_map, image, depth_path):
    from matplotlib import cm
    # 1. 归一化深度图
    depth_normalized = (depth_map - depth_map.min()) / (depth_map.max() - depth_map.min() + 1e-8)
    # depth_normalized = depth / 255.  # 分界线不明显
    # 2. 将深度图转换为彩色图
    cmap = cm.get_cmap("plasma")
    depth_colored = (cmap(depth_normalized)[:, :, :3] * 255).astype(np.uint8)[..., ::-1]

    # 3. 叠加深度图和原始图像
    for i in range(depth_colored.shape[0]):
        for j in range(depth_colored.shape[1]):
            if depth_map[i, j] != 0:
                cv2.circle(image, (j, i), 1, depth_colored[i, j].tolist(), -1)
    cv2.imwrite(depth_path, image)
    
def check_align(depth_map, moge_depth, moge_depth_align, image, image_path, res_path):
    image = cv2.imread(image_path)
    dynamic_mask_path = image_path.replace("images", "dynamic_masks").replace(".jpg", ".png")
    dynamic_mask = cv2.imread(dynamic_mask_path, cv2.IMREAD_GRAYSCALE)
    dynamic_mask = dynamic_mask > 128
    
    location = np.where((depth_map > 0) & (dynamic_mask))
    # 从location中随机选择十个点
    selected_points = np.random.choice(len(location[0]), size=10, replace=False)
    image = cv2.imread(image_path)
    for idx in selected_points:
        y, x = location[0][idx], location[1][idx]
        cv2.circle(image, (x, y), 5, (0, 0, 255), -1)  # 红色圆点
        info = f"idx: {idx}, Lidar: {depth_map[y, x]:.4f}, MoGe: {moge_depth[y, x]:.4f}, Aligned MoGe: {moge_depth_align[y, x]:.4f}"
        # 显示在左上角
        loc_j = int(30 + np.where(selected_points == idx)[0] * 20)
        cv2.putText(image, info, (10, loc_j), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        # 显示在每个点旁边
        info = f"{depth_map[y, x]:.2f}, {moge_depth[y, x]:.2f}, {moge_depth_align[y, x]:.2f}"
        cv2.putText(image, info, (x - 40, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 1)
    cv2.imwrite(res_path, image)
    
    for idx in selected_points:
        y, x = location[0][idx], location[1][idx]
        print(f"Location: ({x}, {y}), LiDAR Depth: {depth_map[y, x]:.4f}, MoGe Depth: {moge_depth[y, x]:.4f}, Aligned MoGe Depth: {moge_depth_align[y, x]:.4f}")
        
    
def load_16bit_png_depth(depth_png: str) -> np.ndarray:
    """
    Loads a 16-bit PNG as a half-float depth map (H, W), returning a float32 NumPy array.

    Implementation detail:
      - PIL loads 16-bit data as 32-bit "I" mode.
      - We reinterpret the bits as float16, then cast to float32.

    Args:
        depth_png (str):
            File path to the 16-bit PNG.

    Returns:
        np.ndarray:
            A float32 depth array of shape (H, W).
    """
    with Image.open(depth_png) as depth_pil:
        depth = (
            np.frombuffer(np.array(depth_pil, dtype=np.uint16), dtype=np.float16)
            .astype(np.float32)
            .reshape((depth_pil.size[1], depth_pil.size[0]))
        )
    return depth
    
    
def porject_points_to_depth(img_path, downsample_factor, depth_path=None):
    # parse img_path
    scene_path = os.path.dirname(os.path.dirname(img_path))
    frame_id = int(img_path.split('/')[-1].split('_')[0])
    cam_id = int(img_path.split('/')[-1].split('_')[1].split('.')[0])
    # load point cloud
    pc_path = f"{scene_path}/lidar/{str(frame_id).zfill(3)}.bin"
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
    # downsample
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
    try:
        low_depth_percentile = np.percentile(depth_image[depth_image != 0], 2.0)
        high_depth_percentile = np.percentile(depth_image[depth_image != 0], 98.0)
        depth_image[depth_image < low_depth_percentile] = 0
        depth_image[depth_image > high_depth_percentile] = 0
    except:
        print("depth map all zero! write to error")
    if depth_path is not None:
        depth_float16 = depth_image.astype(np.float16)
        depth_uint16 = depth_float16.view(np.uint16)
        image = Image.fromarray(depth_uint16, mode="I;16")
        image.save("test_depth.png")
    
    # save depth map
    depth_map = depth_image.astype(np.float16).astype(np.float32)
    # depth_map = depth_image
    return depth_map

def parse_args():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", type=str, default="/data/projs/dggt/data/waymo/processed/train", help="root dir of the dataset")
    parser.add_argument("--split_file", type=str, default="/data/projs/dggt/data/waymo_train_list_tmp.txt", help="file listing scenes to process")
    parser.add_argument("--rgb_dir_name", type=str, default="images", help="name of rgb image folder under each scene folder")
    parser.add_argument("--rank_id", type=int, default=None, help="begin index of scene to process")
    parser.add_argument("--world_size", type=int, default=None, help="step size for processing scenes")
    parser.add_argument("--device", type=str, default="cuda", help="device to use")
    parser.add_argument("--ignore_existing", action="store_true", help="whether to skip existing results")
    parser.add_argument("--error_image_file", type=str, default="error_dense_depth.txt", help="file listing scenes to process")
    parser.add_argument("--process_error", action="store_true", help="whether to skip existing results")
    args = parser.parse_args()
    return args

def get_moge_dense_depth(img, model, device):
    input_image = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    input_image = torch.tensor(input_image / 255, dtype=torch.float32, device=device).permute(2, 0, 1)
    output = model.infer(input_image)
    return output['points'].cpu().numpy(), output['depth'].cpu().numpy(), output['mask'].cpu().numpy(), output['intrinsics'].cpu().numpy()

def valid_point_overlap_ratio(depth_gt, predicted_depth, predicted_depth_mask):
    """
    计算有效LiDAR点与深度预测之间的重叠比例
    """
    # 1. 获取有效的LiDAR点（去除无效点，如inf、NaN等）
    valid_lidar_mask = np.isfinite(depth_gt) & (depth_gt > 0)
    
    # 2. 获取深度模型预测的有效点
    valid_depth_mask = np.isfinite(predicted_depth) & (predicted_depth > 0) & predicted_depth_mask
    
    # 3. 计算重叠比例
    overlap_ratio = np.sum(valid_lidar_mask & valid_depth_mask) / np.sum(valid_lidar_mask)
    
    return overlap_ratio

def absolute_relative_error(lidar_depth, predicted_depth, mask):
    """
    计算绝对相对误差
    """
    valid_mask = mask & (lidar_depth > 0) & (predicted_depth > 0)
    if np.sum(valid_mask) == 0:
        return float('inf')
    
    abs_rel = np.mean(np.abs(lidar_depth[valid_mask] - predicted_depth[valid_mask]) / lidar_depth[valid_mask])
    return abs_rel

def delta_accuracy(lidar_depth, predicted_depth, mask, delta=1.25):
    """
    计算δ准确度指标
    """
    valid_mask = mask & (lidar_depth > 0) & (predicted_depth > 0)
    if np.sum(valid_mask) == 0:
        return 0.0
    
    ratio = np.maximum(lidar_depth[valid_mask] / predicted_depth[valid_mask],
                      predicted_depth[valid_mask] / lidar_depth[valid_mask])
    delta_acc = np.mean(ratio < delta)
    return delta_acc


def spatial_variance(lidar_depth):
    """
    确保投影点有足够的空间分布
    """
    # 计算投影点在图像平面上的方差
    v_coords, u_coords = np.where(lidar_depth > 0)
    # spatial_variance = np.var(u_coords) + np.var(v_coords)
    # 计算点集的质心（平均位置）
    valid_points = np.column_stack((u_coords, v_coords))
    centroid = np.mean(valid_points, axis=0)
    # 将坐标中心化（减去质心）
    points_centered = valid_points - centroid
    # 计算u方向（宽度方向）和v方向（高度方向）的方差
    variance_u = np.var(points_centered[:, 0])
    variance_v = np.var(points_centered[:, 1])
    # 总方差是两个方向方差的和
    total_variance = variance_u + variance_v
    return total_variance

def process_error_info(args):
    error_dict = dict()

    # 处理阈值不合适导致没有生成dense depth的情况
    lines = open(args.error_image_file, "r").readlines()[:]
    image_list = [line.strip().split(":")[0] for line in lines]
    for line in lines:
        image_path = line.strip().split(":")[0]
        scene_path = image_path.split("/")[-3]
        if scene_path not in error_dict:
            error_dict[scene_path] = []
        error_dict[scene_path].append(image_path)
    return error_dict


def process_one_scene(scene_path, args, model, image_list=None):
    image_dir = os.path.join(scene_path, args.rgb_dir_name)
    if image_list is None:
        image_list = sorted(glob(os.path.join(image_dir, "*.jpg")))
    logger.info(f"len of image_list: {len(image_list)}")

    # prepare dense_depth_dir
    dense_depth_dir = os.path.join(scene_path, "dense_depth")
    dense_depth_show_dir = os.path.join(scene_path, "dense_depth_show")
    os.makedirs(dense_depth_dir, exist_ok=True)
    os.makedirs(dense_depth_show_dir, exist_ok=True)
    if args.rgb_dir_name == "images_4":
        dense_depth_dir = os.path.join(scene_path, "dense_depth_4")
        dense_depth_show_dir = os.path.join(scene_path, "dense_depth_4_show")
        os.makedirs(dense_depth_dir, exist_ok=True)
        os.makedirs(dense_depth_show_dir, exist_ok=True)
        
    
    for img_path in tqdm(image_list, desc=f"[Processing Images in {scene_path.split('/')[-1]}]"):
        # img_path = "/data/projs/dggt/data/waymo/processed/train/segment-9985243312780923024_3049_720_3069_720_with_camera_labels/images/000_0.jpg"
        # img_path = "/mnt/dongchengrui/wxl/data/waymo/processed/train/segment-4898453812993984151_199_000_219_000_with_camera_labels/images/150_4.jpg"
        fbase = os.path.splitext(os.path.basename(img_path))[0]
        depth_save_path = os.path.join(dense_depth_dir, fbase + ".png")
        # depth_save_path = img_path.replace("images", "dense_depth").replace("jpg", "png")
        if args.ignore_existing and os.path.exists(depth_save_path):
            continue
        
        image = cv2.imread(img_path)
        # moge infer
        moge_points, moge_depth, moge_mask, moge_intrinsics = get_moge_dense_depth(image, model, args.device)
        
        # parse rgb_dir_name
        if len(args.rgb_dir_name.split("_")) > 1:
            downsample_factor = int(args.rgb_dir_name.split("_")[-1])
            depth_path = img_path.replace("images", "depth_map").replace(".jpg", "png")
            try:
                depth_map = load_16bit_png_depth(depth_path)
            except:
                depth_map = porject_points_to_depth(img_path, downsample_factor)
        else:
            # 原始尺寸的图depth map是不存在的 
            downsample_factor = 1
            depth_map = porject_points_to_depth(img_path, downsample_factor)
        
        # ROE
        valid_mask = (depth_map > 0) & moge_mask & np.isfinite(depth_map) & np.isfinite(moge_depth)
        try:
            scale, shift = align_depth_affine(
                torch.tensor(moge_depth[valid_mask], device=args.device)[None, ...], 
                torch.tensor(depth_map[valid_mask], device=args.device)[None, ...], 
                1 / torch.tensor(depth_map[valid_mask], device=args.device)[None, ...]
            )
        except:
            error_path = "error_dense_depth_final.txt"
            # error_path = "error_dense_depth_4.txt"
            with open(error_path, "a") as f:
                f.write(
                    f"error{img_path}: {overlap_ratio} {abs_rel} {delta_acc} {valid_lidar_points} {spatial_var} {scale} {shift}\n"
                )
            continue
        scale = scale.cpu().numpy()
        shift = shift.cpu().numpy()
        moge_aligned_depth = moge_depth * scale + shift
        
        # filter
        keep = True
        # 过滤规则1: 有效点重叠：我们计算有效 LiDAR 点与深度模型预测为有效点的比例,来剔除由语义误解(a)和光度不稳定(d)导致的预测结果不佳的情况
        overlap_ratio= valid_point_overlap_ratio(depth_map, moge_aligned_depth, moge_mask)
        keep = keep & (overlap_ratio > THRES["valid_points_ratio_thres"])
        # 过滤规则2: 标准深度指标：我们使用绝对相对误差 (Abs Rel) 和 δ < 1.25 指标, 来剔除由平面结构(c)或运动模糊(d)导致的预测结果不佳的情况
        abs_rel = absolute_relative_error(depth_map, moge_aligned_depth, moge_mask)
        delta_acc = delta_accuracy(depth_map, moge_aligned_depth, moge_mask, delta=1.35)
        keep = keep & (abs_rel < THRES["abs_rel_thres"]) & (delta_acc > THRES["delta_acc_thres"])
        # 过滤规则3: 对齐质量指标：过滤掉投影 LiDAR 点数量不足或这些点之间的空间方差较低的图像，并限制对齐算法的输出尺度和平移参数，来解决(e)对齐病态
        valid_lidar_points = np.sum(depth_map > 0)
        spatial_var = spatial_variance(depth_map)
        keep = keep & (valid_lidar_points > THRES["valid_lidar_points_thres"]) & (spatial_var > THRES["lidar_depth_spatial_variance_thres"])
        keep = keep & (THRES["align_scale_range"][0] <= scale <= THRES["align_scale_range"][1])
        keep = keep & (THRES["align_shift_range"][0] <= shift <= THRES["align_shift_range"][1])
        
        if False and random.choice([True, False, False]):
            depth_save_show_path = depth_save_path.replace("dense_depth", "dense_depth_show")
            visualize_dense_depth(moge_aligned_depth, image, depth_save_show_path)
        
        # process res
        if keep:
            save_16bit_png_depth(moge_aligned_depth, depth_save_path)
        else:
            error_path = "error_dense_depth.txt"
            if args.rgb_dir_name == "images_4":
                error_path = "error_dense_depth_4.txt"
            with open(error_path, "a") as f:
                f.write(
                    f"{img_path}: {overlap_ratio} {abs_rel} {delta_acc} {valid_lidar_points} {spatial_var} {scale} {shift}\n"
                )
            

if __name__ == "__main__":
    # prepare args
    args = parse_args()
    
    # prepare model
    logger.info("Loading MoGe model...")
    device = torch.device(args.device)
    # Load the model from huggingface hub (or load from local).
    model = MoGeModel.from_pretrained("Ruicheng/moge-2-vitl-normal").to(device)
    
    # prepare data
    if args.process_error:
        assert os.path.exists(args.error_image_file)
        # 处理阈值不合适导致没有生成dense depth的情况
        error_info = process_error_info(args)
        scene_ids_list = list(error_info.keys())
    else:  
        logger.info(f"Preparing data list: {args.split_file}...")
        lines = open(args.split_file, "r").readlines()[:]
        scene_ids_list = [line.strip().split(",")[0] for line in lines]
    
    # prepare parallel
    if args.rank_id is not None and args.world_size is not None:
        step = args.world_size
        begin = args.rank_id
    else:
        step = 1
        begin = 0
    
    if not args.process_error:
        for idx in tqdm(range(begin, len(scene_ids_list), step), desc="[Processing Scenes]:"):
            scene_id = str(scene_ids_list[idx]).zfill(3)
            scene_path = os.path.join(args.data_root, scene_id)
            process_one_scene(scene_path, args, model)
    else:
        for idx in tqdm(range(begin, len(scene_ids_list), step), desc="[Processing Error Scenes]:"):
            scene_id = str(scene_ids_list[idx]).zfill(3)
            scene_path = os.path.join(args.data_root, scene_id)
            process_one_scene(scene_path, args, model, image_list=error_info[scene_id])
            
    exit()