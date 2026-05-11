import os
import pickle
import cv2
import numpy as np
import torch
from tqdm import tqdm
import sys
from pathlib import Path
if (_package_root := str(Path(__file__).absolute().parents[2])) not in sys.path:
    sys.path.insert(0, _package_root)
from moge.model.v2 import MoGeModel # Let's try MoGe-2
from loguru import logger
from moge.utils.alignment import align_depth_affine
np.set_printoptions(precision=4, suppress=True)
from loguru import logger



def parse_args():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", type=str, default="/mnt/dongchengrui/wxl/data/nuscenes/", help="root dir of the dataset")
    # parser.add_argument("--pkl_path", type=str, default="/mnt/dongchengrui/wxl/data/nuscenes/vad_nuscenes_infos_temporal_train.pkl", help="file listing scenes to process")
    parser.add_argument("--pkl_path", type=str, default="/mnt/dongchengrui/wxl/data/nuscenes/vad_nuscenes_infos_temporal_val.pkl", help="file listing scenes to process")
    parser.add_argument("--rank_id", type=int, default=None, help="begin index of scene to process")
    parser.add_argument("--world_size", type=int, default=None, help="step size for processing scenes")
    parser.add_argument("--device", type=str, default="cuda", help="device to use")
    parser.add_argument("--ignore_existing", action="store_true", help="whether to skip existing results")
    parser.add_argument("--error_image_file", type=str, default="error_dense_depth.txt", help="file listing scenes to process")
    parser.add_argument("--process_error", action="store_true", help="whether to skip existing results")
    parser.add_argument("--debug", action="store_true", help="whether to run in debug mode with limited data")
    args = parser.parse_args()
    return args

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
    print("saved image shape: ", image.shape)
    cv2.imwrite(depth_path, image)
    
def porject_points_to_depth(ptc, cam_info, downsample_factor, depth_path=None):
    img_path = cam_info["data_path"].replace("./data/nuscenes/", "/mnt/dongchengrui/wxl/data/nuscenes/")
    image = cv2.imread(img_path)
    H, W, _ = image.shape
    h = H // downsample_factor
    w = W // downsample_factor
    # 读取外参
    lidar2cam_r = np.linalg.inv(cam_info['sensor2lidar_rotation'])
    lidar2cam_t = cam_info['sensor2lidar_translation'] @ lidar2cam_r.T
    lidar2cam_rt = np.eye(4)
    lidar2cam_rt[:3, :3] = lidar2cam_r.T
    lidar2cam_rt[3, :3] = -lidar2cam_t
    # 读取内参
    intrinsic = cam_info['cam_intrinsic'].copy()
    intrinsic[:1, :] = intrinsic[0, :] / downsample_factor
    intrinsic[1:2, :] = intrinsic[1, :] / downsample_factor
    viewpad = np.eye(4)
    viewpad[:intrinsic.shape[0], :intrinsic.shape[1]] = intrinsic
    # 坐标变换
    lidar2img_rt = (viewpad @ lidar2cam_rt.T)
    points_2d = (lidar2img_rt @ np.concatenate([ptc.T, np.ones((1, ptc.shape[0]))], axis=0)).T
    depth_2d = points_2d[:, 2]
    cam_coords = points_2d[:, :2] / (depth_2d[:, None] + 1e-6)
    
    valid_mask = (
        (cam_coords[:, 0] >= 0)
        & (cam_coords[:, 0] < w)  # x对应宽
        & (cam_coords[:, 1] >= 0)
        & (cam_coords[:, 1] < h)  # y对应高
        & (depth_2d > 0)
    )
    # Get valid depth points and corresponding coordinates
    valid_cam_coords = cam_coords[valid_mask]
    depth_image = np.zeros((h, w))
    # Convert coordinates to integer indices
    x_indices = valid_cam_coords[:, 0].astype(np.int16)
    y_indices = valid_cam_coords[:, 1].astype(np.int16)
    # Fill the depth image
    depth_image[y_indices, x_indices] = depth_2d[valid_mask]
    return depth_image

def get_moge_dense_depth(img, model, device):
    input_image = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    input_image = torch.tensor(input_image / 255, dtype=torch.float32, device=device).permute(2, 0, 1)
    output = model.infer(input_image)
    return output['points'].cpu().numpy(), output['depth'].cpu().numpy(), output['mask'].cpu().numpy(), output['intrinsics'].cpu().numpy()

def process_one_info(args, info, model, device):
    lidar_path = info["lidar_path"].replace("./data/nuscenes/", "/mnt/dongchengrui/wxl/data/nuscenes/")
    ptc = np.fromfile(lidar_path, dtype=np.float32).reshape(-1, 5)[:, :3]
    for cam_type, cam_info in info["cams"].items():
        img_path = cam_info["data_path"].replace("./data/nuscenes/", "/mnt/dongchengrui/wxl/data/nuscenes/")
        image = cv2.imread(img_path)
        basename = os.path.basename(img_path)
        name_without_ext = os.path.splitext(basename)[0]
        # sparse depth
        try:
            sparse_depth = porject_points_to_depth(ptc.copy(), cam_info, downsample_factor=1)
            sparse_depth_path = os.path.join(sparse_depth_dir, f"{name_without_ext}.npy")
            np.save(sparse_depth_path, sparse_depth)
        except Exception as e:
            error_path = args.error_image_file
            with open(error_path, "a") as f:
                f.write(
                    f"error sparse depth{img_path}: {scale} {shift}\n"
                )
            continue
        
        # dense depth
        # moge infer
        depth_map = sparse_depth
        moge_points, moge_depth, moge_mask, moge_intrinsics = get_moge_dense_depth(image, model, device)
        valid_mask = (depth_map > 0) & moge_mask & np.isfinite(depth_map) & np.isfinite(moge_depth)
        try:
            scale, shift = align_depth_affine(
                torch.tensor(moge_depth[valid_mask], device=device)[None, ...], 
                torch.tensor(depth_map[valid_mask], device=device)[None, ...], 
                1 / torch.tensor(depth_map[valid_mask], device=device)[None, ...]
            )
        except:
            error_path = args.error_image_file
            with open(error_path, "a") as f:
                f.write(
                    f"error{img_path}: {scale} {shift}\n"
                )
            return
        
        
        scale = scale.cpu().numpy()
        shift = shift.cpu().numpy()
        moge_aligned_depth = moge_depth * scale + shift
        # save dense depth
        dense_depth_path = os.path.join(dense_depth_dir, f"{name_without_ext}.npy")
        np.save(dense_depth_path, moge_aligned_depth)

if __name__ == "__main__":
    # prepare args
    args = parse_args()
    
    
    # pickle_path = "/mnt/dongchengrui/wxl/data/nuscenes/vad_nuscenes_infos_temporal_train.pkl"
    pickle_path = "/mnt/dongchengrui/wxl/data/nuscenes/vad_nuscenes_infos_temporal_val.pkl"
    logger.info(f"loadding {pickle_path}")
    with open(pickle_path, 'rb') as f:
        infos = pickle.load(f)
        
    sparse_depth_dir = "/mnt/dongchengrui/wxl/data/nuscenes/sparse_depth/"
    dense_depth_dir = "/mnt/dongchengrui/wxl/data/nuscenes/dense_depth/"
    logger.info(f"save sparse depth into {sparse_depth_dir}")
    logger.info(f"save sparse depth into {dense_depth_dir}")
    os.makedirs(sparse_depth_dir, exist_ok=True)
    os.makedirs(dense_depth_dir, exist_ok=True)
    args.sparse_depth_dir = sparse_depth_dir
    args.dense_depth_dir = dense_depth_dir

    # prepare model
    logger.info("Loading MoGe model...")
    device = torch.device(args.device)
    # Load the model from huggingface hub (or load from local).
    model = MoGeModel.from_pretrained("Ruicheng/moge-2-vitl-normal").to(device)
    
    # prepare parallel
    if args.rank_id is not None and args.world_size is not None:
        step = args.world_size
        begin = args.rank_id
    else:
        step = 1
        begin = 0
    
    if not args.debug: 
        for idx in tqdm(range(begin, len(infos["infos"]), step), desc="[Processing infos]: "):
            info = infos["infos"][idx]
            process_one_info(args, info, model, device)
    else:
        for info in tqdm(infos["infos"]):
            lidar_path = info["lidar_path"].replace("./data/nuscenes/", "/mnt/dongchengrui/wxl/data/nuscenes/")
            ptc = np.fromfile(lidar_path, dtype=np.float32).reshape(-1, 5)[:, :3]
            for cam_type, cam_info in info["cams"].items():
                img_path = cam_info["data_path"].replace("./data/nuscenes/", "/mnt/dongchengrui/wxl/data/nuscenes/")
                image = cv2.imread(img_path)
                basename = os.path.basename(img_path)
                name_without_ext = os.path.splitext(basename)[0]
                # sparse depth
                sparse_depth = porject_points_to_depth(ptc.copy(), cam_info, downsample_factor=1)
                sparse_depth_path = os.path.join(sparse_depth_dir, f"{name_without_ext}.npy")
                np.save(sparse_depth_path, sparse_depth)
                #! temp check
                visualize_sparse_depth(sparse_depth, image, f"test_sparse_depth_{name_without_ext}.png")
                
                
                # dense depth
                # moge infer
                depth_map = sparse_depth
                moge_points, moge_depth, moge_mask, moge_intrinsics = get_moge_dense_depth(image, model, args.device)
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
                            f"error{img_path}: {scale} {shift}\n"
                        )
                    continue
                
                
                scale = scale.cpu().numpy()
                shift = shift.cpu().numpy()
                moge_aligned_depth = moge_depth * scale + shift
                # save dense depth
                dense_depth_path = os.path.join(dense_depth_dir, f"{name_without_ext}.npy")
                np.save(dense_depth_path, moge_aligned_depth)
                #! temp check
                visualize_dense_depth(moge_aligned_depth, image, f"test_dense_depth_{name_without_ext}.png")
                import IPython; IPython.embed()

        
        