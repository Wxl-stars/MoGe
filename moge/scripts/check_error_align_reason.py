from tqdm import tqdm
from pathlib import Path
import sys
if (_package_root := str(Path(__file__).absolute().parents[2])) not in sys.path:
    sys.path.insert(0, _package_root)
    
error_file_path = "/data/projs/MoGe/error_dense_depth_final.txt"
with open(error_file_path, "r") as f:
    lines = f.readlines()
print(f"error_file_path: {error_file_path}")

images_4_error = set()
images_error = set()
for line in lines:
    img_path, value_part = line.split(": ", 1)
    img_path = img_path.replace("error", "")
    if "images_4" in img_path:
        images_4_error.add(img_path)
    else:
        images_error.add(img_path)
        
print(f"Total error images: {len(images_error) + len(images_4_error)}")
print(f"Total error images (images_4): {len(images_4_error)}")
print(f"Total error images (others): {len(images_error)}")

res_dict = {
    "0": 0,
    "1": 0,
    "2": 0,
    "3": 0,
    "4": 0
}
for img_path in images_4_error:
    cam_id = img_path.split("_")[-1][0]
    res_dict[cam_id] += 1
for k, v in res_dict.items():
    print(f"images_4_error: error cam {k} -> {v}")
    
res_dict = {
    "0": 0,
    "1": 0,
    "2": 0,
    "3": 0,
    "4": 0
}
for img_path in images_error:
    cam_id = img_path.split("_")[-1][0]
    res_dict[cam_id] += 1
for k, v in res_dict.items():
    print(f"images_error: error cam {k} -> {v}")