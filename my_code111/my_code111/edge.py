import os
import numpy as np
from skimage import io
from PIL import Image
from scipy.ndimage import distance_transform_edt

# === 配置 ===
NUM_CLASSES = 7
RADIUS = 2  # 控制边界宽度，可调整
INPUT_LABEL_DIR = 'E:/dataset/ISPRS_rgb_dsm/Vaihingen/ISPRS_semantic_labeling_Vaihingen/gts_for_participants/'
SAVE_EDGE_DIR = './gt_edges/'

# ISPRS palette
palette = {
    0: (255, 255, 255),  # Impervious surfaces (white)
    1: (0, 0, 255),      # Buildings (blue)
    2: (0, 255, 255),    # Low vegetation (cyan)
    3: (0, 255, 0),      # Trees (green)
    4: (255, 255, 0),    # Cars (yellow)
    5: (255, 0, 0),      # Clutter (red)
    6: (0, 0, 0)         # Undefined (black)
}
invert_palette = {v: k for k, v in palette.items()}


# === 工具函数 ===
def convert_from_color(arr_3d, palette=invert_palette):
    """将 RGB 标签图转为 2D 类别图"""
    arr_2d = np.zeros((arr_3d.shape[0], arr_3d.shape[1]), dtype=np.uint8)
    for rgb, class_id in palette.items():
        match = np.all(arr_3d == np.array(rgb).reshape(1, 1, 3), axis=2)
        arr_2d[match] = class_id
    return arr_2d

def mask_to_onehot(mask, num_classes):
    """(H,W) → (K,H,W) 的 one-hot 编码"""
    return np.array([mask == i for i in range(num_classes)]).astype(np.uint8)

def onehot_to_binary_edges(mask, radius, num_classes):
    """(K,H,W) 的 one-hot → 二值边界图 (1,H,W)"""
    if radius < 0:
        return mask
    mask_pad = np.pad(mask, ((0, 0), (1, 1), (1, 1)), mode='constant', constant_values=0)
    edgemap = np.zeros(mask.shape[1:])
    for i in range(num_classes):
        dist = distance_transform_edt(mask_pad[i]) + distance_transform_edt(1.0 - mask_pad[i])
        dist = dist[1:-1, 1:-1]
        dist[dist > radius] = 0
        edgemap += dist
    edgemap = (edgemap > 0).astype(np.uint8) * 255
    return edgemap


# === 主函数 ===
def generate_gt_edge_map():
    if not os.path.exists(SAVE_EDGE_DIR):
        os.makedirs(SAVE_EDGE_DIR)

    for filename in os.listdir(INPUT_LABEL_DIR):
        if not filename.endswith('.tif'):
            continue

        label_path = os.path.join(INPUT_LABEL_DIR, filename)
        label_rgb = io.imread(label_path)
        label_2d = convert_from_color(label_rgb)
        label_onehot = mask_to_onehot(label_2d, NUM_CLASSES)
        edge_map = onehot_to_binary_edges(label_onehot, RADIUS, NUM_CLASSES)

        save_path = os.path.join(SAVE_EDGE_DIR, filename.replace('.tif', '_edge.png'))
        Image.fromarray(edge_map).save(save_path)
        print(f"Saved edge map: {save_path}")


# === 执行 ===
if __name__ == '__main__':
    generate_gt_edge_map()
