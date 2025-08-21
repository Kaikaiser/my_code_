import numpy as np
from skimage import io, filters
from skimage.filters import threshold_otsu
import matplotlib.pyplot as plt
import os
from scipy import ndimage

def normalize_to_uint8_1(image):
    """归一化并转为 uint8"""
    norm = (image - image.min()) / (image.max() - image.min() + 1e-8)
    return (norm * 255).astype(np.uint8)

def extract_and_save_dsm_edge111(dsm_path, save_path=None, show=False):
    if not os.path.isfile(dsm_path):
        raise FileNotFoundError(f"文件不存在：{dsm_path}")

    # 读取DSM图像
    dsm = io.imread(dsm_path).astype(np.float32)

    # 归一化
    dsm_norm = (dsm - dsm.min()) / (dsm.max() - dsm.min() + 1e-8)

    # Sobel 提取边缘
    sobel_edge = filters.sobel(dsm_norm)

    # 增强对比度：反转颜色（边缘黑，背景白）
    edge_vis = 255 - normalize_to_uint8_1(sobel_edge)

    # 保存图像
    if save_path:
        io.imsave(save_path, edge_vis)
        print(f"已保存边缘图像到：{save_path}")

    # 显示图像
    if show:
        plt.imshow(edge_vis, cmap='gray')
        plt.title('Sobel Edge (White Background)')
        plt.axis('off')
        plt.show()

    return edge_vis

# # 示例用法
# if __name__ == "__main__":
#     dsm_file = "E:/dataset/ISPRS_rgb_dsm/Vaihingen/ISPRS_semantic_labeling_Vaihingen/dsm/dsm_09cm_matching_area1.tif"
#     save_file = "dsm_edge_area1_whitebg.png"
#     extract_and_save_dsm_edge(dsm_file, save_path=save_file, show=True)
#
#




def extract_and_save_dsm_edge_binary(dsm_path, save_path=None, show=False):
    if not os.path.isfile(dsm_path):
        raise FileNotFoundError(f"文件不存在：{dsm_path}")

    # 读取 DSM 图像
    dsm = io.imread(dsm_path).astype(np.float32)

    # 归一化到 [0, 1]
    dsm_norm = (dsm - np.min(dsm)) / (np.max(dsm) - np.min(dsm) + 1e-8)

    # Sobel 边缘提取
    sobel_edge = filters.sobel(dsm_norm)

    # 使用 Otsu 自动阈值进行二值化
    thresh = 0.00
    binary_edge = sobel_edge > thresh



    # 转为 uint8 图像（255 白边缘，0 黑背景）
    edge_vis = (binary_edge * 255).astype(np.uint8)

    # 保存图像
    if save_path:
        io.imsave(save_path, edge_vis)
        print(f"已保存边缘图像到：{save_path}")

    # 显示图像
    if show:
        plt.imshow(edge_vis, cmap='gray')
        plt.title('Sobel Binary Edge (White = Edge)')
        plt.axis('off')
        plt.show()

    return edge_vis


### Laplacian
def normalize_to_uint8(image):
    """归一化到 uint8 图像"""
    norm = (image - image.min()) / (image.max() - image.min() + 1e-8)
    return (norm * 255).astype(np.uint8)

def extract_log_edges_from_dsm(dsm_path, save_path=None, sigma=1.0, show=False):
    if not os.path.isfile(dsm_path):
        raise FileNotFoundError(f"文件不存在：{dsm_path}")

    # 读取 DSM 图像（32位 float）
    dsm = io.imread(dsm_path).astype(np.float32)

    # 归一化到 [0,1]
    dsm_norm = (dsm - dsm.min()) / (dsm.max() - dsm.min() + 1e-8)

    # Step 1: Gaussian 平滑
    dsm_smooth = filters.gaussian(dsm_norm, sigma=sigma)

    # Step 2: Laplacian（二阶导）
    log_edge = ndimage.laplace(dsm_smooth)

    # 归一化可视化图像（边缘白，背景黑）
    log_edge_uint8 = normalize_to_uint8(np.abs(log_edge))  # 取绝对值防止负边缘
    edge_vis = 255 - log_edge_uint8  # 反色：边缘白，背景黑

    # 保存图像
    if save_path:
        io.imsave(save_path, edge_vis)
        print(f"已保存 LoG 边缘图像至：{save_path}")

    # 显示图像
    if show:
        plt.imshow(edge_vis, cmap='gray')
        plt.title(f'LoG Edge (sigma={sigma})')
        plt.axis('off')
        plt.show()

    return edge_vis


## sobel二值化提取gt边界

def normalize_to_uint8_gt(image):
    """归一化到 [0, 255] 并转换为 uint8"""
    norm = (image - np.min(image)) / (np.max(image) - np.min(image) + 1e-8)
    return (norm * 255).astype(np.uint8)

def extract_and_save_gt_edge(
    dsm_path,
    save_path=None,
    show=False,
    binarize=False,
    normalize=True,
    invert=True,
    threshold=0.05
):
    """
    使用 Sobel 算子提取gt图像边缘
    参数：
        dsm_path: gt图像路径
        save_path: 边缘图保存路径（可选）
        show: 是否显示图像
        binarize: 是否进行二值化（用于监督）
        normalize: 是否对gt图像归一化处理
        invert: 是否将边缘反转（黑边白背景）
        threshold: 二值化的阈值
    返回：
        edge_map: uint8 边缘图像（值为 0~255 或 0/255）
    """
    if not os.path.isfile(dsm_path):
        raise FileNotFoundError(f"文件不存在：{dsm_path}")

    # 读取DSM图像
    dsm = io.imread(dsm_path).astype(np.float32)

    # 归一化（可选）
    if normalize:
        dsm = (dsm - dsm.min()) / (dsm.max() - dsm.min() + 1e-8)

    # Sobel 边缘提取
    sobel_edge = filters.sobel(dsm)

    if binarize:
        # 二值化
        edge_map = (sobel_edge > threshold).astype(np.uint8) * 255
    else:
        # 转换为 uint8
        edge_map = normalize_to_uint8_gt(sobel_edge)

    if invert:
        edge_map = 255 - edge_map

    # 保存图像

    if save_path:
        io.imsave(save_path, edge_map)
        print(f"已保存边缘图像至：{save_path}")

    # 显示图像
    if show:
        plt.imshow(edge_map, cmap='gray')
        plt.title('DSM Edge Map')
        plt.axis('off')
        plt.show()

    return edge_map

# 示例用法
if __name__ == "__main__":
    dsm_file = "E:/dataset/ISPRS_rgb_dsm/Vaihingen/ISPRS_semantic_labeling_Vaihingen/gts_for_participants/top_mosaic_09cm_area1.tif"
    save_file = "log_edge_area1(gts_for_participants).png"
    #extract_and_save_gt_edge(dsm_file, save_path=save_file, show=True)
    # extract_log_edges_from_dsm(
    #     dsm_path=dsm_file,
    #     save_path=save_file,
    #     sigma=0.1,  # 可尝试 0.5 / 1.0 / 1.5
    #     show=True
    # )

    edge = extract_and_save_gt_edge(
        dsm_path=dsm_file,
        save_path=save_file,
        show=True,
        binarize=True,  # 如果用于Loss监督建议设为True
        invert=False  # 如果边缘是白色、背景黑色，设为False
    )
