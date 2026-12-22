# -*- coding: utf-8 -*-
"""
DCP —— 暗通道先验去雾算法（Dark Channel Prior, He et al. 2009）

标准流程：暗通道 → 大气光估计 → 粗透射率 → 引导滤波优化 → 大气散射模型复原
本文件自包含，可单独 import 使用：

    from dcp import dehaze_dcp
    result = dehaze_dcp(img_rgb)   # img_rgb: uint8 RGB 图像
"""

import cv2
import numpy as np


def compute_dark_channel(img, patch_size=15):
    """计算暗通道图 Jdark(x) = min_{y∈Ω(x)} min_{c∈{r,g,b}} I^c(y)。"""
    if img.dtype == np.uint8:
        img = img.astype(np.float64) / 255.0
    min_channel = np.min(img, axis=2)                      # 三通道取最小
    kernel = np.ones((patch_size, patch_size), np.uint8)
    dark = cv2.erode(min_channel, kernel)                  # 最小值滤波（腐蚀）
    return dark


def estimate_atmospheric_light(img, dark, top_percent=0.001):
    """估算全局大气光 A：取暗通道最亮前 0.1% 像素，在原图对应位置取各通道最大值均值。"""
    if img.dtype == np.uint8:
        img_norm = img.astype(np.float64) / 255.0
    else:
        img_norm = img.copy()
    h, w = dark.shape
    num_top = max(int(h * w * top_percent), 1)
    flat_dark = dark.flatten()
    flat_img = img_norm.reshape(-1, 3)
    indices = np.argpartition(flat_dark, -num_top)[-num_top:]
    A = np.max(flat_img[indices], axis=0)
    A = np.clip(A, 0, 0.95)
    return A


def compute_coarse_transmission(img, A, patch_size=15, omega=0.95):
    """粗透射率 t(x) = 1 - ω · min_c min_{y∈Ω(x)} (I^c(y) / A^c)。"""
    if img.dtype == np.uint8:
        img_norm = img.astype(np.float64) / 255.0
    else:
        img_norm = img.copy()
    norm_img = img_norm / A.reshape(1, 1, 3)
    min_channel = np.min(norm_img, axis=2)
    kernel = np.ones((patch_size, patch_size), np.uint8)
    dark_norm = cv2.erode(min_channel, kernel)
    transmission = 1.0 - omega * dark_norm
    return transmission


def guided_filter(I, p, r=40, eps=1e-3):
    """引导滤波：以灰度图 I 为引导，平滑透射率 p 并保留边缘。"""
    I = I.astype(np.float64)
    p = p.astype(np.float64)
    mean_I = cv2.boxFilter(I, -1, (r, r))
    mean_p = cv2.boxFilter(p, -1, (r, r))
    mean_Ip = cv2.boxFilter(I * p, -1, (r, r))
    cov_Ip = mean_Ip - mean_I * mean_p
    mean_II = cv2.boxFilter(I * I, -1, (r, r))
    var_I = mean_II - mean_I * mean_I
    a = cov_Ip / (var_I + eps)
    b = mean_p - a * mean_I
    mean_a = cv2.boxFilter(a, -1, (r, r))
    mean_b = cv2.boxFilter(b, -1, (r, r))
    q = mean_a * I + mean_b
    return q


def recover_image(img, transmission, A, t0=0.1):
    """无雾图像复原 J(x) = (I(x) - A) / max(t(x), t0) + A。"""
    if img.dtype == np.uint8:
        img_norm = img.astype(np.float64) / 255.0
    else:
        img_norm = img.copy()
    t = np.clip(transmission, t0, 1.0)
    t = np.expand_dims(t, axis=2)
    A = A.reshape(1, 1, 3)
    J = (img_norm - A) / t + A
    J = np.clip(J, 0, 1)
    return (J * 255).astype(np.uint8)


def dehaze_dcp(img, patch_size=15, omega=0.95, t0=0.1,
               guide_r=40, guide_eps=1e-3, top_percent=0.001):
    """DCP 暗通道去雾主函数。输入 uint8 RGB，返回去雾后的 uint8 RGB。"""
    dark = compute_dark_channel(img, patch_size=patch_size)
    A = estimate_atmospheric_light(img, dark, top_percent=top_percent)
    print(f"[DCP] 估算大气光 A = {np.round(A * 255, 2)}")
    coarse_t = compute_coarse_transmission(img, A, patch_size=patch_size, omega=omega)
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float64) / 255.0
    refined_t = guided_filter(gray, coarse_t, r=guide_r, eps=guide_eps)
    result = recover_image(img, refined_t, A, t0=t0)
    return result


if __name__ == '__main__':
    import sys
    if len(sys.argv) >= 2:
        src = cv2.imread(sys.argv[1])
        if src is None:
            raise SystemExit(f"读图失败：{sys.argv[1]}")
        rgb = cv2.cvtColor(src, cv2.COLOR_BGR2RGB)
        out = dehaze_dcp(rgb)
        dst = sys.argv[2] if len(sys.argv) >= 3 else 'dcp_result.png'
        cv2.imwrite(dst, cv2.cvtColor(out, cv2.COLOR_RGB2BGR))
        print(f"已保存：{dst}")
    else:
        print("用法：python dcp.py <雾图路径> [输出路径]")
