# -*- coding: utf-8 -*-
"""
CAP —— 颜色衰减先验去雾算法（Color Attenuation Prior, Zhu et al. 2015）

核心思想：雾越浓，亮度 v 越高、饱和度 s 越低。用 (v − s) 作为雾密度代理估计景深，
再由透射率 t = 1 − ω·d/d_max 和大气散射模型复原无雾图像。
本文件自包含，可单独 import 使用：

    from cap import dehaze_cap
    result = dehaze_cap(img_rgb)   # img_rgb: uint8 RGB 图像
"""

import cv2
import numpy as np


def dehaze_cap(img_rgb, patch_size=15, omega=0.90, t0=0.1):
    """CAP 颜色衰减先验去雾主函数。输入 uint8 RGB，返回去雾后的 uint8 RGB。"""
    img_f = img_rgb.astype(np.float64) / 255.0
    # 雾密度代理：亮度-饱和度差。天空/远景浓雾区高、暗色植被区低，
    # 避免论文二次回归式在暗区域给出虚高景深导致全图变黑。
    hsv = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2HSV)
    v = hsv[:, :, 2].astype(np.float64) / 255.0
    s = hsv[:, :, 1].astype(np.float64) / 255.0
    depth = cv2.boxFilter(v - s, -1, (patch_size, patch_size))
    # 2%~95% 分位数归一化：只有雾最浓的区域压到最强去雾
    d_min, d_max = np.percentile(depth, (2, 95))
    rng = max(d_max - d_min, 1e-6)
    t = 1.0 - omega * np.clip((depth - d_min) / rng, 0, 1)
    t = np.clip(t, t0, 1.0)[..., np.newaxis]
    # 大气光：暗通道最亮 0.1% 像素均值（与 DCP 同法）
    dark = cv2.erode(img_f.min(axis=2), np.ones((patch_size, patch_size), np.float32))
    flat = dark.flatten()
    k = max(int(flat.size * 0.001), 1)
    idx = np.argpartition(flat, -k)[-k:]
    A = img_f.reshape(-1, 3)[idx].mean(axis=0)
    A = np.maximum(A, 0.1)
    J = (img_f - A * (1.0 - t)) / t
    return np.clip(J * 255, 0, 255).astype(np.uint8)


if __name__ == '__main__':
    import sys
    if len(sys.argv) >= 2:
        src = cv2.imread(sys.argv[1])
        if src is None:
            raise SystemExit(f"读图失败：{sys.argv[1]}")
        rgb = cv2.cvtColor(src, cv2.COLOR_BGR2RGB)
        out = dehaze_cap(rgb)
        dst = sys.argv[2] if len(sys.argv) >= 3 else 'cap_result.png'
        cv2.imwrite(dst, cv2.cvtColor(out, cv2.COLOR_RGB2BGR))
        print(f"已保存：{dst}")
    else:
        print("用法：python cap.py <雾图路径> [输出路径]")
