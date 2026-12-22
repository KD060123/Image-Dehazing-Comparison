# -*- coding: utf-8 -*-
"""
MSR —— 多尺度 Retinex 去雾增强算法（Multi-Scale Retinex）

核心公式：R(x) = Σ_k w_k · [log I(x) − log(I(x) * G_σk)]
三尺度高斯环绕函数（15/80/250 像素）等权 1/3：
  小尺度保留细节动态压缩，中尺度平衡，大尺度估计整体光照。
对数域作差估计相对反射率，再按百分位拉伸恢复动态范围，
最后经 CLAHE + 饱和度增强 + 伽马校正还原色彩。
本文件自包含，可单独 import 使用：

    from msr import dehaze_msr
    result = dehaze_msr(img_rgb)   # img_rgb: uint8 RGB 图像
"""

import cv2
import numpy as np


def dehaze_msr(img_rgb, sigmas=(15, 80, 250)):
    """MSR 多尺度 Retinex 去雾主函数。输入 uint8 RGB，返回去雾后的 uint8 RGB。"""
    img_f = img_rgb.astype(np.float64) / 255.0
    log_i = np.log(img_f + 1e-6)
    retinex = np.zeros_like(img_f)
    for sigma in sigmas:
        blur = cv2.GaussianBlur(img_f, (0, 0), sigma)
        retinex += (log_i - np.log(blur + 1e-6)) / len(sigmas)
    # 按 0.5%~99.5% 百分位拉伸，恢复动态范围
    result = np.zeros_like(retinex)
    for c in range(3):
        lo, hi = np.percentile(retinex[:, :, c], (0.5, 99.5))
        if hi > lo:
            result[:, :, c] = (retinex[:, :, c] - lo) / (hi - lo)
    result = np.clip(result * 255, 0, 255).astype(np.uint8)
    # MSR 对数域均值化会让色彩发灰、对比度不足，三步还原：
    # 1) V 通道 CLAHE 恢复局部对比度；2) 饱和度 2.4 倍还原色彩；3) 轻度伽马提升暗部
    hsv = cv2.cvtColor(result, cv2.COLOR_RGB2HSV)
    h_ch, s_ch, v_ch = cv2.split(hsv)
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
    v_ch = clahe.apply(v_ch)
    s_ch = np.clip(s_ch.astype(np.float32) * 2.4, 0, 255).astype(np.uint8)
    result = cv2.cvtColor(cv2.merge((h_ch, s_ch, v_ch)), cv2.COLOR_HSV2RGB)
    # 伽马 0.85：轻微提亮中暗调，让近景阴影区域层次可见
    inv_g = 1.0 / 0.85
    table = np.array([((i / 255.0) ** inv_g) * 255
                      for i in np.arange(256)]).astype("uint8")
    return cv2.LUT(result, table)


if __name__ == '__main__':
    import sys
    if len(sys.argv) >= 2:
        src = cv2.imread(sys.argv[1])
        if src is None:
            raise SystemExit(f"读图失败：{sys.argv[1]}")
        rgb = cv2.cvtColor(src, cv2.COLOR_BGR2RGB)
        out = dehaze_msr(rgb)
        dst = sys.argv[2] if len(sys.argv) >= 3 else 'msr_result.png'
        cv2.imwrite(dst, cv2.cvtColor(out, cv2.COLOR_RGB2BGR))
        print(f"已保存：{dst}")
    else:
        print("用法：python msr.py <雾图路径> [输出路径]")
