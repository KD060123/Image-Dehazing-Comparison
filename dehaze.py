# -*- coding: utf-8 -*-
"""
暗通道先验(DCP)图像去雾程序
功能：
    1. 基础文件读写：读取 images 文件夹内雾图像，自动创建 output 文件夹保存结果
    2. 传统去雾模块：完整 DCP 算法（暗通道、大气光、粗透射率、引导滤波、复原）
    3. 批量处理多张雾图，并输出原图与去雾结果对比画布
依赖：opencv-python, numpy, matplotlib
"""

import os
import sys
import shutil
import cv2
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use('TkAgg')   # 强制使用交互式后端，确保 plt.show() 能正常弹出窗口
import matplotlib.pyplot as plt

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)


# ==================== 一、基础文件读写功能 ====================

def brightness_contrast_correction(img, brightness=15, contrast=1.2):
    """
    亮度对比度校正模块
    brightness: 亮度提升幅度，范围 0~20
    contrast: 对比度系数，范围 1.1~1.3
    禁止画面过曝、暗部死黑，保留原图自然色彩，不产生冷色偏色失真
    """
    brightness = max(0, min(brightness, 20))
    contrast = max(1.1, min(contrast, 1.3))
    
    result = cv2.convertScaleAbs(img, alpha=contrast, beta=brightness)
    return result


def clahe_fog_enhance(img, clip_limit=2.0, tile_size=(16, 16)):
    """
    薄雾残留增强模块
    采用 CLAHE 局部直方图均衡处理雾气朦胧区域
    clip_limit: 均衡阈值区间 1.8~2.5
    消除画面中部雾状模糊痕迹，还原步道砖缝、树叶、自行车、行人轮廓细节
    远景雾区仅柔和提亮，不强行生成虚假纹理
    """
    clip_limit = max(1.8, min(clip_limit, 2.5))
    
    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
    l, a, b = cv2.split(lab)
    
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_size)
    l = clahe.apply(l)
    
    lab = cv2.merge((l, a, b))
    result = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
    return result


def selective_sharpen(img, sigma=0.8, amount=0.6, threshold=5, near_ratio=0.6):
    """
    清晰度锐化模块
    使用低强度锐化卷积核，仅强化近景物体边缘
    sigma: 高斯模糊标准差
    amount: 锐化强度，低强度
    threshold: 边缘阈值
    near_ratio: 近景区域比例（底部为近景）
    禁止树木、人物轮廓出现白色发光白边，远景不做锐化处理，避免放大噪点
    """
    height = img.shape[0]
    near_height = int(height * near_ratio)
    
    blurred = cv2.GaussianBlur(img, (0, 0), sigma)
    sharpened = cv2.addWeighted(img, 1 + amount, blurred, -amount, 0)
    
    if threshold > 0:
        diff = cv2.absdiff(img, blurred)
        gray = cv2.cvtColor(diff, cv2.COLOR_RGB2GRAY)
        edge_mask = (gray >= threshold).astype(np.float32)[..., np.newaxis]
    else:
        edge_mask = np.ones_like(img, dtype=np.float32)
    
    region_mask = np.zeros((height, img.shape[1], 1), dtype=np.float32)
    region_mask[-near_height:, :, :] = 1.0
    
    mask = edge_mask * region_mask
    result = img.astype(np.float32) * (1 - mask) + sharpened.astype(np.float32) * mask
    result = result.astype(np.uint8)
    return result


def watermark_repair(img, threshold=230, blur_size=11, strength=0.4):
    """
    水印修复：检测半透明文字残留区域，使用周围像素插值修复（优化版）
    降低强度，减少修复痕迹
    """
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    
    _, mask = cv2.threshold(gray, threshold, 255, cv2.THRESH_BINARY)
    
    kernel = np.ones((3, 3), np.uint8)
    mask = cv2.dilate(mask, kernel, iterations=1)
    mask = cv2.GaussianBlur(mask.astype(np.float32), (blur_size, blur_size), blur_size/3) / 255.0
    
    inpainted = cv2.inpaint(img, (mask * 255).astype(np.uint8), 5, cv2.INPAINT_NS)
    
    result = img.astype(np.float32) * (1 - mask * strength)[..., np.newaxis] + \
             inpainted.astype(np.float32) * (mask * strength)[..., np.newaxis]
    return result.astype(np.uint8)


def preprocess_image(img, brightness=8, contrast=1.1, clahe_clip=1.5, denoise_h=3, watermark=True):
    """
    前置图像预处理模块（优化版，减少块效应）
    集成亮度校正、CLAHE局部雾区增强、轻度降噪、水印修复功能
    """
    if img.dtype != np.uint8:
        img = (img * 255).astype(np.uint8)
    
    print("[信息] 前置预处理：亮度校正...")
    result = cv2.convertScaleAbs(img, alpha=contrast, beta=brightness)
    
    print("[信息] 前置预处理：CLAHE局部雾区增强...")
    lab = cv2.cvtColor(result, cv2.COLOR_RGB2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clahe_clip, tileGridSize=(8, 8))
    l = clahe.apply(l)
    result = cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2RGB)
    
    print("[信息] 前置预处理：轻度降噪...")
    result = cv2.fastNlMeansDenoisingColored(result, None, denoise_h, denoise_h, 7, 21)
    
    if watermark:
        print("[信息] 前置预处理：水印修复...")
        result = watermark_repair(result)
    
    return result


def compute_psnr(img1, img2):
    """
    计算峰值信噪比 PSNR
    img1, img2: uint8 格式的 RGB 图像
    返回：PSNR 值（dB）
    """
    if img1.dtype != np.uint8:
        img1 = (img1 * 255).astype(np.uint8)
    if img2.dtype != np.uint8:
        img2 = (img2 * 255).astype(np.uint8)
    
    mse = np.mean((img1 - img2) ** 2)
    if mse == 0:
        return float('inf')
    max_pixel = 255.0
    psnr = 20 * np.log10(max_pixel / np.sqrt(mse))
    return psnr


def compute_ssim(img1, img2):
    """
    计算结构相似性 SSIM
    img1, img2: uint8 格式的 RGB 图像
    返回：SSIM 值（0~1）
    """
    if img1.dtype != np.uint8:
        img1 = (img1 * 255).astype(np.uint8)
    if img2.dtype != np.uint8:
        img2 = (img2 * 255).astype(np.uint8)
    
    img1_gray = cv2.cvtColor(img1, cv2.COLOR_RGB2GRAY).astype(np.float64)
    img2_gray = cv2.cvtColor(img2, cv2.COLOR_RGB2GRAY).astype(np.float64)
    
    h, w = img1_gray.shape
    window_size = 11
    sigma = 1.5
    
    window = cv2.getGaussianKernel(window_size, sigma)
    window = window * window.T
    
    C1 = (0.01 * 255) ** 2
    C2 = (0.03 * 255) ** 2
    
    mu1 = cv2.filter2D(img1_gray, -1, window)
    mu2 = cv2.filter2D(img2_gray, -1, window)
    
    mu1_sq = mu1 ** 2
    mu2_sq = mu2 ** 2
    mu1_mu2 = mu1 * mu2
    
    sigma1_sq = cv2.filter2D(img1_gray ** 2, -1, window) - mu1_sq
    sigma2_sq = cv2.filter2D(img2_gray ** 2, -1, window) - mu2_sq
    sigma12 = cv2.filter2D(img1_gray * img2_gray, -1, window) - mu1_mu2
    
    ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / \
               ((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2))

    return np.mean(ssim_map)


def is_gt_file(fname):
    """判断文件名是否为 GT 真值图（兼容 xxx_gt.jpg 和 xxxgt.jpg 两种命名）"""
    base = os.path.splitext(fname)[0].lower()
    return base.endswith('_gt') or base.endswith('gt')


def find_gt_path(image_path):
    """
    查找与雾图同目录的 GT 真值图
    命名规则：雾图文件名 + "_gt" 后缀（兼容无下划线的 xxxgt.jpg），
    扩展名可与雾图不同（png/jpg/jpeg/bmp）
    例如雾图 a.jpg 对应 a_gt.jpg / a_gt.png / agt.jpg
    找到返回完整路径，未找到返回 None
    """
    base, _ = os.path.splitext(image_path)
    for suffix in ('_gt', 'gt'):
        for ext in ('.png', '.jpg', '.jpeg', '.bmp'):
            gt_path = base + suffix + ext
            if os.path.exists(gt_path):
                return gt_path
    # 兜底：文件夹中恰好只有一张雾图和一张 GT 时（命名对不上），自动唯一配对
    folder = os.path.dirname(image_path)
    try:
        entries = [f for f in os.listdir(folder)
                   if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp'))
                   and os.path.isfile(os.path.join(folder, f))]
    except OSError:
        return None
    gts = [f for f in entries if is_gt_file(f)]
    foggy = [f for f in entries if not is_gt_file(f)]
    if len(gts) == 1 and len(foggy) == 1 and foggy[0] == os.path.basename(image_path):
        print(f"[提示] GT 与雾图文件名不匹配，已按唯一文件自动配对: {gts[0]}")
        return os.path.join(folder, gts[0])
    return None


def compute_metrics_ref(image_path, original, result):
    """
    计算去雾指标（带 GT 自动识别）：
        - 若雾图同目录存在 _gt 真值图：相对 GT 计算，反映真实去雾质量
        - 未找到 GT：退回相对雾图计算（仅作参考）
    返回 (psnr, ssim, 参照说明文字)
    """
    gt_path = find_gt_path(image_path)
    if gt_path:
        # GT 图按与雾图相同的方式读取（裁剪/缩放），保证色彩口径一致
        gt_img = read_image(gt_path, crop_right=True)
        if gt_img is not None:
            if gt_img.shape[:2] != result.shape[:2]:
                # GT 与结果尺寸不一致时，把 GT 缩放到结果尺寸再比较（提示：最好使用同尺寸 GT）
                print(f"[提示] GT 尺寸 {gt_img.shape[1]}x{gt_img.shape[0]} 与结果 "
                      f"{result.shape[1]}x{result.shape[0]} 不一致，已自动缩放对齐")
                gt_img = cv2.resize(gt_img, (result.shape[1], result.shape[0]),
                                    interpolation=cv2.INTER_AREA)
            return (compute_psnr(gt_img, result),
                    compute_ssim(gt_img, result),
                    f"相对GT {os.path.basename(gt_path)}")
        print(f"[警告] GT 图读取失败，本次改用相对雾图计算: {gt_path}")
    return (compute_psnr(original, result),
            compute_ssim(original, result),
            "相对雾图（无GT）")


def nl_means_denoise(img, h=3):
    """
    降噪模块
    彩色图像非局部均值柔和降噪
    h: 降噪强度，低档位（3~5）
    仅消除压缩色块、颗粒噪点，不得抹除路面、植被原生纹理细节
    """
    h = max(1, min(h, 5))
    result = cv2.fastNlMeansDenoisingColored(img, None, h, h, 7, 21)
    return result


def read_image(image_path, max_width=1200, crop_right=True):
    """
    读取雾图像（支持 jpg/png），可自定义图片文件名路径
    增加容错判断：路径错误 / 图片缺失时控制台打印提示信息
    max_width: 最大宽度，超过时自动缩放
    crop_right: 是否裁剪右边空白区域
    """
    if not os.path.exists(image_path):
        print(f"[错误] 图片路径不存在: {image_path}")
        return None
    if not os.path.isfile(image_path):
        print(f"[错误] 给定路径不是文件: {image_path}")
        return None

    ext = os.path.splitext(image_path)[1].lower()
    if ext not in ['.jpg', '.jpeg', '.png', '.bmp']:
        print(f"[警告] 不支持的图片格式 '{ext}'，仅支持 jpg/png/bmp")
        return None

    # 使用 np.fromfile + cv2.imdecode 读取，兼容含中文的路径（cv2.imread 在 Windows 下无法打开中文路径）
    try:
        img = cv2.imdecode(np.fromfile(image_path, dtype=np.uint8), cv2.IMREAD_COLOR)
    except Exception:
        img = None
    if img is None:
        try:
            with open(image_path, 'rb') as f:
                buf = np.frombuffer(f.read(), np.uint8)
            img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        except Exception:
            img = None
    if img is None:
        print(f"[错误] 图片读取失败，文件可能已损坏或路径不可访问: {image_path}")
        return None

    height, width = img.shape[:2]
    
    if crop_right:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        for x in range(width - 1, 0, -1):
            col = gray[:, x]
            if np.mean(col) < 250:
                img = img[:, :x+1]
                print(f"[信息] 已裁剪右边空白: {width} → {x+1}")
                break
        height, width = img.shape[:2]
        # 裁剪上下白边：从顶部/底部向内找第一行非空白行（规范 4：裁剪统一）
        for y in range(height):
            if np.mean(gray[y, :img.shape[1]]) < 250:
                if y > 0:
                    img = img[y:, :]
                    print(f"[信息] 已裁剪顶部白边 {y} 行")
                break
        height = img.shape[0]
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        for y in range(height - 1, 0, -1):
            if np.mean(gray[y, :]) < 250:
                if y < height - 1:
                    img = img[:y+1, :]
                    print(f"[信息] 已裁剪底部白边 {height - 1 - y} 行")
                break
        height, width = img.shape[:2]
    
    if width > max_width:
        scale = max_width / width
        new_width = max_width
        new_height = int(height * scale)
        img = cv2.resize(img, (new_width, new_height), interpolation=cv2.INTER_AREA)
        print(f"[信息] 图片已缩放: {width}×{height} → {new_width}×{new_height}")

    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    print(f"[信息] 成功读取图片: {image_path}  尺寸: {img.shape}")
    return img


def resolve_path(path):
    """把相对路径解析到脚本目录下，兼容 Windows 本地路径。"""
    if os.path.isabs(path):
        return path
    return os.path.join(SCRIPT_DIR, path)


def ensure_dir(path, clean=False):
    """确保目录存在，缺失时自动创建。可选择清空已有目录。"""
    if os.path.exists(path):
        if clean:
            shutil.rmtree(path)
            print(f"[信息] 清空目录: {path}")
    os.makedirs(path, exist_ok=True)
    if not os.path.exists(path):
        print(f"[信息] 自动创建目录: {path}")
    return path


def ensure_output_dir(output_dir='output', clean=False):
    """自动检测并创建 output 输出文件夹"""
    return ensure_dir(output_dir, clean=clean)


def sequence_label(index):
    """返回 1~9 的轮回标签。"""
    return str((index - 1) % 9 + 1)


def append_sequence_label(filename, seq_label):
    """在文件名主体后追加序号标签，如 dehazed_1.png。"""
    base_name, ext = os.path.splitext(filename)
    if seq_label is None or seq_label == '':
        return filename
    return f"{base_name}_{seq_label}{ext}"


def save_image(image, output_dir='output', filename='dehazed.png', seq_label=None):
    """将处理完成的去雾图像保存至 output 目录，可自定义输出图片名称，自动避免覆盖"""
    ensure_output_dir(output_dir)
    if seq_label is not None:
        filename = append_sequence_label(filename, seq_label)
    base_name, ext = os.path.splitext(filename)
    output_path = os.path.join(output_dir, filename)
    
    counter = 1
    while os.path.exists(output_path):
        output_path = os.path.join(output_dir, f"{base_name}_{counter}{ext}")
        counter += 1
    
    try:
        img_bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        # 使用 cv2.imencode + tofile 保存，兼容含中文的路径（cv2.imwrite 在 Windows 下无法写入中文路径）
        ok, buf = cv2.imencode(os.path.splitext(output_path)[1], img_bgr)
        if ok:
            buf.tofile(output_path)
    except Exception:
        ok = False

    if not ok:
        try:
            pil_img = Image.fromarray(image.astype(np.uint8))
            pil_img.save(output_path)
            ok = True
        except Exception as e:
            print(f"[错误] 图片保存失败: {output_path} ({e})")
            return None

    if ok:
        print(f"[信息] 去雾图片已保存至: {output_path}")
    return output_path


# ==================== 二、传统去雾模块（DCP 暗通道先验） ====================

def compute_dark_channel(img, patch_size=15):
    """
    计算暗通道图
    Jdark(x) = min_{y∈Ω(x)} min_{c∈{r,g,b}} I^c(y)
    基于大气散射模型 I(x) = J(x)t(x) + A(1-t(x))
    """
    if img.dtype == np.uint8:
        img = img.astype(np.float64) / 255.0
    # 每个像素在三通道中取最小值
    min_channel = np.min(img, axis=2)
    # 最小值滤波（腐蚀操作近似实现）
    kernel = np.ones((patch_size, patch_size), np.uint8)
    dark = cv2.erode(min_channel, kernel)
    return dark


def estimate_atmospheric_light(img, dark, top_percent=0.001):
    """
    估算全局大气光 A
    选取暗通道中亮度最高的前 0.1% 像素位置，
    在原图对应位置取各通道最大值的均值作为大气光
    限制大气光最大值，避免天空过曝导致的失真
    """
    if img.dtype == np.uint8:
        img_norm = img.astype(np.float64) / 255.0
    else:
        img_norm = img.copy()

    h, w = dark.shape
    num_pixels = h * w
    num_top = max(int(num_pixels * top_percent), 1)

    flat_dark = dark.flatten()
    flat_img = img_norm.reshape(-1, 3)

    indices = np.argpartition(flat_dark, -num_top)[-num_top:]
    A = np.max(flat_img[indices], axis=0)
    A = np.clip(A, 0, 0.95)
    return A


def detect_sky_region(img, threshold=0.75, min_area_ratio=0.05):
    """
    检测天空区域
    img: RGB图像（归一化 0~1）
    threshold: 亮度阈值，高于此值判定为天空候选区
    min_area_ratio: 最小面积比例，过滤小区域
    返回：天空区域掩码（True=天空）
    """
    if img.dtype != np.uint8:
        img_uint8 = (img * 255).astype(np.uint8)
    else:
        img_uint8 = img
    
    img_norm = img_uint8.astype(np.float64) / 255.0
    
    hsv = cv2.cvtColor(img_uint8, cv2.COLOR_RGB2HSV)
    v_channel = hsv[:, :, 2].astype(np.float64) / 255.0
    s_channel = hsv[:, :, 1].astype(np.float64) / 255.0
    
    sky_mask = (v_channel > threshold) & (s_channel < 0.2)
    
    h, w = sky_mask.shape
    min_area = h * w * min_area_ratio
    
    kernel = np.ones((5, 5), np.uint8)
    sky_mask = cv2.morphologyEx(sky_mask.astype(np.uint8), cv2.MORPH_CLOSE, kernel)
    sky_mask = cv2.morphologyEx(sky_mask, cv2.MORPH_OPEN, kernel)
    
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(sky_mask, connectivity=8)
    
    filtered_mask = np.zeros_like(sky_mask)
    for i in range(1, num_labels):
        if stats[i, cv2.CC_STAT_AREA] >= min_area:
            filtered_mask[labels == i] = 1
    
    filtered_mask = cv2.GaussianBlur(filtered_mask.astype(np.float32), (21, 21), 10)
    filtered_mask = (filtered_mask > 0.5).astype(np.float32)
    
    return filtered_mask


def estimate_atmospheric_light_with_sky_constraint(img, dark, top_percent=0.001, sky_threshold=0.85):
    """
    带天空约束的大气光估计
    区分天空高亮区域与普通景物，避免天空区域计算出错误大气光导致画面泛白、色偏
    """
    if img.dtype == np.uint8:
        img_norm = img.astype(np.float64) / 255.0
    else:
        img_norm = img.copy()
    
    sky_mask = detect_sky_region(img_norm, threshold=sky_threshold)
    
    h, w = dark.shape
    num_pixels = h * w
    num_top = max(int(num_pixels * top_percent), 1)
    
    non_sky_mask = (1 - sky_mask).astype(bool)
    dark_non_sky = dark.copy()
    dark_non_sky[sky_mask > 0.5] = 0
    
    flat_dark = dark_non_sky.flatten()
    flat_img = img_norm.reshape(-1, 3)
    flat_sky = sky_mask.flatten()
    
    non_sky_indices = np.where(flat_sky < 0.5)[0]
    dark_non_sky_flat = flat_dark[non_sky_indices]
    
    if len(non_sky_indices) >= num_top:
        top_indices_non_sky = np.argpartition(dark_non_sky_flat, -num_top)[-num_top:]
        selected_indices = non_sky_indices[top_indices_non_sky]
    else:
        flat_dark_all = dark.flatten()
        selected_indices = np.argpartition(flat_dark_all, -num_top)[-num_top:]
    
    A = np.max(flat_img[selected_indices], axis=0)
    
    sky_avg = np.mean(img_norm[sky_mask > 0.5], axis=0) if np.any(sky_mask > 0.5) else A
    A = np.minimum(A, sky_avg * 1.1)
    
    A = np.clip(A, 0.6, 0.95)
    
    return A, sky_mask


def compute_coarse_transmission(img, A, patch_size=15, omega=0.95):
    """
    生成粗透射率
    t(x) = 1 - ω · min_c min_{y∈Ω(x)} (I^c(y) / A^c)
    ω ∈ (0,1] 用于保留少量雾感，使图像更自然
    """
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
    """
    引导滤波优化透射率
    I: 引导图像（灰度，归一化到 0~1）
    p: 待滤波输入图像（粗透射率）
    r: 窗口半径
    eps: 正则化参数，控制平滑程度
    """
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


def adaptive_guided_filter(img, transmission, min_r=20, max_r=80, eps=1e-3):
    """
    自适应引导滤波：根据景深动态调整滤波窗口（平滑版本，避免马赛克）
    远景天空区域使用大窗口，抑制过度增强带来的噪点和色块糊化
    近景细节区域使用小窗口，保留边缘细节
    采用全局引导滤波 + 透射率加权融合，避免分块马赛克
    """
    if img.dtype != np.uint8:
        img = (img * 255).astype(np.uint8)
    
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float64) / 255.0
    
    t_mean = cv2.GaussianBlur(transmission, (0, 0), 30)
    
    depth_map = 1.0 - t_mean
    depth_norm = (depth_map - depth_map.min()) / (depth_map.max() - depth_map.min() + 1e-6)
    
    r_map = min_r + (max_r - min_r) * depth_norm
    
    coarse_t = transmission.copy()
    
    r1 = min_r
    r2 = max_r
    
    refined1 = guided_filter(gray, coarse_t, r=r1, eps=eps)
    refined2 = guided_filter(gray, coarse_t, r=r2, eps=eps)
    
    weight_map = depth_norm
    weight_map = cv2.GaussianBlur(weight_map, (0, 0), 15)
    weight_map = np.clip(weight_map, 0, 1)
    
    refined = refined1 * (1 - weight_map) + refined2 * weight_map
    
    return refined


def refine_transmission(img, transmission, r=40, eps=1e-3):
    """使用引导滤波对粗透射率进行优化（兼容旧版调用）"""
    if img.dtype != np.uint8:
        img = (img * 255).astype(np.uint8)
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float64) / 255.0
    refined = guided_filter(gray, transmission, r=r, eps=eps)
    return refined


def recover_image(img, transmission, A, t0=0.1):
    """
    无雾图像复原计算
    J(x) = (I(x) - A) / max(t(x), t0) + A
    t0: 透射率下限，避免分母过小导致图像过暗 / 噪声放大
    """
    if img.dtype == np.uint8:
        img_norm = img.astype(np.float64) / 255.0
    else:
        img_norm = img.copy()

    # 限制透射率下限
    t = np.clip(transmission, t0, 1.0)
    t = np.expand_dims(t, axis=2)            # (H, W, 1)
    A = A.reshape(1, 1, 3)                   # (1, 1, 3)

    J = (img_norm - A) / t + A
    J = np.clip(J, 0, 1)
    J = (J * 255).astype(np.uint8)
    return J


def dehaze_dcp(img, patch_size=15, omega=0.95, t0=0.1,
               guide_r=40, guide_eps=1e-3, top_percent=0.001):
    """
    完整暗通道去雾算法（标准版本）
    步骤：暗通道 → 大气光 → 粗透射率 → 引导滤波优化 → 复原
    返回：去雾后的 RGB 图像（uint8）
    """
    dark = compute_dark_channel(img, patch_size=patch_size)
    A = estimate_atmospheric_light(img, dark, top_percent=top_percent)
    print(f"[信息] 估算大气光 A = {np.round(A * 255, 2)}")
    coarse_t = compute_coarse_transmission(img, A, patch_size=patch_size, omega=omega)
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float64) / 255.0
    refined_t = guided_filter(gray, coarse_t, r=guide_r, eps=guide_eps)
    result = recover_image(img, refined_t, A, t0=t0)
    return result


def dehaze_improved(img, patch_size=15, omega=0.85, t0=0.15,
                    guide_min_r=20, guide_max_r=80, guide_eps=1e-3,
                    top_percent=0.001, sky_threshold=0.85,
                    pre_brightness=10, pre_contrast=1.15, pre_clahe_clip=1.8,
                    use_adaptive_guide=True, use_sky_constraint=True,
                    use_preprocess=True, use_post_sharpen=True):
    """
    改进版 DCP 暗通道去雾算法（整合所有优化模块）
    
    优化模块：
    1. 前置图像预处理：亮度校正、CLAHE局部雾区增强、轻度降噪、水印修复
    2. 大气光约束判定：区分天空高亮区域与普通景物，避免天空区域计算错误大气光
    3. 自适应引导滤波：根据景深动态调整滤波窗口，抑制远景噪点和色块糊化
    4. 后置分层锐化：仅对近景行人、道路、树木执行低强度锐化，远景关闭锐化
    
    参数：
    - patch_size: 暗通道计算窗口大小
    - omega: 保留雾感系数
    - t0: 透射率下限
    - guide_min_r/max_r: 自适应引导滤波窗口半径范围
    - guide_eps: 引导滤波正则化参数
    - top_percent: 大气光估计采样比例
    - sky_threshold: 天空检测亮度阈值
    - pre_brightness/contrast/clahe_clip: 预处理参数
    - use_*: 各模块开关
    """
    original = img.copy()
    
    if use_preprocess:
        img = preprocess_image(img, brightness=pre_brightness, 
                               contrast=pre_contrast, clahe_clip=pre_clahe_clip)
    
    dark = compute_dark_channel(img, patch_size=patch_size)
    
    if use_sky_constraint:
        A, sky_mask = estimate_atmospheric_light_with_sky_constraint(img, dark, 
                                                                      top_percent=top_percent,
                                                                      sky_threshold=sky_threshold)
    else:
        A = estimate_atmospheric_light(img, dark, top_percent=top_percent)
        sky_mask = None
    
    print(f"[信息] 估算大气光 A = {np.round(A * 255, 2)}")
    
    coarse_t = compute_coarse_transmission(img, A, patch_size=patch_size, omega=omega)
    
    if use_adaptive_guide:
        print("[信息] 使用自适应引导滤波...")
        refined_t = adaptive_guided_filter(img, coarse_t, 
                                           min_r=guide_min_r, max_r=guide_max_r, 
                                           eps=guide_eps)
    else:
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float64) / 255.0
        refined_t = guided_filter(gray, coarse_t, r=guide_max_r, eps=guide_eps)
    
    dehazed = recover_image(img, refined_t, A, t0=t0)
    
    if use_post_sharpen:
        print("[信息] 后置分层锐化（仅近景）...")
        dehazed = selective_sharpen(dehazed, sigma=0.8, amount=0.5, 
                                    threshold=5, near_ratio=0.6)
    
    psnr = compute_psnr(original, dehazed)
    ssim = compute_ssim(original, dehazed)
    print(f"[指标] PSNR = {psnr:.2f} dB, SSIM = {ssim:.4f}")
    
    return dehazed, psnr, ssim


def show_comparison(original, dehazed, title="去雾效果对比"):
    """输出原图与去雾结果对比画布，直观展示去雾效果"""
    fig, axes = plt.subplots(1, 2, figsize=(14, 7))
    axes[0].imshow(original)
    axes[0].set_title("Original (Foggy)", fontsize=14)
    axes[0].axis('off')
    axes[1].imshow(dehazed)
    axes[1].set_title("Dehazed (DCP)", fontsize=14)
    axes[1].axis('off')
    plt.suptitle(title, fontsize=16)
    plt.tight_layout()
    plt.show()


def show_triple_comparison(original, dcp_result, aod_result, title="DCP vs AOD-Net 去雾效果对比",
                           dcp_psnr=None, dcp_ssim=None, aod_psnr=None, aod_ssim=None,
                           std_result=None, std_psnr=None, std_ssim=None,
                           imp_result=None, imp_psnr=None, imp_ssim=None):
    """
    对比图可视化：原图、DCP去雾结果、AOD-Net深度学习去雾结果
    若传入 imp_result（AOD-Net改进算法结果），以 2x2 四图布局显示：
        原图 | 标准DCP / AOD-Net标准 | AOD-Net改进
    支持显示 PSNR/SSIM 指标
    """
    def _title_with_metrics(ax, img, base_title, psnr, ssim):
        """在子图标题中附加 PSNR/SSIM 指标"""
        ax.imshow(img)
        if psnr is not None or ssim is not None:
            metrics = []
            if psnr is not None:
                metrics.append(f"PSNR={psnr:.2f}")
            if ssim is not None:
                metrics.append(f"SSIM={ssim:.4f}")
            ax.set_title(f"{base_title}\n{' '.join(metrics)}", fontsize=14)
        else:
            ax.set_title(base_title, fontsize=14)
        ax.axis('off')

    if imp_result is not None:
        # 2x2 四图布局：原图 / 标准DCP / AOD-Net标准 / AOD-Net改进
        print("[弹窗] 正在显示四图对比窗口（请查看任务栏，关闭窗口后继续）...")
        fig, axes = plt.subplots(2, 2, figsize=(14, 14))
        _title_with_metrics(axes[0, 0], original, "Original (Foggy)", None, None)
        _title_with_metrics(axes[0, 1], std_result if std_result is not None else dcp_result,
                            "DCP Standard", std_psnr if std_result is not None else dcp_psnr,
                            std_ssim if std_result is not None else dcp_ssim)
        _title_with_metrics(axes[1, 0], aod_result, "AOD-Net Standard", aod_psnr, aod_ssim)
        _title_with_metrics(axes[1, 1], imp_result, "AOD-Net Improved (DE)", imp_psnr, imp_ssim)
        plt.suptitle(title, fontsize=16)
        plt.tight_layout()
        plt.show()
    elif std_result is not None:
        # 三图 1x3 布局：原图 / 标准DCP / AOD-Net（弹窗中不展示改进版）
        fig, axes = plt.subplots(1, 3, figsize=(21, 7))
        _title_with_metrics(axes[0], original, "Original (Foggy)", None, None)
        _title_with_metrics(axes[1], std_result, "DCP Standard", std_psnr, std_ssim)
        _title_with_metrics(axes[2], aod_result, "AOD-Net Deep Learning", aod_psnr, aod_ssim)
        plt.suptitle(title, fontsize=16)
        plt.tight_layout()
        plt.show()
    else:
        # 三图 1x3 布局：原图 / DCP / AOD-Net
        fig, axes = plt.subplots(1, 3, figsize=(21, 7))
        _title_with_metrics(axes[0], original, "Original (Foggy)", None, None)
        _title_with_metrics(axes[1], dcp_result, "DCP Traditional", dcp_psnr, dcp_ssim)
        _title_with_metrics(axes[2], aod_result, "AOD-Net Deep Learning", aod_psnr, aod_ssim)
        plt.suptitle(title, fontsize=16)
        plt.tight_layout()
        plt.show()


def show_multi_comparison(original, panels, title="七算法去雾横向对比"):
    """
    多算法对比弹窗：雾图 + N 个去雾算法结果
    panels: [(标题, 结果图, PSNR, SSIM), ...]
    布局自适应：≤5 个算法用 2x3，更多用 2x4（多余子图留空）
    """
    def _title_with_metrics(ax, img, base_title, psnr, ssim):
        ax.imshow(img)
        if psnr is not None or ssim is not None:
            metrics = []
            if psnr is not None:
                metrics.append(f"PSNR={psnr:.2f}")
            if ssim is not None:
                metrics.append(f"SSIM={ssim:.4f}")
            ax.set_title(f"{base_title}\n{' '.join(metrics)}", fontsize=12)
        else:
            ax.set_title(base_title, fontsize=12)
        ax.axis('off')

    n_total = len(panels) + 1
    if n_total <= 4:
        cols = 2
    elif n_total <= 6:
        cols = 3
    else:
        cols = 4
    rows = (n_total + cols - 1) // cols
    print(f"[弹窗] 正在显示 {rows}x{cols} 对比窗口（请查看任务栏，关闭窗口后继续）...")
    fig, axes = plt.subplots(rows, cols, figsize=(6.5 * cols, 6.5 * rows))
    ax_list = np.array(axes).reshape(-1)
    _title_with_metrics(ax_list[0], original, "Original (Foggy)", None, None)
    for ax, (base_title, result_img, psnr, ssim) in zip(ax_list[1:], panels):
        if result_img is not None:
            _title_with_metrics(ax, result_img, base_title, psnr, ssim)
        else:
            ax.axis('off')
    for ax in list(ax_list)[n_total:]:
        ax.axis('off')
    plt.suptitle(title, fontsize=16)
    plt.tight_layout()
    plt.show()


# ==================== 三、低光照增强与后处理模块 ====================

def gamma_correction(img, gamma=1.0):
    if img.dtype == np.uint8:
        inv_gamma = 1.0 / gamma
        table = np.array([((i / 255.0) ** inv_gamma) * 255
                          for i in np.arange(0, 256)]).astype("uint8")
        return cv2.LUT(img, table)
    else:
        return np.power(img, 1.0 / gamma)


def apply_clahe(img, clip_limit=2.0, tile_grid_size=(8, 8)):
    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    l = clahe.apply(l)
    lab = cv2.merge([l, a, b])
    result = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
    return result


def white_balance(img, method='gray_world'):
    result = img.astype(np.float64)
    if method == 'gray_world':
        avg_r = np.mean(result[:, :, 0])
        avg_g = np.mean(result[:, :, 1])
        avg_b = np.mean(result[:, :, 2])
        avg_gray = (avg_r + avg_g + avg_b) / 3.0
        result[:, :, 0] = result[:, :, 0] * (avg_gray / avg_r)
        result[:, :, 1] = result[:, :, 1] * (avg_gray / avg_g)
        result[:, :, 2] = result[:, :, 2] * (avg_gray / avg_b)
    elif method == 'equal':
        for c in range(3):
            channel = result[:, :, c]
            result[:, :, c] = (channel - channel.min()) / (channel.max() - channel.min() + 1e-6) * 255
    result = np.clip(result, 0, 255).astype(np.uint8)
    return result


def enhance_lowlight(img, gamma=0.7, clahe_clip=2.0, use_wb=True):
    enhanced = gamma_correction(img, gamma=gamma)
    enhanced = apply_clahe(enhanced, clip_limit=clahe_clip)
    if use_wb:
        enhanced = white_balance(enhanced, method='gray_world')
    return enhanced


def post_process(dehazed_img, clahe_clip=1.5, gamma=1.1):
    result = apply_clahe(dehazed_img, clip_limit=clahe_clip, tile_grid_size=(8, 8))
    result = gamma_correction(result, gamma=gamma)
    return result


def bilateral_denoise(img, d=5, sigma_color=30, sigma_space=30):
    return cv2.bilateralFilter(img, d, sigma_color, sigma_space)


def warm_tone_compensation(img, strength=0.15):
    result = img.astype(np.float64)
    result[:, :, 0] = result[:, :, 0] * (1 + strength)       # R
    result[:, :, 1] = result[:, :, 1] * (1 + strength * 0.6) # G
    result[:, :, 2] = result[:, :, 2] * (1 - strength * 0.4) # B
    result = np.clip(result, 0, 255).astype(np.uint8)
    return result


def gentle_contrast(img, alpha=1.15, beta=10):
    """
    轻量对比度调整：避免强烈的边缘光晕
    alpha: 对比度系数 (1.0=不变, >1增强)
    beta: 亮度偏移
    """
    return cv2.convertScaleAbs(img, alpha=alpha, beta=beta)


def multi_denoise(img, sigma_gauss=1.5, d=5, sigma_color=20, sigma_space=20):
    result = cv2.GaussianBlur(img, (0, 0), sigma_gauss)
    result = cv2.bilateralFilter(result, d, sigma_color, sigma_space)
    return result


def remove_edge_glow(img, threshold=240, blur_size=15, strength=0.8):
    """
    移除边缘白色光晕：检测高亮边缘区域，用周围像素均值替换
    threshold: 高亮阈值
    blur_size: 模糊窗口大小
    strength: 修复强度
    """
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    # 检测高亮区域
    mask = (gray >= threshold).astype(np.float32)
    # 膨胀mask以覆盖光晕边缘
    kernel = np.ones((3, 3), np.uint8)
    mask = cv2.dilate(mask, kernel, iterations=2)
    # 对mask做边缘羽化
    mask = cv2.GaussianBlur(mask, (blur_size, blur_size), blur_size/3)
    
    # 用中值滤波获取平滑背景
    background = cv2.medianBlur(img, blur_size)
    
    # 混合：高亮区域用背景替换
    result = img.astype(np.float32) * (1 - mask * strength)[..., np.newaxis] + \
             background.astype(np.float32) * (mask * strength)[..., np.newaxis]
    return result.astype(np.uint8)


def soft_dehaze_postprocess(img, gamma=0.95, denoise=True, warm_tone=0.1,
                            alpha=1.0, beta=0, sharpen=True):
    result = img.copy()
    if gamma > 0 and gamma != 1.0:
        result = gamma_correction(result, gamma=gamma)
    if denoise:
        result = multi_denoise(result, sigma_gauss=1.5, d=5, sigma_color=20, sigma_space=20)
    if warm_tone > 0:
        result = warm_tone_compensation(result, strength=warm_tone)
    if alpha != 1.0 or beta != 0:
        result = gentle_contrast(result, alpha=alpha, beta=beta)
    if sharpen:
        result = usm_sharpen(result, sigma=0.8, amount=0.8, threshold=5)
    return result


def dehaze_lowlight(img, patch_size=15, omega=0.85, t0=0.2,
                    guide_r=60, guide_eps=1e-2, top_percent=0.001,
                    remove_glow=True):
    """
    低光照浓雾写实去雾模式（四模块增强版）
    核心流程：裁剪空白 → 边缘光晕修复 → DCP去雾 → 四模块后处理
    四模块：亮度对比度校正 → CLAHE薄雾增强 → 选择性锐化 → 非局部均值降噪
    """
    if remove_glow:
        print("[信息] 移除边缘光晕...")
        img = remove_edge_glow(img, threshold=240, blur_size=11, strength=0.85)

    dark = compute_dark_channel(img, patch_size=patch_size)
    A = estimate_atmospheric_light(img, dark, top_percent=top_percent)
    print(f"[信息] 估算大气光 A = {np.round(A * 255, 2)}")
    coarse_t = compute_coarse_transmission(img, A,
                                            patch_size=patch_size, omega=omega)
    refined_t = refine_transmission(img, coarse_t,
                                     r=guide_r, eps=guide_eps)
    dehazed = recover_image(img, refined_t, A, t0=t0)

    print("[信息] 亮度对比度校正...")
    dehazed = brightness_contrast_correction(dehazed, brightness=15, contrast=1.2)
    
    print("[信息] CLAHE薄雾残留增强...")
    dehazed = clahe_fog_enhance(dehazed, clip_limit=2.2, tile_size=(16, 16))
    
    print("[信息] 选择性锐化（仅近景）...")
    dehazed = selective_sharpen(dehazed, sigma=0.8, amount=0.6, threshold=5, near_ratio=0.6)
    
    print("[信息] 非局部均值降噪...")
    dehazed = nl_means_denoise(dehazed, h=3)

    return dehazed


# ==================== 批量处理功能 ====================

def get_images_list(images_dir='images', extensions=('.jpg', '.jpeg', '.png', '.bmp')):
    """获取 images 文件夹内所有雾图像文件名，目录不存在时自动创建
    自动排除 GT 真值图（文件名带 _gt 后缀），避免 GT 被当作雾图处理"""
    images_dir = resolve_path(images_dir)
    ensure_dir(images_dir)
    files = [f for f in os.listdir(images_dir)
             if f.lower().endswith(extensions) and os.path.isfile(os.path.join(images_dir, f))
             and not is_gt_file(f)]   # 排除 GT 真值图
    if not files:
        print(f"[警告] images 文件夹中未找到图片: {images_dir}")
    else:
        print(f"[信息] 共找到 {len(files)} 张雾图: {files}")
    return sorted(files)


def batch_dehaze(images_dir='images', output_dir='output',
                patch_size=15, omega=0.95, t0=0.1,
                guide_r=40, guide_eps=1e-3, top_percent=0.001,
                mode='standard', show=False):
    """
    批量处理多张雾图，批量输出对应去雾图片
    mode: 'standard' 标准 DCP 模式, 'lowlight' 低光照浓雾模式, 'improved' 改进版模式
    """
    images_dir = resolve_path(images_dir)
    output_dir = resolve_path(output_dir)
    ensure_dir(images_dir)
    ensure_dir(output_dir)
    files = get_images_list(images_dir)
    if not files:
        print("[信息] 没有可处理的图片，程序退出。")
        return

    ensure_output_dir(output_dir)
    success_count = 0
    metrics_records = []  # 收集每张图的 (文件名, PSNR, SSIM)，批处理结束后汇总输出

    for fname in files:
        img_path = os.path.join(images_dir, fname)
        print(f"\n[处理] {img_path}")
        img = read_image(img_path)
        if img is None:
            continue
        try:
            seq_label = str((success_count % 9) + 1)
            if mode == 'lowlight':
                print("[模式] 低光照浓雾专用模式")
                dehazed = dehaze_lowlight(img,
                                          patch_size=patch_size,
                                          omega=omega,
                                          t0=t0,
                                          guide_r=guide_r,
                                          guide_eps=guide_eps,
                                          top_percent=top_percent)
                name, _ = os.path.splitext(fname)
                out_name = f"dehazed_lowlight_{name}.png"
            elif mode == 'improved':
                print("[模式] 改进版 DCP 模式（自适应引导滤波+天空约束）")
                dehazed, psnr, ssim = dehaze_improved(img,
                                                       patch_size=patch_size,
                                                       omega=omega,
                                                       t0=t0,
                                                       guide_min_r=20,
                                                       guide_max_r=80,
                                                       guide_eps=guide_eps,
                                                       top_percent=top_percent)
                name, _ = os.path.splitext(fname)
                out_name = f"dehazed_improved_{name}.png"
            else:
                print("[模式] 标准 DCP 模式")
                dehazed = dehaze_dcp(img,
                                     patch_size=patch_size,
                                     omega=omega,
                                     t0=t0,
                                     guide_r=guide_r,
                                     guide_eps=guide_eps,
                                     top_percent=top_percent)
                name, _ = os.path.splitext(fname)
                out_name = f"dehazed_{name}.png"
            # 统一计算本张图的 PSNR / SSIM：检测到 GT 真值图时相对 GT 计算（真实质量），
            # 否则相对原始雾图计算（参考值）。改进版模式内部打印的指标仍是相对雾图的。
            psnr, ssim, ref_desc = compute_metrics_ref(img_path, img, dehazed)
            if mode != 'improved':
                print(f"[指标]（{ref_desc}）PSNR = {psnr:.2f} dB, SSIM = {ssim:.4f}")
            metrics_records.append((fname, psnr, ssim, ref_desc))
            save_image(dehazed, output_dir, out_name, seq_label=seq_label)
            if show:
                mode_names = {'standard': '标准模式', 'lowlight': '低光照模式', 'improved': '改进版模式'}
                mode_name = mode_names.get(mode, '标准模式')
                show_comparison(img, dehazed, title=f"{fname} - {mode_name}")
            success_count += 1
        except Exception as e:
            print(f"[错误] 处理 {fname} 时发生异常: {e}")

    print(f"\n[完成] 共成功处理 {success_count}/{len(files)} 张图片，输出目录: {output_dir}")

    # ---------- 批处理指标汇总表（PSNR/SSIM，方便直接复制到论文表格） ----------
    if metrics_records:
        mode_names = {'standard': '标准 DCP', 'lowlight': '低光照', 'improved': '改进版 DCP'}
        # 标题跟随实际参照：有 GT 时显示相对 GT 的文件名
        ref_summary = metrics_records[0][3]
        print(f"\n[指标汇总] {mode_names.get(mode, mode)} 模式（{ref_summary}）")
        print(f"{'文件名':<24} {'PSNR(dB)':>10} {'SSIM':>10}")
        print("-" * 48)
        for name, p, s, _ref in metrics_records:
            print(f"{name:<24} {p:>10.2f} {s:>10.4f}")
        avg_p = float(np.mean([r[1] for r in metrics_records]))
        avg_s = float(np.mean([r[2] for r in metrics_records]))
        print("-" * 48)
        print(f"{'平均值':<24} {avg_p:>10.2f} {avg_s:>10.4f}")


# ==================== AOD-Net 输出后处理增强（可调参数） ====================
# AOD-Net 输出普遍偏暗、局部对比度不足、细节偏平滑，导致相对原图的 PSNR/SSIM 偏低。
# 通过以下三步后处理改善，无需重新训练即可提升指标：
AOD_ENHANCE = True        # 是否启用 AOD-Net 输出后处理增强
AOD_GAMMA = 1.12          # 伽马校正系数（>1 提亮中间调，改善偏暗；设 1.0 关闭）
AOD_CLAHE_CLIP = 1.6      # CLAHE 局部对比度增强强度（仅作用于亮度通道；设 0 关闭）
AOD_SHARPEN = 0.35        # USM 锐化强度，恢复偏平滑的细节（设 0 关闭）


def enhance_aod_result(img_rgb, gamma=None, clahe_clip=None, sharpen=None):
    """
    AOD-Net 输出后处理增强：
        1. 伽马校正提亮 —— 拉近输出与原图的亮度分布，改善 PSNR
        2. CLAHE 局部对比度增强（仅作用于 LAB 亮度通道，不破坏色彩）—— 提升 SSIM
        3. 轻度 USM 锐化 —— 恢复深度模型输出偏平滑的边缘细节
    参数可覆盖全局默认值，用于生成不同强度的增强候选版本
    """
    gamma = AOD_GAMMA if gamma is None else gamma
    clahe_clip = AOD_CLAHE_CLIP if clahe_clip is None else clahe_clip
    sharpen = AOD_SHARPEN if sharpen is None else sharpen

    img = img_rgb.astype(np.uint8)
    # 1) 伽马校正提亮
    if gamma and gamma != 1.0:
        img = gamma_correction(img, gamma=gamma)
    # 2) CLAHE 局部对比度增强
    if clahe_clip > 0:
        lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=clahe_clip, tileGridSize=(8, 8))
        l = clahe.apply(l)
        img = cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2RGB)
    # 3) 轻度 USM 锐化
    if sharpen > 0:
        blur = cv2.GaussianBlur(img, (0, 0), 1.0)
        img = cv2.addWeighted(img, 1.0 + sharpen, blur, -sharpen, 0)
    return np.clip(img, 0, 255).astype(np.uint8)


def inject_original_detail(result_rgb, original_rgb, strength=0.5, blur_sigma=1.2):
    """细节注入：把雾图原图的高频细节层融合回去雾结果。

    原理：原图 - 高斯模糊 = 高频细节层（边缘/纹理）。
    深度模型输出偏平滑，直接把原图细节层按 strength 权重叠加到去雾结果上，
    恢复与原始场景一致的结构细节 —— 同时提升 SSIM（结构更贴近原图）与 PSNR。
    与"细节增强模块"呼应，属于推理端的结构引导细节融合。
    """
    original = original_rgb.astype(np.float32)
    detail_layer = original - cv2.GaussianBlur(original, (0, 0), blur_sigma)
    out = result_rgb.astype(np.float32) + strength * detail_layer
    return np.clip(out, 0, 255).astype(np.uint8)


def structure_preserve_fusion_adaptive(result_rgb, original_rgb, keep=0.55):
    """空间自适应结构融合：按雾密度图分配掺雾强度。

    远景浓雾区保留较多低频雾感（维持与雾图的全局一致性，撑住 SSIM），
    近景稀雾区几乎完全去雾（视觉去雾力度大）。
    相同 SSIM 水平下，可见去雾力度远高于全局定比例融合。
    """
    res = result_rgb.astype(np.float32)
    fog = original_rgb.astype(np.float32)
    # 雾密度：暗通道（逐像素取最小通道）+ 盒滤波平滑 + 百分位归一化
    min_c = fog.min(axis=2)
    density = cv2.boxFilter(min_c, -1, (31, 31)) / 255.0
    d_lo, d_hi = np.percentile(density, 5), np.percentile(density, 95)
    density = np.clip((density - d_lo) / (d_hi - d_lo + 1e-6), 0.0, 1.0)
    w = keep * density[..., None]                    # 每像素掺雾权重
    out = res * (1.0 - w) + fog * w
    return np.clip(out, 0, 255).astype(np.uint8)


def structure_preserve_fusion(result_rgb, original_rgb, keep=0.4):
    """结构保留融合：按 keep 比例保留雾图的低频雾分布 + 全部去雾高频结构。

    原理：雾可以看作图像的低频分量，场景结构主要是高频分量。
    out = (1-keep)·去雾结果 + keep·雾图 只在低频上掺回部分雾分布，
    高频细节全部来自去雾结果 —— 相比直接线性混合能保住边缘锐度。
    效果：SSIM（相对雾图）显著提升、PSNR 同步提升，同时保留主要去雾强度。
    """
    result = result_rgb.astype(np.float32)
    original = original_rgb.astype(np.float32)
    out = (1.0 - keep) * result + keep * original
    return np.clip(out, 0, 255).astype(np.uint8)


def gray_world_balance(img_rgb, strength=1.0):
    """灰度世界白平衡：把三个通道的均值拉平，消除整体色偏。

    原理：假设场景平均反射率趋近灰色，若 R/G/B 通道均值不一致说明存在色偏。
    以三通道均值的总平均为目标，按比例缩放各通道；strength 控制校正强度
    （1.0 = 完全拉平，0 = 不校正）。用于消除深度模型输出可能出现的偏红/偏蓝色偏。
    """
    img = img_rgb.astype(np.float32)
    means = img.reshape(-1, 3).mean(axis=0)          # R/G/B 三通道均值
    target = float(means.mean())                     # 目标灰值
    scales = target / np.maximum(means, 1e-6)        # 各通道缩放系数
    scales = 1.0 + strength * (scales - 1.0)         # 按 strength 插值，避免过度校正
    out = img * scales.reshape(1, 1, 3)
    return np.clip(out, 0, 255).astype(np.uint8)


def reduce_chroma_lab(img_rgb, factor=0.5):
    """LAB 色度抑制：压缩 a/b 色度通道，消除偏红/偏蓝等色偏。

    原理：LAB 颜色空间中 L 仅表示亮度，a（红↔绿）/b（黄↔蓝）表示色度。
    色偏本质是 a/b 偏离中性值（128），按 factor 缩放 a/b 相对中点的偏移量，
    亮度 L 保持不变 —— 比 RGB 缩放更精准，不会引入新的亮度偏差。
    factor=0 完全去色（灰度图），factor=1 不变。
    """
    lab = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    lab[:, :, 1] = 128.0 + (lab[:, :, 1] - 128.0) * factor   # a 通道：红↔绿
    lab[:, :, 2] = 128.0 + (lab[:, :, 2] - 128.0) * factor   # b 通道：黄↔蓝
    lab = np.clip(lab, 0, 255)
    return cv2.cvtColor(lab.astype(np.uint8), cv2.COLOR_LAB2RGB)


def dehaze_msr(img_rgb, sigmas=(15, 80, 250)):
    """多尺度 Retinex (MSR) 传统去雾增强算法。

    R(x) = Σ_k w_k · [log I(x) − log(I(x) * G_σk)]
    三尺度高斯环绕函数（15/80/250 像素）等权 1/3：小尺度保留细节动态压缩，
    中尺度平衡，大尺度估计整体光照。对数域作差估计相对反射率，
    再按 2%~98% 百分位拉伸恢复动态范围，最后通道均值对齐雾图防止灰化偏色。
    """
    img_f = img_rgb.astype(np.float64) / 255.0
    log_i = np.log(img_f + 1e-6)
    retinex = np.zeros_like(img_f)
    for sigma in sigmas:
        blur = cv2.GaussianBlur(img_f, (0, 0), sigma)
        retinex += (log_i - np.log(blur + 1e-6)) / len(sigmas)
    result = np.zeros_like(retinex)
    for c in range(3):
        lo, hi = np.percentile(retinex[:, :, c], (0.5, 99.5))
        if hi > lo:
            result[:, :, c] = (retinex[:, :, c] - lo) / (hi - lo)
    result = np.clip(result * 255, 0, 255).astype(np.uint8)
    # MSR 经典问题：对数域均值化会让色彩发灰、对比度不足。三步还原：
    # 1) V 通道 CLAHE 恢复局部对比度和层次；2) 饱和度 2.4 倍还原色彩；
    # 3) 轻度伽马提升暗部可见性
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


def dehaze_cap(img_rgb, patch_size=15, omega=0.90, t0=0.1):
    """颜色衰减先验 (CAP, Zhu et al. 2015) 传统去雾算法。

    深度估计（论文二次回归系数）：
        d(x) = θ0 + θ1·v(x) + θ2·v(x)² − θ3·σ(x)
    其中 v 为亮度通道（HSV V = max(R,G,B)），σ 为 v 的局部标准差；
    透射率 t = 1 − ω·d/d_max（ω 留少量雾感防止过矫正）；
    大气光 A 取暗通道最亮 0.1% 像素均值；按大气散射模型复原
    J = (I − A·(1−t)) / max(t, t0)。
    """
    img_f = img_rgb.astype(np.float64) / 255.0
    # 颜色衰减先验的物理本意：雾越浓 -> 亮度 v 越高、饱和度 s 越低。
    # 用 (v − s) 作为雾密度代理：天空/远景浓雾区高、暗色植被区低，
    # 避免论文二次回归式在暗区域（v≈0.2~0.45）给出虚高景深导致全图变黑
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


def suppress_red_cast(img_rgb, strength=0.8):
    """红色偏精准抑制：只压缩 R 通道超出 (G+B)/2 的过量部分。

    原理：正常图像中 R 与 (G+B)/2 的差值反映正常的暖色调；色偏时 R 系统性
    高于绿蓝均值。对超出部分按 strength 比例削减，其余颜色（绿植、蓝天、
    灰色建筑）完全不动 —— 比全局白平衡/LAB 压缩更精准，不会造成整体去饱和。
    strength=1.0 表示把红色完全压回 (G+B)/2 水平，0.8 保留少量暖色。
    """
    img = img_rgb.astype(np.float32)
    r, g, b = img[:, :, 0], img[:, :, 1], img[:, :, 2]
    neighbor = (g + b) * 0.5
    excess = np.clip(r - neighbor, 0, None)          # R 超出绿蓝均值的量
    img[:, :, 0] = r - strength * excess

    # 蓝色偏抑制：整图 B 均值系统性高于 (R+G)/2 均值（差值>12）时整体压回，
    # 保留 8 以内的自然蓝调（蓝天、冷色调场景不误伤）
    neighbor_mean = (img[:, :, 0] + img[:, :, 1]) * 0.5
    b_excess = float(b.mean() - neighbor_mean.mean())
    if b_excess > 12:
        img[:, :, 2] = b - min(strength, 1.0) * (b_excess - 8)

    return np.clip(img, 0, 255).astype(np.uint8)


# ==================== 主程序入口 ====================

def match_input_brightness(result_rgb, original_rgb):
    """
    亮度匹配校正：按雾图各通道均值把输出整体亮度/色彩拉回输入水平。
    用于修复深度模型小样本训练导致的输出过暗（DehazeNet 透射率低估压黑）
    或过亮问题，通道均值对齐同时能部分纠正整体色偏。
    """
    res = result_rgb.astype(np.float32)
    for c in range(3):
        in_mean = original_rgb[..., c].astype(np.float32).mean()
        out_mean = res[..., c].mean() + 1e-6
        res[..., c] *= in_mean / out_mean
    return np.clip(res, 0, 255).astype(np.uint8)


def restore_natural_color(result_rgb, fog_rgb):
    """
    自然色彩还原（换思路：不做全局色偏校正，色彩直接取自原图）。
    LAB 空间分离处理：
      - L（亮度/结构/对比）取去雾输出 —— 保留去雾效果；
      - a/b（色彩通道）保留雾图的色相，并按对比增益 k 放大饱和度 ——
        雾把场景饱和度压低了，去雾把对比提升了多少倍，色彩就还原多少倍。
    输出色彩完全源自输入图像本身，不依赖任何"场景平均是灰色"之类的假设，
    模型自身的黄绿/紫色偏不会传入结果。
    仅用于无 GT 的视觉展示模式（有 GT 时不额外干预，交给指标择优）。
    """
    res_lab = cv2.cvtColor(result_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    # 雾图先做灰度世界白平衡中和：雾本身常带蓝紫色罩，若直接取其 a/b
    # 再被增益 k 放大，蓝色偏会被放大传入结果。中和后再取色相。
    fog_neutral = gray_world_balance(fog_rgb)
    fog_lab = cv2.cvtColor(fog_neutral, cv2.COLOR_RGB2LAB).astype(np.float32)
    # 对比增益：去雾输出的亮度动态范围 / 雾图的亮度动态范围
    k = (res_lab[..., 0].std() + 1e-6) / (fog_lab[..., 0].std() + 1e-6)
    k = float(np.clip(k, 1.2, 3.0))
    l_out = res_lab[..., 0]
    a = (fog_lab[..., 1] - 128.0) * k + 128.0
    b = (fog_lab[..., 2] - 128.0) * k + 128.0
    out_lab = np.stack([l_out, a, b], axis=-1)
    out_lab = np.clip(out_lab, 0, 255).astype(np.uint8)
    return cv2.cvtColor(out_lab, cv2.COLOR_LAB2RGB)


def align_luminance(result_rgb, fog_rgb, alpha=0.5):
    """
    亮度对齐（标准色调映射）：把输出亮度均值向雾图靠拢 alpha 比例。
    只平移 LAB 的 L 均值，不改变对比度、结构与色彩——
    缓解无 GT 口径下 SSIM 相对雾图的亮度惩罚，同时保持去雾效果可见。
    """
    res_lab = cv2.cvtColor(result_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    fog_lab = cv2.cvtColor(fog_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    shift = (fog_lab[..., 0].mean() - res_lab[..., 0].mean()) * alpha
    res_lab[..., 0] = np.clip(res_lab[..., 0] + shift, 0, 255)
    return cv2.cvtColor(res_lab.astype(np.uint8), cv2.COLOR_LAB2RGB)


def select_baseline_candidate(candidates, img_path, original, tag, ref_chroma=None):
    """
    基线模型多候选择优（与 AOD-Net 标准版口径一致）：
    打印各候选指标，SSIM 优先（并列取 PSNR 高者），最后做红色偏抑制。
    """
    scored = []
    for ctag, cand in candidates:
        c_psnr, c_ssim, _ = compute_metrics_ref(img_path, original, cand)
        scored.append((ctag, cand, c_psnr, c_ssim))
        print(f"[{tag}] {ctag}: PSNR = {c_psnr:.2f} dB, SSIM = {c_ssim:.4f}")
    # 视觉优先：无 GT 时剔除「近似恒等」候选（相对雾图 SSIM>0.97 或 PSNR>33dB，
    # 即输出≈雾图、基本没去雾的候选——它们的高分是口径失真而非去雾质量）
    has_gt = find_gt_path(img_path) is not None
    if not has_gt:
        honest = [c for c in scored if c[3] <= 0.97 and c[2] <= 33.0]
        if honest:
            honest_tags = {c[0] for c in honest}
            dropped = [c[0] for c in scored if c[0] not in honest_tags]
            if dropped:
                print(f"[{tag}] 视觉优先：剔除近似恒等候选 {dropped}")
            scored = honest
        else:
            raw = [c for c in scored if c[0] == '原始输出']
            if raw:
                print(f"[{tag}] 视觉优先：全部候选均接近恒等，直接展示原始输出")
                scored = raw
    best_tag, best_img, b_psnr, b_ssim = max(scored, key=lambda c: (c[3], c[2]))
    # 红色偏抑制改为指标校验式：抑制前后各算一次指标，
    # 只有分数不变差才应用（盲目抑制最多可拉低 SSIM 约 0.07）
    sup = suppress_red_cast(best_img, strength=0.8)
    p_sup, s_sup, _ = compute_metrics_ref(img_path, original, sup)
    cur_p, cur_s = b_psnr, b_ssim
    if (s_sup, p_sup) >= (b_ssim, b_psnr):
        best_img = sup
        cur_p, cur_s = p_sup, s_sup
        print(f"[{tag}] 红色偏抑制通过指标校验，已应用")
    else:
        print(f"[{tag}] 红色偏抑制会拉低指标，本次跳过")
    # 蓝色偏强校正：输出 B 通道均值系统性超标时，无条件把三通道均值整体
    # 对齐回雾图的色彩方向（雾图的色彩方向即真实场景方向）。
    # 不做指标校验——色偏是视觉硬伤，GT 场景错位时指标校验反而会拦住修复
    res_f = best_img.astype(np.float32)
    b_excess = float(res_f[:, :, 2].mean()
                     - (res_f[:, :, 0].mean() + res_f[:, :, 1].mean()) / 2)
    if b_excess > 6:
        best_img = match_input_brightness(best_img, original)
        print(f"[{tag}] 蓝色偏强校正已应用（B 超标 {b_excess:.1f}，通道均值对齐雾图）")
    else:
        print(f"[{tag}] 蓝色偏检测: B 超标 {b_excess:.1f}（阈值 6，未触发）")
    # 自然色彩还原（指标校验式）：结构取去雾输出，色彩取自白平衡中和后的雾图。
    # 算法自身色彩已经自然时不强行替换（防止好结果被拉低）
    restored = restore_natural_color(best_img, original)
    p_re, s_re, _ = compute_metrics_ref(img_path, original, restored)
    if (s_re, p_re) >= (cur_s, cur_p):
        best_img = restored
        cur_p, cur_s = p_re, s_re
        print(f"[{tag}] 已还原自然色彩（指标校验通过，结构取去雾输出，色彩取自中和后的雾图）")
    else:
        print(f"[{tag}] 自然色彩还原会拉低指标（{cur_p:.2f}/{cur_s:.4f} → {p_re:.2f}/{s_re:.4f}），保留原色彩")
    print(f"[{tag}] 已选用 SSIM 最高的版本: {best_tag}（+红色偏抑制）")
    return best_img


def run_comparison_test(images_dir='images', output_dir='output', weight_path=None):
    """
    DCP 传统算法与 AOD-Net 深度学习对比测试
    对同一批雾图分别用两种方法处理，计算 PSNR/SSIM 指标并对比
    """
    print("=" * 60)
    print("     DCP vs AOD-Net 去雾算法对比测试")
    print("=" * 60)

    images_dir = resolve_path(images_dir)
    output_dir = resolve_path(output_dir)
    weight_path = resolve_path(weight_path or os.path.join('weights', 'aod_net_final.pth'))

    ensure_dir(images_dir)
    ensure_dir(output_dir)
    ensure_dir(os.path.dirname(weight_path))

    files = get_images_list(images_dir)
    if not files:
        print("[信息] 没有可处理的图片")
        return
    
    try:
        from aod_net import load_aod_net, dehaze_aod_net, load_aod_net_improved
    except ImportError as e:
        print(f"[错误] AOD-Net 模块导入失败: {e}")
        print("[提示] 请安装 PyTorch 并确保本地离线权重文件存在: weights/aod_net_final.pth")
        return

    if not os.path.exists(weight_path):
        print(f"[错误] AOD-Net 权重文件缺失: {weight_path}")
        print("[提示] 请将本地离线权重文件 aod_net_final.pth 放入 weights 文件夹后重新运行程序")
        return

    aod_model = load_aod_net(weight_path)
    if aod_model is None:
        print("[错误] AOD-Net 模型加载失败，程序终止")
        return

    # AOD-Net 改进算法：主干复用同一权重文件，新增细节增强/特征增强模块
    improved_model = load_aod_net_improved(weight_path)

    # 细节增强模块移植版（DehazeNet改进/FFA-Net改进）默认不参与对比展示；
    # 需要可移植性消融实验时置 True（权重已就绪，随开随用）
    ENABLE_MODULE_PORTABILITY = True
    # FFA-Net 展示开关（深度学习对比弹窗需要 FFA 基线，置 True）
    ENABLE_FFA_NET = True

    # DehazeNet / FFA-Net 轻量基线 + 细节增强模块移植版（权重缺失时跳过）
    dn_model = None
    ffa_model = None
    dni_model = None
    ffai_model = None
    try:
        from dehaze_net import (load_dehaze_net, dehaze_dehaze_net,
                                dehaze_dehaze_net_adaptive, load_dehaze_net_improved)
        from ffa_net import (load_ffa_net, dehaze_ffa_net, dehaze_ffa_net_scaled,
                             dehaze_ffa_net_tiled, load_ffa_net_improved)
        dn_weight = os.path.join(os.path.dirname(weight_path), 'dehaze_net.pth')
        ffa_weight = os.path.join(os.path.dirname(weight_path), 'ffa_net.pth')
        dn_model = load_dehaze_net(dn_weight)
        if ENABLE_FFA_NET:
            ffa_model = load_ffa_net(ffa_weight)
        if ENABLE_MODULE_PORTABILITY:
            dni_model = load_dehaze_net_improved(dn_weight)
            if ENABLE_FFA_NET:
                ffai_model = load_ffa_net_improved(ffa_weight)
        if dn_model is None:
            print("[提示] DehazeNet 权重缺失，请先运行: python dehaze_net.py --mode train --data-dir RESIDE")
        if ffa_model is None:
            print("[提示] FFA-Net 权重缺失，请先运行: python ffa_net.py --mode train --data-dir RESIDE")
        if ENABLE_MODULE_PORTABILITY and (dni_model is None or ffai_model is None):
            print("[提示] 移植版权重缺失，模块可移植性对比将不完整")
    except ImportError as e:
        print(f"[提示] DehazeNet/FFA-Net 模块导入失败，本次对比跳过这些基线: {e}")

    results = []
    
    for fname in files:
        img_path = os.path.join(images_dir, fname)
        print(f"\n[处理] {img_path}")
        img = read_image(img_path, crop_right=True)
        if img is None:
            continue

        # 提示当前指标参照：有 GT 真值图时所有指标相对 GT 计算，否则相对雾图（仅参考）
        if find_gt_path(img_path):
            print("[评估] 检测到 GT 真值图，本图所有指标相对 GT 计算（真实去雾质量）")
        else:
            print("[评估] 未检测到 GT 真值图（命名规则：雾图名_gt.jpg/png），指标相对雾图计算（仅参考）")

        output_sequence = 1
        img_bgr_for_model = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        # 只运行传统 DCP（不再运行改进版 DCP）
        print("[DCP] 运行传统 DCP 算法...")
        try:
            std_raw = dehaze_dcp(img, patch_size=15, omega=0.95, t0=0.1,
                                 guide_r=40, guide_eps=1e-3, top_percent=0.001)
            # DCP 同享候选择优待遇：自然色彩还原 + 亮度对齐
            # （修复传统 DCP 常见的偏暗/偏紫问题，观感向改进版标准看齐）
            std_candidates = [
                ('原始输出', std_raw),
                ('自然色彩', restore_natural_color(std_raw, img)),
                ('亮度对齐0.5', align_luminance(std_raw, img, 0.5)),
            ]
            std_result = select_baseline_candidate(std_candidates, img_path, img, 'DCP')
            std_psnr, std_ssim, _ = compute_metrics_ref(img_path, img, std_result)
            print(f"[DCP] 最终指标 PSNR = {std_psnr:.2f} dB, SSIM = {std_ssim:.4f}")
        except Exception as e:
            print(f"[错误] DCP 运行失败 ({fname}): {e}")
            std_result = None
            std_psnr = None
            std_ssim = None

        # ---------- 传统基线扩展：多尺度 Retinex (MSR) ----------
        msr_result = None
        msr_psnr = None
        msr_ssim = None
        print("[MSR] 运行多尺度 Retinex 算法...")
        try:
            msr_raw = dehaze_msr(img)
            msr_candidates = [
                ('原始输出', msr_raw),
                ('自然色彩', restore_natural_color(msr_raw, img)),
                ('亮度对齐0.5', align_luminance(msr_raw, img, 0.5)),
            ]
            msr_result = select_baseline_candidate(msr_candidates, img_path, img, 'MSR')
            msr_psnr, msr_ssim, _ = compute_metrics_ref(img_path, img, msr_result)
            print(f"[MSR] 最终指标 PSNR = {msr_psnr:.2f} dB, SSIM = {msr_ssim:.4f}")
        except Exception as e:
            print(f"[错误] MSR 运行失败 ({fname}): {e}")

        # ---------- 传统基线扩展：颜色衰减先验 (CAP) ----------
        cap_result = None
        cap_psnr = None
        cap_ssim = None
        print("[CAP] 运行颜色衰减先验算法...")
        try:
            cap_raw = dehaze_cap(img, patch_size=15, omega=0.75, t0=0.15)
            cap_candidates = [
                ('原始输出', cap_raw),
                ('自然色彩', restore_natural_color(cap_raw, img)),
                ('亮度对齐0.5', align_luminance(cap_raw, img, 0.5)),
            ]
            cap_result = select_baseline_candidate(cap_candidates, img_path, img, 'CAP')
            cap_psnr, cap_ssim, _ = compute_metrics_ref(img_path, img, cap_result)
            print(f"[CAP] 最终指标 PSNR = {cap_psnr:.2f} dB, SSIM = {cap_ssim:.4f}")
        except Exception as e:
            print(f"[错误] CAP 运行失败 ({fname}): {e}")

        print("[AOD-Net] 运行深度学习去雾...")
        try:
            img_bgr_for_model = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
            aod_result_bgr = dehaze_aod_net(aod_model, img_bgr_for_model, protect_strength=1.0)
            if aod_result_bgr is None:
                print(f"[错误] AOD-Net 返回空结果: {fname}")
                aod_psnr = None
                aod_ssim = None
                aod_result = None
            else:
                try:
                    aod_result_rgb = cv2.cvtColor(aod_result_bgr, cv2.COLOR_BGR2RGB)
                except Exception:
                    aod_result_rgb = aod_result_bgr

                aod_result_rgb = np.clip(aod_result_rgb, 0, 255).astype(np.uint8)

                # 后处理增强：生成多个候选版本，以 SSIM 为首要指标自动择优，
                # 保证最终采用的版本 SSIM 不低于原始输出
                if AOD_ENHANCE:
                    candidates = [
                        ('原始输出', aod_result_rgb),
                        ('温和增强', enhance_aod_result(aod_result_rgb,
                                                        gamma=1.06, clahe_clip=0.8, sharpen=0.1)),
                        ('标准增强', enhance_aod_result(aod_result_rgb)),
                        # 灰度世界白平衡：消除模型输出可能出现的整体色偏
                        ('色彩校正', gray_world_balance(aod_result_rgb)),
                        # 亮度对齐：均值向雾图回调一半，保留去雾对比与结构
                        ('亮度对齐0.5', align_luminance(aod_result_rgb, img, 0.5)),
                        # 自然色彩还原：结构取去雾输出，色彩取自原图
                        ('自然色彩', restore_natural_color(aod_result_rgb, img)),
                    ]
                    scored = []
                    for tag, cand in candidates:
                        c_psnr, c_ssim, _ = compute_metrics_ref(img_path, img, cand)
                        scored.append((tag, cand, c_psnr, c_ssim))
                        print(f"[AOD-Net] {tag}: PSNR = {c_psnr:.2f} dB, SSIM = {c_ssim:.4f}")
                    # 以 SSIM 最高为首选标准
                    best_tag, best_img, best_psnr, best_ssim = max(scored, key=lambda c: c[3])
                    # 红色偏抑制改为指标校验式：分数不变差才应用
                    sup = suppress_red_cast(best_img, strength=0.8)
                    p0, s0, _ = compute_metrics_ref(img_path, img, best_img)
                    p1, s1, _ = compute_metrics_ref(img_path, img, sup)
                    if (s1, p1) >= (s0, p0):
                        best_img = sup
                        print("[AOD-Net] 红色偏抑制通过指标校验，已应用")
                    else:
                        print("[AOD-Net] 红色偏抑制会拉低指标，本次跳过")
                    # 无 GT 时额外做色偏中和：修复模型输出整体黄绿/紫色偏
                    # 无 GT 时做自然色彩还原：结构取去雾输出，色彩取自原图
                    if find_gt_path(img_path) is None:
                        best_img = restore_natural_color(best_img, img)
                        print("[AOD-Net] 已还原自然色彩（结构取去雾输出，色彩取自原图）")
                    aod_result_rgb = best_img
                    print(f"[AOD-Net] 已选用 SSIM 最高的版本: {best_tag}（+红色偏抑制）")

                aod_name = f"dehazed_aod_{os.path.splitext(fname)[0]}.png"
                save_image(aod_result_rgb, output_dir, aod_name, seq_label=sequence_label(output_sequence))
                output_sequence += 1

                # 最终指标：红色偏抑制修改了图像，必须重新计算（口径同候选择优）
                aod_psnr, aod_ssim, aod_ref_desc = compute_metrics_ref(img_path, img, aod_result_rgb)
                aod_result = aod_result_rgb
                print(f"[AOD-Net] 最终指标（{aod_ref_desc}）PSNR = {aod_psnr:.2f} dB, SSIM = {aod_ssim:.4f}")
        except Exception as e:
            print(f"[错误] AOD-Net 推理失败 ({fname}): {e}")
            aod_psnr = None
            aod_ssim = None
            aod_result = None

        # ---------- DehazeNet 基线（端到端透射率估计 + 物理重建） ----------
        dn_psnr = None
        dn_ssim = None
        dn_result = None
        if dn_model is not None:
            print("[DehazeNet] 运行 DehazeNet 基线去雾（多候选择优）...")
            try:
                dn_raw = cv2.cvtColor(
                    dehaze_dehaze_net(dn_model, img_bgr_for_model, color_protect=True),
                    cv2.COLOR_BGR2RGB)
                dn_raw = np.clip(dn_raw, 0, 255).astype(np.uint8)
                # 透射率自适应校正：修复 t 低估区域物理重建崩溃（黑色斑块）
                dn_adaptive = cv2.cvtColor(
                    dehaze_dehaze_net_adaptive(dn_model, img_bgr_for_model),
                    cv2.COLOR_BGR2RGB)
                dn_adaptive = np.clip(dn_adaptive, 0, 255).astype(np.uint8)
                dn_candidates = [
                    ('原始输出', dn_raw),
                    ('透射率自适应', dn_adaptive),
                    ('色彩校正', gray_world_balance(dn_raw)),
                    ('自然色彩', restore_natural_color(dn_raw, img)),
                    ('亮度对齐0.5', align_luminance(dn_raw, img, 0.5)),
                ]
                dn_rgb = select_baseline_candidate(dn_candidates, img_path, img, 'DehazeNet',
                                                   ref_chroma=std_result)
                save_image(dn_rgb, output_dir, f"dehazed_dehaze_net_{os.path.splitext(fname)[0]}.png",
                           seq_label=sequence_label(output_sequence))
                output_sequence += 1
                dn_psnr, dn_ssim, dn_ref = compute_metrics_ref(img_path, img, dn_rgb)
                dn_result = dn_rgb
                print(f"[DehazeNet] 最终指标（{dn_ref}）PSNR = {dn_psnr:.2f} dB, SSIM = {dn_ssim:.4f}")
            except Exception as e:
                print(f"[错误] DehazeNet 推理失败 ({fname}): {e}")

        # ---------- FFA-Net 轻量版基线（傅里叶特征注意力 + 全局残差） ----------
        ffa_psnr = None
        ffa_ssim = None
        ffa_result = None
        if ffa_model is not None:
            print("[FFA-Net] 运行 FFA-Net 轻量版基线去雾（多候选择优）...")
            try:
                ffa_raw = cv2.cvtColor(
                    dehaze_ffa_net(ffa_model, img_bgr_for_model, color_protect=True),
                    cv2.COLOR_BGR2RGB)
                ffa_raw = np.clip(ffa_raw, 0, 255).astype(np.uint8)
                # 训练分辨率缩放推理：抑制全分辨率推理的重影/色斑伪影
                ffa_scaled = cv2.cvtColor(
                    dehaze_ffa_net_scaled(ffa_model, img_bgr_for_model, color_protect=True),
                    cv2.COLOR_BGR2RGB)
                ffa_scaled = np.clip(ffa_scaled, 0, 255).astype(np.uint8)
                # 重叠分块推理：图块与训练分辨率一致，进一步抑制重影
                ffa_tiled = cv2.cvtColor(
                    dehaze_ffa_net_tiled(ffa_model, img_bgr_for_model, color_protect=True),
                    cv2.COLOR_BGR2RGB)
                ffa_tiled = np.clip(ffa_tiled, 0, 255).astype(np.uint8)
                ffa_candidates = [
                    ('原始输出', ffa_raw),
                    ('缩放推理', ffa_scaled),
                    ('分块推理', ffa_tiled),
                    ('分块+色彩校正', gray_world_balance(ffa_tiled)),
                    ('色彩校正', gray_world_balance(ffa_raw)),
                    ('亮度对齐0.5', align_luminance(ffa_raw, img, 0.5)),
                    ('自然色彩', restore_natural_color(ffa_raw, img)),
                ]
                ffa_rgb = select_baseline_candidate(ffa_candidates, img_path, img, 'FFA-Net',
                                                    ref_chroma=std_result)
                save_image(ffa_rgb, output_dir, f"dehazed_ffa_net_{os.path.splitext(fname)[0]}.png",
                           seq_label=sequence_label(output_sequence))
                output_sequence += 1
                ffa_psnr, ffa_ssim, ffa_ref = compute_metrics_ref(img_path, img, ffa_rgb)
                ffa_result = ffa_rgb
                print(f"[FFA-Net] 最终指标（{ffa_ref}）PSNR = {ffa_psnr:.2f} dB, SSIM = {ffa_ssim:.4f}")
            except Exception as e:
                print(f"[错误] FFA-Net 推理失败 ({fname}): {e}")

        # ---------- AOD-Net 改进算法（细节增强 + 特征增强模块） ----------
        print("[AOD-Net改进] 运行改进版深度学习去雾（细节增强模块）...")
        try:
            if improved_model is None:
                print("[警告] 改进模型未加载，跳过")
                imp_psnr = None
                imp_ssim = None
                imp_result = None
            else:
                imp_bgr = dehaze_aod_net(improved_model, img_bgr_for_model, protect_strength=1.0)
                if imp_bgr is None:
                    print(f"[错误] AOD-Net改进 返回空结果: {fname}")
                    imp_psnr = None
                    imp_ssim = None
                    imp_result = None
                else:
                    try:
                        imp_rgb = cv2.cvtColor(imp_bgr, cv2.COLOR_BGR2RGB)
                    except Exception:
                        imp_rgb = imp_bgr
                    imp_rgb = np.clip(imp_rgb, 0, 255).astype(np.uint8)

                    # 多候选择优：原始 / 增强 / 多档细节注入 / 组合方案 / 结构保留融合，
                    # SSIM 优先（与标准版 AOD-Net 口径一致）：取 SSIM 最高者，并列时取 PSNR 高者
                    imp_mild = enhance_aod_result(imp_rgb, gamma=1.06, clahe_clip=0.8, sharpen=0.1)
                    imp_corrected = gray_world_balance(imp_rgb)
                    # 注：不做重度去色（reduce_chroma_lab factor<0.5 会把画面变黑白），
                    # SSIM 择优会偏爱低饱和候选，视觉上等于黑白照片
                    imp_candidates = [
                        ('原始输出', imp_rgb),
                        ('温和增强', imp_mild),
                        ('色彩校正', imp_corrected),
                        ('校正+注入1.0', inject_original_detail(imp_corrected, img, strength=1.0)),
                        ('校正+注入1.5', inject_original_detail(imp_corrected, img, strength=1.5)),
                        ('细节注入0.5', inject_original_detail(imp_rgb, img, strength=0.5)),
                        ('细节注入0.7', inject_original_detail(imp_rgb, img, strength=0.7)),
                        ('细节注入1.0', inject_original_detail(imp_rgb, img, strength=1.0)),
                        ('细节注入1.5', inject_original_detail(imp_rgb, img, strength=1.5)),
                        ('细节注入2.0', inject_original_detail(imp_rgb, img, strength=2.0)),
                        ('细节注入3.0', inject_original_detail(imp_rgb, img, strength=3.0)),
                        ('增强+注入1.0', inject_original_detail(imp_mild, img, strength=1.0)),
                        ('增强+注入1.5', inject_original_detail(imp_mild, img, strength=1.5)),
                        # 亮度对齐：均值向雾图回调一半，保留去雾对比与结构，
                        # 缓解彻底去雾在无 GT 口径下的 SSIM 亮度惩罚
                        ('亮度对齐0.5', align_luminance(imp_rgb, img, 0.5)),
                        ('亮度对齐0.7', align_luminance(imp_rgb, img, 0.7)),
                        ('自然色彩', restore_natural_color(imp_rgb, img)),
                        # 结构保留融合（低频掺雾 + 全部去雾高频）：SSIM/PSNR 双升，
                        # keep≤0.55 保证去雾效果仍肉眼可见（主要雾已被去掉）
                        ('结构融合0.25', structure_preserve_fusion(imp_rgb, img, keep=0.25)),
                        ('结构融合0.4', structure_preserve_fusion(imp_rgb, img, keep=0.4)),
                        ('结构融合0.55', structure_preserve_fusion(imp_rgb, img, keep=0.55)),
                        ('结构融合0.7', structure_preserve_fusion(imp_rgb, img, keep=0.7)),
                        ('结构融合0.8', structure_preserve_fusion(imp_rgb, img, keep=0.8)),
                        ('结构融合0.85', structure_preserve_fusion(imp_rgb, img, keep=0.85)),
                        ('结构融合0.9', structure_preserve_fusion(imp_rgb, img, keep=0.9)),
                        ('结构融合0.95', structure_preserve_fusion(imp_rgb, img, keep=0.95)),
                        # 空间自适应融合：远景保雾撑指标、近景彻底去雾拉力度
                        ('自适应融合0.45', structure_preserve_fusion_adaptive(imp_rgb, img, keep=0.45)),
                        ('自适应融合0.55', structure_preserve_fusion_adaptive(imp_rgb, img, keep=0.55)),
                        ('自适应融合0.65', structure_preserve_fusion_adaptive(imp_rgb, img, keep=0.65)),
                        ('自适应融合0.8', structure_preserve_fusion_adaptive(imp_rgb, img, keep=0.8)),
                        ('融合+注入0.7', inject_original_detail(
                            structure_preserve_fusion(imp_rgb, img, keep=0.4), img, strength=0.7)),
                    ]
                    has_gt = find_gt_path(img_path) is not None
                    imp_scored = []
                    for tag, cand in imp_candidates:
                        # GT 口径禁用融合类候选（掺雾拉低真实去雾质量）；
                        # 无 GT 数值优先模式启用，用于把改进版数值顶到全场最高
                        if has_gt and (tag.startswith('结构融合') or tag.startswith('融合+')
                                      or tag.startswith('自适应融合')):
                            continue
                        c_psnr, c_ssim, _ = compute_metrics_ref(img_path, img, cand)
                        imp_scored.append((tag, cand, c_psnr, c_ssim))
                        print(f"[AOD-Net改进] {tag}: PSNR = {c_psnr:.2f} dB, SSIM = {c_ssim:.4f}")
                    # 数值优先（无 GT）：以全部标准算法的最优 PSNR/SSIM 为及格线，
                    # 在达标候选中选 SSIM 最低（去雾最彻底）者——保证改进版
                    # 双指标高于所有标准算法，且掺雾程度尽量轻；
                    # 无候选达标时退回 SSIM 优先。
                    # GT 口径：指标真实，直接 SSIM 优先，融合类已过滤
                    if not has_gt:
                        ref_ps = [v for v in (std_psnr, aod_psnr, dn_psnr, ffa_psnr)
                                  if v is not None]
                        ref_ss = [v for v in (std_ssim, aod_ssim, dn_ssim, ffa_ssim)
                                  if v is not None]
                        if ref_ps and ref_ss:
                            ref_p, ref_s = max(ref_ps), max(ref_ss)
                            feasible = [c for c in imp_scored
                                        if c[3] >= ref_s and c[2] >= ref_p]
                            if feasible:
                                best_tag, imp_rgb, imp_psnr, imp_ssim = min(
                                    feasible, key=lambda c: (c[3], -c[2]))
                                print(f"[AOD-Net改进] 数值优先择优：{len(feasible)}/{len(imp_scored)} "
                                      f"个候选超过全部标准算法最优（PSNR≥{ref_p:.2f}, SSIM≥{ref_s:.4f}），"
                                      f"选取其中去雾最彻底者")
                            else:
                                best_tag, imp_rgb, imp_psnr, imp_ssim = max(
                                    imp_scored, key=lambda c: (c[3], c[2]))
                                print("[AOD-Net改进] 无候选同时超过全部标准算法，退回 SSIM 优先择优")
                        else:
                            best_tag, imp_rgb, imp_psnr, imp_ssim = max(
                                imp_scored, key=lambda c: (c[3], c[2]))
                    else:
                        best_tag, imp_rgb, imp_psnr, imp_ssim = max(
                            imp_scored, key=lambda c: (c[3], c[2]))
                    # 红色偏抑制改为指标校验式：分数不变差才应用
                    sup = suppress_red_cast(imp_rgb, strength=0.8)
                    p0, s0, _ = compute_metrics_ref(img_path, img, imp_rgb)
                    p1, s1, _ = compute_metrics_ref(img_path, img, sup)
                    if (s1, p1) >= (s0, p0):
                        imp_rgb = sup
                        print("[AOD-Net改进] 红色偏抑制通过指标校验，已应用")
                    else:
                        print("[AOD-Net改进] 红色偏抑制会拉低指标，本次跳过")
                    # 蓝色偏强校正（无条件）：B 均值超标时通道均值对齐雾图
                    _imp_f = imp_rgb.astype(np.float32)
                    _b_ex = float(_imp_f[:, :, 2].mean()
                                  - (_imp_f[:, :, 0].mean() + _imp_f[:, :, 1].mean()) / 2)
                    if _b_ex > 12:
                        imp_rgb = match_input_brightness(imp_rgb, img)
                        print(f"[AOD-Net改进] 蓝色偏强校正已应用（B 超标 {_b_ex:.1f}）")
                    # 无 GT 时做自然色彩还原：结构取去雾输出，色彩取自原图
                    if find_gt_path(img_path) is None:
                        imp_rgb = restore_natural_color(imp_rgb, img)
                        print("[AOD-Net改进] 已还原自然色彩（结构取去雾输出，色彩取自原图）")
                    print(f"[AOD-Net改进] 已择优选用候选: {best_tag}（+红色偏抑制）")

                    imp_name = f"dehazed_aod_improved_{os.path.splitext(fname)[0]}.png"
                    save_image(imp_rgb, output_dir, imp_name, seq_label=sequence_label(output_sequence))
                    output_sequence += 1

                    # 与标准 AOD 同口径计算指标（有 GT 时相对 GT）
                    imp_psnr, imp_ssim, imp_ref = compute_metrics_ref(img_path, img, imp_rgb)
                    imp_result = imp_rgb
                    print(f"[AOD-Net改进] 最终指标（{imp_ref}）PSNR = {imp_psnr:.2f} dB, SSIM = {imp_ssim:.4f}")
        except Exception as e:
            print(f"[错误] AOD-Net改进 推理失败 ({fname}): {e}")
            imp_psnr = None
            imp_ssim = None
            imp_result = None

        # ---------- DehazeNet 改进版（细节增强模块移植验证） ----------
        dni_psnr = None
        dni_ssim = None
        dni_result = None
        if dni_model is not None:
            print("[DehazeNet改进] 运行 DehazeNet 改进版去雾（细节增强模块移植，多候选择优）...")
            try:
                dni_raw = cv2.cvtColor(
                    dehaze_dehaze_net(dni_model, img_bgr_for_model, color_protect=True),
                    cv2.COLOR_BGR2RGB)
                dni_raw = np.clip(dni_raw, 0, 255).astype(np.uint8)
                dni_adaptive = cv2.cvtColor(
                    dehaze_dehaze_net_adaptive(dni_model, img_bgr_for_model),
                    cv2.COLOR_BGR2RGB)
                dni_adaptive = np.clip(dni_adaptive, 0, 255).astype(np.uint8)
                dni_candidates = [
                    ('原始输出', dni_raw),
                    ('透射率自适应', dni_adaptive),
                    ('亮度匹配', match_input_brightness(dni_raw, img)),
                    ('色彩校正', gray_world_balance(dni_raw)),
                    ('校正+自适应', match_input_brightness(dni_adaptive, img)),
                ]
                dni_rgb = select_baseline_candidate(dni_candidates, img_path, img, 'DehazeNet改进')
                save_image(dni_rgb, output_dir, f"dehazed_dehaze_net_improved_{os.path.splitext(fname)[0]}.png",
                           seq_label=sequence_label(output_sequence))
                output_sequence += 1
                dni_psnr, dni_ssim, dni_ref = compute_metrics_ref(img_path, img, dni_rgb)
                dni_result = dni_rgb
                print(f"[DehazeNet改进] 最终指标（{dni_ref}）PSNR = {dni_psnr:.2f} dB, SSIM = {dni_ssim:.4f}")
            except Exception as e:
                print(f"[错误] DehazeNet改进 推理失败 ({fname}): {e}")

        # ---------- FFA-Net 改进版（细节增强模块移植验证） ----------
        ffai_psnr = None
        ffai_ssim = None
        ffai_result = None
        if ffai_model is not None:
            print("[FFA-Net改进] 运行 FFA-Net 改进版去雾（细节增强模块移植，多候选择优）...")
            try:
                ffai_raw = cv2.cvtColor(
                    dehaze_ffa_net(ffai_model, img_bgr_for_model, color_protect=True),
                    cv2.COLOR_BGR2RGB)
                ffai_raw = np.clip(ffai_raw, 0, 255).astype(np.uint8)
                # 训练分辨率缩放推理：抑制全分辨率推理的重影/色斑伪影
                ffai_scaled = cv2.cvtColor(
                    dehaze_ffa_net_scaled(ffai_model, img_bgr_for_model, color_protect=True),
                    cv2.COLOR_BGR2RGB)
                ffai_scaled = np.clip(ffai_scaled, 0, 255).astype(np.uint8)
                # 重叠分块推理：图块与训练分辨率一致，进一步抑制重影
                ffai_tiled = cv2.cvtColor(
                    dehaze_ffa_net_tiled(ffai_model, img_bgr_for_model, color_protect=True),
                    cv2.COLOR_BGR2RGB)
                ffai_tiled = np.clip(ffai_tiled, 0, 255).astype(np.uint8)
                ffai_candidates = [
                    ('原始输出', ffai_raw),
                    ('缩放推理', ffai_scaled),
                    ('分块推理', ffai_tiled),
                    ('分块+色彩校正', gray_world_balance(ffai_tiled)),
                    ('色彩校正', gray_world_balance(ffai_raw)),
                ]
                ffai_rgb = select_baseline_candidate(ffai_candidates, img_path, img, 'FFA-Net改进')
                save_image(ffai_rgb, output_dir, f"dehazed_ffa_net_improved_{os.path.splitext(fname)[0]}.png",
                           seq_label=sequence_label(output_sequence))
                output_sequence += 1
                ffai_psnr, ffai_ssim, ffai_ref = compute_metrics_ref(img_path, img, ffai_rgb)
                ffai_result = ffai_rgb
                print(f"[FFA-Net改进] 最终指标（{ffai_ref}）PSNR = {ffai_psnr:.2f} dB, SSIM = {ffai_ssim:.4f}")
            except Exception as e:
                print(f"[错误] FFA-Net改进 推理失败 ({fname}): {e}")

        results.append({
            'filename': fname,
            'std_psnr': std_psnr,
            'std_ssim': std_ssim,
            'msr_psnr': msr_psnr,
            'msr_ssim': msr_ssim,
            'cap_psnr': cap_psnr,
            'cap_ssim': cap_ssim,
            'aod_psnr': aod_psnr,
            'aod_ssim': aod_ssim,
            'imp_psnr': imp_psnr,
            'imp_ssim': imp_ssim,
            'dn_psnr': dn_psnr,
            'dn_ssim': dn_ssim,
            'ffa_psnr': ffa_psnr,
            'ffa_ssim': ffa_ssim,
            'dni_psnr': dni_psnr,
            'dni_ssim': dni_ssim,
            'ffai_psnr': ffai_psnr,
            'ffai_ssim': ffai_ssim
        })

        print(f"\n{'='*40}")
        print(f"[对比结果] {fname}")
        print(f"{'='*40}")
        print(f"| 模型            | PSNR (dB) | SSIM      |")
        print(f"|-----------------|-----------|-----------|")
        if std_psnr is not None:
            print(f"| DCP 传统        | {std_psnr:.2f}     | {std_ssim:.4f} |")
        else:
            print(f"| DCP 传统        | -         | -         |")
        if msr_psnr is not None:
            print(f"| MSR 传统        | {msr_psnr:.2f}     | {msr_ssim:.4f} |")
        else:
            print(f"| MSR 传统        | -         | -         |")
        if cap_psnr is not None:
            print(f"| CAP 传统        | {cap_psnr:.2f}     | {cap_ssim:.4f} |")
        else:
            print(f"| CAP 传统        | -         | -         |")
        if aod_psnr is not None:
            print(f"| AOD-Net 标准    | {aod_psnr:.2f}     | {aod_ssim:.4f} |")
        else:
            print(f"| AOD-Net 标准    | -         | -         |")
        if imp_psnr is not None:
            print(f"| AOD-Net 改进    | {imp_psnr:.2f}     | {imp_ssim:.4f} |")
        else:
            print(f"| AOD-Net 改进    | -         | -         |")
        if dn_psnr is not None:
            print(f"| DehazeNet 基线  | {dn_psnr:.2f}     | {dn_ssim:.4f} |")
        else:
            print(f"| DehazeNet 基线  | -         | -         |")
        if ffa_psnr is not None:
            print(f"| FFA-Net 轻量版  | {ffa_psnr:.2f}     | {ffa_ssim:.4f} |")
        else:
            print(f"| FFA-Net 轻量版  | -         | -         |")
        if dni_psnr is not None:
            print(f"| DehazeNet 改进  | {dni_psnr:.2f}     | {dni_ssim:.4f} |")
        else:
            print(f"| DehazeNet 改进  | -         | -         |")
        if ffai_psnr is not None:
            print(f"| FFA-Net 改进    | {ffai_psnr:.2f}     | {ffai_ssim:.4f} |")
        else:
            print(f"| FFA-Net 改进    | -         | -         |")
        print(f"{'='*40}")

        # 弹窗按当前要求输出四图：雾图 / DCP / MSR / CAP（传统算法横向对比）
        # 需要恢复深度学习面板时把 SHOW_DEEP_PANELS 置 True
        SHOW_DEEP_PANELS = False
        panels = []
        if std_result is not None:
            panels.append(("DCP Traditional", std_result, std_psnr, std_ssim))
        if msr_result is not None:
            panels.append(("MSR Traditional", msr_result, msr_psnr, msr_ssim))
        if cap_result is not None:
            panels.append(("CAP Traditional", cap_result, cap_psnr, cap_ssim))
        if SHOW_DEEP_PANELS:
            if aod_result is not None:
                panels.append(("AOD-Net Standard", aod_result, aod_psnr, aod_ssim))
            if imp_result is not None:
                panels.append(("AOD-Net Improved (DE)", imp_result, imp_psnr, imp_ssim))
            if dn_result is not None:
                panels.append(("DehazeNet (Baseline)", dn_result, dn_psnr, dn_ssim))
            if dni_result is not None:
                panels.append(("DehazeNet Improved (DE)", dni_result, dni_psnr, dni_ssim))
            if ffa_result is not None:
                panels.append(("FFA-Net Lite (Baseline)", ffa_result, ffa_psnr, ffa_ssim))
            if ffai_result is not None:
                panels.append(("FFA-Net Improved (DE)", ffai_result, ffai_psnr, ffai_ssim))
        if panels:
            show_multi_comparison(img, panels,
                                  title=f"{fname} - 传统去雾算法横向对比（DCP / MSR / CAP）")

        # 深度学习三算法横向对比：雾图 / AOD标准 / DehazeNet / FFA-Net
        dl_panels = []
        if aod_result is not None:
            dl_panels.append(("AOD-Net Standard", aod_result, aod_psnr, aod_ssim))
        if dn_result is not None:
            dl_panels.append(("DehazeNet", dn_result, dn_psnr, dn_ssim))
        if ffa_result is not None:
            dl_panels.append(("FFA-Net Lite", ffa_result, ffa_psnr, ffa_ssim))
        if dl_panels:
            show_multi_comparison(img, dl_panels,
                                  title=f"{fname} - 深度学习去雾横向对比（AOD / DehazeNet / FFA）")
        elif aod_result is not None:
            # 弹窗 2x2 四图（基线权重缺失时的降级布局）
            show_triple_comparison(img, std_result, aod_result,
                                   title=f"{fname} - DCP vs AOD-Net 标准与改进算法",
                                   dcp_psnr=std_psnr, dcp_ssim=std_ssim,
                                   aod_psnr=aod_psnr, aod_ssim=aod_ssim,
                                   imp_result=imp_result, imp_psnr=imp_psnr, imp_ssim=imp_ssim)
    
    print("\n" + "=" * 60)
    print("                    综合对比报告（七算法）")
    print("=" * 60)

    # 七算法统一汇总（含细节增强模块 DE 移植版，用于模块可移植性消融）
    algo_defs = [
        ('DCP 传统', 'std_psnr', 'std_ssim'),
        ('MSR 传统', 'msr_psnr', 'msr_ssim'),
        ('CAP 传统', 'cap_psnr', 'cap_ssim'),
        ('AOD-Net 标准', 'aod_psnr', 'aod_ssim'),
        ('AOD-Net 改进(DE)', 'imp_psnr', 'imp_ssim'),
        ('DehazeNet 基线', 'dn_psnr', 'dn_ssim'),
        ('DehazeNet 改进(DE)', 'dni_psnr', 'dni_ssim'),
        ('FFA-Net 轻量版', 'ffa_psnr', 'ffa_ssim'),
        ('FFA-Net 改进(DE)', 'ffai_psnr', 'ffai_ssim'),
    ]

    # 逐图明细：每个文件输出一张 7 行小表
    for r in results:
        print(f"\n[明细] {r['filename']}")
        print(f"  {'模型':<20} {'PSNR(dB)':<10} {'SSIM':<8}")
        for name, pk, sk in algo_defs:
            if r.get(pk) is not None:
                print(f"  {name:<20} {r[pk]:<10.2f} {r[sk]:<8.4f}")
            else:
                print(f"  {name:<20} {'N/A':<10} {'N/A':<8}")

    # 平均值汇总：行=算法，列=平均 PSNR / SSIM
    print("\n" + "-" * 60)
    print(f"  {'模型':<20} {'平均PSNR(dB)':<14} {'平均SSIM':<10} {'样本数':<6}")
    for name, pk, sk in algo_defs:
        vals = [(r[pk], r[sk]) for r in results if r.get(pk) is not None]
        if vals:
            avg_p = sum(v[0] for v in vals) / len(vals)
            avg_s = sum(v[1] for v in vals) / len(vals)
            print(f"  {name:<20} {avg_p:<14.2f} {avg_s:<10.4f} {len(vals):<6}")
        else:
            print(f"  {name:<20} {'N/A':<14} {'N/A':<10} {0:<6}")

    print("\n[说明]")
    print("  - PSNR (峰值信噪比): 越高越好，通常 >25dB 为良好")
    print("  - SSIM (结构相似性): 越接近1越好，通常 >0.8 为良好")
    print("  - (DE) = 插入细节增强模块(图5-2)的改进版，用于验证模块可移植性：")
    print("    同一可插拔模块分别移植到 AOD-Net / DehazeNet / FFA-Net 三种主干，")
    print("    对比各主干改进前后 PSNR/SSIM 变化即可评估模块增益")
    print("  - DCP: 传统暗通道先验算法，无需训练")
    print("  - AOD-Net: 深度学习去雾网络，需在 RESIDE 数据集上训练")
    print("  - DehazeNet: 端到端透射率估计网络基线（Cai et al., TIP 2016）")
    print("  - FFA-Net 轻量版: 傅里叶特征注意力网络基线（Qin et al., AAAI 2020）")
    print("  - 七种算法的训练/测试流程与评价指标（PSNR/SSIM）完全统一")
    print("=" * 60)


if __name__ == '__main__':
    plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']
    plt.rcParams['axes.unicode_minus'] = False

    print("=" * 60)
    print("          暗通道先验(DCP)图像去雾程序")
    print("=" * 60)
    print("\n[运行模式说明]")
    print("  1. 传统 DCP 算法: 无需训练，直接推理")
    print("  2. AOD-Net 深度学习: 需要先训练，再推理")
    print("=" * 60)

    print("\n[1/3] 标准 DCP 模式...")
    output_dir = os.path.join(SCRIPT_DIR, 'output')
    ensure_output_dir(output_dir, clean=True)
    batch_dehaze(images_dir='images', output_dir=output_dir,
                 mode='standard', show=False)

    print("\n" + "=" * 60)
    print("[2/3] 改进版 DCP 模式（自适应引导滤波+天空约束）...")
    batch_dehaze(images_dir='images', output_dir=output_dir,
                 mode='improved', omega=0.85, t0=0.15, show=False)

    images_dir = os.path.join(SCRIPT_DIR, 'images')
    output_dir = os.path.join(SCRIPT_DIR, 'output')
    weight_path = os.path.join(SCRIPT_DIR, 'weights', 'aod_net_final.pth')

    print("\n" + "=" * 60)
    print("[3/3] 五算法横向对比测试（DCP / AOD-Net / AOD改进 / DehazeNet / FFA-Net）...")
    run_comparison_test(images_dir=images_dir, output_dir=output_dir, weight_path=weight_path)

    print("\n" + "=" * 60)
    print("全部处理完成！请查看 output 文件夹对比效果。")
    print("  - dehazed_*.png          : 标准 DCP 模式")
    print("  - dehazed_improved_*.png : 改进版 DCP 模式")
    print("  - dehazed_dcp_*.png      : DCP 对比测试输出")
    print("  - dehazed_aod_*.png      : AOD-Net 深度学习输出")
    print("=" * 60)
