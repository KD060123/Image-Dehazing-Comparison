# -*- coding: utf-8 -*-
"""
AOD-Net: All-in-One Dehazing Network
论文: "AOD-Net: All-in-One Dehazing Network"
轻量级去雾网络，适合作为深度学习对比实验基准。

该实现已经修复以下问题：
1. 内置 PSNR / SSIM 评价函数，不依赖外部脚本；
2. 推理接口统一接收 OpenCV 读取的 BGR 格式 uint8 图像；
3. 训练阶段使用固定尺寸 Resize 预处理，推理阶段保持原图尺寸；
4. Windows 下 DataLoader 使用 num_workers=0；
5. 训练支持余弦退火学习率调度器；
6. 支持单张图片推理、耗时统计、结果保存和可视化；
7. 提供训练、单图推理、测试集评估三种可切换入口。
"""

import argparse
import inspect
import os
import time
from typing import Optional, Tuple

import cv2
import numpy as np

try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    from torch.utils.data import DataLoader, Dataset
except ModuleNotFoundError as exc:
    raise SystemExit("[AOD-Net] 缺少 PyTorch 依赖，请先安装 torch 后再运行。例如：pip install torch") from exc
from PIL import Image


class ChannelAttention(nn.Module):
    """通道注意力（SE 模块）：为 AOD-Net 补充通道特征的自适应调节能力。

    论文指出原始 AOD-Net 缺乏对通道特征的自适应调节，导致复杂场景下细节丢失。
    这里用轻量级 squeeze-excitation 结构，几乎不增加参数量。
    """

    def __init__(self, channels, reduction=4):
        super().__init__()
        reduced = max(channels // reduction, 1)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Conv2d(channels, reduced, kernel_size=1, bias=True),
            nn.ReLU(inplace=True),
            nn.Conv2d(reduced, channels, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )

    def forward(self, x):
        weight = self.fc(self.avg_pool(x))
        return x * weight


class SpatialAttention(nn.Module):
    """空间注意力：增强对非均匀雾浓度、光照变化区域的自适应调节能力。"""

    def __init__(self, kernel_size=7):
        super().__init__()
        padding = kernel_size // 2
        self.conv = nn.Conv2d(2, 1, kernel_size=kernel_size, padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        attn = self.sigmoid(self.conv(torch.cat([avg_out, max_out], dim=1)))
        return x * attn


class DetailEnhanceConv(nn.Module):
    """DE-Conv 细节增强卷积（对应论文图 5-2 中的 DE-Conv）。

    在标准卷积核上叠加零和的拉普拉斯高频核（中心 8α、八邻域各 -α），
    使卷积在保持整体亮度（零和）的同时，从水平/垂直/对角多个方向
    捕捉边缘与纹理等高频细节，弥补原始 AOD-Net 对纹理细节表征不足。
    权重可训练，初始值即具有细节增强特性。
    """

    def __init__(self, channels, alpha=0.1):
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        # 初始化：单位核 + α·拉普拉斯高频核（零和，不改亮度）
        w = torch.zeros(channels, channels, 3, 3)
        for c in range(channels):
            w[c, c, 1, 1] = 1.0 + 8.0 * alpha      # 中心：单位分量 + 拉普拉斯中心
            for i, j in [(0, 0), (0, 1), (0, 2), (1, 0), (1, 2), (2, 0), (2, 1), (2, 2)]:
                w[c, c, i, j] = -alpha             # 八邻域：拉普拉斯负分量
        self.conv.weight.data.copy_(w)

    def forward(self, x):
        return self.conv(x)


class DetailEnhanceBlock(nn.Module):
    """细节增强模块（对应论文图 5-2）。

    结构：x → DE-Conv → ReLU → (⊕ x) → 3×3 Conv → (⊕ x) → 输出
    双残差结构，有效保留图像细节，强化高频细特征提取与保留，
    为后续物理映射参数 K(x) 的学习提供更丰富的细节特征支撑。
    """

    def __init__(self, channels, alpha=0.1):
        super().__init__()
        self.de_conv = DetailEnhanceConv(channels, alpha=alpha)
        self.relu = nn.ReLU(inplace=False)
        self.conv = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        # 3×3 卷积初始化为小尺度细节残差核（拉普拉斯形状），
        # 使模块初始阶段输出 ≈ x + α·Δ(x)，即温和的细节锐化，训练后可继续学习
        with torch.no_grad():
            w = self.conv.weight
            nn.init.zeros_(w)
            nn.init.zeros_(self.conv.bias)
            n_out, n_in = w.shape[0], w.shape[1]
            for co in range(n_out):
                ci = co % n_in
                w[co, ci, 1, 1] = 1.0
                for i, j in [(0, 0), (0, 1), (0, 2), (1, 0), (1, 2), (2, 0), (2, 1), (2, 2)]:
                    w[co, ci, i, j] = -1.0 / 8.0

    def forward(self, x):
        h = x + self.relu(self.de_conv(x))   # 第一处 ⊕：主路与细节增强支路融合
        out = x + self.conv(h)               # 第二处 ⊕：残差输出
        return out


class AODNet(nn.Module):
    """改进版 AOD-Net。

    保留论文原始公式主干 J(x) = K(x)·I(x) - K(x) + 1，
    针对论文指出的「缺乏空间/通道自适应调节、复杂场景失真」问题做如下增强：
      1. 每层卷积后接 InstanceNorm，稳定训练、抑制偏色；
      2. 级联特征融合后加入通道注意力(SE) + 空间注意力(CBAM 思路)；
      3. K 值用 Sigmoid 映射到有界区间 [0, k_scale]，避免 K 过大导致过曝/色彩失真；
      4. 输出对 K 做残差软约束，保持去雾强度的同时防止像素崩坏。
    """

    def __init__(self, k_scale=3.0):
        super().__init__()
        self.k_scale = k_scale

        self.conv1 = nn.Conv2d(3, 3, kernel_size=1, stride=1, padding=0)
        self.conv2 = nn.Conv2d(3, 3, kernel_size=3, stride=1, padding=1)
        self.conv3 = nn.Conv2d(6, 3, kernel_size=5, stride=1, padding=2)
        self.conv4 = nn.Conv2d(6, 3, kernel_size=7, stride=1, padding=3)
        self.conv5 = nn.Conv2d(12, 3, kernel_size=3, stride=1, padding=1)

        self.norm1 = nn.InstanceNorm2d(3, affine=True)
        self.norm2 = nn.InstanceNorm2d(3, affine=True)
        self.norm3 = nn.InstanceNorm2d(3, affine=True)
        self.norm4 = nn.InstanceNorm2d(3, affine=True)

        self.channel_attn = ChannelAttention(12, reduction=4)
        self.spatial_attn = SpatialAttention(kernel_size=7)

        self.relu = nn.ReLU(inplace=True)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        """x: 输入雾图 (B, 3, H, W), 范围 [0, 1]。"""
        x1 = self.relu(self.norm1(self.conv1(x)))
        x2 = self.relu(self.norm2(self.conv2(x1)))

        cat1 = torch.cat([x1, x2], dim=1)
        x3 = self.relu(self.norm3(self.conv3(cat1)))

        cat2 = torch.cat([x2, x3], dim=1)
        x4 = self.relu(self.norm4(self.conv4(cat2)))

        cat3 = torch.cat([x1, x2, x3, x4], dim=1)
        # 通道 + 空间自适应调节，弥补原始 AOD-Net 的自适应能力缺陷
        cat3 = self.channel_attn(cat3)
        cat3 = self.spatial_attn(cat3)

        # K 值有界化：Sigmoid 映射到 [0, k_scale]，避免无界 ReLU 放大失真
        k = self.sigmoid(self.conv5(cat3)) * self.k_scale

        output = k * x - k + 1.0
        output = torch.clamp(output, 0.0, 1.0)
        return output


class AODNetImproved(nn.Module):
    """AOD-Net 改进算法：融入细节增强模块。

    在保留 AOD-Net 物理映射主干 J(x) = K(x)·I(x) - K(x) + 1 的基础上：
      1. 浅层高分辨率特征处（conv1/conv2 之后）嵌入细节增强模块（图 5-2），
         专门强化图像高频细节特征的提取与保留，弥补纹理细节表征不足；
      2. 主干卷积/归一化层与原 AOD-Net 同名同结构，可直接加载已有权重，
         新增模块以"温和细节增强"初始化，无需重新训练即可推理，
         后续可再微调。

    注：曾试验「门控残差 + K 估计细化支路」方案（在 conv5 前对 12 通道
    拼接特征加 DE-Conv 残差），实测在小样本微调条件下 K 支路参数学坏，
    输出出现色斑与块状伪影、SSIM 大幅下降，已回滚。小数据微调场景下
    新增参数宜少不宜多，改动应远离 K 估计核心通路。
    """

    def __init__(self, k_scale=3.0):
        super().__init__()
        self.k_scale = k_scale

        # ---- 主干：与 AODNet 完全同名同结构，保证旧权重可直接加载 ----
        self.conv1 = nn.Conv2d(3, 3, kernel_size=1, stride=1, padding=0)
        self.conv2 = nn.Conv2d(3, 3, kernel_size=3, stride=1, padding=1)
        self.conv3 = nn.Conv2d(6, 3, kernel_size=5, stride=1, padding=2)
        self.conv4 = nn.Conv2d(6, 3, kernel_size=7, stride=1, padding=3)
        self.conv5 = nn.Conv2d(12, 3, kernel_size=3, stride=1, padding=1)

        self.norm1 = nn.InstanceNorm2d(3, affine=True)
        self.norm2 = nn.InstanceNorm2d(3, affine=True)
        self.norm3 = nn.InstanceNorm2d(3, affine=True)
        self.norm4 = nn.InstanceNorm2d(3, affine=True)

        # ---- 新增模块 ----
        # 细节增强模块：浅层高分辨率特征（x1/x2）强化高频细节
        self.detail1 = DetailEnhanceBlock(3)
        self.detail2 = DetailEnhanceBlock(3)

        self.relu = nn.ReLU(inplace=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        """x: 输入雾图 (B, 3, H, W), 范围 [0, 1]。"""
        # 浅层特征 + 细节增强
        x1 = self.relu(self.norm1(self.conv1(x)))
        x1 = self.detail1(x1)
        x2 = self.relu(self.norm2(self.conv2(x1)))
        x2 = self.detail2(x2)

        # 跳跃连接（与原 AOD-Net 一致，直接拼接）
        cat1 = torch.cat([x1, x2], dim=1)
        x3 = self.relu(self.norm3(self.conv3(cat1)))

        cat2 = torch.cat([x2, x3], dim=1)
        x4 = self.relu(self.norm4(self.conv4(cat2)))

        cat3 = torch.cat([x1, x2, x3, x4], dim=1)

        # K 值有界化（与原 AOD-Net 一致）
        k = self.sigmoid(self.conv5(cat3)) * self.k_scale

        output = k * x - k + 1.0
        output = torch.clamp(output, 0.0, 1.0)
        return output


def count_parameters(model):
    """统计可训练参数量。"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def print_model_summary(model):
    """打印网络总参数量，体现轻量化特性。"""
    total_params = count_parameters(model)
    print(f"[AOD-Net] 网络总参数量: {total_params:,}")


def compute_psnr(img1, img2):
    """内置 PSNR 计算，不依赖外部模块。"""
    img1 = _to_uint8_rgb(img1)
    img2 = _to_uint8_rgb(img2)
    mse = np.mean((img1.astype(np.float64) - img2.astype(np.float64)) ** 2)
    if mse <= 1e-12:
        return float("inf")
    return 20 * np.log10(255.0 / np.sqrt(mse))


def compute_ssim(img1, img2):
    """内置 SSIM 计算，使用灰度图通道进行结构相似性评估。"""
    img1 = _to_uint8_rgb(img1)
    img2 = _to_uint8_rgb(img2)

    img1_gray = cv2.cvtColor(img1, cv2.COLOR_RGB2GRAY).astype(np.float64)
    img2_gray = cv2.cvtColor(img2, cv2.COLOR_RGB2GRAY).astype(np.float64)

    window_size = 11
    sigma = 1.5
    window = cv2.getGaussianKernel(window_size, sigma)
    window = window * window.T

    C1 = (0.01 * 255.0) ** 2
    C2 = (0.03 * 255.0) ** 2

    mu1 = cv2.filter2D(img1_gray, -1, window)
    mu2 = cv2.filter2D(img2_gray, -1, window)
    mu1_sq = mu1 ** 2
    mu2_sq = mu2 ** 2
    mu1_mu2 = mu1 * mu2

    sigma1_sq = cv2.filter2D(img1_gray ** 2, -1, window) - mu1_sq
    sigma2_sq = cv2.filter2D(img2_gray ** 2, -1, window) - mu2_sq
    sigma12 = cv2.filter2D(img1_gray * img2_gray, -1, window) - mu1_mu2

    numerator = (2 * mu1_mu2 + C1) * (2 * sigma12 + C2)
    denominator = (mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2)
    ssim_map = numerator / denominator
    return float(np.mean(ssim_map))


def _to_uint8_rgb(img):
    """把输入图像统一转换为 RGB 格式 uint8。"""
    if isinstance(img, torch.Tensor):
        img = img.detach().cpu().numpy()
    if img.dtype != np.uint8:
        if img.max() <= 1.0:
            img = (img * 255.0).astype(np.uint8)
        else:
            img = img.astype(np.uint8)
    if img.ndim == 2:
        img = np.repeat(img[:, :, None], 3, axis=2)
    if img.ndim == 3 and img.shape[2] == 3:
        if img.flags['C_CONTIGUOUS'] is False:
            img = np.ascontiguousarray(img)
        return img.astype(np.uint8)
    raise ValueError(f"Unsupported image shape: {img.shape}")


def _to_bgr_uint8(img_bgr):
    """把 OpenCV 读取的 BGR 图像统一转换成 uint8 BGR。"""
    if isinstance(img_bgr, torch.Tensor):
        img_bgr = img_bgr.detach().cpu().numpy()
    if not isinstance(img_bgr, np.ndarray):
        raise TypeError("输入必须是 numpy 数组或 torch 张量")
    if img_bgr.dtype != np.uint8:
        img_bgr = np.clip(img_bgr, 0, 255).astype(np.uint8)
    if img_bgr.ndim == 2:
        img_bgr = np.repeat(img_bgr[:, :, None], 3, axis=2)
    if img_bgr.ndim != 3 or img_bgr.shape[2] != 3:
        raise ValueError(f"输入图像维度不正确: {img_bgr.shape}")
    return img_bgr.astype(np.uint8)


class RESIDEDataset(Dataset):
    """RESIDE 数据集加载器，训练阶段用固定尺寸 Resize，测试阶段同样可用。"""

    def __init__(self, data_dir, mode='train', transform=None):
        self.data_dir = data_dir
        self.mode = mode
        self.transform = transform

        hazy_dir = os.path.join(data_dir, mode, 'hazy')
        clear_dir = os.path.join(data_dir, mode, 'clear')

        if not os.path.isdir(hazy_dir):
            raise ValueError(f"雾图目录不存在: {hazy_dir}")
        if not os.path.isdir(clear_dir):
            raise ValueError(f"清晰图目录不存在: {clear_dir}")

        self.hazy_files = sorted([
            f for f in os.listdir(hazy_dir)
            if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))
        ])
        self.clear_files = sorted([
            f for f in os.listdir(clear_dir)
            if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))
        ])

        if len(self.hazy_files) != len(self.clear_files):
            raise ValueError(f"雾图数量({len(self.hazy_files)})与清晰图数量({len(self.clear_files)})不匹配")

        self.hazy_paths = [os.path.join(hazy_dir, f) for f in self.hazy_files]
        self.clear_paths = [os.path.join(clear_dir, f) for f in self.clear_files]
        print(f"[AOD-Net] {mode} 数据集加载: {len(self.hazy_files)} 对图像")

    def __len__(self):
        return len(self.hazy_paths)

    def __getitem__(self, idx):
        hazy_path = self.hazy_paths[idx]
        clear_path = self.clear_paths[idx]

        hazy_bgr = _imread_unicode(hazy_path, cv2.IMREAD_COLOR)
        clear_bgr = _imread_unicode(clear_path, cv2.IMREAD_COLOR)
        if hazy_bgr is None or clear_bgr is None:
            raise FileNotFoundError(f"读取图片失败: {hazy_path} / {clear_path}")

        hazy_rgb = cv2.cvtColor(hazy_bgr, cv2.COLOR_BGR2RGB)
        clear_rgb = cv2.cvtColor(clear_bgr, cv2.COLOR_BGR2RGB)

        if self.transform is not None:
            hazy_tensor = self.transform(hazy_rgb)
            clear_tensor = self.transform(clear_rgb)
        else:
            hazy_tensor = _ndarray_to_tensor(hazy_rgb)
            clear_tensor = _ndarray_to_tensor(clear_rgb)

        return hazy_tensor, clear_tensor


def _imread_unicode(path, flags=cv2.IMREAD_COLOR):
    """支持中文/非 ASCII 路径的图片读取。

    Windows 下 cv2.imread 对含中文的路径会失败，这里改用 np.fromfile + imdecode。
    读取失败返回 None，与 cv2.imread 行为一致。
    """
    try:
        data = np.fromfile(path, dtype=np.uint8)
        if data.size == 0:
            return None
        return cv2.imdecode(data, flags)
    except Exception:
        return None


def _imwrite_unicode(path, img):
    """支持中文/非 ASCII 路径的图片保存，返回是否成功。"""
    try:
        ext = os.path.splitext(path)[1]
        if not ext:
            ext = '.png'
        ok, buf = cv2.imencode(ext, img)
        if not ok:
            return False
        buf.tofile(path)
        return True
    except Exception:
        return False


def _ndarray_to_tensor(image_rgb):
    """把 RGB ndarray 转成 [0,1] 的 torch tensor。"""
    image_rgb = image_rgb.astype(np.float32) / 255.0
    return torch.from_numpy(image_rgb.transpose(2, 0, 1)).float()


def _resize_rgb_image(image_rgb, image_size):
    """使用 OpenCV 进行统一的 Resize 预处理。"""
    height, width = image_size
    resized = cv2.resize(image_rgb, (width, height), interpolation=cv2.INTER_AREA)
    return resized


def get_train_transform(image_size=(480, 640)):
    """训练阶段固定尺寸 Resize 预处理。"""
    def transform(image_rgb):
        resized = _resize_rgb_image(image_rgb, image_size)
        return _ndarray_to_tensor(resized)

    return transform


def get_infer_transform():
    """推理阶段保持原图尺寸预处理。"""
    return None


def _torch_load_compat(weight_path, map_location, weights_only=True):
    """兼容新版 torch 的 weights_only 参数。"""
    kwargs = {'map_location': map_location}
    sig = inspect.signature(torch.load)
    if 'weights_only' in sig.parameters:
        kwargs['weights_only'] = weights_only
    return torch.load(weight_path, **kwargs)


def _gaussian_window(window_size, sigma, channels, device):
    """构造用于可微 SSIM 的高斯窗口。"""
    coords = torch.arange(window_size, dtype=torch.float32, device=device) - window_size // 2
    g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    g = (g / g.sum()).unsqueeze(1)
    window_2d = (g @ g.t()).unsqueeze(0).unsqueeze(0)
    return window_2d.expand(channels, 1, window_size, window_size).contiguous()


def ssim_loss(pred, target, window_size=11, sigma=1.5):
    """可微 SSIM 损失（返回 1 - SSIM），保护结构与细节，抑制模糊失真。"""
    channels = pred.size(1)
    window = _gaussian_window(window_size, sigma, channels, pred.device)
    pad = window_size // 2

    mu1 = torch.nn.functional.conv2d(pred, window, padding=pad, groups=channels)
    mu2 = torch.nn.functional.conv2d(target, window, padding=pad, groups=channels)
    mu1_sq, mu2_sq, mu1_mu2 = mu1 ** 2, mu2 ** 2, mu1 * mu2

    sigma1_sq = torch.nn.functional.conv2d(pred * pred, window, padding=pad, groups=channels) - mu1_sq
    sigma2_sq = torch.nn.functional.conv2d(target * target, window, padding=pad, groups=channels) - mu2_sq
    sigma12 = torch.nn.functional.conv2d(pred * target, window, padding=pad, groups=channels) - mu1_mu2

    C1, C2 = 0.01 ** 2, 0.03 ** 2
    ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / \
               ((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2))
    return 1.0 - ssim_map.mean()


def color_constancy_loss(pred):
    """颜色恒常性损失：约束 RGB 通道均值接近，抑制整体偏色失真。"""
    mean_rgb = torch.mean(pred, dim=[2, 3])  # (B, 3)
    mr, mg, mb = mean_rgb[:, 0], mean_rgb[:, 1], mean_rgb[:, 2]
    d_rg = (mr - mg) ** 2
    d_rb = (mr - mb) ** 2
    d_gb = (mg - mb) ** 2
    return torch.sqrt(d_rg + d_rb + d_gb + 1e-8).mean()


class DehazeLoss(nn.Module):
    """组合损失：L1 + SSIM 结构损失 + 颜色恒常性损失。

    单纯 MSE 会带来模糊与偏色，这里综合像素、结构、色彩三方面，
    直接针对「失真严重」问题优化。
    """

    def __init__(self, w_l1=1.0, w_ssim=0.5, w_color=0.1):
        super().__init__()
        self.w_l1 = w_l1
        self.w_ssim = w_ssim
        self.w_color = w_color
        self.l1 = nn.L1Loss()

    def forward(self, pred, target):
        loss_l1 = self.l1(pred, target)
        loss_ssim = ssim_loss(pred, target)
        loss_color = color_constancy_loss(pred)
        total = self.w_l1 * loss_l1 + self.w_ssim * loss_ssim + self.w_color * loss_color
        return total, loss_l1, loss_ssim, loss_color


def train_aod_net(data_dir, save_dir='weights', epochs=50, batch_size=8, lr=1e-4):
    """训练 AOD-Net，并按要求每 10 轮保存权重，最终输出 aod_final.pth。"""
    data_dir = os.path.abspath(data_dir)
    save_dir = os.path.abspath(save_dir)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"[AOD-Net] 使用设备: {device}")

    transform = get_train_transform()
    try:
        train_dataset = RESIDEDataset(data_dir, mode='train', transform=transform)
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0)
    except Exception as exc:
        print(f"[AOD-Net] 数据集加载失败: {exc}")
        return None

    model = AODNet().to(device)
    print_model_summary(model)

    criterion = DehazeLoss().to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    os.makedirs(save_dir, exist_ok=True)
    print(f"[AOD-Net] 开始训练，共 {epochs} 轮，批次大小 {batch_size}")

    for epoch in range(1, epochs + 1):
        model.train()
        epoch_loss = 0.0

        for batch_idx, (hazy, clear) in enumerate(train_loader, start=1):
            hazy = hazy.to(device)
            clear = clear.to(device)

            optimizer.zero_grad()
            output = model(hazy)
            loss, loss_l1, loss_ssim, loss_color = criterion(output, clear)
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()

            if batch_idx % 20 == 0 or batch_idx == len(train_loader):
                avg_loss = epoch_loss / batch_idx
                print(f"[AOD-Net] Epoch {epoch}/{epochs}, Batch {batch_idx}/{len(train_loader)}, "
                      f"Loss: {avg_loss:.6f} (L1={loss_l1.item():.4f}, "
                      f"SSIM={loss_ssim.item():.4f}, Color={loss_color.item():.4f})")

        avg_epoch_loss = epoch_loss / len(train_loader)
        print(f"[AOD-Net] Epoch {epoch}/{epochs} 完成，平均 Loss: {avg_epoch_loss:.6f}")
        scheduler.step()

        if epoch % 10 == 0 or epoch == epochs:
            save_path = os.path.join(save_dir, f'aod_epoch_{epoch}.pth')
            torch.save(model.state_dict(), save_path)
            print(f"[AOD-Net] 权重已保存: {save_path}")

    final_path = os.path.join(save_dir, 'aod_final.pth')
    torch.save(model.state_dict(), final_path)
    compat_path = os.path.join(save_dir, 'aod_net_final.pth')
    torch.save(model.state_dict(), compat_path)
    print(f"[AOD-Net] 训练完成，正式权重保存: {final_path}")
    print(f"[AOD-Net] 兼容权重保存: {compat_path}")

    return model


def load_aod_net(weight_path, device=None):
    """加载权重文件，兼容新版 torch weights_only 参数，并提供清晰提示。"""
    if not os.path.exists(weight_path):
        print(f"[AOD-Net] 权重文件不存在: {weight_path}")
        return None

    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    model = AODNet().to(device)
    print(f"[AOD-Net] 正在加载权重: {weight_path}")

    try:
        state_dict = _torch_load_compat(weight_path, map_location=device, weights_only=True)
        if isinstance(state_dict, dict):
            model.load_state_dict(state_dict)
        else:
            raise RuntimeError("加载得到的不是 state_dict")
    except Exception as first_error:
        print(f"[AOD-Net] 直接加载失败: {first_error}")
        try:
            state_dict = _torch_load_compat(weight_path, map_location=device, weights_only=False)
            if isinstance(state_dict, dict) and 'state_dict' in state_dict:
                state_dict = state_dict['state_dict']
            if isinstance(state_dict, dict):
                model.load_state_dict(state_dict)
            else:
                raise RuntimeError("无法识别 checkpoint 格式")
        except Exception as second_error:
            print(f"[AOD-Net] 权重加载失败，请确认文件格式与模型结构是否一致: {second_error}")
            return None

    model = model.to(device)
    model.eval()
    print(f"[AOD-Net] 权重加载成功: {weight_path}")
    print(f"[AOD-Net] 推理设备: {device}")
    return model


def load_aod_net_improved(weight_path, device=None):
    """加载 AOD-Net 改进算法模型。

    主干卷积/归一化层与原 AOD-Net 同名，直接复用已有权重文件；
    新增的细节增强模块没有对应权重时使用内置的"温和细节增强"初始化值，
    无需重新训练即可推理。旧版权重中的特征增强模块参数会被自动忽略。
    """
    if not os.path.exists(weight_path):
        print(f"[AOD-Net改进] 权重文件不存在: {weight_path}")
        return None

    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # 优先使用微调过的改进模型权重；不存在则退回原权重文件（仅复用主干）
    improved_weight = os.path.join(os.path.dirname(weight_path), 'aod_net_improved_final.pth')
    if os.path.exists(improved_weight):
        print(f"[AOD-Net改进] 检测到微调权重，优先使用: {improved_weight}")
        weight_path = improved_weight

    model = AODNetImproved().to(device)
    print(f"[AOD-Net改进] 正在加载权重: {weight_path}")

    try:
        state_dict = _torch_load_compat(weight_path, map_location=device, weights_only=True)
        if not isinstance(state_dict, dict):
            raise RuntimeError("加载得到的不是 state_dict")
        # strict=False：主干权重加载，新增模块保留初始化值
        missing, unexpected = model.load_state_dict(state_dict, strict=False)
        if missing:
            print(f"[AOD-Net改进] 主干权重已复用，新增模块（细节增强）使用内置初始化")
            print(f"[AOD-Net改进] 新增模块参数键 {len(missing)} 个（预期内），忽略无关键 {len(unexpected)} 个")
        else:
            print(f"[AOD-Net改进] 微调权重完整加载（含细节增强模块）")
    except Exception as load_error:
        print(f"[AOD-Net改进] 权重加载失败: {load_error}")
        return None

    model = model.to(device)
    model.eval()
    print(f"[AOD-Net改进] 模型就绪，推理设备: {device}")
    return model


def finetune_improved_modules(data_dir='RESIDE', weight_path='weights/aod_net_final.pth',
                              save_path='weights/aod_net_improved_final.pth',
                              epochs=200, batch_size=2, lr=1e-3, image_size=(480, 640)):
    """微调 AOD-Net 改进算法的新增模块（细节增强 + 特征增强）。

    策略：
      1. 主干（conv1~conv5 / norm1~norm4）加载已有权重并冻结，不参与训练；
      2. 只训练新增模块参数（约 45 个参数张量，参数量小，CPU 也可快速完成）；
      3. 数据用 RESIDEDataset（data_dir/train/hazy + clear 成对图）；
      4. 训练完成后保存完整 state_dict 到 save_path，
       load_aod_net_improved 会优先加载该文件。
    """
    data_dir = os.path.abspath(data_dir)
    weight_path = os.path.abspath(weight_path)
    save_path = os.path.abspath(save_path)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"[AOD-Net改进微调] 使用设备: {device}")

    # 数据集：固定尺寸 Resize 训练
    transform = get_train_transform(image_size)
    try:
        dataset = RESIDEDataset(data_dir, mode='train', transform=transform)
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=0)
    except Exception as exc:
        print(f"[AOD-Net改进微调] 数据集加载失败: {exc}")
        return None

    # 构建改进模型并复用主干权重
    model = AODNetImproved().to(device)
    if os.path.exists(weight_path):
        state_dict = _torch_load_compat(weight_path, map_location=device, weights_only=True)
        model.load_state_dict(state_dict, strict=False)
        print(f"[AOD-Net改进微调] 主干权重已加载: {weight_path}")
    else:
        print(f"[AOD-Net改进微调] 未找到主干权重 {weight_path}，主干使用随机初始化")

    # 冻结主干，只优化新增模块
    trunk_keys = ('conv1', 'conv2', 'conv3', 'conv4', 'conv5',
                  'norm1', 'norm2', 'norm3', 'norm4')
    module_params = []
    frozen = 0
    for name, param in model.named_parameters():
        if name.split('.')[0] in trunk_keys:
            param.requires_grad = False
            frozen += param.numel()
        else:
            param.requires_grad = True
            module_params.append(param)
    print(f"[AOD-Net改进微调] 冻结主干参数 {frozen:,} 个，待训练新增模块参数 "
          f"{sum(p.numel() for p in module_params):,} 个")

    criterion = DehazeLoss().to(device)
    optimizer = optim.Adam(module_params, lr=lr)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    model.train()
    print(f"[AOD-Net改进微调] 开始微调，共 {epochs} 轮，批次大小 {batch_size}")

    for epoch in range(1, epochs + 1):
        epoch_loss = 0.0
        for batch_idx, (hazy, clear) in enumerate(loader, start=1):
            hazy = hazy.to(device)
            clear = clear.to(device)

            optimizer.zero_grad()
            output = model(hazy)
            loss, loss_l1, loss_ssim, loss_color = criterion(output, clear)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()

        scheduler.step()
        if epoch % 20 == 0 or epoch == 1 or epoch == epochs:
            avg_loss = epoch_loss / len(loader)
            print(f"[AOD-Net改进微调] Epoch {epoch}/{epochs}, 平均 Loss: {avg_loss:.6f}")

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    torch.save(model.state_dict(), save_path)
    print(f"[AOD-Net改进微调] 微调完成，权重已保存: {save_path}")
    return model


def _prepare_input_tensor(img_bgr):
    """把 BGR 图像转换为模型输入张量。"""
    img_bgr = _to_bgr_uint8(img_bgr)
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    img_tensor = torch.from_numpy(img_rgb.transpose(2, 0, 1)).unsqueeze(0).float()
    return img_tensor


def _post_color_protect(input_bgr, output_bgr, gray_world=True, luminance_anchor=True, strength=0.6):
    """推理端色彩/亮度保护，缓解模型输出的偏色、过曝、死黑失真。

    - gray_world: 灰世界白平衡，把 RGB 通道均值拉平，去除整体色偏；
    - luminance_anchor: 亮度锚定，把输出整体亮度向输入靠拢一部分，防止过曝/过暗；
    - strength: 校正强度 [0,1]，0 表示不校正，1 表示完全校正。
    """
    out = output_bgr.astype(np.float32)

    if gray_world:
        means = out.reshape(-1, 3).mean(axis=0) + 1e-6
        gray = means.mean()
        gain = gray / means
        # 按强度插值，避免过度校正
        gain = 1.0 + (gain - 1.0) * strength
        gain = np.clip(gain, 0.7, 1.4)
        out = out * gain[None, None, :]

    if luminance_anchor:
        in_l = cv2.cvtColor(_to_bgr_uint8(input_bgr), cv2.COLOR_BGR2GRAY).astype(np.float32).mean()
        out_l = cv2.cvtColor(np.clip(out, 0, 255).astype(np.uint8), cv2.COLOR_BGR2GRAY).astype(np.float32).mean() + 1e-6
        # 去雾后通常应比原图亮，这里只做温和锚定，防止极端偏亮/偏暗
        target_l = 0.5 * in_l + 0.5 * out_l
        l_gain = 1.0 + (target_l / out_l - 1.0) * strength
        l_gain = np.clip(l_gain, 0.6, 1.5)
        out = out * l_gain

    return np.clip(out, 0, 255).astype(np.uint8)


def dehaze_aod_net(model, img_bgr, color_protect=True, protect_strength=0.6):
    """AOD-Net 去雾推理，输入为 OpenCV 读取的 BGR 图像，输出仍为 BGR 图像。

    color_protect: 是否启用推理端色彩/亮度保护，缓解失真；
    protect_strength: 保护强度 [0,1]，默认 0.6。
    """
    if model is None:
        raise ValueError("模型未加载")

    img_bgr = _to_bgr_uint8(img_bgr)
    device = next(model.parameters()).device
    img_tensor = _prepare_input_tensor(img_bgr).to(device)

    with torch.no_grad():
        output = model(img_tensor)

    output = output.squeeze(0).cpu().numpy().transpose(1, 2, 0)
    output = np.clip(output, 0.0, 1.0)
    output = (output * 255.0).round().astype(np.uint8)
    output_rgb = output
    output_bgr = cv2.cvtColor(output_rgb, cv2.COLOR_RGB2BGR)

    if color_protect:
        output_bgr = _post_color_protect(img_bgr, output_bgr, strength=protect_strength)

    return output_bgr


def _ensure_unique_path(path):
    base, ext = os.path.splitext(path)
    candidate = path
    counter = 1
    while os.path.exists(candidate):
        candidate = f"{base}_{counter}{ext}"
        counter += 1
    return candidate


def save_result_image(input_bgr, output_bgr, output_path):
    """保存单张结果，并附带输入/输出对比图。"""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    output_path = _ensure_unique_path(output_path)
    # 使用支持中文路径的保存方式，失败再回退到 PIL
    ok = _imwrite_unicode(output_path, output_bgr)
    if not ok:
        try:
            Image.fromarray(cv2.cvtColor(output_bgr, cv2.COLOR_BGR2RGB)).save(output_path)
            ok = True
        except Exception as e:
            raise IOError(f"保存图片失败: {output_path} ({e})")

    compare_path = os.path.splitext(output_path)[0] + '_compare.png'
    compare_path = _ensure_unique_path(compare_path)
    canvas = np.concatenate([input_bgr, output_bgr], axis=1)
    ok2 = _imwrite_unicode(compare_path, canvas)
    if not ok2:
        try:
            Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)).save(compare_path)
            ok2 = True
        except Exception as e:
            print(f"[AOD-Net] 对比图保存失败: {compare_path} ({e})")

    print(f"[AOD-Net] 结果已保存: {output_path}")
    if ok2:
        print(f"[AOD-Net] 对比图已保存: {compare_path}")
    return output_path, compare_path


def infer_single_image(model, image_path, output_dir='output', output_name=None):
    """读取本地雾图，进行单张推理并保存结果，统计耗时。"""
    if model is None:
        raise ValueError("模型未加载")
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"图片不存在: {image_path}")
    img_bgr = _imread_unicode(image_path, cv2.IMREAD_COLOR)
    if img_bgr is None:
        raise ValueError(f"读取图片失败: {image_path}")

    start = time.perf_counter()
    output_bgr = dehaze_aod_net(model, img_bgr)
    elapsed_ms = (time.perf_counter() - start) * 1000.0

    base_name = os.path.splitext(os.path.basename(image_path))[0] if output_name is None else output_name
    output_path = os.path.join(output_dir, f'{base_name}_aod_dehazed.png')
    save_result_image(img_bgr, output_bgr, output_path)
    print(f"[AOD-Net] 推理耗时: {elapsed_ms:.2f} ms")
    return output_bgr, output_path, elapsed_ms


def evaluate_aod_net(model, data_dir, mode='test'):
    """自动遍历测试集图像，批量计算平均 PSNR、SSIM。"""
    if model is None:
        raise ValueError("模型未加载")

    try:
        test_dataset = RESIDEDataset(data_dir, mode=mode, transform=get_train_transform())
        test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False, num_workers=0)
    except Exception as exc:
        print(f"[AOD-Net] 测试集加载失败: {exc}")
        return None

    device = next(model.parameters()).device
    model.eval()
    total_psnr = 0.0
    total_ssim = 0.0

    with torch.no_grad():
        for hazy, clear in test_loader:
            hazy = hazy.to(device)
            clear = clear.to(device)
            output = model(hazy)

            output_np = output.squeeze(0).cpu().numpy().transpose(1, 2, 0)
            output_np = np.clip(output_np, 0.0, 1.0)
            output_np = (output_np * 255.0).round().astype(np.uint8)

            clear_np = clear.squeeze(0).cpu().numpy().transpose(1, 2, 0)
            clear_np = np.clip(clear_np, 0.0, 1.0)
            clear_np = (clear_np * 255.0).round().astype(np.uint8)

            total_psnr += compute_psnr(output_np, clear_np)
            total_ssim += compute_ssim(output_np, clear_np)

    avg_psnr = total_psnr / len(test_loader)
    avg_ssim = total_ssim / len(test_loader)
    print(f"[AOD-Net] 测试集评估完成: 平均 PSNR = {avg_psnr:.2f} dB, 平均 SSIM = {avg_ssim:.4f}")
    return avg_psnr, avg_ssim


def main(mode='train', data_dir='.', weights_path='weights/aod_final.pth', input_image='images/OIP-C.bmp', output_dir='output', epochs=50, batch_size=8, lr=1e-4):
    """三段可切换示例：训练、加载权重推理、测试集评估。"""
    script_dir = os.path.dirname(os.path.abspath(__file__))

    def resolve_path(path):
        if os.path.isabs(path):
            return path
        return os.path.join(script_dir, path)

    data_dir = resolve_path(data_dir)
    weights_path = resolve_path(weights_path)
    input_image = resolve_path(input_image)
    output_dir = resolve_path(output_dir)

    if mode == 'train':
        print("[AOD-Net] 入口模式: 训练")
        train_aod_net(data_dir=data_dir, save_dir=os.path.dirname(weights_path) or os.path.join(script_dir, 'weights'), epochs=epochs, batch_size=batch_size, lr=lr)
    elif mode == 'finetune':
        print("[AOD-Net] 入口模式: 改进算法模块微调（冻结主干，只训细节增强/特征增强模块）")
        finetune_improved_modules(data_dir=data_dir,
                                  weight_path=weights_path,
                                  save_path=os.path.join(os.path.dirname(weights_path), 'aod_net_improved_final.pth'),
                                  epochs=epochs, batch_size=batch_size, lr=lr)
    elif mode in {'infer', 'infer_single'}:
        print("[AOD-Net] 入口模式: 加载权重并单图推理")
        model = load_aod_net(weights_path)
        if model is None:
            return None
        infer_single_image(model, image_path=input_image, output_dir=output_dir)
    elif mode == 'evaluate':
        print("[AOD-Net] 入口模式: 测试集评估")
        model = load_aod_net(weights_path)
        if model is None:
            return None
        evaluate_aod_net(model, data_dir=data_dir)
    else:
        raise ValueError(f"未知模式: {mode}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='AOD-Net training/inference/evaluation entrypoint')
    parser.add_argument('--mode', choices=['train', 'finetune', 'infer', 'evaluate'], default='train', help='运行模式')
    parser.add_argument('--data-dir', default='.', help='数据集根目录，包含 train/test 子目录')
    parser.add_argument('--weights', default='weights/aod_final.pth', help='权重文件路径，推理前必须先加载')
    parser.add_argument('--input-image', default='images/OIP-C.bmp', help='单张推理输入图片路径')
    parser.add_argument('--output-dir', default='output', help='输出结果目录')
    parser.add_argument('--epochs', type=int, default=50, help='训练轮数')
    parser.add_argument('--batch-size', type=int, default=8, help='训练批次大小')
    parser.add_argument('--lr', type=float, default=1e-4, help='学习率')
    args = parser.parse_args()

    main(mode=args.mode, data_dir=args.data_dir, weights_path=args.weights, input_image=args.input_image, output_dir=args.output_dir, epochs=args.epochs, batch_size=args.batch_size, lr=args.lr)



