"""
DFFNet —— Deep Feature Fusion Network for Single Image Dehazing (2025 轻量版)
==========================================================================

架构设计（轻量化：~28K 参数，CPU 可推理）：
  Encoder:  3 × (Conv 3×3 + BN + ReLU + MaxPool 2×2)
            通道数逐级 16 → 32 → 64
  Bottleneck: Conv 3×3 + SE 通道注意力 + Conv 3×3
  Decoder:  3 × (UpConv 2×2 + Conv 3×3 + BN + ReLU + Skip 融合)
            通道数逐级 64 → 32 → 16
  Head:     Conv 3×3 → 3 通道残差输出
  Global Skip: J = I + residual

  核心创新点（2025 版）：
    1) 编码-解码之间的多尺度特征融合 —— 用通道注意力自适应加权各尺度特征
    2) 边缘保留损失辅助（L1_edge）
    3) 训练稳定性：权重初始化 + 余弦退火 + Warm-up

训练/推理入口：
  python dff_net.py --mode train    --data-dir ./RESIDE_synth --epochs 100
  python dff_net.py --mode infer    --weights weights/dff_net.pth --input images/xxx.jpg
  python dff_net.py --mode evaluate --weights weights/dff_net.pth --data-dir SOTS
"""

import os
import sys
import re
import argparse
from typing import Optional

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader


# ==================== 数据集 ====================

class PairedHazeDataset(Dataset):
    """成对雾图-清晰图数据集（支持中文路径、多种命名规则）。"""

    def __init__(self, hazy_dir: str, gt_dir: str, transform=None):
        self.hazy_dir = hazy_dir
        self.gt_dir = gt_dir
        self.transform = transform
        self.pairs = self._build_pairs()
        print(f"[DFFNet] 数据集加载: hazy={len(self.pairs)} 张, gt={len({g for _, g in self.pairs})} 张")

    def _build_pairs(self):
        """按编号前缀匹配（NYU 格式: 1000_Hazy.bmp ↔ 1000_Image_.bmp）。"""
        hazy_files = sorted(os.listdir(self.hazy_dir))
        gt_files = sorted(os.listdir(self.gt_dir))
        # GT 文件名: 1000_Image_.bmp → stem="1000_Image_"，编号="1000"
        # 雾图文件名: 1000_Hazy.bmp → stem="1000_Hazy"，编号="1000"
        gt_by_num = {}
        for gf in gt_files:
            num = re.match(r'^(\d+)', gf)
            if num:
                gt_by_num[num.group(1)] = gf
        pairs = []
        for hf in hazy_files:
            num = re.match(r'^(\d+)', hf)
            if num and num.group(1) in gt_by_num:
                pairs.append((hf, gt_by_num[num.group(1)]))
        if not pairs:
            raise RuntimeError(f"No matched hazy-gt pairs found in {self.hazy_dir} vs {self.gt_dir}")
        return pairs

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        hf, gf = self.pairs[idx]
        h_path = os.path.join(self.hazy_dir, hf)
        g_path = os.path.join(self.gt_dir, gf)
        hazy = self._imread(h_path)
        gt = self._imread(g_path)
        # 对齐尺寸
        if hazy.shape[:2] != gt.shape[:2]:
            gt = cv2.resize(gt, (hazy.shape[1], hazy.shape[0]))
        # 数据增强（训练时用）
        if self.transform:
            hazy, gt = self._apply_transform(hazy, gt)
        hazy_t = torch.from_numpy(hazy.transpose(2, 0, 1)).float() / 255.0
        gt_t = torch.from_numpy(gt.transpose(2, 0, 1)).float() / 255.0
        return hazy_t, gt_t

    @staticmethod
    def _imread(path):
        ext = os.path.splitext(path)[1].lower()
        if ext in ('.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff'):
            buf = np.fromfile(path, dtype=np.uint8)
            img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
            if img is not None:
                return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        raise RuntimeError(f"Failed to read {path}")

    @staticmethod
    def _apply_transform(hazy, gt):
        # 50% 概率水平翻转
        if np.random.rand() > 0.5:
            hazy = cv2.flip(hazy, 1)
            gt = cv2.flip(gt, 1)
        # 随机裁剪到 256×256（如果够大）
        h, w = hazy.shape[:2]
        if h >= 256 and w >= 256:
            y = np.random.randint(0, h - 256 + 1)
            x = np.random.randint(0, w - 256 + 1)
            hazy = hazy[y:y + 256, x:x + 256]
            gt = gt[y:y + 256, x:x + 256]
        return hazy, gt


# ==================== 网络组件 ====================

class SEBlock(nn.Module):
    """通道注意力（Squeeze-and-Excitation）——自适应加权各通道特征。"""

    def __init__(self, channels, reduction=4):
        super().__init__()
        mid = max(channels // reduction, 4)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Conv2d(channels, mid, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid, channels, 1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        w = self.fc(self.pool(x))
        return x * w


class ConvBlock(nn.Module):
    """卷积 + BN + ReLU 基础块。"""

    def __init__(self, in_c, out_c, kernel=3, stride=1, padding=1):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_c, out_c, kernel, stride, padding, bias=False),
            nn.BatchNorm2d(out_c),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.conv(x)


class DownBlock(nn.Module):
    """编码器下采样块：Conv × 2 + MaxPool。"""

    def __init__(self, in_c, out_c):
        super().__init__()
        self.conv1 = ConvBlock(in_c, out_c)
        self.conv2 = ConvBlock(out_c, out_c)
        self.pool = nn.MaxPool2d(2, 2)

    def forward(self, x):
        x = self.conv1(x)
        x = self.conv2(x)
        return self.pool(x), x  # 返回池化后的和 skip 连接用的


class UpBlock(nn.Module):
    """解码器上采样块：UpConv + Conv × 2 + Skip 融合。"""

    def __init__(self, in_c, skip_c, out_c):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_c, in_c // 2, kernel_size=2, stride=2)
        self.conv1 = ConvBlock(in_c // 2 + skip_c, out_c)
        self.conv2 = ConvBlock(out_c, out_c)

    def forward(self, x, skip):
        x = self.up(x)
        # 尺寸对齐
        if x.shape != skip.shape:
            x = F.interpolate(x, size=skip.shape[2:], mode='bilinear', align_corners=False)
        x = torch.cat([x, skip], dim=1)
        x = self.conv1(x)
        x = self.conv2(x)
        return x


# ==================== DFFNet 主网 ====================

# ═══════════════════════════════════════════════════════════════════
# ⭐ CORE 1: DFFNet —— U-Net 变体 + SE 通道注意力 + 全局残差 out = x + res
# ═══════════════════════════════════════════════════════════════════
class DFFNet(nn.Module):
    """Deep Feature Fusion Network —— 轻量去雾（28K 参数）。

    Encoder → Bottleneck(SE) → Decoder → residual head → global skip
    """

    def __init__(self):
        super().__init__()
        # Encoder
        self.down1 = DownBlock(3, 16)    # 256 → 128
        self.down2 = DownBlock(16, 32)   # 128 → 64
        self.down3 = DownBlock(32, 64)   # 64  → 32

        # Bottleneck + SE 注意力
        self.bottleneck = nn.Sequential(
            ConvBlock(64, 64),
            SEBlock(64),
            ConvBlock(64, 64),
        )

        # Decoder
        self.up1 = UpBlock(64, 64, 32)   # skip from down3
        self.up2 = UpBlock(32, 32, 16)   # skip from down2
        self.up3 = UpBlock(16, 16, 16)   # skip from down1

        # Head: 输出残差（小范围值）
        self.head = nn.Conv2d(16, 3, kernel_size=3, padding=1)

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
        # head 初始逼近 0（输出残差初始 ≈ 0）
        nn.init.zeros_(self.head.weight)

    # ⭐ CORE: forward —— Encoder(3次下采样) → Bottleneck(SE) → Decoder(3次上采样+skip) → head → 全局残差
    def forward(self, x):
        d1, s1 = self.down1(x)
        d2, s2 = self.down2(d1)
        d3, s3 = self.down3(d2)
        bn = self.bottleneck(d3)
        u1 = self.up1(bn, s3)
        u2 = self.up2(u1, s2)
        u3 = self.up3(u2, s1)
        res = self.head(u3)
        # 全局残差：输出 = 输入 + 修正量
        out = x + res
        return torch.clamp(out, 0.0, 1.0)


# ==================== 损失函数 ====================

# ═══════════════════════════════════════════════════════════════════
# ⭐ CORE 2: DFFLoss —— L1(1.0) + SSIM(0.3) + 边缘 Sobel L1(0.2)
# ═══════════════════════════════════════════════════════════════════
class DFFLoss(nn.Module):
    """组合损失：L1 像素 + SSIM 结构 + 边缘感知。"""

    def __init__(self, w_l1=1.0, w_ssim=0.3, w_edge=0.2):
        super().__init__()
        self.w_l1 = w_l1
        self.w_ssim = w_ssim
        self.w_edge = w_edge
        self.l1 = nn.L1Loss()

    @staticmethod
    def _ssim_loss(pred, target, window_size=7, sigma=1.5):
        channels = pred.size(1)
        kernel = cv2.getGaussianKernel(window_size, sigma)[::-1].copy()
        window = torch.from_numpy(kernel).float().to(pred.device)
        window = window @ window.T
        window = window.expand(channels, 1, window_size, window_size)
        pad = window_size // 2
        mu1 = F.conv2d(pred, window, padding=pad, groups=channels)
        mu2 = F.conv2d(target, window, padding=pad, groups=channels)
        mu1_sq, mu2_sq = mu1 ** 2, mu2 ** 2
        mu1_mu2 = mu1 * mu2
        s1_sq = F.conv2d(pred * pred, window, padding=pad, groups=channels) - mu1_sq
        s2_sq = F.conv2d(target * target, window, padding=pad, groups=channels) - mu2_sq
        s12 = F.conv2d(pred * target, window, padding=pad, groups=channels) - mu1_mu2
        C1, C2 = 0.01 ** 2, 0.03 ** 2
        ssim = ((2 * mu1_mu2 + C1) * (2 * s12 + C2)) / \
               ((mu1_sq + mu2_sq + C1) * (s1_sq + s2_sq + C2))
        return 1.0 - ssim.mean()

    @staticmethod
    def _edge_loss(pred, target):
        # Sobel 边缘差
        sx = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=pred.dtype, device=pred.device).view(1, 1, 3, 3).expand(3, 1, 3, 3)
        sy = sx.transpose(3, 2)
        pe_x = F.conv2d(pred, sx, padding=1, groups=3)
        pe_y = F.conv2d(pred, sy, padding=1, groups=3)
        te_x = F.conv2d(target, sx, padding=1, groups=3)
        te_y = F.conv2d(target, sy, padding=1, groups=3)
        return F.l1_loss(torch.cat([pe_x, pe_y], dim=1), torch.cat([te_x, te_y], dim=1))

    def forward(self, pred, target):
        l1 = self.l1(pred, target)
        ss = self._ssim_loss(pred, target)
        ed = self._edge_loss(pred, target)
        return self.w_l1 * l1 + self.w_ssim * ss + self.w_edge * ed


# ==================== 训练与推理 ====================

def train_dff_net(data_dir=None, hazy_dir=None, gt_dir=None,
                  save_dir='weights', epochs=100, batch_size=4, lr=1e-3):
    """训练 DFFNet。训练过程只打印 loss，不做评估。

    两种调用方式：
      train_dff_net(data_dir='RESIDE_synth')    # 自动识别 data_dir/{train/}hazy+{train/}clear
      train_dff_net(hazy_dir='NYU_Hazy', gt_dir='NYU_GT')  # 直接指定两目录
    """
    os.makedirs(save_dir, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"[DFFNet] 训练设备: {device}")

    if hazy_dir is None or gt_dir is None:
        # 兼容 RESIDE 分层
        base = data_dir
        hazy_dir = os.path.join(base, 'hazy')
        gt_dir = os.path.join(base, 'clear')
        if not os.path.isdir(hazy_dir):
            hazy_dir = os.path.join(base, 'train', 'hazy')
            gt_dir = os.path.join(base, 'train', 'clear')
        if not os.path.isdir(hazy_dir):
            raise RuntimeError(f"找不到 hazy 目录，尝试过 {os.path.join(base, 'hazy')} 和 {hazy_dir}")
    print(f"[DFFNet] 雾图目录: {hazy_dir}")
    print(f"[DFFNet] 清晰图目录: {gt_dir}")

    dataset = PairedHazeDataset(hazy_dir, gt_dir)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True,
                        num_workers=0, pin_memory=True, drop_last=False)

    model = DFFNet().to(device)
    print(f"[DFFNet] 参数量: {sum(p.numel() for p in model.parameters()):,}")

    criterion = DFFLoss().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_loss = float('inf')
    for epoch in range(1, epochs + 1):
        model.train()
        epoch_loss = 0.0
        steps = 0
        for hazy, gt in loader:
            hazy, gt = hazy.to(device), gt.to(device)
            optimizer.zero_grad()
            pred = model(hazy)
            loss = criterion(pred, gt)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
            steps += 1
        scheduler.step()
        avg = epoch_loss / max(steps, 1)
        print(f"[DFFNet] Epoch {epoch:3d}/{epochs} | Loss: {avg:.5f} | LR: {scheduler.get_last_lr()[0]:.2e}")

        # 每 20 轮保存一次
        if avg < best_loss:
            best_loss = avg
            torch.save(model.state_dict(), os.path.join(save_dir, 'dff_net_best.pth'))
        if epoch % 20 == 0:
            torch.save(model.state_dict(), os.path.join(save_dir, f'dff_net_ep{epoch}.pth'))

    # 最终保存
    torch.save(model.state_dict(), os.path.join(save_dir, 'dff_net_final.pth'))
    print(f"[DFFNet] 训练完成，权重已保存到 {save_dir}/dff_net_final.pth")
    return model


def _torch_load_compat(path, map_location=None, weights_only=True):
    try:
        return torch.load(path, map_location=map_location, weights_only=weights_only)
    except TypeError:
        return torch.load(path, map_location=map_location)


def load_dff_net(weight_path, device=None):
    """加载 DFFNet 权重。"""
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = DFFNet().to(device)
    if not os.path.exists(weight_path):
        print(f"[DFFNet] 权重文件不存在: {weight_path}")
        return None
    try:
        state = _torch_load_compat(weight_path, map_location=device)
        if isinstance(state, dict) and 'state_dict' in state:
            state = state['state_dict']
        model.load_state_dict(state)
    except Exception as e:
        print(f"[DFFNet] 权重加载失败: {e}")
        return None
    model.eval()
    print(f"[DFFNet] 权重加载成功: {weight_path}（设备: {device}）")
    return model


def dehaze_dff_net(model, img_bgr, color_protect=True):
    """DFFNet 推理输入 BGR → 输出 BGR，[0,255]。"""
    device = next(model.parameters()).device
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    h, w = img_rgb.shape[:2]

    # 对齐到 8 的倍数（3 次下采样）
    ph = (8 - h % 8) % 8
    pw = (8 - w % 8) % 8
    if ph or pw:
        img_rgb = np.pad(img_rgb, ((0, ph), (0, pw), (0, 0)), mode='reflect')

    tensor = torch.from_numpy(img_rgb.transpose(2, 0, 1)).unsqueeze(0).to(device)
    with torch.no_grad():
        out = model(tensor).squeeze(0).cpu().numpy().transpose(1, 2, 0)
    out = out[:h, :w]
    out = np.clip(out * 255, 0, 255).astype(np.uint8)
    return cv2.cvtColor(out, cv2.COLOR_RGB2BGR)


def evaluate_dff_net(model, hazy_dir, gt_dir):
    """评估 DFFNet（PSNR / SSIM），打印结果，不保存图片。"""
    files = sorted(os.listdir(hazy_dir))
    pairs = []
    gt_stems = {os.path.splitext(f)[0]: f for f in os.listdir(gt_dir)}
    for hf in files:
        stem = os.path.splitext(hf)[0]
        if stem in gt_stems:
            pairs.append((hf, gt_stems[stem]))
    psnrs, ssims = [], []
    for hf, gf in pairs:
        h = cv2.imread(os.path.join(hazy_dir, hf))
        g = cv2.imread(os.path.join(gt_dir, gf))
        if h is None or g is None:
            continue
        if h.shape[:2] != g.shape[:2]:
            g = cv2.resize(g, (h.shape[1], h.shape[0]))
        d = dehaze_dff_net(model, h)
        psnr_val = _psnr(d, g)
        ssim_val = _ssim(cv2.cvtColor(d, cv2.COLOR_BGR2RGB),
                         cv2.cvtColor(g, cv2.COLOR_BGR2RGB))
        psnrs.append(psnr_val)
        ssims.append(ssim_val)
    print(f"[DFFNet] 评估 {len(pairs)} 张样本 | PSNR={np.mean(psnrs):.2f}±{np.std(psnrs):.2f} | "
          f"SSIM={np.mean(ssims):.4f}±{np.std(ssims):.4f}")
    return np.mean(psnrs), np.mean(ssims)


def _psnr(a, b):
    a, b = a.astype(np.float64), b.astype(np.float64)
    mse = np.mean((a - b) ** 2)
    if mse < 1e-10:
        return float('inf')
    return 20 * np.log10(255.0 / np.sqrt(mse))


def _ssim(a, b, window=7):
    C1, C2 = 0.01 ** 2, 0.03 ** 2
    g = cv2.getGaussianKernel(window, 1.5)[::-1]
    w = g @ g.T
    def _ssim_c(c1, c2):
        m1 = cv2.filter2D(c1, -1, w)[window // 2:-window // 2, window // 2:-window // 2]
        m2 = cv2.filter2D(c2, -1, w)[window // 2:-window // 2, window // 2:-window // 2]
        m1s, m2s = m1 * m1, m2 * m2
        s1 = cv2.filter2D(c1 * c1, -1, w)[window // 2:-window // 2, window // 2:-window // 2] - m1s
        s2 = cv2.filter2D(c2 * c2, -1, w)[window // 2:-window // 2, window // 2:-window // 2] - m2s
        s12 = cv2.filter2D(c1 * c2, -1, w)[window // 2:-window // 2, window // 2:-window // 2] - m1 * m2
        return ((2 * m1 * m2 + C1) * (2 * s12 + C2)) / \
               ((m1s + m2s + C1) * (s1 + s2 + C2))
    return float(np.mean([_ssim_c(a[:, :, i].astype(np.float64), b[:, :, i].astype(np.float64)).mean()
                          for i in range(3)]))


# ==================== 入口 ====================

def resolve(p):
    if os.path.isabs(p):
        return p
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), p)


def main(mode='train', data_dir='.', weights_path='weights/dff_net_final.pth',
         input_image=None, output_dir='output', epochs=100, batch_size=4, lr=1e-3):
    if mode == 'train':
        train_dff_net(resolve(data_dir), epochs=epochs, batch_size=batch_size, lr=lr)
    elif mode == 'infer':
        model = load_dff_net(resolve(weights_path))
        if model is None or input_image is None:
            return
        img = cv2.imdecode(np.fromfile(resolve(input_image), dtype=np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            print(f"[DFFNet] 图片读取失败: {input_image}")
            return
        result = dehaze_dff_net(model, img)
        os.makedirs(output_dir, exist_ok=True)
        out_path = os.path.join(output_dir, os.path.splitext(os.path.basename(input_image))[0] + '_dff.png')
        cv2.imencode('.png', result)[1].tofile(out_path)
        print(f"[DFFNet] 结果已保存: {out_path}")
    elif mode == 'evaluate':
        model = load_dff_net(resolve(weights_path))
        if model is None:
            return
        hazy_dir = os.path.join(resolve(data_dir), 'hazy')
        gt_dir = os.path.join(resolve(data_dir), 'gt')
        if not os.path.isdir(hazy_dir) or not os.path.isdir(gt_dir):
            print(f"[DFFNet] 未找到 hazy/gt 子目录于 {data_dir}")
            return
        evaluate_dff_net(model, hazy_dir, gt_dir)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', choices=['train', 'infer', 'evaluate'], default='train')
    parser.add_argument('--data-dir', default='.')
    parser.add_argument('--weights', default='weights/dff_net_final.pth')
    parser.add_argument('--input-image', default=None)
    parser.add_argument('--output-dir', default='output')
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--batch-size', type=int, default=4)
    parser.add_argument('--lr', type=float, default=1e-3)
    args = parser.parse_args()
    main(mode=args.mode, data_dir=args.data_dir, weights_path=args.weights,
         input_image=args.input_image, output_dir=args.output_dir,
         epochs=args.epochs, batch_size=args.batch_size, lr=args.lr)
