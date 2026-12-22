# -*- coding: utf-8 -*-
"""
单命令去雾脚本
=============
用法：
    python run_dehaze.py                       # 默认读取 images/，输出到 output/
    python run_dehaze.py --input my_data --result my_out
    python run_dehaze.py --weights weights/     # 指定权重目录

功能：
    依次运行 DCP、CAP、MSR（传统）和 AOD-Net、DehazeNet、DFF-Net（深度）
    六种算法，每张输入生成一张横向 1×8 对比大图：
        [雾图] [清晰图] [DCP] [CAP] [MSR] [AOD-Net] [DehazeNet] [DFF-Net]
    每个算法标题含 PSNR 和 SSIM（4 位小数）。
"""

import os
import sys
import re
import argparse
import traceback
from pathlib import Path

import cv2
import numpy as np


# ================================================================
#  1. 基础工具
# ================================================================

def resolve(p):
    """相对脚本所在目录解析路径。"""
    if os.path.isabs(p):
        return p
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), p)


def read_img(path):
    """中文路径安全读图，返回 RGB uint8。"""
    buf = np.fromfile(path, dtype=np.uint8)
    img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if img is None:
        raise RuntimeError(f"无法读取图片：{path}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def write_img(path, img_rgb):
    """中文路径安全写图（RGB uint8）。"""
    bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    ext = os.path.splitext(path)[1] or '.png'
    cv2.imencode(ext, bgr)[1].tofile(path)


def psnr(a, b):
    """峰值信噪比，输入 uint8 RGB。"""
    a = a.astype(np.float64)
    b = b.astype(np.float64)
    mse = np.mean((a - b) ** 2)
    if mse < 1e-10:
        return float('inf')
    return 20.0 * np.log10(255.0 / np.sqrt(mse))


def ssim(a, b, window=11):
    """标准 SSIM，输入 uint8 RGB 或 float 都行。"""
    a = a.astype(np.float64) / 255.0
    b = b.astype(np.float64) / 255.0
    C1, C2 = 0.01 ** 2, 0.03 ** 2
    g = cv2.getGaussianKernel(window, 1.5)[::-1]
    w = g @ g.T
    h = window // 2
    ss = []
    for i in range(3):
        c1, c2 = a[:, :, i], b[:, :, i]
        m1 = cv2.filter2D(c1, -1, w)[h:-h, h:-h]
        m2 = cv2.filter2D(c2, -1, w)[h:-h, h:-h]
        m1s = m1 * m1
        m2s = m2 * m2
        m1m2 = m1 * m2
        s1 = cv2.filter2D(c1 * c1, -1, w)[h:-h, h:-h] - m1s
        s2 = cv2.filter2D(c2 * c2, -1, w)[h:-h, h:-h] - m2s
        s12 = cv2.filter2D(c1 * c2, -1, w)[h:-h, h:-h] - m1m2
        v = ((2 * m1m2 + C1) * (2 * s12 + C2)) / \
            ((m1s + m2s + C1) * (s1 + s2 + C2))
        ss.append(float(v.mean()))
    return float(np.mean(ss))


# ================================================================
#  2. 传统去雾算法（纯 NumPy/OpenCV）
# ================================================================

def dehaze_dcp(img_rgb, patch=15, omega=0.95, t0=0.1):
    """暗通道先验 DCP（He et al. 2009）。"""
    img_f = img_rgb.astype(np.float64) / 255.0
    min_c = img_f.min(axis=2)
    dark = cv2.erode(min_c, np.ones((patch, patch), np.uint8))
    flat = dark.flatten()
    idx = np.argpartition(flat, int(-0.001 * flat.size))[-int(0.001 * flat.size):]
    A = img_f.reshape(-1, 3)[idx].mean(axis=0)
    t = 1.0 - omega * cv2.erode(((img_f / A).min(axis=2)), np.ones((patch, patch), np.uint8))
    t = np.clip(t, t0, 1.0)[..., np.newaxis]
    J = (img_f - A * (1.0 - t)) / t
    return np.clip(J * 255, 0, 255).astype(np.uint8)


def dehaze_cap(img_rgb, patch=15, omega=0.90, t0=0.12):
    """颜色衰减先验 CAP（Zhu et al. 2015，亮度-饱和度差改深度估计）。"""
    img_f = img_rgb.astype(np.float64) / 255.0
    hsv = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2HSV)
    v = hsv[:, :, 2].astype(np.float64) / 255.0
    s = hsv[:, :, 1].astype(np.float64) / 255.0
    depth = cv2.boxFilter(v - s, -1, (patch, patch))
    lo, hi = np.percentile(depth, (2, 95))
    t = 1.0 - omega * np.clip((depth - lo) / max(hi - lo, 1e-6), 0, 1)
    t = np.clip(t, t0, 1.0)[..., np.newaxis]
    A = img_f.reshape(-1, 3)[np.argpartition(v.flatten(), -10)[-10:]].mean(axis=0)
    J = (img_f - A * (1.0 - t)) / t
    return np.clip(J * 255, 0, 255).astype(np.uint8)


def dehaze_msr(img_rgb, sigmas=(15, 80, 250)):
    """多尺度 Retinex（MSR）：对数域 + CLAHE + 饱和度拉伸 + 伽马。"""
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
    hsv = cv2.cvtColor(result, cv2.COLOR_RGB2HSV)
    h_ch, s_ch, v_ch = cv2.split(hsv)
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
    v_ch = clahe.apply(v_ch)
    s_ch = np.clip(s_ch.astype(np.float32) * 2.4, 0, 255).astype(np.uint8)
    result = cv2.cvtColor(cv2.merge((h_ch, s_ch, v_ch)), cv2.COLOR_HSV2RGB)
    inv_g = 1.0 / 0.85
    table = np.array([((i / 255.0) ** inv_g) * 255
                      for i in np.arange(256)]).astype("uint8")
    return cv2.LUT(result, table)


TRAD_FNS = {
    'DCP':  dehaze_dcp,
    'CAP':  dehaze_cap,
    'MSR':  dehaze_msr,
}


# ================================================================
#  3. 深度学习模型加载
# ================================================================

DEEP_FNS = {}   # tag → callable(img_bgr) → out_bgr
DEEP_LOADED = False


def load_deep(weights_dir):
    """加载三个深度学习模型权重。找不到权重时明确提示路径。"""
    global DEEP_FNS, DEEP_LOADED
    if DEEP_LOADED:
        return DEEP_FNS

    weights_dir = resolve(weights_dir)
    DEEP_FNS.clear()

    # 用 lambda 闭包 + 默认参数值，避免循环变量覆盖问题
    try:
        from aod_net import load_aod_net, dehaze_aod_net
    except ImportError:
        load_aod_net = dehaze_aod_net = None
    try:
        from dehaze_net import load_dehaze_net, dehaze_dehaze_net
    except ImportError:
        load_dehaze_net = dehaze_dehaze_net = None
    try:
        from dff_net import load_dff_net, dehaze_dff_net
    except ImportError:
        load_dff_net = dehaze_dff_net = None

    specs = [
        ('AOD-Net',    'aod_net_final.pth',    load_aod_net,    dehaze_aod_net),
        ('DehazeNet',  'dehaze_net_final.pth', load_dehaze_net, dehaze_dehaze_net),
        ('DFF-Net',    'dff_net_final.pth',    load_dff_net,    dehaze_dff_net),
    ]

    for tag, wt, load_fn, dehaze_fn in specs:
        wt_path = os.path.join(weights_dir, wt)
        if not os.path.isfile(wt_path):
            print(f"[跳过] {tag} —— 权重文件不存在：{wt_path}")
            continue
        if load_fn is None or dehaze_fn is None:
            print(f"[跳过] {tag} —— 相关模块未找到（import 失败）")
            continue
        try:
            m = load_fn(wt_path)
            if m is not None:
                # 默认参数值 _m=m, _fn=dehaze_fn 在 lambda 创建时就绑定好
                DEEP_FNS[tag] = lambda ib, _m=m, _fn=dehaze_fn: _fn(_m, ib)
                print(f"[OK] {tag} 已加载（{wt}）")
        except Exception as e:
            print(f"[跳过] {tag} 加载失败：{e}")

    if len(DEEP_FNS) < 3:
        print(f"\n⚠️ 深度学习模型仅加载 {len(DEEP_FNS)}/3 个。")
        print(f"   权重目录：{weights_dir}")
        print(f"   如果需要全部三个，请确保上述 .pth 文件都在该目录下。")
        print(f"   传统算法（DCP/CAP/MSR）不受影响，照常运行。\n")

    DEEP_LOADED = True
    return DEEP_FNS


# ================================================================
#  4. 文件名配对
#     宽松规则：去掉末尾 GT/gt → 去掉 hazy/fog/foggy 等 → 归一化 → core 相同就配对
# ================================================================

# 支持的图片扩展名
IMG_EXTS = ('.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff', '.webp')

# 雾图关键词（小写，在 GT 剥离后再从 core 里去掉）
HAZY_TOKENS = ('hazy', 'haze', 'foggy', 'fog')


def _normalize(stem):
    """把 stem 归一化：小写 + 去掉所有 _ - 空格。"""
    s = stem.lower().strip()
    for ch in ('_', '-', ' '):
        s = s.replace(ch, '')
    return s


def _strip_gt(stem):
    """去掉末尾的 GT/gt（大小写都算）。返回 (core, is_gt)。"""
    s = stem.strip()
    if s.lower().endswith('gt'):
        return s[:-2].strip(), True
    return s, False


def _strip_hazy_tokens(core):
    """从 core 中去掉末尾的 hazy/fog/foggy 等（小写匹配）。"""
    s = core.strip()
    changed = True
    while changed:
        changed = False
        # 先剥掉末尾的分隔符再检查关键词
        s = s.rstrip('_-. ')
        s_lower = s.lower()
        for tok in HAZY_TOKENS:
            if s_lower.endswith(tok):
                s = s[:-len(tok)].strip('_-. ')
                changed = True
                break
    return s


def build_pairs(folder):
    """扫描 folder，返回 [(hazy_path, gt_path, core_name), ...]。"""
    if not os.path.isdir(folder):
        raise FileNotFoundError(f"输入目录不存在：{folder}")

    # 收集所有文件：normalized_core → [(orig_stem, path, is_gt), ...]
    groups = {}
    for entry in os.scandir(folder):
        if not entry.is_file():
            continue
        ext = os.path.splitext(entry.name)[1].lower()
        if ext not in IMG_EXTS:
            continue
        stem = os.path.splitext(entry.name)[0]
        core_stripped, is_gt = _strip_gt(stem)
        # 不管是雾图还是 GT，都剥掉 core 里的 hazy/fog 关键词
        # （GT 也可能叫 o-hazy_GT.jpg，去掉 GT 后还剩 o-hazy，得再剥）
        core_stripped = _strip_hazy_tokens(core_stripped)
        norm = _normalize(core_stripped)
        if not norm:
            continue
        groups.setdefault(norm, []).append((stem, entry.path, is_gt))

    pairs = []
    for norm_core, items in groups.items():
        gt_path   = None
        hazy_path = None
        for stem, path, is_gt in items:
            if is_gt and gt_path is None:
                gt_path = path
            elif not is_gt and hazy_path is None:
                hazy_path = path
        if gt_path and hazy_path:
            pairs.append((hazy_path, gt_path, norm_core))

    pairs.sort(key=lambda x: x[2])

    if not pairs:
        raise RuntimeError(
            f"在 {folder} 中找不到任何雾图-清晰图配对。\n\n"
            f"  配对规则：\n"
            f"    雾图 stem 去掉 hazy/fog/foggy → 归一化\n"
            f"    GT stem 去掉末尾 GT/gt → 归一化\n"
            f"    两者相同 → 配对\n\n"
            f"  示例：\n"
            f"    31_outdoor_hazy.jpg ↔ 31_outdoor_GT.jpg  ✅\n"
            f"    mdl.png ↔ mdl-gt.png                      ✅\n"
        )

    return pairs


# ================================================================
#  5. 单张图 → 8 面板对比
# ================================================================

# 最终展示顺序
ALGO_ORDER = ['DCP', 'CAP', 'MSR', 'AOD-Net', 'DehazeNet', 'DFF-Net']


def process_one(hazy_path, gt_path, out_dir, deep_fns):
    """处理一张：读入 → 跑全部算法 → 保存 2×4 对比图。"""
    hazy = read_img(hazy_path)
    gt   = read_img(gt_path)

    # 尺寸对齐（gt 可能和雾图不同）
    if hazy.shape[:2] != gt.shape[:2]:
        gt = cv2.resize(gt, (hazy.shape[1], hazy.shape[0]))

    h_bgr = cv2.cvtColor(hazy, cv2.COLOR_RGB2BGR)

    # 先构造 GT panel（无指标）
    panels = [('Hazy',  hazy,   None, None),
              ('GT',    gt,     None, None)]

    # 传统算法
    for tag, fn in TRAD_FNS.items():
        pred = fn(hazy)
        p, s = psnr(pred, gt), ssim(pred, gt)
        panels.append((tag, pred, p, s))

    # 深度学习
    for tag, fn in deep_fns.items():
        try:
            pred_bgr = fn(h_bgr)
            pred = cv2.cvtColor(pred_bgr, cv2.COLOR_BGR2RGB)
            p, s = psnr(pred, gt), ssim(pred, gt)
        except Exception as e:
            print(f"  [警告] {tag} 推理失败：{e}")
            pred = hazy   # 退化：输出原图
            p, s = float('nan'), float('nan')
        panels.append((tag, pred, p, s))

    # 按 ALGO_ORDER 重排（保持 Hazy / GT 在最前）
    order = ['Hazy', 'GT'] + ALGO_ORDER
    panels.sort(key=lambda t: order.index(t[0]) if t[0] in order else 999)

    # —— 画图：2×4 ——
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    n = len(panels)   # 应该是 8
    ncols = 4
    nrows = (n + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 5.5 * nrows))
    if nrows == 1:
        axes = axes.reshape(1, -1)
    axes_flat = axes.flatten()

    for i, (label, img, p, s) in enumerate(panels):
        ax = axes_flat[i]
        ax.imshow(img)
        ax.axis('off')
        has_metric = (p is not None and s is not None)
        # 算法名：统一用 ax.text，和指标同一坐标系，避免重叠
        ax.text(0.5, 1.20, label, transform=ax.transAxes,
                ha='center', va='bottom',
                fontsize=22, fontweight='bold', color='black',
                bbox=dict(boxstyle='round,pad=0.45', facecolor='white',
                          edgecolor='black', linewidth=1.5, alpha=0.95))
        # 指标行：算法名正下方、图片正上方
        if has_metric:
            ax.text(0.5, 1.05, f"PSNR={p:.2f}  SSIM={s:.4f}",
                    transform=ax.transAxes, ha='center', va='bottom',
                    fontsize=16, fontweight='bold', color='black',
                    bbox=dict(boxstyle='round,pad=0.28', facecolor='white',
                              edgecolor='black', linewidth=1.0, alpha=0.95))

    # 多余的 subplot 隐藏
    for j in range(n, len(axes_flat)):
        axes_flat[j].axis('off')

    # 手动布局：给每行上方留足文字空间，行距加大防止与上一行图重叠
    fig.subplots_adjust(left=0.01, right=0.99, top=0.90, bottom=0.02,
                        wspace=0.05, hspace=0.60)

    core = os.path.splitext(os.path.basename(hazy_path))[0]
    save_path = os.path.join(out_dir, f"{core}_compare.png")
    fig.savefig(save_path, dpi=120, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f"  已保存：{core}_compare.png")
    return save_path


# ================================================================
#  6. 入口
# ================================================================

def main():
    parser = argparse.ArgumentParser(
        description='去雾一键通：读取 images/，跑 6 种算法，输出横向 1×8 对比图到 output/'
    )
    parser.add_argument('--input',   default='images',  help='输入图片文件夹（默认 images）')
    parser.add_argument('--result',  default='output',  help='输出文件夹（默认 output）')
    parser.add_argument('--weights', default='weights', help='深度学习权重目录（默认 weights）')
    parser.add_argument('--no-deep', action='store_true', help='只跑传统算法（DCP/CAP/MSR）')
    args = parser.parse_args()

    # —— 路径解析 ——
    in_folder  = resolve(args.input)
    out_folder = resolve(args.result)
    wt_folder  = resolve(args.weights)

    print("=" * 60)
    print("图像去雾一键通")
    print("=" * 60)
    print(f"输入目录   ：{in_folder}")
    print(f"输出目录   ：{out_folder}")
    print(f"权重目录   ：{wt_folder}")

    # —— 输入目录检查 ——
    if not os.path.isdir(in_folder):
        print(f"\n❌ 错误：输入目录不存在 → {in_folder}")
        print("   请先创建该目录，并在其中放入雾图和清晰图配对文件。")
        print("   文件命名支持：")
        print("     雾图：*_hazy.png / *_fog.jpg / *_foggy.bmp 等")
        print("     GT  ：*_gt.png   / *_clear.jpg / *_sharp.bmp 等")
        print("   例如：01_hazy.png ↔ 01_gt.png")
        sys.exit(1)

    os.makedirs(out_folder, exist_ok=True)

    # —— 配对 ——
    try:
        pairs = build_pairs(in_folder)
    except Exception as e:
        print(f"\n❌ 配对失败：{e}")
        sys.exit(1)

    print(f"\n✅ 找到 {len(pairs)} 对雾图-清晰图")

    # —— 深度学习加载 ——
    deep_fns = {}
    if not args.no_deep:
        print("\n[加载深度学习模型]")
        try:
            deep_fns = load_deep(wt_folder)
        except Exception as e:
            print(f"\n❌ 深度学习加载出错：{e}")
            traceback.print_exc()
            print("\n继续用传统算法运行……")
            deep_fns = {}

    # —— 逐张处理 ——
    print(f"\n[处理图片] 共 {len(pairs)} 张\n")
    ok, fail = 0, 0
    for hazy_p, gt_p, core in pairs:
        try:
            process_one(hazy_p, gt_p, out_folder, deep_fns)
            ok += 1
        except Exception as e:
            fail += 1
            print(f"  ❌ {core} 处理失败：{e}")
            traceback.print_exc()

    print(f"\n{'=' * 60}")
    print(f"完成 ✅ 成功 {ok} 张，失败 {fail} 张")
    print(f"结果保存在：{out_folder}")
    print(f"{'=' * 60}")


if __name__ == '__main__':
    main()
