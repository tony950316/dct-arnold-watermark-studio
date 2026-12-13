import os
import csv
import urllib.request
import cv2
import numpy as np
import pandas as pd
import gradio as gr
import matplotlib.pyplot as plt
from scipy.fftpack import dct, idct
from matplotlib import font_manager
from matplotlib.patches import FancyBboxPatch
from skimage.metrics import structural_similarity as ssim
from skimage.metrics import peak_signal_noise_ratio as psnr


def setup_chinese_font():
    font_path = "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc"
    alt_path = "/tmp/NotoSansTC-Regular.ttf"
    candidate_paths = [
        font_path,
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
        "/System/Library/Fonts/PingFang.ttc",
        alt_path,
    ]
    for p in candidate_paths:
        if os.path.exists(p):
            try:
                font_manager.fontManager.addfont(p)
                prop = font_manager.FontProperties(fname=p)
                plt.rcParams["font.sans-serif"] = [prop.get_name(), "DejaVu Sans"]
                plt.rcParams["axes.unicode_minus"] = False
                return
            except Exception:
                continue

    try:
        url = "https://github.com/google/fonts/raw/main/ofl/notosanstc/NotoSansTC%5Bwght%5D.ttf"
        urllib.request.urlretrieve(url, alt_path)
        font_manager.fontManager.addfont(alt_path)
        prop = font_manager.FontProperties(fname=alt_path)
        plt.rcParams["font.sans-serif"] = [prop.get_name(), "DejaVu Sans"]
    except Exception:
        plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False


setup_chinese_font()


def dct2(block):
    """2D 離散餘弦正轉換 (DCT Transform)"""
    return dct(dct(block.T, norm='ortho').T, norm='ortho')


def idct2(block):
    """2D 離散餘弦反轉換 (IDCT Transform)"""
    return idct(idct(block.T, norm='ortho').T, norm='ortho')


def arnold_permute(img, k, r, inverse=False):
    """廣義阿諾轉換 (Generalized Arnold Transform)"""
    N = img.shape[0]
    y, x = np.meshgrid(np.arange(N), np.arange(N), indexing='ij')
    coords = np.stack([x.ravel(), y.ravel()], axis=0)

    T_k = np.array([[1, 1],
                    [int(k), int(k) + 1]], dtype=np.int64)

    if inverse:
        T_inv = np.array([[int(k) + 1, -1],
                          [-int(k),     1]], dtype=np.int64)
        M = np.linalg.matrix_power(T_inv, int(r))
    else:
        M = np.linalg.matrix_power(T_k, int(r))

    new_coords = (M @ coords) % N
    x_new = new_coords[0].reshape(N, N)
    y_new = new_coords[1].reshape(N, N)

    out = np.zeros_like(img)
    out[y_new, x_new] = img[y, x]
    return out


def create_default_logo():
    """產生預設 128x128 二值化 Logo 浮水印"""
    w = np.ones((128, 128), dtype=np.uint8) * 255
    cv2.circle(w, (64, 52), 28, 0, -1)
    cv2.ellipse(w, (52, 22), (6, 18), -15, 0, 360, 0, -1)
    cv2.ellipse(w, (76, 22), (6, 18), 15, 0, 360, 0, -1)
    cv2.circle(w, (56, 48), 4, 255, -1)
    cv2.putText(w, "LOGO", (22, 112), cv2.FONT_HERSHEY_SIMPLEX, 0.95, 0, 3)
    return w


def apply_dct_watermark_pipeline(img_rgb, logo_img, wm_k, wm_r, wm_alpha, ext_k, ext_r):
    orig_h, orig_w = img_rgb.shape[:2]
    gray_256 = cv2.resize(cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY), (256, 256), interpolation=cv2.INTER_AREA)

    if logo_img is None:
        w_gray = create_default_logo()
    else:
        w_gray = cv2.cvtColor(logo_img, cv2.COLOR_RGB2GRAY) if len(logo_img.shape) == 3 else logo_img.copy()
        w_gray = cv2.resize(w_gray, (128, 128), interpolation=cv2.INTER_AREA)
    _, w_bin = cv2.threshold(w_gray, 127, 1, cv2.THRESH_BINARY)

    # 1. 嵌入端 (Embedding: 1.Permute -> 2.DCT -> 3.Reduce -> 4.Adjust -> 5.Embed -> 6.IDCT)
    wp_bin = arnold_permute(w_bin, k=wm_k, r=wm_r, inverse=False)
    F_dct = dct2(gray_256.astype(np.float64))
    Bj = F_dct[64:192, 64:192].copy()
    wp_sign = np.where(wp_bin == 1, 1.0, -1.0)
    Bj_prime = wp_sign * np.maximum(np.abs(Bj), float(wm_alpha))
    G_dct = F_dct.copy()
    G_dct[64:192, 64:192] = Bj_prime
    g_256 = np.clip(np.round(idct2(G_dct)), 0, 255).astype(np.uint8)

    # 2. 萃取與還原端 (Extracting: 1.DCT -> 2.Reduce -> 3.Polarity -> 4.Permute / 5.IDCT)
    G_ext_dct = dct2(g_256.astype(np.float64))
    Bj_prime_ext = G_ext_dct[64:192, 64:192]
    Wp_prime_ext = np.where(Bj_prime_ext >= 0, 1, 0).astype(np.uint8)
    Wr_logo = arnold_permute(Wp_prime_ext, k=ext_k, r=ext_r, inverse=True)

    wp_rec_check = arnold_permute(Wr_logo, k=ext_k, r=ext_r, inverse=False)
    sign_check = np.where(wp_rec_check == 1, 1.0, -1.0)
    G_target_dct = G_ext_dct.copy()
    compensated_Bj = np.where(
        np.abs(Bj_prime_ext) <= float(wm_alpha) + 1.5,
        Bj_prime_ext - sign_check * (float(wm_alpha) * 0.85),
        Bj_prime_ext
    )
    G_target_dct[64:192, 64:192] = compensated_Bj
    fr_256 = np.clip(np.round(idct2(G_target_dct)), 0, 255).astype(np.uint8)

    ber_val = float(np.mean(w_bin != Wr_logo) * 100.0)
    nc_val = float(np.sum(w_bin == Wr_logo) / w_bin.size)
    fr_psnr = float(psnr(gray_256, fr_256, data_range=255))
    fr_ssim = float(ssim(gray_256, fr_256, data_range=255))

    g_out_rgb = cv2.cvtColor(cv2.resize(g_256, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR), cv2.COLOR_GRAY2RGB)
    fr_out_rgb = cv2.cvtColor(cv2.resize(fr_256, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR), cv2.COLOR_GRAY2RGB)
    wp_vis = (wp_bin * 255).astype(np.uint8)
    wp_ext_vis = (Wp_prime_ext * 255).astype(np.uint8)
    wr_vis = (Wr_logo * 255).astype(np.uint8)

    return g_out_rgb, fr_out_rgb, wp_vis, wp_ext_vis, wr_vis, ber_val, nc_val, fr_psnr, fr_ssim


def create_sample_image():
    h, w = 400, 600
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    r = (x / w) * 255.0
    g = (y / h) * 255.0
    b = 128.0 + 100.0 * np.sin(x / 35.0) * np.cos(y / 35.0)
    img = np.stack([r, g, b], axis=-1).clip(0, 255).astype(np.uint8)

    cv2.rectangle(img, (45, 45), (210, 185), (255, 240, 120), -1)
    cv2.circle(img, (390, 150), 75, (80, 220, 255), -1)
    cv2.putText(img, "IMAGE STUDIO", (150, 320), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (255, 255, 255), 3)

    rng = np.random.default_rng(42)
    mask = rng.random((h, w))
    img[mask < 0.008] = 0
    img[mask > 0.992] = 255
    return img


def format_color_params_text(
    r_gain, g_gain, b_gain, r_off, g_off, b_off,
    yuv_std, y_gain, y_off, u_gain, u_off, v_gain, v_off
):
    std_short = "BT.601" if "601" in yuv_std else "BT.709"
    line1 = f"RGB 增益: R={r_gain:.2f}, G={g_gain:.2f}, B={b_gain:.2f} | 偏移: {r_off:+.0f}, {g_off:+.0f}, {b_off:+.0f}"
    line2 = f"YUV ({std_short}) Y: 增{y_gain:.2f}/偏{y_off:+.0f} | U: 增{u_gain:.2f}/偏{u_off:+.0f} | V: 增{v_gain:.2f}/偏{v_off:+.0f}"
    return f"{line1}\n{line2}"


def format_filter_params_text(
    filter_type, ksize, sigma, sharpen_amt, thresh_val,
    k00, k01, k02, k10, k11, k12, k20, k21, k22, k_div, k_bias
):
    k = int(ksize) if int(ksize) % 2 == 1 else int(ksize) + 1
    if filter_type == "無濾波 (None)":
        return "目前未啟用濾波器"
    elif filter_type in ["高斯模糊 (Gaussian Blur)", "雙邊濾波 (Bilateral - 保邊磨皮)"]:
        return f"核心={k}x{k}, Sigma={sigma:.1f}"
    elif filter_type in ["均值模糊 (Box Blur)", "中值濾波 (Median - 去椒鹽雜訊)"]:
        return f"核心大小={k}x{k}"
    elif filter_type == "銳利化 (Unsharp Mask)":
        return f"核心={k}x{k}, Sigma={sigma:.1f}, 強度={sharpen_amt:.1f}"
    elif filter_type in ["Sobel 邊緣偵測", "Laplacian 邊緣偵測"]:
        return f"核心大小={min(k, 7)}x{min(k, 7)}"
    elif filter_type == "二值化 (Threshold)":
        return f"閾值={thresh_val:.0f} (0~255)"
    elif filter_type == "自訂 3x3 卷積核心 (Custom Kernel)":
        return (
            f"[{k00:g}, {k01:g}, {k02:g}; {k10:g}, {k11:g}, {k12:g}; {k20:g}, {k21:g}, {k22:g}]\n"
            f"除數={k_div:g}, 偏移={k_bias:g}"
        )
    else:
        return "固定轉換參數"


def plot_pipeline_flowchart(
    pipeline_order, color_active,
    r_gain, g_gain, b_gain, r_off, g_off, b_off,
    yuv_std, y_gain, y_off, u_gain, u_off, v_gain, v_off,
    filter_type, ksize, sigma, sharpen_amt, thresh_val,
    k00, k01, k02, k10, k11, k12, k20, k21, k22, k_div, k_bias,
    wm_enable, wm_k, wm_r, wm_alpha, ext_k, ext_r, ber_val, fr_psnr,
    ref_mode, diff_amp, psnr_str, ssim_val, verdict_short
):
    fig, ax = plt.subplots(figsize=(7.8, 7.6), dpi=110)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 13.0)
    ax.axis("off")

    is_color_first = ("調色" in pipeline_order.split("->")[0])
    color_text = format_color_params_text(
        r_gain, g_gain, b_gain, r_off, g_off, b_off,
        yuv_std, y_gain, y_off, u_gain, u_off, v_gain, v_off
    )
    filter_text = format_filter_params_text(
        filter_type, ksize, sigma, sharpen_amt, thresh_val,
        k00, k01, k02, k10, k11, k12, k20, k21, k22, k_div, k_bias
    )

    color_box = (
        f"色彩調整 (RGB / YUV) [{'已調整' if color_active else '預設值'}]\n{color_text}",
        "#e6f4ea" if color_active else "#f1f3f4",
        "#137333" if color_active else "#80868b",
        8.4
    )
    filter_active = (filter_type != "無濾波 (None)")
    filter_box = (
        f"空間濾波：{filter_type} [{'已啟用' if filter_active else '關閉'}]\n{filter_text}",
        "#e6f4ea" if filter_active else "#f1f3f4",
        "#137333" if filter_active else "#80868b",
        8.4
    )

    if is_color_first:
        stage1_title, stage1_fc, stage1_ec, stage1_w = color_box
        stage2_title, stage2_fc, stage2_ec, stage2_w = filter_box
    else:
        stage1_title, stage1_fc, stage1_ec, stage1_w = filter_box
        stage2_title, stage2_fc, stage2_ec, stage2_w = color_box

    if wm_enable:
        wm_title = (
            f"4. 浮水印嵌入與盲萃取 [1.DCT→2.Reduce→3.Polarity→4.Permute / 5.IDCT]\n"
            f"嵌入(k={int(wm_k)}, r={int(wm_r)}, α={wm_alpha:.0f}) → 解密(k'={int(ext_k)}, r'={int(ext_r)})｜Wr BER={ber_val:.2f}%｜fr PSNR={fr_psnr:.1f}dB"
        )
        wm_fc, wm_ec = "#e0f2fe", "#0369a1"
    else:
        wm_title = "4. DCT + Arnold 浮水印嵌入與萃取 [未啟用]\n可至「🛡️ 浮水印嵌入與萃取」分頁開啟"
        wm_fc, wm_ec = "#f1f3f4", "#80868b"

    ref_short = "額外參考圖 (Ground Truth)" if "額外" in ref_mode else "左側原始影像"

    nodes = [
        (5.0, 12.1, "1. 影像輸入\n來源：測試圖 / 使用者上傳影像", 5.8, 0.95, "#e8f0fe", "#1a73e8", 8.6),
        (5.0, 10.15, f"2. 第一階段：{stage1_title}", stage1_w, 1.35, stage1_fc, stage1_ec, 7.8),
        (5.0, 8.05, f"3. 第二階段：{stage2_title}", stage2_w, 1.35, stage2_fc, stage2_ec, 7.8),
        (5.0, 5.95, wm_title, 8.8, 1.35, wm_fc, wm_ec, 7.4),
        (5.0, 3.85, f"5. 輸出結果影像 g(x,y)\n管線順序：{pipeline_order}｜同步更新 RGB 直方圖", 6.6, 0.95, "#fef7e0", "#b06000", 8.3),
        (2.55, 1.45, f"6A. 客觀評價：{verdict_short}\nPSNR: {psnr_str}｜SSIM: {ssim_val:.4f}", 4.4, 1.3, "#fce8e6", "#c5221f", 8.0),
        (7.45, 1.45, f"6B. 差異熱力圖\n基準：{ref_short}\n放大倍率：{diff_amp:.0f}x", 4.4, 1.3, "#f3e8fd", "#7627bb", 8.0),
    ]

    for cx, cy, text, w_box, h_box, fc, ec, fsize in nodes:
        box = FancyBboxPatch(
            (cx - w_box / 2, cy - h_box / 2), w_box, h_box,
            boxstyle="round,pad=0.06,rounding_size=0.16",
            facecolor=fc, edgecolor=ec, linewidth=1.7
        )
        ax.add_patch(box)
        ax.text(cx, cy, text, ha="center", va="center", fontsize=fsize, fontweight="bold", color="#202124")

    arrows = [
        (5.0, 11.60, 5.0, 10.85),
        (5.0, 9.45, 5.0, 8.75),
        (5.0, 7.35, 5.0, 6.65),
        (5.0, 5.25, 5.0, 4.35),
        (4.1, 3.35, 2.9, 2.13),
        (5.9, 3.35, 7.1, 2.13),
    ]
    for x1, y1, x2, y2 in arrows:
        ax.annotate(
            "", xy=(x2, y2), xytext=(x1, y1),
            arrowprops=dict(arrowstyle="->", lw=1.6, color="#3c4043")
        )

    ax.set_title(f"即時影像處理、浮水印與評價流程圖（順序：{pipeline_order}）", fontsize=11, fontweight="bold", pad=8)
    plt.tight_layout()
    return fig


def plot_histogram(img_rgb):
    fig, ax = plt.subplots(figsize=(5, 2.2), dpi=100)
    colors = ('#ff4b4b', '#2ecc71', '#3498db')
    labels = ('R', 'G', 'B')
    for i, (col, lbl) in enumerate(zip(colors, labels)):
        hist = cv2.calcHist([img_rgb], [i], None, [256], [0, 256])
        ax.plot(hist, color=col, label=lbl, linewidth=1.3)
        ax.fill_between(range(256), hist.flatten(), color=col, alpha=0.15)
    ax.set_xlim([0, 256])
    ax.set_yticks([])
    ax.legend(loc='upper right', frameon=False, fontsize=8)
    ax.set_title("RGB 直方圖", fontsize=9)
    plt.tight_layout()
    return fig


def build_objective_verdict(psnr_val, ssim_val, mse_val, is_same):
    if is_same or mse_val == 0:
        return (
            "🟢 **客觀評價：完全一致（無失真）** — 處理後影像與參考基準像素完全相同。",
            "完全一致"
        )

    if psnr_val >= 40 and ssim_val >= 0.98:
        level = "🟢 **客觀評價：極佳（近乎無損）**"
        detail = "訊噪比極高且結構高度保留，僅有細微數值變化或輕微雜訊抑制。"
        short = "極佳"
    elif psnr_val >= 30 and ssim_val >= 0.90:
        level = "🔵 **客觀評價：良好（可接受失真）**"
        detail = "整體輪廓與主體結構完整，適合一般降噪、輕度調色或浮水印嵌入。"
        short = "良好"
    elif psnr_val >= 20 and ssim_val >= 0.70:
        level = "🟡 **客觀評價：中等（明顯改變）**"
        detail = "影像亮度、色彩或平滑程度已有明顯調整，若用於原圖還原需注意細節流失。"
        short = "中等"
    else:
        level = "🔴 **客觀評價：差異顯著（強轉換/結構重塑）**"
        detail = "屬於邊緣偵測、二值化、負片或大幅度調色等強轉換，不適合以傳統 PSNR/SSIM 視為保真度指標。"
        short = "差異顯著"

    return f"{level}\n\n> {detail}", short


def compute_quality_metrics(img_ref, img_proc, diff_amp):
    if img_ref.shape != img_proc.shape:
        img_ref = cv2.resize(img_ref, (img_proc.shape[1], img_proc.shape[0]), interpolation=cv2.INTER_AREA)

    ref_f = img_ref.astype(np.float64)
    proc_f = img_proc.astype(np.float64)

    mse_val = float(np.mean((ref_f - proc_f) ** 2))
    rmse_val = float(np.sqrt(mse_val))
    mae_val = float(np.mean(np.abs(ref_f - proc_f)))
    is_same = np.array_equal(img_ref, img_proc)

    if mse_val == 0:
        psnr_val = float('inf')
        psnr_str = "∞ dB"
    else:
        psnr_val = float(psnr(img_ref, img_proc, data_range=255))
        psnr_str = f"{psnr_val:.2f} dB"

    ssim_val = float(ssim(img_ref, img_proc, channel_axis=2, data_range=255))
    ssim_r = float(ssim(img_ref[:, :, 0], img_proc[:, :, 0], data_range=255))
    ssim_g = float(ssim(img_ref[:, :, 1], img_proc[:, :, 1], data_range=255))
    ssim_b = float(ssim(img_ref[:, :, 2], img_proc[:, :, 2], data_range=255))

    y_ref = cv2.cvtColor(img_ref, cv2.COLOR_RGB2GRAY)
    y_proc = cv2.cvtColor(img_proc, cv2.COLOR_RGB2GRAY)
    y_mse = float(np.mean((y_ref.astype(np.float64) - y_proc.astype(np.float64)) ** 2))
    y_psnr_str = "∞ dB" if y_mse == 0 else f"{psnr(y_ref, y_proc, data_range=255):.2f} dB"
    y_ssim_val = float(ssim(y_ref, y_proc, data_range=255))

    abs_diff = np.mean(np.abs(ref_f - proc_f), axis=2)
    amp_diff = np.clip(abs_diff * diff_amp, 0, 255).astype(np.uint8)
    diff_heatmap_bgr = cv2.applyColorMap(amp_diff, cv2.COLORMAP_JET)
    diff_heatmap_rgb = cv2.cvtColor(diff_heatmap_bgr, cv2.COLOR_BGR2RGB)

    verdict_md, verdict_short = build_objective_verdict(psnr_val, ssim_val, mse_val, is_same)

    metrics_md = f"""
{verdict_md}

### 📊 客觀量化數據表
| 評估指標 | 數值 | 說明與參考標準 |
| :--- | :--- | :--- |
| **PSNR (峰值訊噪比)** | **{psnr_str}** | 越高越好（一般 >30 dB 良好，>40 dB 細節高度保留） |
| **SSIM (結構相似度)** | **{ssim_val:.4f}** | 範圍 `-1 ~ 1`，越接近 `1.0000` 結構越相似 |
| **Y-PSNR / Y-SSIM (亮度通道)** | **{y_psnr_str}** / **{y_ssim_val:.4f}** | 針對人眼最敏感的亮度通道評估 |
| **MSE / RMSE** | **{mse_val:.2f}** / **{rmse_val:.2f}** | 均方誤差與均方根誤差（0~255 尺度），越低越佳 |
| **MAE (平均絕對誤差)** | **{mae_val:.2f}** | 各通道平均灰階差異量 |
| **各通道 SSIM (R / G / B)** | `{ssim_r:.3f}` / `{ssim_g:.3f}` / `{ssim_b:.3f}` | 檢視單一色彩通道結構變化 |
"""
    return metrics_md, diff_heatmap_rgb, psnr_str, ssim_val, verdict_short


def process_image(
    img_rgb, ref_custom_img, ref_mode, diff_amp,
    pipeline_order,
    r_gain, g_gain, b_gain, r_off, g_off, b_off,
    yuv_std, y_gain, y_off, u_gain, u_off, v_gain, v_off,
    filter_type, ksize, sigma, sharpen_amt, thresh_val,
    k00, k01, k02, k10, k11, k12, k20, k21, k22, k_div, k_bias,
    wm_enable, wm_logo_img, wm_k, wm_r, wm_alpha, ext_k, ext_r
):
    if img_rgb is None:
        img_rgb = create_sample_image()

    color_active = any([
        r_gain != 1.0, g_gain != 1.0, b_gain != 1.0,
        r_off != 0, g_off != 0, b_off != 0,
        y_gain != 1.0, y_off != 0, u_gain != 1.0,
        u_off != 0, v_gain != 1.0, v_off != 0
    ])

    def apply_color(img):
        out = img.astype(np.float32)
        out[:, :, 0] = out[:, :, 0] * r_gain + r_off
        out[:, :, 1] = out[:, :, 1] * g_gain + g_off
        out[:, :, 2] = out[:, :, 2] * b_gain + b_off
        out = np.clip(out, 0, 255).astype(np.uint8)

        if any([y_gain != 1.0, y_off != 0, u_gain != 1.0, u_off != 0, v_gain != 1.0, v_off != 0]):
            f_rgb = out.astype(np.float32)
            if yuv_std == "BT.601 (SD)":
                kr, kb = 0.299, 0.114
            else:
                kr, kb = 0.2126, 0.0722
            kg = 1.0 - kr - kb

            R, G, B = f_rgb[:, :, 0], f_rgb[:, :, 1], f_rgb[:, :, 2]
            Y = kr * R + kg * G + kb * B
            U = (B - Y) / (2.0 * (1.0 - kb)) + 128.0
            V = (R - Y) / (2.0 * (1.0 - kr)) + 128.0

            Y = Y * y_gain + y_off
            U = 128.0 + (U - 128.0) * u_gain + u_off
            V = 128.0 + (V - 128.0) * v_gain + v_off

            U_c = U - 128.0
            V_c = V - 128.0
            R_new = Y + 2.0 * (1.0 - kr) * V_c
            B_new = Y + 2.0 * (1.0 - kb) * U_c
            G_new = (Y - kr * R_new - kb * B_new) / kg

            out = np.clip(np.stack([R_new, G_new, B_new], axis=-1), 0, 255).astype(np.uint8)
        return out

    def apply_spatial_filter(img):
        k = int(ksize) if int(ksize) % 2 == 1 else int(ksize) + 1
        k = max(1, k)

        if filter_type == "無濾波 (None)":
            return img
        elif filter_type == "高斯模糊 (Gaussian Blur)":
            return cv2.GaussianBlur(img, (k, k), sigmaX=sigma)
        elif filter_type == "均值模糊 (Box Blur)":
            return cv2.blur(img, (k, k))
        elif filter_type == "中值濾波 (Median - 去椒鹽雜訊)":
            return cv2.medianBlur(img, k)
        elif filter_type == "雙邊濾波 (Bilateral - 保邊磨皮)":
            return cv2.bilateralFilter(img, d=k, sigmaColor=sigma * 20, sigmaSpace=sigma * 20)
        elif filter_type == "銳利化 (Unsharp Mask)":
            blur = cv2.GaussianBlur(img, (k, k), sigmaX=max(0.5, sigma))
            return cv2.addWeighted(img, 1.0 + sharpen_amt, blur, -sharpen_amt, 0)
        elif filter_type == "Sobel 邊緣偵測":
            gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
            gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=min(k, 7))
            gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=min(k, 7))
            mag = np.clip(np.hypot(gx, gy), 0, 255).astype(np.uint8)
            return cv2.cvtColor(mag, cv2.COLOR_GRAY2RGB)
        elif filter_type == "Laplacian 邊緣偵測":
            gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
            lap = cv2.Laplacian(gray, cv2.CV_64F, ksize=min(k, 7))
            mag = np.clip(np.abs(lap), 0, 255).astype(np.uint8)
            return cv2.cvtColor(mag, cv2.COLOR_GRAY2RGB)
        elif filter_type == "浮雕 (Emboss)":
            kernel = np.array([[-2, -1, 0], [-1, 1, 1], [0, 1, 2]], dtype=np.float32)
            return cv2.filter2D(img, -1, kernel)
        elif filter_type == "二值化 (Threshold)":
            gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
            _, b = cv2.threshold(gray, thresh_val, 255, cv2.THRESH_BINARY)
            return cv2.cvtColor(b, cv2.COLOR_GRAY2RGB)
        elif filter_type == "灰階 (Grayscale)":
            gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
            return cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
        elif filter_type == "負片 (Invert)":
            return 255 - img
        elif filter_type == "自訂 3x3 卷積核心 (Custom Kernel)":
            div = k_div if k_div != 0 else 1.0
            kernel = np.array([
                [k00, k01, k02],
                [k10, k11, k12],
                [k20, k21, k22]
            ], dtype=np.float32) / div
            res = cv2.filter2D(img.astype(np.float32), -1, kernel) + k_bias
            return np.clip(res, 0, 255).astype(np.uint8)
        return img

    if pipeline_order == "調色 -> 濾波":
        res = apply_spatial_filter(apply_color(img_rgb))
    else:
        res = apply_color(apply_spatial_filter(img_rgb))

    if wm_enable:
        res, fr_out_rgb, wp_vis, wp_ext_vis, wr_vis, ber_val, nc_val, fr_psnr, fr_ssim = apply_dct_watermark_pipeline(
            res, wm_logo_img, wm_k, wm_r, wm_alpha, ext_k, ext_r
        )
        wm_status_md = (
            f"### 🛡️ Watermark Extracting Method（盲萃取與目標影像還原報告）\n"
            f"* **萃取流程：** `1. DCT → 2. Reduce (Bj') → 3. Polarity (Wp') → 4. Permute (Wr) / 5. IDCT (fr)`\n"
            f"* **加密參數：** $k={int(wm_k)}, r={int(wm_r)}, \\alpha={wm_alpha:.1f}$ ｜ **解密密鑰：** $k'={int(ext_k)}, r'={int(ext_r)}$\n"
            f"* **還原 Logo $W_r(x,y)$ 準確度：** 位元錯誤率 `BER = {ber_val:.2f}%` ｜ 正規化相關係數 `NC = {nc_val:.4f}`\n"
            f"* **目標影像 $f_r(x,y)$ 畫質（步驟 5 IDCT）：** `PSNR = {fr_psnr:.2f} dB` ｜ `SSIM = {fr_ssim:.4f}`"
        )
    else:
        default_logo = create_default_logo() if wm_logo_img is None else (
            cv2.resize(cv2.cvtColor(wm_logo_img, cv2.COLOR_RGB2GRAY), (128, 128))
            if len(wm_logo_img.shape) == 3 else cv2.resize(wm_logo_img, (128, 128))
        )
        wp_vis = arnold_permute((default_logo > 127).astype(np.uint8), wm_k, wm_r, inverse=False) * 255
        wp_ext_vis = np.zeros((128, 128), dtype=np.uint8)
        wr_vis = np.zeros((128, 128), dtype=np.uint8)
        fr_out_rgb = np.zeros_like(res)
        ber_val = 0.0
        fr_psnr = 0.0
        wm_status_md = "ℹ️ 目前**未啟用**浮水印嵌入（勾選「啟用 DCT + Arnold 浮水印嵌入與 5 步驟盲萃取還原」即可執行完整嵌入與萃取流程）。"

    if ref_mode == "使用額外上傳的參考圖 (Ground Truth)" and ref_custom_img is not None:
        reference_img = ref_custom_img
    else:
        reference_img = img_rgb

    metrics_md, diff_heatmap, psnr_str, ssim_val, verdict_short = compute_quality_metrics(reference_img, res, diff_amp)

    hist_fig = plot_histogram(res)
    plt.close(hist_fig)

    flow_fig = plot_pipeline_flowchart(
        pipeline_order, color_active,
        r_gain, g_gain, b_gain, r_off, g_off, b_off,
        yuv_std, y_gain, y_off, u_gain, u_off, v_gain, v_off,
        filter_type, ksize, sigma, sharpen_amt, thresh_val,
        k00, k01, k02, k10, k11, k12, k20, k21, k22, k_div, k_bias,
        wm_enable, wm_k, wm_r, wm_alpha, ext_k, ext_r, ber_val, fr_psnr,
        ref_mode, diff_amp, psnr_str, ssim_val, verdict_short
    )
    plt.close(flow_fig)

    return res, hist_fig, metrics_md, diff_heatmap, flow_fig, wp_vis, wp_ext_vis, wr_vis, fr_out_rgb, wm_status_md


with gr.Blocks(title="DCT+Arnold 浮水印與影像處理工作室", theme=gr.themes.Soft()) as demo:
    gr.Markdown("## 🎨 互動式影像處理、DCT+Arnold 浮水印與客觀/主觀評價工作室")

    eval_records_state = gr.State([])

    with gr.Row():
        with gr.Column(scale=6):
            with gr.Row():
                input_img = gr.Image(value=create_sample_image(), label="1. 原始影像 f(x,y) (可拖曳上傳)", type="numpy")
                output_img = gr.Image(label="2. 處理結果 / 含浮水印影像 g(x,y)", type="numpy", interactive=False)
            with gr.Row():
                diff_img = gr.Image(label="3. 像素差異熱力圖 (藍=無差異, 紅=差異大)", type="numpy", interactive=False)
                hist_plot = gr.Plot(label="4. 即時 RGB 直方圖")

        with gr.Column(scale=5):
            with gr.Row():
                pipeline_order = gr.Radio(["調色 -> 濾波", "濾波 -> 調色"], value="調色 -> 濾波", label="處理管線順序")
                reset_btn = gr.Button("🔄 重設所有參數", variant="secondary")

            with gr.Tabs():
                with gr.Tab("📊 客觀與主觀評價"):
                    metrics_display = gr.Markdown()
                    with gr.Accordion("進階比較設定 (可上傳無雜訊 Ground Truth 原圖比較)", open=False):
                        ref_mode = gr.Radio(
                            ["與左側「原始影像」比較", "使用額外上傳的參考圖 (Ground Truth)"],
                            value="與左側「原始影像」比較",
                            label="比較基準來源"
                        )
                        ref_custom_img = gr.Image(label="額外參考圖 (例如去噪前的乾淨原圖)", type="numpy")
                        diff_amp = gr.Slider(1, 20, value=5, step=1, label="差異熱力圖放大倍率")

                    gr.Markdown("### 📝 記錄目前實驗評價")
                    with gr.Row():
                        user_score = gr.Slider(1, 5, value=4, step=1, label="主觀視覺評分 (1~5分)")
                        user_note = gr.Textbox(placeholder="輸入觀察心得（例如：Polarity 盲萃取無損、Target Image 清晰）", label="主觀評語")
                    with gr.Row():
                        add_eval_btn = gr.Button("➕ 加入評價紀錄", variant="primary")
                        clear_eval_btn = gr.Button("🗑️ 清空紀錄")
                        export_csv_btn = gr.Button("💾 匯出 CSV")

                    eval_table = gr.Dataframe(
                        headers=["序號", "濾波器/浮水印", "PSNR", "SSIM", "客觀等級", "主觀評分", "主觀評語"],
                        datatype=["number", "str", "str", "number", "str", "number", "str"],
                        interactive=False,
                        label="實驗評價紀錄表"
                    )
                    csv_file_out = gr.File(label="下載評價 CSV 檔")

                with gr.Tab("🛡️ 浮水印嵌入與萃取"):
                    wm_enable = gr.Checkbox(value=False, label="✅ 啟用 DCT + Arnold 浮水印嵌入與 5 步驟盲萃取還原")
                    with gr.Row():
                        wm_logo_img = gr.Image(value=create_default_logo(), label="原始 Logo w(x,y) [128×128]", type="numpy")
                        wm_perm_out = gr.Image(label="嵌入置亂 wp(x,y)", type="numpy", interactive=False)
                        wm_ext_wp_out = gr.Image(label="3. Polarity 萃取 Wp'(x,y)", type="numpy", interactive=False)
                    with gr.Row():
                        wm_rec_out = gr.Image(label="4. Permute 還原 Logo Wr(x,y)", type="numpy", interactive=False)
                        wm_host_rec_out = gr.Image(label="5. IDCT 還原目標影像 fr(x,y) [Target Image]", type="numpy", interactive=False)
                    with gr.Row():
                        wm_k = gr.Slider(1, 20, value=3, step=1, label="加密矩陣參數 k (T_k)")
                        wm_r = gr.Slider(1, 50, value=12, step=1, label="加密迭代次數 r (T_k^r)")
                        wm_alpha = gr.Slider(1.0, 50.0, value=15.0, step=1.0, label="極性調製強度 α (Alpha)")
                    with gr.Row():
                        ext_k = gr.Number(value=3, precision=0, label="接收端解密密鑰 k'")
                        ext_r = gr.Number(value=12, precision=0, label="接收端解密次數 r'")
                    wm_status_display = gr.Markdown()

                with gr.Tab("🔄 系統流程圖"):
                    flow_plot = gr.Plot(label="即時中文參數流程圖")
                    gr.Markdown("流程圖會隨您拉動滑桿、切換濾波器或啟用浮水印即時更新數值與評價摘要。")

                with gr.Tab("🎨 RGB 調整"):
                    with gr.Row():
                        r_gain = gr.Slider(0.0, 2.5, value=1.0, step=0.05, label="R 增益")
                        r_off = gr.Slider(-100, 100, value=0, step=1, label="R 偏移")
                    with gr.Row():
                        g_gain = gr.Slider(0.0, 2.5, value=1.0, step=0.05, label="G 增益")
                        g_off = gr.Slider(-100, 100, value=0, step=1, label="G 偏移")
                    with gr.Row():
                        b_gain = gr.Slider(0.0, 2.5, value=1.0, step=0.05, label="B 增益")
                        b_off = gr.Slider(-100, 100, value=0, step=1, label="B 偏移")

                with gr.Tab("📺 YUV 空間"):
                    yuv_std = gr.Radio(["BT.601 (SD)", "BT.709 (HD)"], value="BT.601 (SD)", label="轉換矩陣標準")
                    with gr.Row():
                        y_gain = gr.Slider(0.0, 2.5, value=1.0, step=0.05, label="Y 亮度對比")
                        y_off = gr.Slider(-100, 100, value=0, step=1, label="Y 亮度偏移")
                    with gr.Row():
                        u_gain = gr.Slider(0.0, 2.5, value=1.0, step=0.05, label="U (Cb) 飽和度")
                        u_off = gr.Slider(-80, 80, value=0, step=1, label="U 色偏")
                    with gr.Row():
                        v_gain = gr.Slider(0.0, 2.5, value=1.0, step=0.05, label="V (Cr) 飽和度")
                        v_off = gr.Slider(-80, 80, value=0, step=1, label="V 色偏")

                with gr.Tab("🔍 空間濾波器"):
                    filter_type = gr.Dropdown(
                        choices=[
                            "無濾波 (None)",
                            "高斯模糊 (Gaussian Blur)",
                            "均值模糊 (Box Blur)",
                            "中值濾波 (Median - 去椒鹽雜訊)",
                            "雙邊濾波 (Bilateral - 保邊磨皮)",
                            "銳利化 (Unsharp Mask)",
                            "Sobel 邊緣偵測",
                            "Laplacian 邊緣偵測",
                            "浮雕 (Emboss)",
                            "二值化 (Threshold)",
                            "灰階 (Grayscale)",
                            "負片 (Invert)",
                            "自訂 3x3 卷積核心 (Custom Kernel)"
                        ],
                        value="無濾波 (None)",
                        label="選擇濾波器"
                    )
                    ksize = gr.Slider(1, 15, value=5, step=2, label="核心大小 Kernel Size (奇數)")
                    sigma = gr.Slider(0.1, 10.0, value=1.5, step=0.1, label="Sigma (高斯 / 雙邊強度)")
                    sharpen_amt = gr.Slider(0.0, 3.0, value=1.0, step=0.1, label="銳利化強度 (Sharpen Amount)")
                    thresh_val = gr.Slider(0, 255, value=128, step=1, label="二值化閾值 (Threshold)")

                with gr.Tab("🧮 自訂 3x3 卷積"):
                    gr.Markdown("請在「空間濾波器」選擇 **自訂 3x3 卷積核心** 以啟用此矩陣：")
                    with gr.Row():
                        k00 = gr.Number(value=0, label="W[0,0]")
                        k01 = gr.Number(value=-1, label="W[0,1]")
                        k02 = gr.Number(value=0, label="W[0,2]")
                    with gr.Row():
                        k10 = gr.Number(value=-1, label="W[1,0]")
                        k11 = gr.Number(value=5, label="W[1,1]")
                        k12 = gr.Number(value=-1, label="W[1,2]")
                    with gr.Row():
                        k20 = gr.Number(value=0, label="W[2,0]")
                        k21 = gr.Number(value=-1, label="W[2,1]")
                        k22 = gr.Number(value=0, label="W[2,2]")
                    with gr.Row():
                        k_div = gr.Number(value=1, label="除數 (Divisor)")
                        k_bias = gr.Number(value=0, label="偏移 (Bias)")

    all_inputs = [
        input_img, ref_custom_img, ref_mode, diff_amp,
        pipeline_order,
        r_gain, g_gain, b_gain, r_off, g_off, b_off,
        yuv_std, y_gain, y_off, u_gain, u_off, v_gain, v_off,
        filter_type, ksize, sigma, sharpen_amt, thresh_val,
        k00, k01, k02, k10, k11, k12, k20, k21, k22, k_div, k_bias,
        wm_enable, wm_logo_img, wm_k, wm_r, wm_alpha, ext_k, ext_r
    ]

    all_outputs = [
        output_img, hist_plot, metrics_display, diff_img, flow_plot,
        wm_perm_out, wm_ext_wp_out, wm_rec_out, wm_host_rec_out, wm_status_display
    ]

    for comp in all_inputs:
        comp.change(fn=process_image, inputs=all_inputs, outputs=all_outputs)

    def add_evaluation_record(records, img_rgb, ref_custom_img, ref_mode, filter_type, wm_enable, score, note):
        if img_rgb is None:
            img_rgb = create_sample_image()
        ref_img = ref_custom_img if (ref_mode == "使用額外上傳的參考圖 (Ground Truth)" and ref_custom_img is not None) else img_rgb
        if ref_img.shape != img_rgb.shape:
            ref_img = cv2.resize(ref_img, (img_rgb.shape[1], img_rgb.shape[0]), interpolation=cv2.INTER_AREA)

        _, _, psnr_str, ssim_val, verdict_short = compute_quality_metrics(ref_img, img_rgb, 1)
        idx = len(records) + 1
        tag = f"{filter_type} + DCT浮水印" if wm_enable else filter_type
        row = [idx, tag, psnr_str, round(ssim_val, 4), verdict_short, int(score), note.strip() if note else "（無評語）"]
        updated = records + [row]
        return updated, updated

    def clear_evaluation_records():
        return [], []

    def export_evaluation_csv(records):
        path = "/tmp/image_evaluation_records.csv"
        headers = ["序號", "濾波器/浮水印", "PSNR", "SSIM", "客觀等級", "主觀評分", "主觀評語"]
        with open(path, "w", newline="", encoding="utf-8-sig") as f:
            writer = csv.writer(f)
            writer.writerow(headers)
            writer.writerows(records)
        return path

    add_eval_btn.click(
        fn=add_evaluation_record,
        inputs=[eval_records_state, output_img, ref_custom_img, ref_mode, filter_type, wm_enable, user_score, user_note],
        outputs=[eval_records_state, eval_table]
    )

    clear_eval_btn.click(
        fn=clear_evaluation_records,
        inputs=[],
        outputs=[eval_records_state, eval_table]
    )

    export_csv_btn.click(
        fn=export_evaluation_csv,
        inputs=[eval_records_state],
        outputs=[csv_file_out]
    )

    def reset_defaults():
        return [
            "與左側「原始影像」比較", 5,
            "調色 -> 濾波",
            1.0, 1.0, 1.0, 0, 0, 0,
            "BT.601 (SD)", 1.0, 0, 1.0, 0, 1.0, 0,
            "無濾波 (None)", 5, 1.5, 1.0, 128,
            0, -1, 0, -1, 5, -1, 0, -1, 0, 1, 0,
            False, create_default_logo(), 3, 12, 15.0, 3, 12
        ]

    reset_btn.click(
        fn=reset_defaults,
        inputs=[],
        outputs=all_inputs[2:]
    )

    demo.load(fn=process_image, inputs=all_inputs, outputs=all_outputs)

if __name__ == "__main__":
    demo.launch(share=True)
