"""
SẢN PHẨM MÔN XỬ LÝ ẢNH - BIẾN ĐỔI LOGARIT (Log Transformation)
================================================================

Công thức:
    s = c * log(1 + r)          (biến đổi log)
    s = exp(r / c) - 1          (biến đổi log ngược - inverse log)

    r : mức xám ảnh đầu vào (0..255)
    s : mức xám ảnh đầu ra
    c : hằng số tỉ lệ. Chọn c = 255 / log(1 + r_max) để ảnh ra phủ đủ 0..255.

Ý nghĩa:
    - Giãn các mức xám TỐI (r nhỏ), nén các mức xám SÁNG (r lớn)
      => làm rõ chi tiết vùng tối.
    - Hay dùng để hiển thị phổ Fourier (dải động rất lớn).

Cách chạy (VS Code / terminal):
    python log_transform.py                     # dùng ảnh mẫu tự sinh
    python log_transform.py --input anh.jpg     # dùng ảnh của bạn
    python log_transform.py --input anh.jpg --c 40 --out ket_qua

Thư viện: opencv-python, numpy, matplotlib
"""
import argparse
import os

import cv2
import matplotlib

matplotlib.use("Agg")  # lưu file, không cần cửa sổ; đổi thành "TkAgg" nếu muốn hiện cửa sổ
import matplotlib.pyplot as plt
import numpy as np


# --------------------------------------------------------------------------
# 1. Các hàm biến đổi
# --------------------------------------------------------------------------
def auto_c(max_val):
    """c sao cho mức xám lớn nhất của ảnh ánh xạ đúng về 255."""
    return 255.0 / np.log(1.0 + max(float(max_val), 1.0))


def log_transform(img, c=None):
    """Biến đổi log trên ảnh xám uint8. Trả về (ảnh kết quả, c đã dùng)."""
    f = img.astype(np.float64)
    if c is None:
        c = auto_c(f.max())
    s = c * np.log1p(f)
    return np.clip(s, 0, 255).astype(np.uint8), c


def inverse_log_transform(img, c=None):
    """Biến đổi log ngược: s = exp(r/c) - 1 (làm tối vùng sáng, giãn vùng sáng)."""
    f = img.astype(np.float64)
    if c is None:
        c = 255.0 / np.log(256.0)
    s = np.expm1(f / c)
    return np.clip(s, 0, 255).astype(np.uint8), c


def log_transform_color(img_bgr, c=None):
    """Ảnh màu: chỉ biến đổi kênh V (độ sáng) trong HSV để không lệch màu."""
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    v, c = log_transform(hsv[:, :, 2], c)
    hsv[:, :, 2] = v
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR), c


def fourier_spectrum(gray):
    """Trả về (phổ biên độ thô, phổ sau log) đều chuẩn hoá về uint8."""
    F = np.fft.fftshift(np.fft.fft2(gray.astype(np.float64)))
    mag = np.abs(F)
    raw = cv2.normalize(mag, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    logged = cv2.normalize(np.log1p(mag), None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    return raw, logged


# --------------------------------------------------------------------------
# 2. Ảnh mẫu (tự sinh) - ảnh thiếu sáng, chi tiết ẩn trong vùng tối
# --------------------------------------------------------------------------
def make_dark_sample(h=360, w=520):
    rng = np.random.default_rng(7)
    x = np.linspace(0, 1, w)[None, :]
    y = np.linspace(0, 1, h)[:, None]
    base = 6 + 22 * (0.5 * x + 0.5 * y)                 # nền rất tối 6..28
    img = np.repeat(base[:, :, None], 3, axis=2).astype(np.float64)

    def shade(col, k):  # màu tối
        return tuple(int(v * k) for v in col)

    canvas = img.astype(np.uint8)
    cv2.circle(canvas, (120, 130), 70, shade((60, 90, 200), 0.35), -1)
    cv2.rectangle(canvas, (250, 70), (420, 200), shade((70, 180, 90), 0.30), -1)
    cv2.ellipse(canvas, (200, 270), (120, 45), 0, 0, 360, shade((200, 120, 60), 0.28), -1)
    cv2.line(canvas, (20, 330), (500, 40), shade((200, 200, 200), 0.25), 6)
    cv2.putText(canvas, "XU LY ANH", (260, 320), cv2.FONT_HERSHEY_SIMPLEX, 1.4,
                shade((220, 220, 220), 0.22), 3, cv2.LINE_AA)
    # một điểm sáng để ảnh có giá trị max cao (giống ảnh chụp đêm)
    cv2.circle(canvas, (470, 300), 10, (255, 255, 255), -1)
    noise = rng.normal(0, 2.0, canvas.shape)
    return np.clip(canvas.astype(np.float64) + noise, 0, 255).astype(np.uint8)


def make_texture_sample(size=256):
    """Ảnh có cấu trúc tuần hoàn để phổ Fourier có đỉnh rất lớn ở tâm."""
    yy, xx = np.mgrid[0:size, 0:size]
    img = 128 + 60 * np.sin(2 * np.pi * xx / 16) + 40 * np.sin(2 * np.pi * yy / 32)
    cv2.circle(img, (size // 2, size // 2), 40, 220, -1)
    cv2.rectangle(img, (30, 30), (90, 90), 30, -1)
    return np.clip(img, 0, 255).astype(np.uint8)


# --------------------------------------------------------------------------
# 3. Thống kê + vẽ hình
# --------------------------------------------------------------------------
def stats(name, a):
    print(f"{name:<28} min={a.min():3d}  max={a.max():3d}  mean={a.mean():6.2f}  std={a.std():6.2f}")


def to_rgb(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB) if img.ndim == 3 else img


def show(ax, img, title):
    ax.imshow(to_rgb(img), cmap="gray", vmin=0, vmax=255)
    ax.set_title(title, fontsize=10)
    ax.axis("off")


def fig_curves(path):
    r = np.arange(256)
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    ax.plot(r, r, "k--", label="Đồng nhất (s = r)")
    for c in (20, 35):
        ax.plot(r, np.clip(c * np.log1p(r), 0, 255), label=f"Log, c = {c}")
    c0 = 255 / np.log(256)
    ax.plot(r, c0 * np.log1p(r), lw=2.5, label=f"Log, c = {c0:.1f} (tự động)")
    ax.plot(r, np.clip(np.expm1(r / c0), 0, 255), label="Log ngược, c = 46")
    ax.set_xlim(0, 255); ax.set_ylim(0, 255)
    ax.set_xlabel("Mức xám vào r"); ax.set_ylabel("Mức xám ra s")
    ax.set_title("Đường cong biến đổi logarit"); ax.grid(alpha=0.3); ax.legend()
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def fig_main(src, res, path, c):
    gray_s = cv2.cvtColor(src, cv2.COLOR_BGR2GRAY) if src.ndim == 3 else src
    gray_r = cv2.cvtColor(res, cv2.COLOR_BGR2GRAY) if res.ndim == 3 else res
    fig, ax = plt.subplots(2, 2, figsize=(11, 8))
    show(ax[0, 0], src, "Ảnh gốc (thiếu sáng)")
    show(ax[0, 1], res, f"Sau biến đổi log (c = {c:.2f})")
    ax[1, 0].hist(gray_s.ravel(), bins=64, range=(0, 255), color="#4C72B0")
    ax[1, 0].set_title("Histogram ảnh gốc"); ax[1, 0].set_xlabel("Mức xám")
    ax[1, 1].hist(gray_r.ravel(), bins=64, range=(0, 255), color="#DD8452")
    ax[1, 1].set_title("Histogram sau biến đổi log"); ax[1, 1].set_xlabel("Mức xám")
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def fig_c_compare(src, path, c_list):
    fig, ax = plt.subplots(1, len(c_list) + 1, figsize=(3.2 * (len(c_list) + 1), 3.6))
    show(ax[0], src, "Ảnh gốc")
    for a, c in zip(ax[1:], c_list):
        out, cu = (log_transform_color(src, c) if src.ndim == 3 else log_transform(src, c))
        show(a, out, f"c = {cu:.1f}")
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def fig_log_vs_inverse(src, path):
    fwd, _ = log_transform_color(src)
    gray = cv2.cvtColor(src, cv2.COLOR_BGR2GRAY)
    inv_g, _ = inverse_log_transform(cv2.cvtColor(fwd, cv2.COLOR_BGR2GRAY))
    fig, ax = plt.subplots(1, 3, figsize=(12, 4))
    show(ax[0], gray, "Ảnh xám gốc")
    show(ax[1], cv2.cvtColor(fwd, cv2.COLOR_BGR2GRAY), "Log")
    show(ax[2], inv_g, "Log ngược của ảnh đã log")
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def fig_fourier(gray, raw, logged, path):
    fig, ax = plt.subplots(1, 3, figsize=(12, 4))
    show(ax[0], gray, "Ảnh gốc")
    show(ax[1], raw, "Phổ Fourier thô (chỉ thấy 1 điểm sáng)")
    show(ax[2], logged, "Phổ Fourier sau biến đổi log")
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


# --------------------------------------------------------------------------
# 4. Chương trình chính
# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="Biến đổi logarit - Xử lý ảnh")
    ap.add_argument("--input", help="đường dẫn ảnh (bỏ trống = ảnh mẫu tự sinh)")
    ap.add_argument("--c", type=float, default=None, help="hằng số c (bỏ trống = tự tính)")
    ap.add_argument("--out", default="ket_qua", help="thư mục lưu kết quả")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    if args.input:
        src = cv2.imread(args.input, cv2.IMREAD_COLOR)
        if src is None:
            raise SystemExit(f"Không đọc được ảnh: {args.input}")
    else:
        src = make_dark_sample()
    cv2.imwrite(os.path.join(args.out, "01_anh_goc.png"), src)

    # --- Phần 1: làm sáng ảnh tối
    res, c = log_transform_color(src, args.c)
    cv2.imwrite(os.path.join(args.out, "02_anh_log.png"), res)
    print(f"Hằng số c = {c:.4f}\n")
    stats("Ảnh gốc (xám)", cv2.cvtColor(src, cv2.COLOR_BGR2GRAY))
    stats("Ảnh sau log (xám)", cv2.cvtColor(res, cv2.COLOR_BGR2GRAY))

    fig_curves(os.path.join(args.out, "03_duong_cong_log.png"))
    fig_main(src, res, os.path.join(args.out, "04_so_sanh_histogram.png"), c)
    fig_c_compare(src, os.path.join(args.out, "05_so_sanh_cac_gia_tri_c.png"), [20, 35, 60])
    fig_log_vs_inverse(src, os.path.join(args.out, "06_log_va_log_nguoc.png"))

    # --- Phần 2: hiển thị phổ Fourier (ứng dụng kinh điển của biến đổi log)
    gray = cv2.cvtColor(src, cv2.COLOR_BGR2GRAY) if args.input else make_texture_sample()
    raw, logged = fourier_spectrum(gray)
    fig_fourier(gray, raw, logged, os.path.join(args.out, "07_pho_fourier.png"))
    print()
    stats("Phổ Fourier thô", raw)
    stats("Phổ Fourier sau log", logged)
    print(f"\nĐã lưu kết quả vào thư mục: {os.path.abspath(args.out)}")


if __name__ == "__main__":
    main()
