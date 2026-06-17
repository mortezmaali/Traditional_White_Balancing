# -*- coding: utf-8 -*-
"""
Created on Sun Jun 14 10:20:30 2026

@author: Morteza
"""

import cv2
import numpy as np
import tkinter as tk
import time


# =========================
# User settings
# =========================

IMAGE_PATH = r"C:\Users\Morteza\OneDrive\Desktop\YouTube\WB\NikonD5200_Indoor_Scene_16_3500_D_CS.jpg"

SECONDS_PER_METHOD = 5
FPS = 30
WINDOW_NAME = "Classical White Balance Methods"


# =========================
# Utility functions
# =========================

def imread_unicode(path):
    """
    Safer image loading for Windows paths.
    """
    data = np.fromfile(path, dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Could not read image:\n{path}")
    return img


def to_uint8(img):
    return np.clip(img, 0, 255).astype(np.uint8)


def apply_channel_gains(img, channel_estimate):
    """
    Applies diagonal white-balance gains.

    img is BGR.
    channel_estimate is estimated illuminant/color cast in BGR.
    """
    img_f = img.astype(np.float32)

    channel_estimate = np.asarray(channel_estimate, dtype=np.float32)
    channel_estimate[channel_estimate < 1e-6] = 1e-6

    target = np.mean(channel_estimate)
    gains = target / channel_estimate

    out = img_f * gains.reshape(1, 1, 3)
    return to_uint8(out)


def simplest_color_balance(img, percent=1.0):
    """
    Classical automatic color balance by clipping low/high percentiles
    independently per channel.
    """
    img_f = img.astype(np.float32)
    out = np.zeros_like(img_f)

    for c in range(3):
        channel = img_f[:, :, c]
        low = np.percentile(channel, percent)
        high = np.percentile(channel, 100 - percent)

        if high <= low:
            out[:, :, c] = channel
        else:
            out[:, :, c] = (channel - low) * 255.0 / (high - low)

    return to_uint8(out)


def fit_to_screen(img, screen_w, screen_h):
    """
    Resize image to fit screen while keeping aspect ratio.
    Pads with black borders.
    """
    h, w = img.shape[:2]

    scale = min(screen_w / w, screen_h / h)
    new_w = int(w * scale)
    new_h = int(h * scale)

    resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)

    canvas = np.zeros((screen_h, screen_w, 3), dtype=np.uint8)
    x0 = (screen_w - new_w) // 2
    y0 = (screen_h - new_h) // 2

    canvas[y0:y0 + new_h, x0:x0 + new_w] = resized
    return canvas


def draw_label(img, label):
    """
    Draw large method name on image.
    """
    out = img.copy()
    h, w = out.shape[:2]

    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = max(1.2, min(w, h) / 550)
    thickness = max(3, int(font_scale * 2.5))

    text_size, baseline = cv2.getTextSize(label, font, font_scale, thickness)
    text_w, text_h = text_size

    pad_x = int(30 * font_scale)
    pad_y = int(22 * font_scale)

    x = int(45 * font_scale)
    y = int(75 * font_scale)

    rect_x1 = x - pad_x
    rect_y1 = y - text_h - pad_y
    rect_x2 = x + text_w + pad_x
    rect_y2 = y + baseline + pad_y

    overlay = out.copy()
    cv2.rectangle(
        overlay,
        (rect_x1, rect_y1),
        (rect_x2, rect_y2),
        (0, 0, 0),
        -1
    )

    alpha = 0.55
    out = cv2.addWeighted(overlay, alpha, out, 1 - alpha, 0)

    cv2.putText(
        out,
        label,
        (x, y),
        font,
        font_scale,
        (255, 255, 255),
        thickness,
        cv2.LINE_AA
    )

    return out


# =========================
# White balance methods
# =========================

def gray_world(img):
    """
    Assumes the average scene color should be gray.
    """
    img_f = img.astype(np.float32)
    estimate = np.mean(img_f, axis=(0, 1))
    return apply_channel_gains(img, estimate)


def white_patch_max_rgb(img):
    """
    Max-RGB / White Patch method.
    Uses very bright pixels to estimate the illuminant.
    """
    img_f = img.astype(np.float32)
    estimate = np.percentile(img_f.reshape(-1, 3), 99.9, axis=0)
    return apply_channel_gains(img, estimate)


def perfect_reflector(img, top_percent=1.0):
    """
    Uses the brightest pixels in the image as approximate white/reflector pixels.
    """
    img_f = img.astype(np.float32)

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    threshold = np.percentile(gray, 100 - top_percent)

    mask = gray >= threshold

    if np.sum(mask) < 10:
        return gray_world(img)

    estimate = np.mean(img_f[mask], axis=0)
    return apply_channel_gains(img, estimate)


def shades_of_gray(img, p=6):
    """
    Generalization of Gray World using Minkowski norm.
    p=1 is close to Gray World.
    Large p approaches White Patch.
    """
    img_f = img.astype(np.float32)
    estimate = np.power(np.mean(np.power(img_f, p), axis=(0, 1)), 1.0 / p)
    return apply_channel_gains(img, estimate)


def gray_edge_first_order(img, p=1):
    """
    Gray Edge method using first-order image derivatives.
    """
    img_f = img.astype(np.float32)

    blurred = cv2.GaussianBlur(img_f, (0, 0), sigmaX=1.0)

    estimates = []

    for c in range(3):
        channel = blurred[:, :, c]

        dx = cv2.Sobel(channel, cv2.CV_32F, 1, 0, ksize=3)
        dy = cv2.Sobel(channel, cv2.CV_32F, 0, 1, ksize=3)

        mag = np.sqrt(dx ** 2 + dy ** 2)

        if p == 1:
            estimate = np.mean(mag)
        else:
            estimate = np.power(np.mean(np.power(mag, p)), 1.0 / p)

        estimates.append(estimate)

    estimates = np.array(estimates)

    if np.any(estimates < 1e-6):
        return gray_world(img)

    return apply_channel_gains(img, estimates)


def gray_edge_second_order(img, p=1):
    """
    Gray Edge method using second-order derivatives.
    """
    img_f = img.astype(np.float32)

    blurred = cv2.GaussianBlur(img_f, (0, 0), sigmaX=1.0)

    estimates = []

    for c in range(3):
        channel = blurred[:, :, c]

        lap = cv2.Laplacian(channel, cv2.CV_32F, ksize=3)
        mag = np.abs(lap)

        if p == 1:
            estimate = np.mean(mag)
        else:
            estimate = np.power(np.mean(np.power(mag, p)), 1.0 / p)

        estimates.append(estimate)

    estimates = np.array(estimates)

    if np.any(estimates < 1e-6):
        return gray_world(img)

    return apply_channel_gains(img, estimates)


def single_scale_retinex(img, sigma=80):
    """
    Classical Retinex-style correction.
    """
    img_f = img.astype(np.float32) + 1.0

    blur = cv2.GaussianBlur(img_f, (0, 0), sigmaX=sigma, sigmaY=sigma)
    retinex = np.log(img_f) - np.log(blur + 1.0)

    out = np.zeros_like(retinex)

    for c in range(3):
        ch = retinex[:, :, c]
        low = np.percentile(ch, 1)
        high = np.percentile(ch, 99)

        if high <= low:
            out[:, :, c] = ch
        else:
            out[:, :, c] = (ch - low) * 255.0 / (high - low)

    return to_uint8(out)


def multi_scale_retinex(img, sigmas=(15, 80, 250)):
    """
    Multi-scale Retinex.
    """
    img_f = img.astype(np.float32) + 1.0
    retinex = np.zeros_like(img_f)

    for sigma in sigmas:
        blur = cv2.GaussianBlur(img_f, (0, 0), sigmaX=sigma, sigmaY=sigma)
        retinex += np.log(img_f) - np.log(blur + 1.0)

    retinex /= len(sigmas)

    out = np.zeros_like(retinex)

    for c in range(3):
        ch = retinex[:, :, c]
        low = np.percentile(ch, 1)
        high = np.percentile(ch, 99)

        if high <= low:
            out[:, :, c] = ch
        else:
            out[:, :, c] = (ch - low) * 255.0 / (high - low)

    return to_uint8(out)


# =========================
# Main program
# =========================

def main():
    img = imread_unicode(IMAGE_PATH)

    # Get screen size
    root = tk.Tk()
    root.withdraw()
    screen_w = root.winfo_screenwidth()
    screen_h = root.winfo_screenheight()
    root.destroy()

    print("Loaded image:", IMAGE_PATH)
    print("Image shape:", img.shape)
    print("Screen size:", screen_w, "x", screen_h)

    methods = [
        ("Original Image", lambda x: x),
        ("Gray World", gray_world),
        ("White Patch / Max RGB", white_patch_max_rgb),
        ("Perfect Reflector", perfect_reflector),
        ("Shades of Gray", shades_of_gray),
        ("Gray Edge - 1st Order", gray_edge_first_order),
        ("Gray Edge - 2nd Order", gray_edge_second_order),
        ("Simplest Color Balance", simplest_color_balance),
        ("Single-Scale Retinex", single_scale_retinex),
        ("Multi-Scale Retinex", multi_scale_retinex),
    ]

    results = []

    for name, func in methods:
        print("Processing:", name)
        corrected = func(img)
        results.append((name, corrected))

    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.setWindowProperty(WINDOW_NAME, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

    delay_ms = int(1000 / FPS)
    frames_per_method = int(SECONDS_PER_METHOD * FPS)

    for name, result in results:
        display = fit_to_screen(result, screen_w, screen_h)
        display = draw_label(display, name)

        for _ in range(frames_per_method):
            cv2.imshow(WINDOW_NAME, display)

            key = cv2.waitKey(delay_ms) & 0xFF

            if key == 27 or key == ord("q"):
                cv2.destroyAllWindows()
                return

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()