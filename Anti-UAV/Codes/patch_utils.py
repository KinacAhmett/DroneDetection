# patch_utils.py
import cv2
import numpy as np
import random
import math

def make_checker_patch(size=128, cells=8):
    """ Basit ve güçlü bir 'high-frequency' checker patch (FP tetikler). """
    patch = np.zeros((size, size, 3), dtype=np.uint8)
    cell = size // cells
    for i in range(cells):
        for j in range(cells):
            c = 255 if (i + j) % 2 == 0 else 0
            patch[i*cell:(i+1)*cell, j*cell:(j+1)*cell] = (c, 255-c, c)  # renkli damalı
    return patch

def make_sine_patch(size=128, freq=12):
    """ Sine/cos dalgalı, kamera sıkıştırma ve motion’da da agresif kalan patch. """
    y, x = np.mgrid[0:size, 0:size]
    s = (np.sin(2*np.pi*x/freq) + np.cos(2*np.pi*y/freq))
    s = (s - s.min()) / (s.max()-s.min() + 1e-6)
    rgb = np.stack([
        s,
        (1 - s**0.7),
        ((s*0.5 + 0.5) % 1.0)
    ], axis=-1)
    patch = (rgb * 255).astype(np.uint8)
    return patch

def random_affine(patch, scale=1.0, rot_deg=0.0):
    """ Patch’i ölçekle/çevir/döndür. """
    h, w = patch.shape[:2]
    M = cv2.getRotationMatrix2D((w/2,h/2), rot_deg, scale)
    out = cv2.warpAffine(patch, M, (w,h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT101)
    return out

def blend_at(img, patch, center_xy, alpha=1.0):
    """ Patch’i img üstüne merkezden yapıştır (clamp + alpha blend). """
    H, W = img.shape[:2]
    ph, pw = patch.shape[:2]
    cx, cy = int(center_xy[0]), int(center_xy[1])
    x1 = max(0, cx - pw//2); y1 = max(0, cy - ph//2)
    x2 = min(W, x1 + pw);    y2 = min(H, y1 + ph)
    px1 = max(0, pw - (x2 - x1)); py1 = max(0, ph - (y2 - y1))
    roi = img[y1:y2, x1:x2]
    p   = patch[py1:py1+(y2-y1), px1:px1+(x2-x1)]
    if p.shape[0]==0 or p.shape[1]==0: return img
    if alpha < 1.0:
        blended = (alpha * p + (1-alpha) * roi).astype(np.uint8)
    else:
        blended = p
    img[y1:y2, x1:x2] = blended
    return img

def place_on_bbox(img, patch, bbox, rel_scale=0.6, rot_range=20, alpha=1.0):
    """ Patch’i bbox içine oturt (drone üstü için). bbox=(x,y,w,h) """
    x,y,w,h = map(int, bbox)
    if w<=0 or h<=0: return img
    target = int(min(w,h) * rel_scale)
    target = max(16, target)
    p = cv2.resize(patch, (target, target), interpolation=cv2.INTER_LINEAR)
    angle = random.uniform(-rot_range, rot_range)
    p = random_affine(p, scale=1.0, rot_deg=angle)
    cx = x + w//2; cy = y + h//2
    return blend_at(img, p, (cx, cy), alpha=alpha)

def place_random_bg(img, patch, min_scale=0.08, max_scale=0.18, alpha=1.0):
    """ Patch’i arka planda rastgele bir konuma yapıştır (FP testi). """
    H, W = img.shape[:2]
    s = random.uniform(min_scale, max_scale)
    target = int(min(H,W) * s)
    target = max(16, target)
    p = cv2.resize(patch, (target, target), interpolation=cv2.INTER_LINEAR)
    angle = random.uniform(-30, 30)
    p = random_affine(p, scale=1.0, rot_deg=angle)
    cx = random.randint(target//2, W - target//2)
    cy = random.randint(target//2, H - target//2)
    return blend_at(img, p, (cx, cy), alpha=alpha)
