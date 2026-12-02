from __future__ import annotations

import albumentations as A
import cv2
import numpy as np
import torch
from albumentations.pytorch import ToTensorV2
from typing import Optional, Tuple

from utils.config import AugmentConfig, DataConfig

_INTERP = {
    "bilinear": cv2.INTER_LINEAR,
    "bicubic": cv2.INTER_CUBIC,
    "nearest": cv2.INTER_NEAREST,
    "area": cv2.INTER_AREA,
    "lanczos": cv2.INTER_LANCZOS4,
}
_TRAIN_RANDOM_INTERPS = (cv2.INTER_AREA, cv2.INTER_LINEAR, cv2.INTER_CUBIC)


def resolve_interp(
    name: str,
    scale: float = 1.0,
    train: bool = False,
    random_interp: bool = False,
) -> int:
    if train and random_interp:
        return int(np.random.choice(_TRAIN_RANDOM_INTERPS))
    key = (name or "auto").lower()
    if key == "auto":
        return cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    return _INTERP.get(key, cv2.INTER_LINEAR)


class DualTowerTransforms:
    """构建两阶段训练变换 (空间几何 + 画质退化) 与验证变换。"""

    def __init__(self, cfg: DataConfig):
        self.cfg = cfg
        self.aug: AugmentConfig = cfg.augment
        self.train_geom = self._build_train_geom()
        self.train_degrade = self._build_train_degrade(degrade_prob_override=None)
        self.force_degrade = self._build_train_degrade(degrade_prob_override=1.0)
        self.post = A.Compose([self._normalize(), ToTensorV2()])

        self.train = A.Compose([self.train_geom, self.train_degrade, self.post])
        self.val = A.Compose([self._common_resize(train=False), self.post])

    # ---------------- resize / letterbox ---------------- #
    @staticmethod
    def letterbox(
        image: np.ndarray,
        size: int,
        pad_value: int,
        interp: int | str = "auto",
        train: bool = False,
        random_interp: bool = False,
    ) -> np.ndarray:
        h, w = image.shape[:2]
        scale = min(size / h, size / w)
        nh, nw = int(round(h * scale)), int(round(w * scale))
        ih, iw = size - nh, size - nw
        top, left = ih // 2, iw // 2
        interp_flag = interp if isinstance(interp, int) else resolve_interp(
            interp, scale=scale, train=train, random_interp=random_interp
        )
        resized = cv2.resize(image, (nw, nh), interpolation=interp_flag)
        canvas = np.full((size, size, image.shape[2]), pad_value, dtype=image.dtype)
        canvas[top:top + nh, left:left + nw] = resized
        return canvas

    @staticmethod
    def apply_crop(
        image: np.ndarray,
        method: str,
        scale_range: tuple[float, float],
        directional_prob: float = 0.5,
    ) -> np.ndarray:
        h, w = image.shape[:2]
        if h < 16 or w < 16:
            return image

        s_min, s_max = scale_range
        ratio = np.random.uniform(s_min, s_max)

        actual_method = method
        if method == "hybrid":
            actual_method = "directional" if np.random.rand() < directional_prob else "random"

        if actual_method == "directional":
            direction = np.random.randint(0, 4)
            if direction in (0, 1):
                cw = max(8, int(round(w * ratio)))
                return image[:, w - cw :] if direction == 0 else image[:, :cw]
            else:
                ch = max(8, int(round(h * ratio)))
                return image[h - ch :, :] if direction == 2 else image[:ch, :]

        ch = max(8, int(round(h * ratio)))
        cw = max(8, int(round(w * ratio)))

        if actual_method == "center":
            top = (h - ch) // 2
            left = (w - cw) // 2
        else:
            top = np.random.randint(0, max(1, h - ch + 1))
            left = np.random.randint(0, max(1, w - cw + 1))

        return image[top : top + ch, left : left + cw]

    # ---------------- 构建 ---------------- #
    def _common_resize(self, train: bool):
        r = self.aug.resize
        rnd = bool(train and getattr(r, "random_interp", False))

        if r.method == "letterbox":
            def _letterbox_op(image, **kwargs):
                return self.letterbox(
                    image, r.size, r.pad_value, interp=r.interp, train=train, random_interp=rnd
                )
            return A.Lambda(name="Letterbox", image=_letterbox_op, p=1.0)

        if r.method == "shortest_edge":
            def _shortest_op(image, **kwargs):
                h, w = image.shape[:2]
                scale = r.size / min(h, w)
                nh, nw = int(round(h * scale)), int(round(w * scale))
                flag = resolve_interp(r.interp, scale=scale, train=train, random_interp=rnd)
                return cv2.resize(image, (nw, nh), interpolation=flag)
            return A.Lambda(name="ShortestEdgeResize", image=_shortest_op, p=1.0)

        def _direct_op(image, **kwargs):
            h, w = image.shape[:2]
            scale = min(r.size / h, r.size / w)
            flag = resolve_interp(r.interp, scale=scale, train=train, random_interp=rnd)
            return cv2.resize(image, (r.size, r.size), interpolation=flag)
        return A.Lambda(name="DirectResize", image=_direct_op, p=1.0)

    def _build_train_geom(self):
        a = self.aug
        ops = []
        geom_interp = _INTERP.get(a.resize.interp.lower(), cv2.INTER_LINEAR)

        if a.crop.enabled and a.crop.prob > 0:
            scale_tuple = (float(a.crop.scale[0]), float(a.crop.scale[1]))
            crop_method = a.crop.method.lower()
            dir_prob = a.crop.directional_prob

            def _crop_op(image, **kwargs):
                return self.apply_crop(image, crop_method, scale_tuple, dir_prob)

            ops.append(A.Lambda(name="AdaptiveCrop", image=_crop_op, p=a.crop.prob))

        ops.append(self._common_resize(train=True))

        if a.flip and a.flip > 0:
            ops.append(A.HorizontalFlip(p=a.flip))
        if a.vflip and a.vflip > 0:
            ops.append(A.VerticalFlip(p=a.vflip))

        if a.rotate.prob > 0:
            ops.append(A.Rotate(
                limit=tuple(a.rotate.limit),
                p=a.rotate.prob,
                border_mode=0,
                interpolation=geom_interp,
                fill=(a.resize.pad_value, a.resize.pad_value, a.resize.pad_value)
            ))

        if a.affine.prob > 0:
            ops.append(A.Affine(
                scale=tuple(a.affine.scale) if isinstance(a.affine.scale, list) else a.affine.scale,
                shear=a.affine.shear,
                translate_percent=a.affine.percent,
                p=a.affine.prob,
                interpolation=geom_interp,
                fill=(a.resize.pad_value, a.resize.pad_value, a.resize.pad_value),
            ))

        if a.perspective.prob > 0:
            ops.append(A.Perspective(
                scale=tuple(a.perspective.scale),
                p=a.perspective.prob,
                border_mode=0,
                interpolation=geom_interp,
                fill=(a.resize.pad_value, a.resize.pad_value, a.resize.pad_value),
            ))

        if a.hsv.prob > 0:
            ops.append(A.HueSaturationValue(
                hue_shift_limit=int(a.hsv.h * 180),
                sat_shift_limit=int(a.hsv.s * 100),
                val_shift_limit=int(a.hsv.v * 100),
                p=a.hsv.prob,
            ))

        return A.Compose(ops)

    def _build_train_degrade(self, degrade_prob_override: Optional[float] = None):
        a = self.aug
        ops = []
        d = getattr(a, "degrade", None)

        if d is not None and d.enabled and (degrade_prob_override is not None or d.prob > 0):
            degrade_choices = [
                A.ImageCompression(
                    compression_type="jpeg",
                    quality_range=(int(d.jpeg_quality[0]), int(d.jpeg_quality[1])),
                    p=1.0,
                ),
                A.Downscale(
                    scale_range=(float(d.downscale[0]), float(d.downscale[1])),
                    interpolation_pair={"downscale": cv2.INTER_AREA, "upscale": cv2.INTER_LINEAR},
                    p=1.0,
                ),
                A.GaussNoise(
                    std_range=(float(d.gauss_noise[0]), float(d.gauss_noise[1])),
                    p=1.0,
                ),
                A.Sharpen(
                    alpha=(float(d.sharpen_alpha[0]), float(d.sharpen_alpha[1])),
                    lightness=(0.6, 1.0),
                    p=1.0,
                ),
            ]
            n_ops = max(1, min(int(d.num_ops), len(degrade_choices)))
            outer_p = float(degrade_prob_override if degrade_prob_override is not None else d.prob)
            ops.append(A.SomeOf(degrade_choices, n=n_ops, replace=False, p=outer_p))

        if a.gauss_blur.prob > 0:
            ops.append(A.GaussianBlur(
                blur_limit=tuple(a.gauss_blur.blur),
                sigma_limit=tuple(a.gauss_blur.sigma),
                p=a.gauss_blur.prob,
            ))

        if a.erase.prob > 0:
            h_min = max(1, int(a.erase.range[0] * a.resize.size))
            h_max = max(1, int(a.erase.range[1] * a.resize.size))
            try:
                erase_op = A.CoarseDropout(
                    num_holes_range=(1, a.erase.max_holes),
                    hole_height_range=(h_min, h_max),
                    hole_width_range=(h_min, h_max),
                    fill="random",
                    p=a.erase.prob,
                )
            except TypeError:
                erase_op = A.CoarseDropout(
                    num_holes=a.erase.max_holes,
                    max_height=h_max,
                    max_width=h_max,
                    min_height=h_min,
                    min_width=h_min,
                    fill_value="random",
                    p=a.erase.prob,
                )
            ops.append(erase_op)

        return A.Compose(ops)

    def _normalize(self):
        n = self.aug.normalize
        return A.Normalize(mean=n.mean, std=n.std, max_pixel_value=255.0)

    # ---------------- 调用 ---------------- #
    def apply_pair(self, image: np.ndarray) -> Tuple[torch.Tensor, torch.Tensor]:
        """生成空间对齐的 (clean_tensor, degraded_tensor) 双视图，用于画质不变性一致性约束。"""
        if not image.flags["C_CONTIGUOUS"]:
            image = np.ascontiguousarray(image)
        base_img = self.train_geom(image=image)["image"]
        clean_tensor = self.post(image=base_img)["image"].contiguous()
        deg_img = self.force_degrade(image=base_img)["image"]
        deg_tensor = self.post(image=deg_img)["image"].contiguous()
        return clean_tensor, deg_tensor

    def __call__(self, image: np.ndarray, train: bool = True) -> torch.Tensor:
        if not image.flags["C_CONTIGUOUS"]:
            image = np.ascontiguousarray(image)
        tf = self.train if train else self.val
        return tf(image=image)["image"].contiguous()
