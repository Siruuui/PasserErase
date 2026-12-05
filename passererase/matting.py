"""Mask-guided subject extraction and foreground/background recomposition."""
import gc
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

def dilate(mask, radius):
    mask = mask.astype(np.uint8)
    if radius <= 0:
        return mask
    return cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1)))


class SAM2Matter:
    """Official SAM2Matting image path, loaded strictly from a local snapshot."""

    def __init__(self, source, weights, variant, device="cuda:0"):
        if variant not in {"tiny", "base_plus"}:
            raise ValueError("SAM2Matting variant must be tiny or base_plus")
        source = Path(source).resolve()
        if not (source / "sam2/sam2matting_image_predictor.py").is_file():
            raise FileNotFoundError("Official SAM2Matting source is missing: " + str(source))
        if not Path(weights).is_file():
            raise FileNotFoundError(weights)
        self.device = torch.device(device)
        if self.device.type != "cuda":
            raise ValueError("SAM2Matting inference requires CUDA")
        if str(source) not in sys.path:
            sys.path.insert(0, str(source))
        import sam2
        if not Path(sam2.__file__).resolve().is_relative_to(source):
            raise RuntimeError("Another sam2 package was already imported; use a fresh process")
        from sam2.build_sam import build_sam2matting
        from sam2.sam2matting_image_predictor import SAM2MattingImagePredictor

        config = {"tiny": "configs/sam2matting-sam2.1tiny.yaml",
                  "base_plus": "configs/sam2matting-sam2.1base+.yaml"}[variant]
        model = build_sam2matting(config, ckpt_path=None, device=str(self.device))
        checkpoint = torch.load(weights, map_location="cpu", weights_only=True)
        model.load_state_dict(checkpoint["model"], strict=True)
        del checkpoint
        self.parameters = sum(parameter.numel() for parameter in model.parameters())
        self.predictor = SAM2MattingImagePredictor(model.eval())

    @torch.inference_mode()
    def predict(self, image, retained_mask):
        retained_mask = np.asarray(retained_mask, dtype=bool)
        if retained_mask.shape != (image.height, image.width):
            raise ValueError("Matting guidance shape differs from input image")
        if not retained_mask.any():
            return np.zeros(retained_mask.shape, dtype=np.float32)
        if self.predictor is None:
            raise RuntimeError("Matting model is closed")
        raw = torch.from_numpy(retained_mask.copy())
        # Match the official mask-to-logit and resize operations exactly.
        prompt = raw.float()[None, None] * 20 - 10
        prompt = torch.nn.functional.interpolate(prompt, (256, 256), mode="bilinear", align_corners=False)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            encoded = self.predictor.set_image(image.convert("RGB"))
            _, alpha, _ = self.predictor.predict(img=encoded, raw_mask=raw,
                                               mask_input=prompt, multimask_output=False)
        alpha = np.asarray(alpha, dtype=np.float32).squeeze(axis=0)
        if alpha.shape != retained_mask.shape or not np.isfinite(alpha).all():
            raise RuntimeError("Matting returned a non-finite or incorrectly sized alpha")
        # Use the official exported 8-bit matte precision. This also gives exact
        # zero/one endpoints instead of expanding removal support for sub-byte noise.
        alpha = np.floor(np.clip(alpha, 0., 1.) * 255.) / 255.
        if not alpha.any():
            raise RuntimeError("Matting lost all foreground despite nonempty retained-person guidance")
        return alpha

    def close(self):
        self.predictor = None
        gc.collect()
        torch.cuda.empty_cache()


def retained_guidance(people, decision, shape, dilation_radius=0):
    """Expand retained-person guidance before the model estimates soft alpha."""
    if type(dilation_radius) is not int or dilation_radius < 0:
        raise ValueError("Guidance dilation radius must be a nonnegative integer")
    decision.validate(people)
    retained = np.zeros(shape, dtype=bool)
    for person in people:
        if person.mask.shape != tuple(shape):
            raise ValueError("Person mask shape differs from input image")
        if person.id in decision.protected:
            retained |= person.mask.astype(bool)
    return dilate(retained, dilation_radius).astype(bool)


def full_person_erase(people, alpha, radius=7, geometry="convex_hull"):
    """Erase all detected people, including subjects, before restoring foreground."""
    alpha = checked_alpha(alpha)
    if geometry not in {"instances", "convex_hull"}:
        raise ValueError("Unsupported matting removal geometry")
    if type(radius) is not int or radius < 0:
        raise ValueError("Removal radius must be a nonnegative integer")
    support = alpha > 0
    for person in people:
        if person.mask.shape != alpha.shape:
            raise ValueError("Person mask shape differs from alpha")
        support |= person.mask.astype(bool)
    support = dilate(support, radius)
    if geometry == "convex_hull":
        points = cv2.findNonZero(support)
        if points is not None:
            support = np.zeros_like(support)
            cv2.fillConvexPoly(support, cv2.convexHull(points), 1)
    return support * 255


def checked_alpha(alpha):
    alpha = np.asarray(alpha, dtype=np.float32)
    if alpha.ndim != 2 or not np.isfinite(alpha).all() or np.any((alpha < 0) | (alpha > 1)):
        raise ValueError("Alpha must be a finite HxW array in [0, 1]")
    return alpha


def estimate_foreground(image, alpha, method="multilevel"):
    """Recover foreground RGB; alpha alone cannot remove old-background colors."""
    alpha = checked_alpha(alpha)
    rgb = np.asarray(image.convert("RGB"), dtype=np.float64) / 255.
    if rgb.shape[:2] != alpha.shape:
        raise ValueError("Foreground estimation dimensions differ")
    if method == "original":
        return rgb.astype(np.float32)
    if method != "multilevel":
        raise ValueError("Foreground estimator must be multilevel or original")
    if not alpha.any():
        return np.zeros_like(rgb, dtype=np.float32)
    from pymatting import estimate_foreground_ml
    foreground = estimate_foreground_ml(rgb, alpha.astype(np.float64))
    if foreground.shape != rgb.shape or not np.isfinite(foreground).all():
        raise RuntimeError("Foreground estimation returned invalid RGB")
    # Fully opaque pixels contain no old background mixture and stay exact.
    foreground[alpha == 1] = rgb[alpha == 1]
    return np.clip(foreground, 0., 1.).astype(np.float32)


def foreground_composite(original, repaired, erase, alpha, foreground):
    """Composite straight foreground RGB over repaired background within edit support."""
    alpha = checked_alpha(alpha)
    original_rgb = np.asarray(original.convert("RGB"))
    repaired_rgb = np.asarray(repaired.convert("RGB"))
    foreground = np.asarray(foreground, dtype=np.float32)
    erase = np.asarray(erase)
    if (original_rgb.shape != repaired_rgb.shape or foreground.shape != original_rgb.shape
            or erase.shape != alpha.shape or original_rgb.shape[:2] != alpha.shape):
        raise ValueError("Composite dimensions differ")
    if not np.isfinite(foreground).all() or np.any((foreground < 0) | (foreground > 1)):
        raise ValueError("Foreground RGB must be finite in [0, 1]")
    if np.any((alpha > 0) & (erase == 0)):
        raise ValueError("Erase support must contain all foreground alpha support")
    blend = foreground * alpha[..., None] * 255. + repaired_rgb * (1. - alpha[..., None])
    result = original_rgb.copy()
    editable = erase > 0
    result[editable] = np.rint(blend[editable]).clip(0, 255).astype(np.uint8)
    result[alpha == 1] = original_rgb[alpha == 1]
    return Image.fromarray(result)
