"""Single-GPU, subject-aware photo editing."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import gc
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
import torch

from .inpainting import FluxInpainter
from .matting import SAM2Matter, estimate_foreground, foreground_composite, full_person_erase, retained_guidance
from .segmentation import Segmenter
from .selection import QwenSelector
from .types import Decision

ROOT = Path(__file__).resolve().parents[1]
FLUX_REVISION = "e7b7dc27f91deacad38e78976d1f2b499d76a294"


class Models:
    """Own resident models, or preload and release individual stages on a CUDA stream."""

    def __init__(self, route, weights):
        self.device = torch.device("cuda:0")
        self.resident = route["loading"] == "resident"
        self.factories = {
            "seg": lambda: Segmenter(ROOT / "third_party/LoopDVR", weights / "loopseg-l.pth", self.device),
            "role": lambda: QwenSelector(weights / route["qwen"], self.device, route["role_format"]),
            "matte": lambda: SAM2Matter(ROOT / "third_party/SAM2Matting", weights / "SAM2Matting-SAM2.1Tiny.pt",
                                        "tiny", self.device),
            "repair": lambda: FluxInpainter(weights / "FLUX.2-klein-4B", device=self.device, cpu_offload=False,
                                            revision=FLUX_REVISION,
                                            prompt_embeddings_path=ROOT / "assets/conditioning/removal.safetensors"),
        }
        self.stream = torch.cuda.Stream(device=self.device)
        self.loader = ThreadPoolExecutor(max_workers=1)
        self.pending = {}

    def load(self, name):
        with torch.cuda.stream(self.stream):
            model = self.factories[name]()
            self.stream.synchronize()
        return model

    def prepare(self, *names):
        for name in names:
            if name not in self.pending:
                self.pending[name] = self.loader.submit(self.load, name)

    def __enter__(self):
        if self.resident:
            try:
                self.prepare(*self.factories)
                for future in self.pending.values():
                    future.result()
            except BaseException:
                self.close()
                raise
        return self

    def release(self, model):
        torch.cuda.current_stream(self.device).synchronize()
        model.close()
        gc.collect()
        torch.cuda.empty_cache()

    @contextmanager
    def use(self, name):
        self.prepare(name)
        model = self.pending[name].result()
        try:
            yield model
        finally:
            if not self.resident:
                del self.pending[name]
                self.release(model)

    def discard(self, name):
        if not self.resident and name in self.pending:
            future = self.pending.pop(name)
            if not future.cancel():
                self.release(future.result())

    def close(self):
        self.loader.shutdown(wait=True, cancel_futures=True)
        for future in self.pending.values():
            if not future.cancelled() and future.exception() is None:
                self.release(future.result())
        self.pending.clear()

    def __exit__(self, *exc):
        self.close()


def process(path, models, *, stages=None):
    """Process a photo, optionally exporting the intermediate stages for the web UI."""
    with Image.open(path) as opened:
        image = ImageOps.exif_transpose(opened).convert("RGB")
    models.prepare("seg", "role")
    with models.use("seg") as segmenter:
        people = segmenter.predict(image)
    if stages is not None:
        stages.people(image, people)
    if people:
        with models.use("role") as selector:
            models.prepare("matte")
            decision = selector.predict(image, people)
    else:
        models.discard("role")
        decision = Decision([], [], [], "vlm")
    if stages is not None:
        stages.people(image, people, decision)
    if not decision.bystanders:
        models.discard("matte")
        if stages is not None:
            stages.skip_repair()
        return image, decision, people
    shape = (image.height, image.width)
    guidance = retained_guidance(people, decision, shape, dilation_radius=5)
    with models.use("matte") as matter:
        alpha = matter.predict(image, guidance) if guidance.any() else np.zeros(shape, dtype=np.float32)
    models.prepare("repair")
    if stages is not None:
        stages.alpha(alpha)
    foreground = estimate_foreground(image, alpha)
    if stages is not None:
        stages.foreground(foreground, alpha)
    erase = full_person_erase(people, alpha, radius=7)
    with models.use("repair") as inpainter:
        background = inpainter.predict(image, erase)
    if stages is not None:
        stages.save("background", background)
    return foreground_composite(image, background, erase, alpha, foreground), decision, people
