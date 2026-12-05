"""Masked FLUX.2 Klein inference with sequential model offload and bounded resolution."""

import gc
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


REMOVAL_PROMPT = ("A natural photograph of the same background, with the masked incidental "
                  "people completely removed. Continue the existing ground, architecture, "
                  "vegetation and textures realistically. Empty background in the masked area, "
                  "no new people, no silhouettes, no text.")
MAX_SEQUENCE_LENGTH = 256
TEXT_ENCODER_LAYERS = (9, 18, 27)


def prompt_cache_metadata(model_path, revision=None):
    """Bind the precomputed condition to its exact prompt and local model snapshot."""
    model_path = Path(model_path)
    tokenizer_files = sorted(path for path in (model_path / "tokenizer").rglob("*") if path.is_file())
    if not tokenizer_files:
        raise ValueError("Prompt cache requires the tokenizer source files for verification")
    tokenizer_hashes = {str(path.relative_to(model_path)): hashlib.sha256(path.read_bytes()).hexdigest()
                        for path in tokenizer_files}
    return {"format_version": "flux2-klein-fixed-prompt-v1",
            "model": "black-forest-labs/FLUX.2-klein-4B", "revision": revision,
            "prompt_sha256": hashlib.sha256(REMOVAL_PROMPT.encode()).hexdigest(),
            "tokenizer_files_sha256": json.dumps(tokenizer_hashes, sort_keys=True),
            "text_encoder_config_sha256": hashlib.sha256((model_path / "text_encoder/config.json").read_bytes()).hexdigest(),
            "max_sequence_length": str(MAX_SEQUENCE_LENGTH),
            "text_encoder_out_layers": json.dumps(TEXT_ENCODER_LAYERS), "dtype": "bfloat16"}


class FluxInpainter:
    def __init__(self, model_path, device="cuda:0", steps=4, max_side=1024,
                 seed=42, cpu_offload=True, revision=None, local_files_only=True,
                 prompt_embeddings_path=None):
        import torch
        from diffusers import Flux2KleinInpaintPipeline

        if steps < 1 or max_side < 64:
            raise ValueError("FLUX steps must be positive and max_side must be >=64")
        self.device = torch.device(device)
        if self.device.type != "cuda":
            raise ValueError("FLUX inference requires a CUDA device")
        self.steps = int(steps)
        self.max_side = int(max_side)
        self.seed = int(seed)
        self.model_path = str(model_path)
        self.revision = revision
        self.prompt_embeds = None
        optional_components = {}
        if prompt_embeddings_path is not None:
            from safetensors import safe_open

            expected = prompt_cache_metadata(model_path, revision)
            with safe_open(prompt_embeddings_path, framework="pt", device="cpu") as cache:
                if cache.metadata() != expected or list(cache.keys()) != ["prompt_embeds"]:
                    raise ValueError("FLUX prompt cache metadata does not match the configured model/prompt")
                embedding = cache.get_tensor("prompt_embeds")
            hidden_size = json.loads((Path(model_path) / "text_encoder/config.json").read_text())["hidden_size"]
            if embedding.dtype != torch.bfloat16 or tuple(embedding.shape) != (1, MAX_SEQUENCE_LENGTH, hidden_size * len(TEXT_ENCODER_LAYERS)):
                raise ValueError("FLUX prompt cache has an invalid dtype or shape")
            if not torch.isfinite(embedding).all():
                raise ValueError("FLUX prompt cache contains non-finite values")
            self.prompt_embeds = embedding.to(device=self.device, dtype=torch.bfloat16)
            optional_components = {"text_encoder": None, "tokenizer": None}
        self.pipe = Flux2KleinInpaintPipeline.from_pretrained(
            self.model_path, torch_dtype=torch.bfloat16, is_distilled=True,
            revision=revision, local_files_only=local_files_only, **optional_components,
        )
        self.pipe.set_progress_bar_config(disable=True)
        if cpu_offload:
            self.pipe.enable_model_cpu_offload(
                gpu_id=self.device.index if self.device.index is not None else torch.cuda.current_device(),
                device="cuda",
            )
        else:
            self.pipe.to(self.device)
        self.pipe.vae.enable_tiling()

    def predict(self, image: Image.Image, mask: np.ndarray) -> Image.Image:
        generated = self.predict_generated(image, mask)
        binary = (np.asarray(mask) > 0).astype(np.uint8) * 255
        # Preserve original pixels outside the removal mask in production inference.
        return Image.composite(generated, image.convert("RGB"), Image.fromarray(binary))

    def predict_generated(self, image: Image.Image, mask: np.ndarray) -> Image.Image:
        """Return the full decoder image for explicit component-level diagnostics."""
        import torch

        if self.pipe is None:
            raise RuntimeError("FluxInpainter is closed")
        original = image.convert("RGB")
        mask = np.asarray(mask)
        if mask.ndim != 2 or mask.shape != (image.height, image.width):
            raise ValueError("Inpaint mask must match input image HxW")
        if not np.all(np.isfinite(mask)):
            raise ValueError("Inpaint mask contains non-finite values")
        binary = (mask > 0).astype(np.uint8) * 255
        if not np.any(binary):
            return original.copy()
        scale = min(1.0, self.max_side / max(original.size))
        width = max(16, int(round(original.width * scale / 16)) * 16)
        height = max(16, int(round(original.height * scale / 16)) * 16)
        working = original.resize((width, height), Image.Resampling.LANCZOS)
        # Area interpolation preserves small mask islands during downsampling.
        working_mask = cv2.resize(binary.astype(np.float32), (width, height), interpolation=cv2.INTER_AREA)
        working_mask = Image.fromarray((working_mask > 0).astype(np.uint8) * 255)
        generator = torch.Generator(device="cpu").manual_seed(self.seed)
        with torch.inference_mode():
            generated = self.pipe(
                **({"prompt": REMOVAL_PROMPT} if self.prompt_embeds is None
                   else {"prompt_embeds": self.prompt_embeds}),
                image=working, mask_image=working_mask,
                width=width, height=height, num_inference_steps=self.steps,
                guidance_scale=1.0, strength=1.0, generator=generator,
                max_sequence_length=MAX_SEQUENCE_LENGTH,
            ).images[0]
        return generated.resize(original.size, Image.Resampling.LANCZOS)

    def close(self):
        import torch

        if self.pipe is not None:
            self.pipe.remove_all_hooks()
        self.pipe = None
        self.prompt_embeds = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
