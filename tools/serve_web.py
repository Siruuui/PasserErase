#!/usr/bin/env python3
"""Serve the local PasserErase workbench and optionally process uploads on one GPU."""
import argparse
from contextlib import ExitStack
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import mimetypes
import os
from pathlib import Path
import queue
import re
import shutil
import socket
import sys
import threading
import time
from urllib.parse import parse_qs, urlsplit
from uuid import uuid4
import warnings

from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
ROUTES = json.loads((ROOT / "configs/routes.json").read_text())
MAX_UPLOAD = 20 * 1024 * 1024
MAX_PIXELS = 25_000_000
STAGES = {"segmentation": "人物分割", "roles": "人物判断", "alpha": "抠图蒙版",
          "foreground": "透明前景", "background": "背景修复"}


class Workbench:
    def __init__(self, enabled, weights, output):
        self.enabled = enabled
        self.weights = weights
        self.output = output
        self.jobs = {}
        self.lock = threading.Lock()
        self.pending = queue.Queue(maxsize=4)
        self.files = {url: ROOT / "web" / name for url, name in [
            ("/", "index.html"), ("/index.html", "index.html"), ("/style.css", "style.css"), ("/app.js", "app.js")
        ]}
        self.files["/assets/logo.png"] = ROOT / "assets/logo.png"
        self.examples = json.loads((ROOT / "web/examples/index.json").read_text())
        for example in self.examples:
            for url in [example["input"], *example["artifacts"].values()]:
                path = ROOT / url.lstrip("/")
                if not path.is_file():
                    raise FileNotFoundError(path)
                self.files[url] = path
            example["progress"] = {"stage": "案例预览", "completed_steps": 7, "total_steps": 7, "skipped": []}
        if enabled:
            from passererase.pipeline import Models, process
            from passererase.web_stages import StageWriter

            self.output.mkdir(parents=True, exist_ok=True)
            threading.Thread(target=self.work, args=(Models, process, StageWriter), name="inference", daemon=True).start()

    def mode_info(self, mode):
        model = ROUTES[mode]["qwen"]
        if not self.enabled:
            return {"available": False, "reason": "当前为预览模式。", "role_model": model}
        paths = [self.weights / "loopseg-l.pth", self.weights / "SAM2Matting-SAM2.1Tiny.pt",
                 self.weights / model / "model.safetensors.index.json",
                 self.weights / "FLUX.2-klein-4B/model_index.json",
                 ROOT / "assets/conditioning/removal.safetensors",
                 ROOT / "third_party/LoopDVR/configs/loopseg/loopseg-l.yaml",
                 ROOT / "third_party/SAM2Matting/sam2/sam2matting_image_predictor.py"]
        installed = all(path.is_file() for path in paths)
        return {"available": installed, "role_model": model,
                "reason": "" if installed else "请按 README 安装此路线所需的权重和模型源码。"}

    def snapshot(self, job_id):
        with self.lock:
            job = self.jobs.get(job_id)
            if job is None:
                return None
            return {**job, "artifacts": dict(job["artifacts"]),
                    "progress": {**job["progress"], "skipped": list(job["progress"]["skipped"])}}

    def submit(self, data, mode):
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(data)) as image:
                if image.format not in {"JPEG", "PNG", "WEBP"} or getattr(image, "n_frames", 1) != 1:
                    raise ValueError("请上传静态 JPEG、PNG 或 WebP 照片。")
                if image.width * image.height > MAX_PIXELS:
                    raise ValueError("图片不能超过 2500 万像素。")
                image.load()
                normalized = ImageOps.exif_transpose(image).convert("RGB")

        job_id = uuid4().hex
        folder = self.output / job_id
        folder.mkdir()
        url = f"/media/{job_id}/input.png"
        try:
            normalized.save(folder / "input.png")
            with self.lock:
                self.pending.put_nowait(job_id)
                self.files[url] = folder / "input.png"
                self.jobs[job_id] = {
                    "id": job_id, "mode": mode, "status": "queued", "input": url, "artifacts": {},
                    "progress": {"stage": "等待处理", "completed_steps": 1, "total_steps": 7, "skipped": []},
                }
        except Exception:
            shutil.rmtree(folder)
            raise
        return self.snapshot(job_id)

    def stage_ready(self, job_id, name, path):
        with self.lock:
            job = self.jobs[job_id]
            progress = job["progress"]
            progress["stage"] = STAGES[name]
            progress["completed_steps"] += 1
            if path is None:
                progress["skipped"].append(name)
            else:
                url = f"/media/{job_id}/{path.name}"
                self.files[url] = path
                job["artifacts"][name] = url

    def work(self, model_class, process, writer_class):
        active = None
        models = None
        with ExitStack() as loaded:
            while True:
                job_id = self.pending.get()
                folder = self.output / job_id
                with self.lock:
                    job = self.jobs[job_id]
                    mode = job["mode"]
                    job["status"] = "running"
                    job["progress"]["stage"] = "正在加载模型"
                try:
                    start = time.monotonic()
                    if mode != active:
                        loaded.close()
                        models = loaded.enter_context(model_class(ROUTES[mode], self.weights))
                        active = mode
                    writer = writer_class(folder, lambda name, path: self.stage_ready(job_id, name, path))
                    result, decision, people = process(folder / "input.png", models, stages=writer)
                    out = folder / "result.png"
                    result.save(out)
                    metrics = {"end_to_end_s": time.monotonic() - start, "detected_people": len(people),
                               "decision": {k: getattr(decision, k) for k in ("subjects", "bystanders", "uncertain")}}
                    url = f"/media/{job_id}/result.png"
                    with self.lock:
                        self.files[url] = out
                        job["artifacts"]["result"] = url
                        job.update(status="done", metrics=metrics)
                        job["progress"].update(stage="处理完成", completed_steps=7)
                except Exception as exc:
                    active = None
                    loaded.close()
                    with self.lock:
                        job.update(status="failed", error=f"推理失败：{exc}")
                finally:
                    self.pending.task_done()


def handler_for(workbench):
    class Handler(BaseHTTPRequestHandler):
        def headers_for(self, code, kind, size):
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(size))
            self.send_header("X-Content-Type-Options", "nosniff")
            if kind.startswith("application/json"):
                self.send_header("Cache-Control", "no-store")
            self.end_headers()

        def json_response(self, code, value):
            data = json.dumps(value, ensure_ascii=False).encode()
            self.headers_for(code, "application/json; charset=utf-8", len(data))
            if self.command != "HEAD":
                self.wfile.write(data)

        def do_GET(self):
            path = urlsplit(self.path).path
            if path == "/api/info":
                return self.json_response(200, {
                    "inference_enabled": workbench.enabled, "examples": workbench.examples,
                    "modes": {key: workbench.mode_info(key) for key in ROUTES},
                })
            if re.fullmatch(r"/api/jobs/[0-9a-f]{32}", path):
                job = workbench.snapshot(path.rsplit("/", 1)[1])
                return self.json_response(200 if job else 404, job or {"error": "任务不存在。"})
            with workbench.lock:
                asset = workbench.files.get(path)
            if asset is None or not asset.is_file():
                return self.json_response(404, {"error": "文件不存在。"})
            self.headers_for(200, mimetypes.guess_type(asset.name)[0] or "application/octet-stream", asset.stat().st_size)
            if self.command != "HEAD":
                try:
                    with asset.open("rb") as source:
                        shutil.copyfileobj(source, self.wfile)
                except (BrokenPipeError, ConnectionResetError):
                    pass  # A browser can cancel downloads when switching photos.

        do_HEAD = do_GET

        def do_POST(self):
            url = urlsplit(self.path)
            if url.path != "/api/jobs":
                return self.json_response(404, {"error": "接口不存在。"})
            origin = self.headers.get("Origin")
            if origin and urlsplit(origin).netloc != self.headers.get("Host"):
                return self.json_response(403, {"error": "不允许跨站提交。"})
            if not workbench.enabled:
                return self.json_response(403, {"error": "当前为案例预览模式。"})
            mode = parse_qs(url.query).get("mode", ["quality"])[0]
            if mode not in ROUTES:
                return self.json_response(400, {"error": "处理路线无效。"})
            availability = workbench.mode_info(mode)
            if not availability["available"]:
                return self.json_response(409, {"error": availability["reason"]})
            if self.headers.get_content_type() not in {"image/jpeg", "image/png", "image/webp"}:
                return self.json_response(415, {"error": "请上传 JPEG、PNG 或 WebP 照片。"})
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                return self.json_response(400, {"error": "上传长度无效。"})
            if not 0 < length <= MAX_UPLOAD:
                return self.json_response(413, {"error": "图片大小必须在 0 至 20 MiB 之间。"})
            self.connection.settimeout(30)
            try:
                data = self.rfile.read(length)
                if len(data) != length:
                    raise ValueError("图片上传不完整。")
                job = workbench.submit(data, mode)
            except queue.Full:
                return self.json_response(429, {"error": "等待队列已满，请稍后提交。"})
            except (Image.DecompressionBombError, Image.DecompressionBombWarning):
                return self.json_response(400, {"error": "图片分辨率过大。"})
            except (ValueError, OSError) as exc:
                return self.json_response(400, {"error": f"无法处理上传图片：{exc}"})
            self.json_response(202, job)

    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--enable-inference", action="store_true", help="Enable uploads on an allocated GPU")
    parser.add_argument("--weights", type=Path, default=ROOT / "weights")
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("--port must be between 1 and 65535")
    if args.enable_inference:
        if socket.gethostname().lower().startswith("login"):
            parser.error("请在已分配的 GPU 计算节点启用推理。")
        os.environ.setdefault("TVM_FFI_DISABLE_TORCH_C_DLPACK", "1")
        import torch
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(including_emulation=False):
            parser.error("Inference requires an NVIDIA GPU with native BF16 support")
        torch.manual_seed(42)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    app = Workbench(args.enable_inference, args.weights.resolve(), ROOT / "outputs/web")
    with ThreadingHTTPServer(("127.0.0.1", args.port), handler_for(app)) as server:
        print(f"PasserErase: http://127.0.0.1:{server.server_port}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
