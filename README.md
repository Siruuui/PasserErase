<p align="center"><img src="assets/logo.png" width="112" alt="PasserErase"></p>
<h1 align="center">PasserErase</h1>
<p align="center"><strong>Automatic Passerby Recognition and Removal System</strong></p>
<p align="center"><a href="https://siruuui.github.io/">Sirui Liang</a> · <a href="https://bohan.bohandeng102647.workers.dev/">Bohan Deng</a> · Zhonghua Huang · Shixin Huang</p>
<p align="center"><img src="assets/award-en.svg" alt="First Prize, 2026 Dongguan Industrial AI Innovation Challenge"></p>
<p align="center"><strong>English</strong> · <a href="README_zh.md">简体中文</a></p>

## 👀 Gallery

<p align="center">
  <img src="assets/demos/showcase.gif" width="500" alt="Four photographs with a sliding comparison of the original and edited images">
</p>

## ⚙️ How it works

1. **Find each person.** LoopSeg-L produces an instance mask for each detected person and PasserErase puts a numbered label inside each mask.
2. **Decide whom to keep.** Qwen reads the original photo and the numbered view together. It assigns each ID to the subject group, the bystanders, or an uncertain group. Both subjects and uncertain people are protected.
3. **Restore the background and composite the subjects.** SAM2Matting-Tiny estimates a soft alpha matte, and PyMatting recovers the foreground colors. FLUX.2-klein-4B repairs the region occupied by people in four steps. The recovered foreground is blended back over the repair. Images with no predicted bystanders keep their original RGB pixels.

| Route | Role model | When to use it |
| --- | --- | --- |
| `quality` (default) | Qwen3.5-9B | Group portraits and ambiguous scenes. Models load in stages so the larger role model can share one GPU with the inpainter. |
| `memory` | Qwen3.5-4B | Lower VRAM. Stages release their models after use and overlap the next load where possible. |
| `speed` | Qwen3.5-4B | Multiple photos in one invocation. The four models stay on the GPU and subsequent images reuse them. |

## 📦 Installation

Use Python 3.11 on Linux with an NVIDIA GPU that supports native BF16. The requirements select PyTorch 2.6 with CUDA 12.4. Run the commands from the repository root.

```bash
git clone https://github.com/Siruuui/PasserErase.git
cd PasserErase
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt

git clone https://github.com/Intellindust-AI-Lab/LoopDVR.git third_party/LoopDVR
git -C third_party/LoopDVR checkout --detach 60fb9e66f9214e8ea41f85e9062807a042242692
git clone https://github.com/FudanCVL/SAM2Matting.git third_party/SAM2Matting
git -C third_party/SAM2Matting checkout --detach 73dd721d77b56749248aefe5e8824d7f61b9d13c
```

## ⏬ Download weights

**Automatic download.** Fetch the shared weights and the role model for your route. The two 4B routes use the same files.

```bash
python tools/download_weights.py --route quality
python tools/download_weights.py --route all --list
```

Choose `--route memory` or `--route speed` for the 4B model, or `--route all` to install both role models. The downloader checks the two individual checkpoints against SHA-256 and fetches model directories at fixed Hugging Face revisions.

**Manual download.** Save the files under `weights/` using the names below. Retain the directory structure inside model snapshots.

| Used by | Official download | Destination under `weights/` |
| --- | --- | --- |
| All routes | [LoopSeg-L release checkpoint](https://github.com/Siruuui/LoopDVR_Weights/releases/download/v1.0/loopseg-l.pth) | `loopseg-l.pth` |
| All routes | [SAM2Matting-Tiny checkpoint](https://huggingface.co/FudanCVL/SAM2Matting/resolve/4315db9c60d27fde396b09765748a0ca6c97bed5/checkpoints/SAM2Matting-SAM2.1Tiny.pt) | `SAM2Matting-SAM2.1Tiny.pt` |
| Quality | [Qwen3.5-9B files](https://huggingface.co/Qwen/Qwen3.5-9B/tree/c202236235762e1c871ad0ccb60c8ee5ba337b9a) | `Qwen3.5-9B/` |
| Memory, speed | [Qwen3.5-4B files](https://huggingface.co/Qwen/Qwen3.5-4B/tree/851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a) | `Qwen3.5-4B/` |
| All routes | [FLUX.2-klein-4B Diffusers files](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B/tree/e7b7dc27f91deacad38e78976d1f2b499d76a294) | `FLUX.2-klein-4B/` |

For Qwen, include every weight shard, the weight index, processor and tokenizer files, configuration files and chat template. For FLUX, download `model_index.json`, `scheduler/`, `transformer/`, `vae/`, `tokenizer/` and `text_encoder/config.json`. PasserErase bundles the fixed removal-prompt embedding in `assets/conditioning/`, so the FLUX text encoder weights are optional.

## ⚡ Inference

Run a complete example on the original palace-gate photograph included in this repository.

```bash
python tools/infer.py --route quality --input assets/demos/palace-gate.png --output outputs/quality
```

Open `outputs/quality/palace-gate/result.png` for the full-resolution edit. The adjacent `roles.json` records the subject, bystander and uncertain IDs. For a batch, pass multiple input files in one command. Input stems must be distinct, and each result directory must be new.

```bash
python tools/infer.py --route speed --input photos/*.jpg --output outputs/batch
```

## 🖥️ Local workbench

Explore four saved examples, open any of the seven stage images at full size, and drag the divider to compare the original photo with the result.

![PasserErase workbench showing the seven processing stages and the comparison slider](assets/workbench.png)

**Preview the examples.** From the repository root, run the following commands with Python 3.11.

```bash
python -m pip install Pillow
python tools/serve_web.py --port 7860
```

**Process your own photos.** After installing the inference dependencies and downloading weights for your route, start the workbench on a supported GPU with the following command.

```bash
python tools/serve_web.py --port 7860 --enable-inference
```

Open the [local workbench](http://127.0.0.1:7860) in your browser.

## ❤️ Acknowledgements

We thank the teams behind [LoopDVR](https://github.com/Intellindust-AI-Lab/LoopDVR), [Qwen](https://huggingface.co/Qwen), [SAM2Matting](https://github.com/FudanCVL/SAM2Matting), [PyMatting](https://github.com/pymatting/pymatting), and [FLUX.2-klein-4B](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B) for sharing their code and models.
