<p align="center"><img src="assets/logo.png" width="112" alt="PasserErase"></p>
<h1 align="center">PasserErase</h1>
<p align="center"><strong>路人自动识别与消除系统</strong></p>
<p align="center"><a href="https://siruuui.github.io/">梁思睿</a> · <a href="https://bohan.bohandeng102647.workers.dev/">邓柏瀚</a> · 黄仲华 · 黄世鑫</p>
<p align="center"><img src="assets/award-zh.svg" alt="东莞市2026年工业AI应用创新挑战“百景大赛”一等奖"></p>
<p align="center"><a href="README.md">English</a> · <strong>简体中文</strong></p>

## 👀 效果展示

<p align="center">
  <img src="assets/demos/showcase.gif" width="500" alt="四组原片与处理结果依次滑动对比">
</p>

## ⚙️ 工作原理

1. **逐人分割。** LoopSeg-L 为每个检测到的人输出独立掩膜，程序将编号标在对应人物的掩膜内。
2. **判断谁是主角。** Qwen 同时读取原图和编号图，根据构图、姿态和人物互动，把每个编号归入主体、路人或存疑。主体与存疑人物都予以保留。
3. **恢复背景并合成前景。** SAM2Matting-Tiny 估计需要保留人物的软 alpha，PyMatting 恢复前景颜色。FLUX.2-klein-4B 用四步推理修复人物所在区域，再将前景按 alpha 合成回去。没有检出路人的照片保留原始 RGB 像素。

| 路线 | 角色模型 | 适用场景 |
| --- | --- | --- |
| 质量 `quality`（默认） | Qwen3.5-9B | 多人合影、主体意图复杂。模型分阶段加载，角色判断和背景修复共用一张显卡。 |
| 显存 `memory` | Qwen3.5-4B | 显存有限。各阶段用完释放模型，并在可重叠的阶段预加载下一模型。 |
| 速度 `speed` | Qwen3.5-4B | 一次处理多张照片。四个模型常驻显存，后续照片复用已加载的模型。 |

## 📦 安装

使用 Linux、Python 3.11 和原生支持 BF16 的 NVIDIA 显卡。依赖文件指定 PyTorch 2.6 与 CUDA 12.4。以下命令在仓库根目录执行。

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

## ⏬ 下载模型权重

**自动下载。** 按路线获取公共模型与对应的 Qwen。两条 4B 路线共用同一份权重。

```bash
python tools/download_weights.py --route quality
python tools/download_weights.py --route all --list
```

将路线换成 `memory` 或 `speed` 即可下载 4B 模型。使用 `--route all` 下载两种角色模型。脚本对两个单文件权重校验 SHA-256，并从 Hugging Face 的固定版本获取模型目录。

**手动下载。** 从下表官方链接下载，将文件放在 `weights/` 下。模型目录内保留上游文件结构。

| 使用路线 | 官方下载 | 相对于 `weights/` 的保存位置 |
| --- | --- | --- |
| 三条路线 | [LoopSeg-L 发布权重](https://github.com/Siruuui/LoopDVR_Weights/releases/download/v1.0/loopseg-l.pth) | `loopseg-l.pth` |
| 三条路线 | [SAM2Matting-Tiny 权重](https://huggingface.co/FudanCVL/SAM2Matting/resolve/4315db9c60d27fde396b09765748a0ca6c97bed5/checkpoints/SAM2Matting-SAM2.1Tiny.pt) | `SAM2Matting-SAM2.1Tiny.pt` |
| 质量 | [Qwen3.5-9B 文件](https://huggingface.co/Qwen/Qwen3.5-9B/tree/c202236235762e1c871ad0ccb60c8ee5ba337b9a) | `Qwen3.5-9B/` |
| 显存、速度 | [Qwen3.5-4B 文件](https://huggingface.co/Qwen/Qwen3.5-4B/tree/851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a) | `Qwen3.5-4B/` |
| 三条路线 | [FLUX.2-klein-4B Diffusers 文件](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B/tree/e7b7dc27f91deacad38e78976d1f2b499d76a294) | `FLUX.2-klein-4B/` |

Qwen 需下载全部权重分片、权重索引、处理器、分词器、配置文件及聊天模板。FLUX 需要 `model_index.json`、`scheduler/`、`transformer/`、`vae/`、`tokenizer/` 以及 `text_encoder/config.json`。固定擦除提示词的嵌入已随仓库放在 `assets/conditioning/`，可以省去 FLUX 文本编码器的权重。

## ⚡ 推理

仓库附带一张宫门原片，可直接运行完整流程。

```bash
python tools/infer.py --route quality --input assets/demos/palace-gate.png --output outputs/quality
```

完整分辨率的成片保存在 `outputs/quality/palace-gate/result.png`，同目录的 `roles.json` 记录主体、路人和存疑人物的编号。批量处理时，可在同一条命令中传入多张照片。各张照片的文件主名须不同，每个案例使用新的结果目录。

```bash
python tools/infer.py --route speed --input photos/*.jpg --output outputs/batch
```

## 🖥️ 本地工作台

工作台内置四组案例。可以放大查看七个阶段的图像，也可以拖动分隔线对比原片与成片。

![PasserErase 工作台中的七个处理阶段与原片、成片滑动对比](assets/workbench.png)

**预览已有案例。** 使用 Python 3.11，在仓库根目录运行以下命令。

```bash
python -m pip install Pillow
python tools/serve_web.py --port 7860
```

**处理自己的照片。** 安装推理依赖并下载所选路线的权重后，在支持的 GPU 机器上运行以下命令。

```bash
python tools/serve_web.py --port 7860 --enable-inference
```

在浏览器打开[本地工作台](http://127.0.0.1:7860)。

## ❤️ 致谢

感谢 [LoopDVR](https://github.com/Intellindust-AI-Lab/LoopDVR)、[Qwen](https://huggingface.co/Qwen)、[SAM2Matting](https://github.com/FudanCVL/SAM2Matting)、[PyMatting](https://github.com/pymatting/pymatting) 和 [FLUX.2-klein-4B](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B) 的作者开源代码与模型，为本项目提供支持。
