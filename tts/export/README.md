# GPT-SoVITS 模型转换与打包

按 [打包格式规范](../PACK_FORMAT.md) 将 GPT-SoVITS v2、v2Pro 和 v2ProPlus 转成 Rust 可加载的离线模型包。四张音色图使用 Opset 17，全部是自包含 ONNX。ZIP 使用 `ZIP_STORED`，参考特征使用小端 GSVC v1。T2S 两张解码图默认进行动态 INT8 权重量化，文本编码器和 VITS 保持 FP32。

## 模型文件

模型和验收音频按需在本地生成。直接运行语音引擎可使用 [TTS 运行时说明](../README.md#准备模型) 中的预打包文件。
下列转换命令使用你有权使用的本地权重或 `voices-v1.0.0` 发布资产，保留其许可和来源信息。

## 环境

推荐 Python 3.11。真实转换需要一个本地 [GPT-SoVITS checkout](https://github.com/RVC-Boss/GPT-SoVITS) 和已备好的权重。验收使用提交 `1b47ca07ef43a284e0b8bd7f29d3e1e3ff76082a`。默认读取下列资源，前三个模型路径分别可用 `--bert-dir`、`--hubert-dir`、`--sv-checkpoint` 覆盖。

| 路径（相对 GPT-SoVITS 根目录） | 用途 |
| --- | --- |
| `GPT_SoVITS/pretrained_models/chinese-roberta-wwm-ext-large/` | 中文 BERT 和 tokenizer |
| `GPT_SoVITS/pretrained_models/chinese-hubert-base/` | 参考音语义编码 |
| `GPT_SoVITS/pretrained_models/sv/pretrained_eres2netv2w24s4ep4.ckpt` | Pro 系列说话人嵌入 |
| `GPT_SoVITS/text/G2PWModel/` | 上游中文前端需要的 G2PW 离线资产 |

已有能合成语音的 GPT-SoVITS CPU 环境时，可用该环境运行脚本并安装 ONNX。全新环境可使用 `uv sync --extra export`。上游语言前端还需要对应本地资源，例如日语的 Open JTalk 词典和英语的 NLTK 数据。Windows 若没有 `jieba-fast` 匹配平台的 wheel，需要按上游方式安装或使用已有 CPU 环境。仅运行 ORT 合成时，`uv sync` 安装运行时依赖即可。

```powershell
Set-Location .\tts\export
$gsv = 'D:\path\to\GPT-SoVITS'
uv sync --extra export
uv run python acceptance.py --synthetic-smoke
```

`requirements.txt` 可用于给已有上游环境补齐 ONNX 工具链。Smoke 使用合成权重验证四张图的导出、T2S INT8 量化、动态 KV 长度和 VITS 变速、ZIP 与目录模式、GSVC 校验和纯 ORT 合成。

## 导出原生克隆编码器

`export_clone.py` 从 GPT-SoVITS 源模型导出可复用的 `.clonepack`，供 `umeko-local clone` 使用。同一个共享底座导出一次即可。导出使用 Python 和 PyTorch，使用已生成的编码器包时只需 Rust 引擎。默认量化 HuBERT 的线性层，使用 `--fp32` 可保留语义编码器的 FP32 权重。

对于 All-in-One 的 `base-v2proplus.gsvpack`，使用 [对应的官方 v2ProPlus 检查点](https://huggingface.co/lj1995/GPT-SoVITS/resolve/8f8857563c040d542de108a2c18b0425abd6c9c5/v2Pro/s2Gv2ProPlus.pth)。准备 [HuBERT 与 ERes2NetV2 预训练文件](https://huggingface.co/lj1995/GPT-SoVITS/tree/8f8857563c040d542de108a2c18b0425abd6c9c5) 后运行以下命令。

```sh
python tts/export/export_clone.py --gsv-root /path/to/GPT-SoVITS \
  --base-pack ./models/tts/runtime/voices/base-v2proplus.gsvpack \
  --sovits ./models/tts/s2Gv2ProPlus.pth \
  --output ./models/tts/base-v2proplus.clonepack
```

默认在 GPT-SoVITS 的 `GPT_SoVITS/pretrained_models/` 下寻找 `chinese-hubert-base/` 和 `sv/pretrained_eres2netv2w24s4ep4.ckpt`，也可用 `--hubert-dir` 和 `--sv-checkpoint` 指定路径。

## 从录音导出音色

已有共享底座时，可用 `clone_voice.py` 从新录音和转写生成 `.refpack`。生成音色只需与底座匹配的 SoVITS 源检查点，GPT 权重由现有底座提供。完整命令见 [参考音频克隆](../README.md#参考音频克隆)。

## 转换与打包

下载并校验 Release 中的仁菜、播音女声和播音男声，再导出公共底座、生成对拍固件和清单。

```powershell
uv run python acceptance.py --gsv-root $gsv --downloads .\downloads --output .\dist
```

也可直接处理本地 ZIP 或扁平目录。以下命令会按权重 SHA256 检查两个播音音色能否共用同一个基座。支持上游官方 Pro/ProPlus 文件签名。对于无标记的自定义 Pro 权重，用 `--arch` 指定具体版本。

```powershell
uv run python convert_voice.py .\downloads\nina.zip --gsv-root $gsv --output .\dist\obs\voices --fp32-dir .\dist\fp32
uv run python convert_voice.py .\downloads\narrator_female.zip --gsv-root $gsv --output .\dist\obs\voices --shared-base base-v2proplus --fp32-dir .\dist\fp32
uv run python convert_voice.py .\downloads\narrator_male.zip --gsv-root $gsv --output .\dist\obs\voices --shared-base base-v2proplus
uv run python export_base.py --gsv-root $gsv --output .\dist\obs
uv run python build_manifest.py .\dist\obs
```

- `--unpack-dir` 同时输出去掉包后缀的同名目录。若目录已存在，可选择新的输出路径。
- `--fp32` 生成全 FP32 包。`--fp32-dir` 在转换默认 INT8 包时额外留存完整的 FP32 对照包。
- `--quantize-vits` 用于实验性卷积和线性层权重量化，默认交付包保留 FP32 VITS。
- `export_base.py --lang-assets .\lang-assets` 可填充语言包。目录约定为 `zh/dict.tsv`、`en/cmudict.tsv`、`ja/naist-jdic/`，同时接受相应的可选 ONNX 和词表。省略该参数时生成由 Rust 使用内置 G2P 的模板。
- 在 `dist/obs/bin/` 放入 SPEC 命名的引擎文件后，用 `build_manifest.py .\dist\obs --engine-version 0.1.0` 登记引擎。

## CPU 验证与回归夹具

```powershell
uv run python verify_onnx.py compare .\dist\obs\voices\narrator_female.refpack --source .\downloads\narrator_female.zip --fp32-pack .\dist\fp32\narrator_female.gsvpack --gsv-root $gsv --output .\dist\golden --threads 4
uv run python verify_onnx.py infer .\dist\obs\voices\narrator_female.refpack .\dist\golden\narrator_female .\dist\inference --bert-pack .\dist\obs\base\bert-zh-int8.gsvpack
```

`infer` 从夹具读取目标音素和 BERT，或通过 `--bert-pack` 用纯 ORT 重算其中的中文 BERT。音色为 `.refpack` 时自动查找同目录下的共享基座。验收的贪心采样与当前 Rust 引擎的 EOS、重复惩罚及位置索引语义对齐。随机采样的参数规则一致，Python 和 Rust 使用各自的随机数生成器。

`compare` 在独立 CPU 进程中测量三个后端。首句耗时是模型会话或权重加载加合成，RTF 是合成耗时除以 WAV 时长。输入前端、参考缓存预计算和 WAV 文件写盘均在计时之外。各后端先独立贪心生成，再在相同 PyTorch token 历史上对比 prefill 与增量 logits。默认把 `noise_scale` 设为 0，使 WAV 可数值对拍。

`dist/golden/<slug>/` 包含 `golden_input.json`、`golden_bert.npy`（`float32 [1024, L_text]`）、`golden_semantic.npy`（`int64 [1, 1, T_sem]`）、`golden_pytorch.wav`、`golden_onnx.wav`、`onnx_int8.wav` 与 `benchmark.json`。其中 `golden_onnx.wav` 由 FP32 图生成。

## 当前 Release 差异

- [voices-v1.0.0](https://github.com/umeiko/umeko-tts-server/releases/tag/voices-v1.0.0) 的曼波标为 v2ProPlus，v2 回归使用仁菜。
- 两个播音参考都包含 56 个音素，仅 GSVC 的 FP32 BERT 即需 `1024 × 56 × 4 = 229376` 字节。保留参考文本、许可文件和 SPEC v1 字节布局后，各引用包约 258 KB。若需要硬性低于 200 KB，需要缩短并重新对齐参考录音和文本，或者更新打包格式。

## 本机验收

Windows，Intel Core i7-12700，32 GB RAM，4 个推理线程。Python 3.11.16、PyTorch 2.8.0 CPU、ONNX 1.20.1、ONNX Runtime 1.31.0。转换耗时含同时保留 FP32 对照包的开销，仁菜 66.76 秒，播音女声及共享基座 74.77 秒。播音男声复用基座耗时 13.04 秒，公共资产共耗时 73.37 秒。

| 音色 | 后端 | 首句（秒） | RTF | 峰值 RSS（MiB） | 包体积（MB） | Logits 最大 / 平均绝对误差 |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| 仁菜 v2 | PyTorch | 5.06 | 0.702 | 1,322 | 222.36 | 基线 |
| 仁菜 v2 | ORT FP32 | 5.05 | 0.644 | 1,820 | 778.36 | 1.81e-5 / 3.04e-6 |
| 仁菜 v2 | ORT INT8 | 3.57 | 0.463 | 976 | 323.66 | 0.7792 / 0.1113 |
| 播音女声 v2ProPlus | PyTorch | 6.35 | 0.851 | 1,696 | 329.24 | 基线 |
| 播音女声 v2ProPlus | ORT FP32 | 5.84 | 0.697 | 2,013 | 869.43 | 1.72e-5 / 2.48e-6 |
| 播音女声 v2ProPlus | ORT INT8 | 4.20 | 0.571 | 1,150 | 414.75 | 0.6998 / 0.1083 |

两组 FP32 贪心序列逐 token 匹配。INT8 的独立贪心序列有差异，仁菜前 37 步中 13 步匹配，播音女声 44 步中 39 步匹配。INT8 和 PyTorch 使用相同语义序列时，波形平均绝对误差分别为 `1.57e-7` 和 `7.84e-8`。WAV 可用于后续主观听评。独立的 ONNX Runtime 1.24.4 环境加载公共 INT8 BERT 和两个播音音色包，分别生成 1.76 秒和 1.52 秒的 32 kHz 单声道 WAV。仁菜的实验性 INT8 VITS 通过了单 token、变速和非零噪声的 CPU 前向检查。

表中 INT8 播音女声包含 414.49 MB 共享基座和 0.26 MB 引用包。播音男声的引用包也是 0.26 MB。仁菜 INT8 包小于 FP32 ONNX 对照包，原始压缩权重 ZIP 为 222.36 MB。

本地验收使用缓存的 Release 成员。三个音色的权重与参考音均通过 Release 内 `PROVENANCE.json` 所列 SHA256 校验。元数据及许可文件取自 Release ZIP。测量的 PyTorch 包大小来自以这些成员重新打包的 ZIP。完整原始 ZIP 的网络下载在本机中断。`acceptance.py` 使用发行资产 SHA256 校验自动下载的原始 ZIP。
