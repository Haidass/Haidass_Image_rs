# GPT-SoVITS 语音合成

`umeko-local` 在 CPU 上离线运行 GPT-SoVITS v2、v2Pro 和 v2ProPlus。静态构建把 ONNX Runtime 链接进可执行文件。CLI 可直接输出 WAV，常驻服务提供与 Umeko 兼容的 HTTP 和 MCP 接口。

```mermaid
flowchart LR
    Text[文本] --> Frontend[规范化、音素与 BERT]
    Frontend --> T2S[T2S 语义采样]
    Reference[音色包参考缓存] --> T2S
    T2S --> VITS[VITS 声码器]
    Reference --> VITS
    VITS --> WAV[PCM WAV]
```

导出器可预计算参考音频特征、将 T2S 解码图量化为 INT8，并把权重写入可通过内存映射读取的 `.gsvpack`。共享底座的音色可以使用轻量 `.refpack`。

## 构建

从仓库根目录使用 Rust 1.100.0 构建。Cargo 首次编译时会下载依赖和适用于当前目标的 ONNX Runtime 静态库。macOS 需安装 Xcode Command Line Tools，并在构建和测试前执行 `export MACOSX_DEPLOYMENT_TARGET=13.4`，以匹配预编译的 ONNX Runtime。

```sh
cargo build --locked --release --manifest-path tts/Cargo.toml
cargo test --locked --manifest-path tts/Cargo.toml
```

可执行文件位于 `tts/target/release/umeko-local`，Windows 上为 `tts/target/release/umeko-local.exe`。若使用系统提供的兼容 ONNX Runtime 动态库，用 `--no-default-features --features onnx-dynamic` 编译，并将 `ORT_DYLIB_PATH` 指向该动态库。

## 准备模型

可从 [Umeko 语音 All-in-One 发行页](https://github.com/Haidass/Haidass_rs/releases/tag/umeko-all-in-one-packages) 下载 `umkeo-tts.zip`，从包内取出已转换的语音模型文件。也可以用 [Python 导出工具](export/README.md) 转换本地 GPT-SoVITS 模型。源码检出只有引擎和导出工具，音色和权重随各自的许可分发。

在仓库根目录解压模型和随附许可。

```sh
unzip umkeo-tts.zip 'runtime/base/*' 'runtime/voices/*' 'runtime/langs/*' \
  'runtime/notices/*' -d ./models/tts
```

`--data-dir` 指向 `models/tts/runtime/`。`narrator_female` 旁白使用 `voices/` 下的共享底座，独立 `.gsvpack` 音色可直接放入 `voices/`。

```text
models/tts/runtime/
├── base/
│   └── bert-zh-int8.gsvpack
├── voices/
│   ├── base-v2proplus.gsvpack
│   └── narrator_female.refpack
└── langs/                     # 可选语言扩展包
```

## 合成 WAV

```sh
./tts/target/release/umeko-local --data-dir ./models/tts/runtime synth \
  --voice narrator_female --text '你好，欢迎使用离线语音合成。' --lang zh --output speech.wav
```

可以用 `inspect ./models/tts/runtime/voices/narrator_female.refpack --verify-sha256` 校验音色包。自定义模型的容器、参考缓存和 ONNX 张量签名见 [打包格式规范](PACK_FORMAT.md)。

## 参考音频克隆

提供一段 **3–10 秒、单人、无背景音乐的录音**和逐字转写。导出工具在本机提取参考音频的语义和音色特征，生成 `.refpack`。生成新文本时，Rust 引擎复用现有 GPT-SoVITS 底座权重。音色包包含转写和参考特征，文件体积随参考文本长度变化。

先准备 [导出工具环境](export/README.md#环境)，以及共享 `.gsvpack` 和当初转换它所用的原始 SoVITS `.pth`。工具会比对源权重 SHA-256 和包内各模型的校验值。使用 All-in-One 的 `base-v2proplus.gsvpack` 时，取 [对应的官方 v2ProPlus 检查点](https://huggingface.co/lj1995/GPT-SoVITS/resolve/8f8857563c040d542de108a2c18b0425abd6c9c5/v2Pro/s2Gv2ProPlus.pth)。

在仓库根目录运行以下命令。参考语言可选 `zh`、`en`、`ja`、`ko` 或 `yue`，相应的离线预处理资源与模型转换相同。中文需要 RoBERTa 与 G2PW，Pro 系列还需要 ERes2NetV2。公开预训练文件见 [GPT-SoVITS 权重目录](https://huggingface.co/lj1995/GPT-SoVITS/tree/8f8857563c040d542de108a2c18b0425abd6c9c5)。

```sh
python tts/export/clone_voice.py ./reference.wav \
  --ref-text '请换成参考录音中实际说出的文字。' --ref-lang zh \
  --gsv-root /path/to/GPT-SoVITS \
  --sovits ./models/tts/s2Gv2ProPlus.pth \
  --base-pack ./models/tts/runtime/voices/base-v2proplus.gsvpack \
  --output ./models/tts/runtime/voices/my_voice.refpack --name '我的音色'

./tts/target/release/umeko-local --data-dir ./models/tts/runtime synth \
  --voice my_voice --text '这是一段用新音色合成的文字。' --lang zh --output cloned.wav
```

文件名 `my_voice` 是 `--voice` 使用的标识。将生成的 `.refpack` 和本次选用的共享 `.gsvpack` 一起放在 `voices/` 下，使用不同的文件名和显示名区分音色。已启动的服务可重启后重新读取音色列表。

## 用作本地服务

```sh
./tts/target/release/umeko-local --data-dir ./models/tts/runtime ensure --port 0
```

`ensure` 在本机回环地址启动或复用服务并输出 JSON，其中包含 `url`、`mcp_url` 和 Bearer `token`。把 `TTS_URL` 和 `TTS_TOKEN` 设置为返回的 `url` 和 `token` 后，可以发出同步请求。

```sh
curl --fail --silent --show-error "$TTS_URL/tts" \
  -H "Authorization: Bearer $TTS_TOKEN" \
  -H 'Content-Type: application/json' \
  -d '{"voice":"narrator_female","text":"你好，正在测试本地语音服务。","text_lang":"zh"}' \
  --output speech.wav
```

异步请求使用 `/v1/jobs`，音色列表使用 `/v1/voices`。MCP 的 Streamable HTTP 端点是 `/mcp`，提供 `list_voices`、`submit_synthesis`、`get_job`、`get_audio` 和 `cancel_job`。使用同一 `--data-dir` 和 `stop` 子命令停止守护进程。

指定 `--obs-url` 可从自建的模型文件服务器读取 `manifest.json`，用 `pull` 下载模型。模型已在 `--data-dir` 下时，可以直接离线合成。
