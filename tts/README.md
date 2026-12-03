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

同一个 `umeko-local.exe` 的 `clone` 子命令把 **3–10 秒单人 WAV 和对应转写** 编码成 `.refpack`，`synth` 子命令用选定音色生成 WAV。两条命令都能离线运行。克隆时另行加载与共享底座配套的 `.clonepack`，音色包保存转写和参考特征。

准备好上面的 `models/tts/runtime/` 和 [参考编码器包](export/README.md#导出原生克隆编码器)。把下列命令的参考文字替换成录音里实际说出的内容。`--ref-lang` 支持 `zh`、`en`、`ja`、`ko` 和 `yue`。中文参考需要 `runtime/base/bert-zh-int8.gsvpack`。

```powershell
.\umeko-local.exe --data-dir .\models\tts\runtime clone --reference .\reference.wav --ref-text "请换成录音中的实际文字。" --ref-lang zh --base-pack .\models\tts\runtime\voices\base-v2proplus.gsvpack --encoder-pack .\models\tts\base-v2proplus.clonepack --output .\models\tts\runtime\voices\my_voice.refpack --name "我的音色"
.\umeko-local.exe --data-dir .\models\tts\runtime synth --voice my_voice --text "这是一段用新音色合成的文字。" --lang zh --output .\cloned.wav
```

macOS 和 Linux 使用 `umeko-local`，支持同样的参数。`my_voice` 是 `--voice` 使用的标识。部署时把生成的 `.refpack` 和对应的共享 `.gsvpack` 放在 `voices/` 下。已启动的服务可重启后重新读取音色列表。已有 Python 转换环境也可以用 [`clone_voice.py`](export/README.md#从录音导出音色) 生成同样格式的音色包。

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
