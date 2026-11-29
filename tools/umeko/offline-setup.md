# 安装 Umeko Desktop 离线生图

这个 ZIP 包含 Haidass Image Q8 Provider 0.2.0、三平台引擎和两份官方 Q8 权重。使用支持从 ZIP 导入生图 Provider 的 Umeko Desktop。安装和生图均可离线完成。

在 macOS 15 或更新版本的 Apple Silicon Mac 上，512×512 生图会自动准备并使用 Core ML DiT。首次使用时，Provider 从包内权重在本机编译 Core ML 模型，后续请求复用缓存。普通提示词和带引号的文字提示词各自使用对应的缓存。其他分辨率、旧版 macOS、Windows 和 Linux 使用 Rust CPU 引擎。

## 安装与验证

1. 将 `umkeo-image-gen.zip` 解压到本机。保留 `weights/` 内的两个官方 ZIP。建议预留 12 GB 磁盘空间，用于解包权重、编译和保存两种模型的缓存。
2. 在 Umeko 打开「设置 → 账号与供应商 → 多模态模型选项 → 图像生成 → 添加供应商」，导入 `provider/haidass-image-q8-umeko-provider-latest.zip`。
3. 把「本地权重 ZIP 目录」设为解压后 `weights/` 的绝对路径。点击「登录并刷新模型」，将 `haidass-image-q8` 选为默认生图模型。
4. 用 `image_gen` 生成一张 512×512 PNG。首次请求会核验并解包权重，支持 Core ML 的 Mac 还会准备模型缓存。可以用 `A small shop sign reading "HELLO"` 验证文字生成路径。

`SHA256SUMS.txt` 包含内层 Provider ZIP 和两份权重 ZIP 的 SHA-256。macOS 可运行 `shasum -a 256 -c SHA256SUMS.txt`，Linux 可运行 `sha256sum -c SHA256SUMS.txt`，Windows 可用 PowerShell 的 `Get-FileHash -Algorithm SHA256` 逐个核对。

## 来源与许可

`SOURCES.json` 记录引擎、权重和 Provider 的来源。内层 Provider 保留第三方许可、权重来源和修改说明。随附的 Qwen-Image-2.1 VAE 按 Qwen Research License 用于非商业研究或评估。
