# Umeko Qwen3-Embedding-4B All-in-One

本包包含指定精度的权重、官方分词器，以及 `provider/` 中各平台对应的 Provider ZIP。Rust 引擎在 Provider ZIP 内。模型推理可离线使用。

## 导入 Umeko

1. 如果下载的是 Release 分卷，先按同一版本和精度合并各个 `.zip.part-*` 文件。分卷合并说明位于 Release 页面。
2. 解压完整的外层 ZIP。打开支持 `/v1/embeddings` 的 Umeko Desktop，在「设置 → API 供应商 → 自定义供应商」中导入 `provider/` 内适合当前系统的 ZIP。
3. 将「模型目录」填写为解压目录中的 `weights/` 的绝对路径，然后登录供应商。INT8 版本会自动找到该目录内的 `qwen3-embedding-4b-int8.himg`。
4. 启用 OpenAI 代理并通过 `GET /v1/models` 查看模型 ID。使用 `POST /v1/embeddings` 请求向量。

模型 ID 为 `qwen3-embedding-4b-int8` 或 `qwen3-embedding-4b-bf16`，取决于所下载的精度。默认向量为 2560 维。请求可以设置 `dimensions` 缩短向量。

`SOURCES.json` 记录权重来源和引擎版本。`SHA256SUMS.txt` 记录容器内文件的校验值。
