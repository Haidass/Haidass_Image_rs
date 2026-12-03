# Haidass Qwen3 Embedding

Requires Umeko with the embedding Provider extension and OpenAI embeddings route. Import the ZIP in **Provider plugins** and enter the local path to the official model directory containing `tokenizer.json`, `config.json`, `model.safetensors.index.json` and the two BF16 shards. You can use a tokenizer-only directory for INT8. Enter the INT8 `.himg` path or place `qwen3-embedding-4b-int8.himg` beside the tokenizer. On macOS ARM64 the ZIP includes the native engine. See the Haidass_rs README for converting weights, building engines and querying Umeko.

The package does not ship or download weights. It registers `qwen3-embedding-4b-bf16` and/or `qwen3-embedding-4b-int8` when the corresponding files are present. Requests select a model by its ID. The process exits and releases its memory mappings after each request. By default a sequence is capped at 2048 tokens. Set `max_tokens` in the Provider configuration to use a different limit.
