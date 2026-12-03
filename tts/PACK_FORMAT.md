# GPT-SoVITS 模型打包格式 v1

本文档定义 [离线导出器](export/README.md) 与 [Rust 推理引擎](README.md) 共用的模型包、参考音频缓存和 ONNX 张量接口。

---

## 1. 设计目标

1. 兼容 `umeiko/umeko-tts-server` 的 REST/MCP 接口及 `voices-v1.0.0` 所有音色包（同时覆盖 **GPT-SoVITS v2** 与 **GPT-SoVITS v2Pro / v2ProPlus**）。
2. 将参考音频的固定计算（CNHuBERT、ERes2NetV2、`ref_enc`、参考文本 BERT）离线预计算为 `ref_cache.bin`，使 **v2 / v2Pro / v2ProPlus 共用完全一致的 `vits.onnx` 接口**，且运行时免加载 CNHuBERT 与 ERes2NetV2。
3. 采样逻辑（`temperature`、`top_k`、`top_p`、`repetition_penalty`、`max_sec`、`EOS`）完全放在 Rust 推理引擎，ONNX 图仅输出原始 `logits`，以 100% 动态兼容 `/tts` 所有参数。
4. 权重容器使用 **无压缩 ZIP（`ZIP_STORED`，扩展名 `.gsvpack` / `.refpack`）**，同时支持直接解压为同名目录。无压缩 ZIP 允许 Rust 端通过 `mmap` 零拷贝直载 ONNX Session，无需二次解压。

---

## 2. 容器格式：`.gsvpack` / `.refpack` 与目录模式

### 2.1 打包方式
- 标准 ZIP 格式，**必须使用 `ZIP_STORED`（不压缩，compression method = 0）**。
- 引擎同时支持：
  1. 单文件 `voices/<slug>.gsvpack`（或 `.refpack`）；
  2. 同名目录 `voices/<slug>/`（内部文件结构完全一致，便于本地调试）。

### 2.2 完整音色包（`*.gsvpack`）内部文件清单
```text
mambo.gsvpack
├── voice.json              # 必填：音色元数据与模型结构描述
├── ref_cache.bin           # 必填：预计算参考特征（GSVC v1 二进制）
├── t2s_encoder.onnx        # 必填：T2S 文本+BERT 编码器
├── t2s_fsdec.onnx          # 必填：T2S Prefill 首步解码器
├── t2s_sdec.onnx           # 必填：T2S 单步 KV-Cache 解码器（建议 INT8 动态量化）
├── vits.onnx               # 必填：统一 VITS 声码器（建议保持 FP32，防电音）
├── PROVENANCE.json         # 可选：透传原始音色包来源与许可信息
├── README.md               # 可选
└── LICENSES/               # 可选
```
> 若模型过大（>2GB，GPT-SoVITS 不会触发），禁止使用 ONNX external data；每个 `.onnx` 必须是自包含单文件，以支持 `commit_from_memory`。

### 2.3 共享基座轻量引用包（`*.refpack`）
用于像 `narrator_male` / `narrator_female` 这类共享同一套官方 `v2ProPlus` 基座、仅参考音不同的零样本预设：
```text
narrator_female.refpack     # 通常 < 200 KB
├── voice.json              # 包含 "base_pack": "base-v2proplus"
├── ref_cache.bin
├── PROVENANCE.json         # 可选
└── LICENSES/               # 可选
```
对应共享基座包 `base-v2proplus.gsvpack` 包含 `t2s_encoder.onnx`、`t2s_fsdec.onnx`、`t2s_sdec.onnx`、`vits.onnx` 及基础 `voice.json`（无 `ref_cache.bin` 亦可，标记 `"is_base_only": true`）。

---

## 3. `voice.json` Schema

兼容 `umeko-tts-server` 原有字段，并新增引擎元字段：

```json
{
  "schema_version": 1,
  "name": "曼波",
  "slug": "mambo",
  "description": "曼波角色音色",
  "ref_text": "参考音频对应的原始文本。",
  "ref_lang": "zh",
  "is_default": true,
  "is_base_only": false,
  "base_pack": null,
  "arch": "v2",
  "sample_rate": 32000,
  "semantic_hz": 50,
  "eos_token": 1024,
  "t2s_num_layers": 24,
  "t2s_hidden_dim": 512,
  "ge_dim": 512,
  "default_noise_scale": 0.5,
  "default_repetition_penalty": 1.35,
  "quantization": {
    "t2s_encoder": "fp32",
    "t2s_fsdec": "int8",
    "t2s_sdec": "int8",
    "vits": "fp32"
  },
  "sha256": {
    "ref_cache.bin": "...",
    "t2s_encoder.onnx": "...",
    "t2s_fsdec.onnx": "...",
    "t2s_sdec.onnx": "...",
    "vits.onnx": "..."
  }
}
```

字段约束：
- `arch`: `"v2"` | `"v2Pro"` | `"v2ProPlus"`（由于 `ge` 已离线预计算，三种架构走统一推理契约，仅 `ge_dim` 可能不同，如 `512` 或 `1024`）。
- `ref_lang`: `"zh"` | `"en"` | `"ja"` | `"ko"` | `"yue"`。
- `base_pack`: 若非 `null`（例如 `"base-v2proplus"`），则从 `voices/<base_pack>.gsvpack`（或目录）加载 4 个 `.onnx`，从当前包加载 `ref_cache.bin` 与元数据。

---

## 4. `ref_cache.bin` 二进制格式 (`GSVC` v1)

所有多字节整型与浮点均为 **Little-Endian (LE)**，零外部库依赖，按顺序紧排：

### Header（固定 32 字节）
| Offset | Size | Type | 字段名 | 说明 |
|---|---|---|---|---|
| 0 | 4 | `[u8; 4]` | `magic` | 固定 ASCII `"GSVC"` (`0x47 0x53 0x56 0x43`) |
| 4 | 4 | `u32` | `version` | 固定 `1` |
| 8 | 4 | `u32` | `ref_phones_len` | `L_ref`，参考文本音素个数（> 0） |
| 12 | 4 | `u32` | `bert_dim` | 固定 `1024` |
| 16 | 4 | `u32` | `prompt_sem_len` | `L_prompt`，CNHuBERT+VQ 提取的语义 token 长度（> 0） |
| 20 | 4 | `u32` | `ge_dim` | `C_ge`，VITS `ge` 向量通道维度（如 `512` 或 `1024`） |
| 24 | 4 | `u32` | `flags` | 保留标志位，固定 `0` |
| 28 | 4 | `u32` | `reserved` | 保留对齐，固定 `0` |

### Payload（紧接在偏移 32 字节之后，按行主序 C-contiguous 排列）
1. **`ref_phones`**: `i64[L_ref]`（`L_ref * 8` 字节）
   - 对应参考文本按 `symbols_v2` 映射后的音素 ID 序列。
2. **`ref_bert`**: `f32[bert_dim * L_ref]`（`1024 * L_ref * 4` 字节）
   - 形状为 `[1024, L_ref]`（与 GPT-SoVITS 内部 `bert_features` 一致，每个音素对应 1024 维特征；非中文参考音频如 `ja` 全部填 `0.0f32`）。
3. **`prompt_semantic`**: `i64[L_prompt]`（`L_prompt * 8` 字节）
   - 由 `vits.extract_latent(ssl_content)[0, 0]` 得到的参考语义 token 序列（长度约 `ref_audio_sec * 25`）。
4. **`ge`**: `f32[ge_dim]`（`C_ge * 4` 字节）
   - 由官方 `SynthesizerTrn.decode` 中 `get_ge(refer_spec, sv_emb)` 计算得到，并在推理时 reshape 为 `[1, ge_dim, 1]`。
   - **关键对齐要求**：
     - 对 `v2`：`ge = ref_enc(refer[:, :704] * refer_mask, refer_mask)`，形状 `[1, 512, 1]`。
     - 对 `v2Pro` / `v2ProPlus`：`ge = prelu(ref_enc(refer[:, :704] * refer_mask, refer_mask) + sv_emb_proj(sv_model.compute_embedding3(audio_16k)).unsqueeze(-1))`，形状 `[1, C_ge, 1]`。
     - 离线阶段把 `ge` 算好后，导出 `vits.onnx` 时直接把 `ge` 作为输入喂给后续 `enc_p`（v2Pro 会经过 `ge_to512`）、`flow` 和 `dec`！

---

## 5. ONNX 模型精确张量契约 (Opset 17)

### 5.1 `t2s_encoder.onnx`
计算文本音素嵌入、BERT 投影与正弦位置编码：
```python
# 等价公式：
# x = ar_text_embedding(phoneme_ids) + bert_proj(bert_features.transpose(1, 2))
# x = ar_text_position(x)
```
- **Inputs**:
  - `phoneme_ids`: `int64`, shape `[1, L_all]`（`ref_phones` 与目标 `text_phones` 拼接）
  - `bert_features`: `float32`, shape `[1, 1024, L_all]`（`ref_bert` 与目标 `text_bert` 沿 dim=2 拼接）
- **Outputs**:
  - `x`: `float32`, shape `[1, L_all, 512]`

### 5.2 `t2s_fsdec.onnx`（T2S First-Stage / Prefill Decoder）
将 `x` 与 `prompts`（经 `ar_audio_embedding` + `ar_audio_position`）沿序列维度拼接，过全部 `N_layers` Transformer Block（使用 GPT-SoVITS 标准前缀双向 + 音频因果注意力掩码），输出首步 `logits` 与全部层的 KV-Cache。
- **Inputs**:
  - `x`: `float32`, shape `[1, L_all, 512]`
  - `prompts`: `int64`, shape `[1, L_prompt]`
- **Outputs**:
  - `logits`: `float32`, shape `[1, 1025]`（`ar_predict_layer(last_hidden)`，**不做 softmax / sampling**）
  - `k_cache`: `float32`, shape `[N_layers, 1, L_all + L_prompt, 512]`
  - `v_cache`: `float32`, shape `[N_layers, 1, L_all + L_prompt, 512]`

> 注意掩码语义与官方 `Text2SemanticDecoder` 完全一致：前 `L_all` 个文本 token 互相可见、不可见音频 token；音频 token 可见全部文本 token 以及自身和之前的音频 token（下三角因果掩码）。

### 5.3 `t2s_sdec.onnx`（T2S Incremental Stage Decoder，O(1) 单步增量）
每一步只前向 **1 个新 token**，追加到 `k_cache` / `v_cache`，无冗余历史重算：
```python
# 等价公式：
# y_emb = ar_audio_embedding(next_token) + ar_audio_position.pe[:, y_pos:y_pos+1, :] * ar_audio_position.alpha
# (或按 SinePositionalEmbedding 精确公式计算位置 y_pos 的正弦编码)
# 过 N_layers 个 T2SBlock.decode_next_token（无需 mask，因为新 token 可看全部 past KV）
# logits = ar_predict_layer(hidden[:, 0, :])
```
- **Inputs**:
  - `next_token`: `int64`, shape `[1, 1]`
  - `y_pos`: `int64`, shape `[1]`（音频侧位置编号，第 1 次调用 sdec 时等于 `L_prompt`，之后每步 `+1`）
  - `k_cache`: `float32`, shape `[N_layers, 1, T_past, 512]`
  - `v_cache`: `float32`, shape `[N_layers, 1, T_past, 512]`
- **Outputs**:
  - `logits`: `float32`, shape `[1, 1025]`（**不做 softmax / sampling**）
  - `new_k_cache`: `float32`, shape `[N_layers, 1, T_past + 1, 512]`
  - `new_v_cache`: `float32`, shape `[N_layers, 1, T_past + 1, 512]`

### 5.4 `vits.onnx`（统一 v2 / v2Pro / v2ProPlus 声码器）
封装 `SynthesizerTrn.decode` 中拿到 `ge` 之后的全部流程（`quantizer.decode` → 25Hz `interpolate(2x)` → `enc_p`（v2Pro 内部走 `ge_to512`）→ `m_p + randn * exp(logs_p) * noise_scale` → `flow(reverse=True)` → `dec`）。
- **Inputs**:
  - `pred_semantic`: `int64`, shape `[1, 1, T_sem]`（T2S 生成的语义 token，不含 prompt，不含 EOS；若为空则保护填 `[1, 1, 1]`）
  - `text_seq`: `int64`, shape `[1, L_text]`（目标句音素 IDs，不含 `ref_phones`）
  - `ge`: `float32`, shape `[1, C_ge, 1]`（来自 `ref_cache.bin`）
  - `speed`: `float32`, shape `[1]`（默认 `[1.0]`）
  - `noise_scale`: `float32`, shape `[1]`（默认 `[0.5]`）
- **Outputs**:
  - `audio`: `float32`, shape `[1, 1, T_audio]`（32000 Hz 单声道浮点波形）

### 5.5 公共中文 BERT：`base/bert-zh-int8.onnx` + `base/bert-zh-tokenizer.json`
由 `chinese-roberta-wwm-ext-large` 导出并做 INT8 动态量化：
- **Inputs**:
  - `input_ids`: `int64`, shape `[1, S]`（含首尾 `[CLS]` 和 `[SEP]`）
  - `attention_mask`: `int64`, shape `[1, S]`
  - `token_type_ids`: `int64`, shape `[1, S]`
- **Outputs**:
  - `hidden_state`: `float32`, shape `[1, S, 1024]`（取倒数第 3 层 `hidden_states[-3]`；Rust 端自行切 `[1..S-1]` 并按 `word2ph` 展开到音素长度）

### 5.6 可选零样本扩展包：`base/zero_shot_ext.gsvpack`（按需）
仅用于未来支持动态上传新参考音频：
- `ssl.onnx`: `audio_16k` (`float32 [1, T_16k]`) → `ssl_content` (`float32 [1, 768, T_ssl]`)
- `sv.onnx`: `fbank` (`float32 [1, T_frames, 80]`) → `sv_emb` (`float32 [1, 20480]`)

---

## 6. 音素词表 (`symbols_v2`)

严格对齐官方 `RVC-Boss/GPT-SoVITS` 的 `GPT_SoVITS/text/symbols2.py`（总长度 **732**，索引 `0..731`）：
- 前 322 项：`sorted(set([pad] + c + v + ja_symbols + pu_symbols + list(arpa)))`
- 接着 2 项：`["[", "]"]`
- 接着 29 项：`sorted(list(ko_symbols))`
- 最后 379 项：`sorted(list(yue_symbols))`
- 导出器 导出时输出 `base/symbols_v2.json`（含 732 个字符串的数组），推理引擎 内置完全一致的静态表，并在加载时做长度与哈希校验。

---

## 7. 多语言扩展包（OBS `langs/lang-<code >.gsvpack`）

所有语言包采用同一 `ZIP_STORED` 容器（或目录）：
```json
// lang_manifest.json
{
  "schema_version": 1,
  "lang": "zh",
  "version": "1.0.0",
  "engine": "builtin_zh | builtin_en | builtin_ja | builtin_ko | builtin_yue | dict_rules | onnx_g2p",
  "files": {
    "dict": "dict.tsv",
    "g2pw_onnx": "g2pW.onnx",
    "g2pw_vocab": "g2pW_vocab.json"
  }
}
```
- `lang-zh`: 词典 + 可选 `g2pW.onnx`（多音字消歧，优先使用，缺失时自动降级为词典/规则拼音）。
- `lang-en`: `cmudict.tsv` + 可选 `g2p_en.onnx`（OOV 词发音预测，缺失时降级为规则 G2P）。
- `lang-ja`: `naist-jdic` 词典目录（供 Rust `jpreprocess` / `lindera` 加载，缺失时降级为假名规则映射）。
- 任意新语种：上传 `lang-<xx>.gsvpack`（词典 + 规则映射到 `symbols_v2` 音素，或可选 ONNX G2P 模型）并在 OBS `manifest.json` 注册，无需重发二进制。

---

## 8. OBS `manifest.json` 规范

```json
{
  "schema_version": 1,
  "updated_at": "2026-11-23T00:00:00Z",
  "engines": {
    "windows-x86_64": { "version": "0.1.0", "path": "bin/umeko-local-win-x64.exe", "size": 0, "sha256": "..." },
    "darwin-aarch64": { "version": "0.1.0", "path": "bin/umeko-local-macos-arm64", "size": 0, "sha256": "..." },
    "linux-x86_64":   { "version": "0.1.0", "path": "bin/umeko-local-linux-x64", "size": 0, "sha256": "..." }
  },
  "base": {
    "bert_zh": { "path": "base/bert-zh-int8.gsvpack", "size": 0, "sha256": "..." },
    "symbols_v2": { "path": "base/symbols_v2.json", "size": 0, "sha256": "..." }
  },
  "langs": {
    "zh": { "path": "langs/lang-zh.gsvpack", "size": 0, "sha256": "..." },
    "en": { "path": "langs/lang-en.gsvpack", "size": 0, "sha256": "..." },
    "ja": { "path": "langs/lang-ja.gsvpack", "size": 0, "sha256": "..." }
  },
  "voices": {
    "曼波": {
      "slug": "mambo",
      "arch": "v2",
      "ref_lang": "zh",
      "is_default": true,
      "path": "voices/mambo.gsvpack",
      "base_pack": null,
      "size": 0,
      "sha256": "..."
    },
    "播音女声": {
      "slug": "narrator_female",
      "arch": "v2ProPlus",
      "ref_lang": "zh",
      "is_default": false,
      "path": "voices/narrator_female.refpack",
      "base_pack": "voices/base-v2proplus.gsvpack",
      "size": 0,
      "sha256": "..."
    }
  }
}
```

---

## 9. 验收对拍基线（导出器 交付给 推理引擎 的回归固件）

导出器 转换每个测试音色（至少覆盖 1 个 `v2` 如 `mambo.zip` + 1 个 `v2ProPlus` 如 `narrator_female.zip`）时，额外输出一份测试对拍目录 `golden/<slug>/`：
- `golden_input.json`：`text`, `text_lang`, `phones`, `word2ph`, `seed`, `top_k`, `top_p`, `temperature`, `speed_factor`, `noise_scale`
- `golden_bert.npy`（如中文）：`[1024, L_text]` float32
- `golden_semantic.npy`：T2S greedy (`top_k=1`) 输出的 `pred_semantic`
- `golden_pytorch.wav` vs `golden_onnx.wav`：用于 导出器 自检 ONNX 导出与原 PyTorch 数值/听感一致性，并供 推理引擎 跑端到端自动化对拍测试。

## 原生克隆编码器包

`.clonepack` 是同样使用 `ZIP_STORED` 的独立编码器包。`clone.json` 的 `schema_version` 为 1，记录 `arch`、`ge_dim`、`sovits_sha256`、频谱窗口参数和两个 ONNX 文件的 `sha256`。`sovits_sha256` 对应共享底座 `voice.json` 中的 `source_weight_sha256.sovits_weights.pth`。

- `semantic.onnx` 接收已补零的 16 kHz 单声道 `audio16`（`float32 [1, N]`），返回 `semantic`（`int64 [L]`）。
- `style.onnx` 接收 `spectrum`（`float32 [1, F, T]`）。Pro 系列同时接收 `fbank`（`float32 [1, U, 80]`）。输出 `ge` 为 `float32 [ge_dim]`。

引擎把语义序列、风格向量和参考文本特征写入标准 GSVC v1 `.refpack`。合成时沿用同一共享 `.gsvpack`。
