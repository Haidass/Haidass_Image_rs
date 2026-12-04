---
name: haidass-voice-clone
description: Clone a custom local voice (.refpack) from a 3-10 second reference WAV and transcript using Umeko's existing HAIDASS GPT-SoVITS (umeko-local) engine and base weights. Automatically detects outdated engines lacking `clone` and upgrades them from the official Haidass_rs release into Umeko Desktop.
---

# HAIDASS Local Voice Cloning (Zero-Bundle Skill)

This skill clones a reusable offline `.refpack` voice from a **3–10 second single-speaker WAV** and its **exact transcript**, reusing the HAIDASS GPT-SoVITS (`umeko-local`) engine and shared base weights already installed in Umeko Desktop. It bundles **no** engine binaries and **no** model weights.

## Prerequisites Assumed

- Umeko Desktop already has **Umeko Local TTS** (`umeko-tts-provider`) configured and local shared weights installed under `<runtime>` (`voices/base-v2proplus.gsvpack`, `base/bert-zh-int8.gsvpack`, `base/symbols_v2.json`, `langs/`).
- The user provides (or you ask them for):
  1. A reference audio file (3–10 s, single speaker, clean speech; WAV preferred, or convert to mono PCM16 WAV first if needed).
  2. The **exact transcript** spoken in the reference audio (`--ref-text`) and its language (`--ref-lang`: `zh`, `en`, `ja`, `ko`, or `yue`).
  3. A short ASCII voice slug (`[A-Za-z0-9_][A-Za-z0-9_-]{0,63}`, e.g. `my_voice`) and optional display name (`--name`).

## Step 1: Locate Local TTS Engine & Runtime Directory

1. Inspect Umeko's current speech configuration via `umeko_desktop` (`settings.get` / `providers.list`) or check the provider state directory (`~/.umeko/desktop/provider-plugins/state/<account-hash>/runtime-v0.1.0/` or the user-configured `model_directory` and `engine_path`).
2. Confirm `<runtime>/voices/base-v2proplus.gsvpack` exists. For Chinese (`zh`) references, also confirm `<runtime>/base/bert-zh-int8.gsvpack` exists.
   - If the base weights are missing, stop and tell the user to deploy HAIDASS Local TTS base weights first (do not silently download 648 MB without consent).

## Step 2: Check Engine Version & Auto-Upgrade If `clone` Is Missing

Test whether the installed `umeko-local` binary supports native cloning:

```sh
"<engine_path>" clone --help
```

- **If exit code is 0**: the engine already supports native `clone`; proceed to Step 3.
- **If exit code is non-zero** (old `v0.1.0` engine without `clone`):
  1. Inform the user that the local `umeko-local` engine is an older version without native voice cloning, and upgrade it from the official Release (`https://github.com/Haidass/Haidass_rs/releases/tag/umeko-provider`):
     - **Windows x64**:
       - Engine ZIP: `https://github.com/Haidass/Haidass_rs/releases/download/umeko-provider/umeko-tts-engine-win-x64-v0.2.0.zip` (+ `.sha256`)
     - **macOS 13.4+ Apple Silicon**:
       - Engine ZIP: `https://github.com/Haidass/Haidass_rs/releases/download/umeko-provider/umeko-tts-engine-macos-arm64-v0.2.0.zip` (+ `.sha256`)
     - **Matching Umeko TTS Provider ZIP (required so SHA-256 verification accepts the v0.2.0 engine)**:
       - `https://github.com/Haidass/Haidass_rs/releases/latest/download/umeko-tts-provider-latest.zip` (+ `.sha256`)
  2. Download the platform engine ZIP + `.sha256` and `umeko-tts-provider-latest.zip` + `.sha256` into a temporary directory, and **verify every SHA-256** before unpacking.
  3. Stop any running `umeko-local` daemon (`"<engine_path>" --data-dir "<runtime>" stop` if running), replace `<engine_path>` with the newly extracted `umeko-local` / `umeko-local.exe` (keeping execute bit `chmod +x` on macOS).
  4. Import/update `umeko-tts-provider-latest.zip` into Umeko Desktop using the `umeko_desktop` provider management flow (keep existing `model_directory` and `engine_path`, refresh models, and preserve existing speech settings without touching unrelated providers).
  5. Re-run `"<engine_path>" clone --help` to confirm exit code 0, and clean up only the temporary download archives created during this upgrade.

## Step 3: Locate or Auto-Pull the Clone Encoder Pack (`.clonepack`)

`umeko-local clone` requires the companion encoder pack `base-v2proplus.clonepack` (~378 MiB, matching `base-v2proplus.gsvpack`):

1. Check `<runtime>/base-v2proplus.clonepack`, `<runtime>/base/base-v2proplus.clonepack`, and `<runtime>/../base-v2proplus.clonepack`. If already present, reuse it directly.
2. If not found locally, automatically pull it from the official Release (`https://github.com/Haidass/Haidass_rs/releases/tag/umeko-provider`):
   - Encoder pack: `https://github.com/Haidass/Haidass_rs/releases/download/umeko-provider/base-v2proplus.clonepack`
   - Checksum: `https://github.com/Haidass/Haidass_rs/releases/download/umeko-provider/base-v2proplus.clonepack.sha256`
   1. Download both files into a temporary path (or `<runtime>/base-v2proplus.clonepack.part`), verify the SHA-256 against `base-v2proplus.clonepack.sha256`, and atomically move it to `<runtime>/base-v2proplus.clonepack`.
   2. Keep `<runtime>/base-v2proplus.clonepack` on disk so future voice clones run completely offline with zero re-download.

## Step 4: Clone the Reference Audio into `.refpack`

Run the native offline clone command:

```sh
"<engine_path>" --data-dir "<runtime>" clone \
  --reference "<reference.wav>" \
  --ref-text "<exact transcript>" \
  --ref-lang <zh|en|ja|ko|yue> \
  --base-pack "<runtime>/voices/base-v2proplus.gsvpack" \
  --encoder-pack "<path/to/base-v2proplus.clonepack>" \
  --output "<runtime>/voices/<slug>.refpack" \
  --name "<display_name>"
```

Optionally verify the generated pack:

```sh
"<engine_path>" inspect "<runtime>/voices/<slug>.refpack" --verify-sha256
```

## Step 5: Verify Synthesis & Use in Umeko Desktop

1. Synthesize a short verification WAV to confirm voice quality and pack integrity:
   ```sh
   "<engine_path>" --data-dir "<runtime>" synth \
     --voice "<slug>" \
     --text "你好，这是一段新克隆音色的试听测试。" \
     --lang <zh|en|ja|ko|yue> \
     --output "<preview.wav>"
   ```
2. Or call Umeko's `voice_gen` tool with `voice: "<slug>"` and `format: "wav"` (if a `umeko-local` HTTP daemon was already running, restart it via `stop` so it rescans `voices/`).
3. Present the preview WAV to the user and report:
   - Output path: `<runtime>/voices/<slug>.refpack`
   - Voice ID (`slug`): `<slug>` (can be passed directly to `voice_gen` or selected as the default speech voice in Umeko Settings → Multimodal → Speech).
   - Clean up any temporary audio conversions or upgrade ZIPs created during this run; never delete the user's original reference audio, installed weights, or generated `.refpack`.
