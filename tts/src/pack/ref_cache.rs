//! `ref_cache.bin` (`GSVC` v1) binary parser and serializer (strictly matching `docs/SPEC.md` §4).
//!
//! Layout (all Little-Endian):
//! - Header (32 bytes):
//!   - [0..4]   magic:          b"GSVC"
//!   - [4..8]   version:        u32 = 1
//!   - [8..12]  ref_phones_len: u32 (L_ref)
//!   - [12..16] bert_dim:       u32 = 1024
//!   - [16..20] prompt_sem_len: u32 (L_prompt)
//!   - [20..24] ge_dim:         u32 (C_ge: 512 for v2, 512/1024 for v2Pro/v2ProPlus)
//!   - [24..28] flags:          u32 = 0
//!   - [28..32] reserved:       u32 = 0
//! - Payload (contiguous, C-order):
//!   1. ref_phones:      i64[L_ref]
//!   2. ref_bert:        f32[bert_dim * L_ref]  (shape [1024, L_ref])
//!   3. prompt_semantic: i64[L_prompt]
//!   4. ge:              f32[ge_dim]            (reshaped to [1, ge_dim, 1])

use anyhow::{bail, ensure, Result};

pub const GSVC_MAGIC: &[u8; 4] = b"GSVC";
pub const GSVC_VERSION: u32 = 1;
pub const GSVC_HEADER_LEN: usize = 32;

#[derive(Debug, Clone, PartialEq)]
pub struct RefCache {
    pub ref_phones: Vec<i64>,
    pub bert_dim: usize,
    /// Flattened `[bert_dim, ref_phones.len()]` in C-order.
    pub ref_bert: Vec<f32>,
    pub prompt_semantic: Vec<i64>,
    /// Speaker/style conditioning vector `ge` of length `ge_dim` (reshaped `[1, ge_dim, 1]`).
    pub ge: Vec<f32>,
    pub flags: u32,
}

impl RefCache {
    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        ensure!(
            bytes.len() >= GSVC_HEADER_LEN,
            "ref_cache.bin too short: {} bytes (need >= {})",
            bytes.len(),
            GSVC_HEADER_LEN
        );
        if &bytes[0..4] != GSVC_MAGIC {
            bail!(
                "invalid ref_cache.bin magic: {:?}, expected {:?}",
                &bytes[0..4],
                GSVC_MAGIC
            );
        }
        let read_u32 = |off: usize| -> u32 {
            u32::from_le_bytes(bytes[off..off + 4].try_into().unwrap())
        };
        let version = read_u32(4);
        ensure!(
            version == GSVC_VERSION,
            "unsupported ref_cache.bin version {version}, expected {GSVC_VERSION}"
        );

        let ref_phones_len = read_u32(8) as usize;
        let bert_dim = read_u32(12) as usize;
        let prompt_sem_len = read_u32(16) as usize;
        let ge_dim = read_u32(20) as usize;
        let flags = read_u32(24);
        let _reserved = read_u32(28);

        ensure!(ref_phones_len > 0, "ref_phones_len must be > 0");
        ensure!(bert_dim > 0, "bert_dim must be > 0");
        ensure!(prompt_sem_len > 0, "prompt_sem_len must be > 0");
        ensure!(ge_dim > 0, "ge_dim must be > 0");

        let phones_bytes = ref_phones_len
            .checked_mul(8)
            .ok_or_else(|| anyhow::anyhow!("ref_phones byte length overflow"))?;
        let bert_elems = bert_dim
            .checked_mul(ref_phones_len)
            .ok_or_else(|| anyhow::anyhow!("ref_bert element count overflow"))?;
        let bert_bytes = bert_elems
            .checked_mul(4)
            .ok_or_else(|| anyhow::anyhow!("ref_bert byte length overflow"))?;
        let prompt_bytes = prompt_sem_len
            .checked_mul(8)
            .ok_or_else(|| anyhow::anyhow!("prompt_semantic byte length overflow"))?;
        let ge_bytes = ge_dim
            .checked_mul(4)
            .ok_or_else(|| anyhow::anyhow!("ge byte length overflow"))?;

        let expected_total = GSVC_HEADER_LEN
            .checked_add(phones_bytes)
            .and_then(|v| v.checked_add(bert_bytes))
            .and_then(|v| v.checked_add(prompt_bytes))
            .and_then(|v| v.checked_add(ge_bytes))
            .ok_or_else(|| anyhow::anyhow!("ref_cache total size overflow"))?;

        ensure!(
            bytes.len() == expected_total,
            "ref_cache.bin size mismatch: got {} bytes, expected {} bytes (L_ref={}, bert_dim={}, L_prompt={}, ge_dim={})",
            bytes.len(),
            expected_total,
            ref_phones_len,
            bert_dim,
            prompt_sem_len,
            ge_dim
        );

        let mut cursor = GSVC_HEADER_LEN;

        let mut ref_phones = Vec::with_capacity(ref_phones_len);
        for chunk in bytes[cursor..cursor + phones_bytes].chunks_exact(8) {
            ref_phones.push(i64::from_le_bytes(chunk.try_into().unwrap()));
        }
        cursor += phones_bytes;

        let mut ref_bert = Vec::with_capacity(bert_elems);
        for chunk in bytes[cursor..cursor + bert_bytes].chunks_exact(4) {
            ref_bert.push(f32::from_le_bytes(chunk.try_into().unwrap()));
        }
        cursor += bert_bytes;

        let mut prompt_semantic = Vec::with_capacity(prompt_sem_len);
        for chunk in bytes[cursor..cursor + prompt_bytes].chunks_exact(8) {
            prompt_semantic.push(i64::from_le_bytes(chunk.try_into().unwrap()));
        }
        cursor += prompt_bytes;

        let mut ge = Vec::with_capacity(ge_dim);
        for chunk in bytes[cursor..cursor + ge_bytes].chunks_exact(4) {
            ge.push(f32::from_le_bytes(chunk.try_into().unwrap()));
        }

        Ok(Self {
            ref_phones,
            bert_dim,
            ref_bert,
            prompt_semantic,
            ge,
            flags,
        })
    }

    pub fn to_bytes(&self) -> Result<Vec<u8>> {
        ensure!(
            self.ref_bert.len() == self.bert_dim * self.ref_phones.len(),
            "ref_bert length {} != bert_dim({}) * ref_phones({})",
            self.ref_bert.len(),
            self.bert_dim,
            self.ref_phones.len()
        );
        let total = GSVC_HEADER_LEN
            + self.ref_phones.len() * 8
            + self.ref_bert.len() * 4
            + self.prompt_semantic.len() * 8
            + self.ge.len() * 4;
        let mut out = Vec::with_capacity(total);
        out.extend_from_slice(GSVC_MAGIC);
        out.extend_from_slice(&GSVC_VERSION.to_le_bytes());
        out.extend_from_slice(&(self.ref_phones.len() as u32).to_le_bytes());
        out.extend_from_slice(&(self.bert_dim as u32).to_le_bytes());
        out.extend_from_slice(&(self.prompt_semantic.len() as u32).to_le_bytes());
        out.extend_from_slice(&(self.ge.len() as u32).to_le_bytes());
        out.extend_from_slice(&self.flags.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());

        for &v in &self.ref_phones {
            out.extend_from_slice(&v.to_le_bytes());
        }
        for &v in &self.ref_bert {
            out.extend_from_slice(&v.to_le_bytes());
        }
        for &v in &self.prompt_semantic {
            out.extend_from_slice(&v.to_le_bytes());
        }
        for &v in &self.ge {
            out.extend_from_slice(&v.to_le_bytes());
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_gsvc_v1() {
        let orig = RefCache {
            ref_phones: vec![10, 42, 3, 215],
            bert_dim: 1024,
            ref_bert: vec![0.25_f32; 1024 * 4],
            prompt_semantic: vec![101, 202, 303, 404, 505],
            ge: (0..512).map(|i| i as f32 * 0.001).collect(),
            flags: 0,
        };
        let bytes = orig.to_bytes().unwrap();
        let parsed = RefCache::from_bytes(&bytes).unwrap();
        assert_eq!(orig, parsed);
    }

    #[test]
    fn rejects_corrupt_magic_or_size() {
        let mut bad = vec![0u8; 64];
        bad[0..4].copy_from_slice(b"NOPE");
        assert!(RefCache::from_bytes(&bad).is_err());
    }
}
