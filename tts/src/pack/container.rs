//! Zero-copy `ZIP_STORED` (`.gsvpack` / `.refpack`) memory-mapped reader + directory fallback.
//!
//! Because SPEC v1 mandates `ZIP_STORED` (compression method = 0), every entry inside a
//! `.gsvpack` / `.refpack` file is a contiguous byte slice in the memory-mapped file.
//! This allows passing `&[u8]` directly to `ort::Session::commit_from_memory` without
//! extracting to disk or doubling RAM usage.

use std::collections::HashMap;
use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::{bail, ensure, Context, Result};
use memmap2::Mmap;

#[derive(Debug, Clone, Copy)]
struct ZipSlice {
    offset: usize,
    len: usize,
}

#[derive(Debug)]
enum ContainerInner {
    MmapZip {
        mmap: Mmap,
        entries: HashMap<String, ZipSlice>,
    },
    Directory {
        root: PathBuf,
    },
}

/// Unified read-only handle to either a single-file `.gsvpack`/`.refpack` or an unpacked directory.
#[derive(Debug, Clone)]
pub struct PackContainer {
    source_path: PathBuf,
    inner: Arc<ContainerInner>,
}

/// Borrowed or owned view of an entry payload.
/// For `ZIP_STORED` mmap packs, `MmapSlice` is strictly zero-copy.
pub enum EntryBytes<'a> {
    Borrowed(&'a [u8]),
    Owned(Vec<u8>),
}

impl<'a> AsRef<[u8]> for EntryBytes<'a> {
    fn as_ref(&self) -> &[u8] {
        match self {
            EntryBytes::Borrowed(s) => s,
            EntryBytes::Owned(v) => v.as_slice(),
        }
    }
}

impl PackContainer {
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref().to_path_buf();
        if path.is_dir() {
            return Ok(Self {
                source_path: path.clone(),
                inner: Arc::new(ContainerInner::Directory { root: path }),
            });
        }
        ensure!(
            path.is_file(),
            "pack path does not exist: {}",
            path.display()
        );
        let file = File::open(&path)
            .with_context(|| format!("failed to open pack file {}", path.display()))?;
        // Safety: pack files are immutable OBS artifacts replaced only via atomic rename.
        let mmap = unsafe { Mmap::map(&file) }
            .with_context(|| format!("failed to mmap pack file {}", path.display()))?;
        let entries = parse_stored_zip_index(&mmap)
            .with_context(|| format!("failed to index ZIP_STORED pack {}", path.display()))?;
        Ok(Self {
            source_path: path,
            inner: Arc::new(ContainerInner::MmapZip { mmap, entries }),
        })
    }

    pub fn source_path(&self) -> &Path {
        &self.source_path
    }

    pub fn is_single_file(&self) -> bool {
        matches!(&*self.inner, ContainerInner::MmapZip { .. })
    }

    pub fn has_entry(&self, name: &str) -> bool {
        let norm = normalize_entry_name(name);
        match &*self.inner {
            ContainerInner::MmapZip { entries, .. } => entries.contains_key(&norm),
            ContainerInner::Directory { root } => root.join(&norm).is_file(),
        }
    }

    pub fn list_entries(&self) -> Vec<String> {
        match &*self.inner {
            ContainerInner::MmapZip { entries, .. } => {
                let mut names: Vec<_> = entries.keys().cloned().collect();
                names.sort();
                names
            }
            ContainerInner::Directory { root } => {
                let mut out = Vec::new();
                collect_dir_files(root, root, &mut out);
                out.sort();
                out
            }
        }
    }

    pub fn read_entry(&self, name: &str) -> Result<EntryBytes<'_>> {
        let norm = normalize_entry_name(name);
        match &*self.inner {
            ContainerInner::MmapZip { mmap, entries } => {
                let slice = entries.get(&norm).ok_or_else(|| {
                    anyhow::anyhow!("entry {norm:?} not found in {}", self.source_path.display())
                })?;
                Ok(EntryBytes::Borrowed(
                    &mmap[slice.offset..slice.offset + slice.len],
                ))
            }
            ContainerInner::Directory { root } => {
                let full = root.join(&norm);
                let data = std::fs::read(&full)
                    .with_context(|| format!("failed to read {}", full.display()))?;
                Ok(EntryBytes::Owned(data))
            }
        }
    }

    pub fn read_utf8(&self, name: &str) -> Result<String> {
        let bytes = self.read_entry(name)?;
        String::from_utf8(bytes.as_ref().to_vec())
            .with_context(|| format!("entry {name:?} is not valid UTF-8"))
    }
}

fn normalize_entry_name(name: &str) -> String {
    name.trim_start_matches("./")
        .trim_start_matches('/')
        .replace('\\', "/")
}

fn collect_dir_files(root: &Path, current: &Path, out: &mut Vec<String>) {
    if let Ok(rd) = std::fs::read_dir(current) {
        for entry in rd.flatten() {
            let p = entry.path();
            if p.is_dir() {
                collect_dir_files(root, &p, out);
            } else if p.is_file() {
                if let Ok(rel) = p.strip_prefix(root) {
                    out.push(rel.to_string_lossy().replace('\\', "/"));
                }
            }
        }
    }
}

/// Parse ZIP End-Of-Central-Directory (EOCD, including ZIP64) and Central Directory entries,
/// resolving each entry's exact contiguous data offset in the mmap buffer.
/// Rejects compressed entries (`method != 0`) because SPEC v1 requires `ZIP_STORED`.
fn parse_stored_zip_index(buf: &[u8]) -> Result<HashMap<String, ZipSlice>> {
    const EOCD_SIG: [u8; 4] = [0x50, 0x4b, 0x05, 0x06];
    const CD_SIG: [u8; 4] = [0x50, 0x4b, 0x01, 0x02];
    const LFH_SIG: [u8; 4] = [0x50, 0x4b, 0x03, 0x04];
    const ZIP64_EOCD_LOC_SIG: [u8; 4] = [0x50, 0x4b, 0x06, 0x07];
    const ZIP64_EOCD_SIG: [u8; 4] = [0x50, 0x4b, 0x06, 0x06];

    ensure!(buf.len() >= 22, "file too small to be a ZIP archive");
    let min_eocd = buf.len().saturating_sub(22 + 65535);
    let mut eocd_pos = None;
    for pos in (min_eocd..=buf.len() - 22).rev() {
        if buf[pos..pos + 4] == EOCD_SIG {
            let comment_len = u16::from_le_bytes([buf[pos + 20], buf[pos + 21]]) as usize;
            if pos + 22 + comment_len == buf.len() {
                eocd_pos = Some(pos);
                break;
            }
        }
    }
    let eocd_pos = eocd_pos.ok_or_else(|| anyhow::anyhow!("ZIP EOCD record not found"))?;

    let mut total_entries = u16::from_le_bytes([buf[eocd_pos + 10], buf[eocd_pos + 11]]) as u64;
    let mut cd_size = u32::from_le_bytes(buf[eocd_pos + 12..eocd_pos + 16].try_into().unwrap()) as u64;
    let mut cd_offset = u32::from_le_bytes(buf[eocd_pos + 16..eocd_pos + 20].try_into().unwrap()) as u64;

    // Handle ZIP64 if sentinel values are present
    if total_entries == 0xFFFF || cd_size == 0xFFFF_FFFF || cd_offset == 0xFFFF_FFFF {
        ensure!(eocd_pos >= 20, "truncated ZIP64 EOCD locator");
        let loc_pos = eocd_pos - 20;
        ensure!(
            buf[loc_pos..loc_pos + 4] == ZIP64_EOCD_LOC_SIG,
            "missing ZIP64 EOCD locator"
        );
        let z64_off = u64::from_le_bytes(buf[loc_pos + 8..loc_pos + 16].try_into().unwrap()) as usize;
        ensure!(
            z64_off + 56 <= buf.len() && buf[z64_off..z64_off + 4] == ZIP64_EOCD_SIG,
            "invalid ZIP64 EOCD record"
        );
        total_entries = u64::from_le_bytes(buf[z64_off + 32..z64_off + 40].try_into().unwrap());
        cd_size = u64::from_le_bytes(buf[z64_off + 40..z64_off + 48].try_into().unwrap());
        cd_offset = u64::from_le_bytes(buf[z64_off + 48..z64_off + 56].try_into().unwrap());
    }

    let cd_start = cd_offset as usize;
    let cd_end = cd_start
        .checked_add(cd_size as usize)
        .ok_or_else(|| anyhow::anyhow!("ZIP central directory overflow"))?;
    ensure!(cd_end <= buf.len(), "ZIP central directory out of bounds");

    let mut entries = HashMap::with_capacity(total_entries as usize);
    let mut p = cd_start;
    for _ in 0..total_entries {
        ensure!(p + 46 <= cd_end, "truncated central directory header");
        ensure!(buf[p..p + 4] == CD_SIG, "invalid central directory signature");

        let method = u16::from_le_bytes([buf[p + 10], buf[p + 11]]);
        let mut comp_size = u32::from_le_bytes(buf[p + 20..p + 24].try_into().unwrap()) as u64;
        let mut uncomp_size = u32::from_le_bytes(buf[p + 24..p + 28].try_into().unwrap()) as u64;
        let name_len = u16::from_le_bytes([buf[p + 28], buf[p + 29]]) as usize;
        let extra_len = u16::from_le_bytes([buf[p + 30], buf[p + 31]]) as usize;
        let comment_len = u16::from_le_bytes([buf[p + 32], buf[p + 33]]) as usize;
        let mut local_hdr_off = u32::from_le_bytes(buf[p + 42..p + 46].try_into().unwrap()) as u64;

        let name_start = p + 46;
        let name_end = name_start + name_len;
        let extra_end = name_end + extra_len;
        let next_p = extra_end + comment_len;
        ensure!(next_p <= cd_end, "central directory entry out of bounds");

        let raw_name = std::str::from_utf8(&buf[name_start..name_end])
            .context("non-UTF8 entry name in pack")?;
        let name = normalize_entry_name(raw_name);

        // Parse ZIP64 extra field if needed
        if uncomp_size == 0xFFFF_FFFF || comp_size == 0xFFFF_FFFF || local_hdr_off == 0xFFFF_FFFF {
            let mut ep = name_end;
            while ep + 4 <= extra_end {
                let tag = u16::from_le_bytes([buf[ep], buf[ep + 1]]);
                let sz = u16::from_le_bytes([buf[ep + 2], buf[ep + 3]]) as usize;
                ep += 4;
                if ep + sz > extra_end {
                    break;
                }
                if tag == 0x0001 {
                    let mut z = ep;
                    if uncomp_size == 0xFFFF_FFFF && z + 8 <= ep + sz {
                        uncomp_size = u64::from_le_bytes(buf[z..z + 8].try_into().unwrap());
                        z += 8;
                    }
                    if comp_size == 0xFFFF_FFFF && z + 8 <= ep + sz {
                        comp_size = u64::from_le_bytes(buf[z..z + 8].try_into().unwrap());
                        z += 8;
                    }
                    if local_hdr_off == 0xFFFF_FFFF && z + 8 <= ep + sz {
                        local_hdr_off = u64::from_le_bytes(buf[z..z + 8].try_into().unwrap());
                    }
                    break;
                }
                ep += sz;
            }
        }

        if !name.ends_with('/') {
            if method != 0 {
                bail!(
                    "entry {name:?} uses compression method {method}, but SPEC v1 requires ZIP_STORED (0)"
                );
            }
            ensure!(
                comp_size == uncomp_size,
                "stored entry {name:?} size mismatch ({comp_size} != {uncomp_size})"
            );
            let lfh = local_hdr_off as usize;
            ensure!(
                lfh + 30 <= buf.len() && buf[lfh..lfh + 4] == LFH_SIG,
                "invalid local file header for {name:?}"
            );
            let lfh_name_len = u16::from_le_bytes([buf[lfh + 26], buf[lfh + 27]]) as usize;
            let lfh_extra_len = u16::from_le_bytes([buf[lfh + 28], buf[lfh + 29]]) as usize;
            let data_off = lfh + 30 + lfh_name_len + lfh_extra_len;
            let data_len = uncomp_size as usize;
            ensure!(
                data_off.checked_add(data_len).map_or(false, |e| e <= buf.len()),
                "entry {name:?} payload out of bounds"
            );
            entries.insert(
                name,
                ZipSlice {
                    offset: data_off,
                    len: data_len,
                },
            );
        }
        p = next_p;
    }

    Ok(entries)
}

/// Write a `ZIP_STORED` pack file from `(name, bytes)` pairs (used for tooling and tests).
pub fn write_stored_pack(dest: impl AsRef<Path>, files: &[(&str, &[u8])]) -> Result<()> {
    let file = File::create(dest.as_ref())
        .with_context(|| format!("failed to create {}", dest.as_ref().display()))?;
    write_stored_pack_to(file, files)
}

pub(crate) fn write_stored_pack_to(
    writer: impl std::io::Write + std::io::Seek,
    files: &[(&str, &[u8])],
) -> Result<()> {
    use std::io::Write;
    use zip::write::SimpleFileOptions;
    use zip::{CompressionMethod, ZipWriter};

    let mut zw = ZipWriter::new(writer);
    let opts = SimpleFileOptions::default().compression_method(CompressionMethod::Stored);
    for &(name, data) in files {
        zw.start_file(name, opts)?;
        zw.write_all(data)?;
    }
    zw.finish()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::tempdir;

    #[test]
    fn zero_copy_mmap_reads_stored_gsvpack() {
        let dir = tempdir().unwrap();
        let pack_path = dir.path().join("demo.gsvpack");
        write_stored_pack(
            &pack_path,
            &[
                ("voice.json", br#"{"name":"demo"}"#),
                ("ref_cache.bin", b"GSVC1234"),
                ("LICENSES/MIT.txt", b"MIT"),
            ],
        )
        .unwrap();

        let container = PackContainer::open(&pack_path).unwrap();
        assert!(container.is_single_file());
        assert!(container.has_entry("voice.json"));
        assert!(container.has_entry("LICENSES/MIT.txt"));
        assert_eq!(container.read_utf8("voice.json").unwrap(), r#"{"name":"demo"}"#);
        assert_eq!(container.read_entry("ref_cache.bin").unwrap().as_ref(), b"GSVC1234");
    }

    #[test]
    fn directory_fallback_reads_unpacked_voice() {
        let dir = tempdir().unwrap();
        std::fs::write(dir.path().join("voice.json"), r#"{"name":"dir_demo"}"#).unwrap();
        let container = PackContainer::open(dir.path()).unwrap();
        assert!(!container.is_single_file());
        assert_eq!(
            container.read_utf8("voice.json").unwrap(),
            r#"{"name":"dir_demo"}"#
        );
    }
}
