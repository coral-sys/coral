//! **Pinned code bytes.** A [`PinnedBytes`] (private field: only [`PinnedBytes::check`] makes one)
//! is code whose SHA-256 ([`sha256`]) is a pinned digest; [`crate::DriverRuntime::register_pinned`]
//! loads only such bytes.

use coral_tcb::digest::sha256;

/// SHA-256's digest size in bytes.
const DIGEST_BYTES: usize = 32;

/// **Code bytes whose SHA-256 is a pinned digest**, with that digest.
/// ```compile_fail,E0451
/// let _forged = coral_driver_ffi::PinnedBytes { bytes: b"unverified", digest: [0; 32] };
/// ```
pub struct PinnedBytes<'a> {
    bytes: &'a [u8],
    digest: [u8; DIGEST_BYTES],
}

impl<'a> PinnedBytes<'a> {
    /// `bytes`, pinned, if their SHA-256 is `expected`; otherwise the digest they have.
    pub fn check(
        bytes: &'a [u8],
        expected: &[u8; DIGEST_BYTES],
    ) -> Result<Self, [u8; DIGEST_BYTES]> {
        let digest = sha256(bytes);
        if &digest == expected {
            Ok(PinnedBytes { bytes, digest })
        } else {
            Err(digest)
        }
    }

    /// The pinned bytes.
    pub fn bytes(&self) -> &'a [u8] {
        self.bytes
    }

    /// Their SHA-256: the pin they were checked against.
    pub fn digest(&self) -> [u8; DIGEST_BYTES] {
        self.digest
    }
}

/// ELF64 header field `e_phoff` (System V gABI): the program header table's file offset.
const ELF_PHOFF: u64 = 0x20;
/// ELF64 header field `e_phentsize`: the size of one program header table entry.
const ELF_PHENTSIZE: u64 = 0x36;
/// ELF64 header field `e_phnum`: the number of program header table entries.
const ELF_PHNUM: u64 = 0x38;
/// ELF64 header field `e_shoff`: the section header table's file offset.
const ELF_SHOFF: u64 = 0x28;
/// ELF64 header field `e_shentsize`: the size of one section header table entry.
const ELF_SHENTSIZE: u64 = 0x3a;
/// ELF64 header field `e_shnum`: the number of section header table entries.
const ELF_SHNUM: u64 = 0x3c;

/// The size of an ELF64 program header (`Elf64_Phdr`).
const PHDR_BYTES: u64 = 56;
/// `Elf64_Phdr` field `p_offset`: the segment's file offset.
const PHDR_OFFSET: u64 = 8;
/// `Elf64_Phdr` field `p_filesz`: the segment's size in the file.
const PHDR_FILESZ: u64 = 0x20;

/// The size of an ELF64 section header (`Elf64_Shdr`).
const SHDR_BYTES: u64 = 64;
/// `Elf64_Shdr` field `sh_offset`: the section's file offset.
const SHDR_OFFSET: u64 = 0x18;
/// `Elf64_Shdr` field `sh_size`: the section's size (no file bytes for `SHT_NOBITS`).
const SHDR_SIZE: u64 = 0x20;

/// A CUDA fatbin's magic number (`0xba55ed50`), little-endian.
const FATBIN_MAGIC: [u8; 4] = [0x50, 0xed, 0x55, 0xba];

/// A clang offload bundle's magic string; its entry count follows it.
const BUNDLE_MAGIC: &[u8] = b"__CLANG_OFFLOAD_BUNDLE__";
/// Offset, in a bundle entry's header, of the length of the entry's id. The header is the offset
/// and the size (8 bytes each) and this length; the id follows it.
const BUNDLE_ID_LEN_AT: u64 = 16;
/// Offset, from the start of a bundle entry's header, of its id.
const BUNDLE_ID_AT: u64 = 24;

/// Refused containers: the magic numbers `0x466243b1` and `0x1ee55a01`, in both byte orders, start
/// CUDA containers whose contents this check cannot bound by `code`'s length.
const REFUSED_MAGICS: [[u8; 4]; 4] = [
    [0xb1, 0x43, 0x62, 0x46],
    [0x46, 0x62, 0x43, 0xb1],
    [0x01, 0x5a, 0xe5, 0x1e],
    [0x1e, 0xe5, 0x5a, 0x01],
];

/// **Whether `code` is a whole module image**, so a vendor loader (given no length) reads only
/// inside it: a little-endian ELF64 file (cubin, AMD code object) whose header tables, segments and
/// sections, a fatbin whose payload, or a clang offload bundle whose entries lie in `code`; other
/// bytes (PTX text) need a NUL in `code`.
pub fn module_image_fits(code: &[u8]) -> bool {
    let n = u64::try_from(code.len()).unwrap_or(u64::MAX);
    let rd = |o: u64, w: usize| {
        usize::try_from(o)
            .ok()
            .and_then(|o| code.get(o..o.checked_add(w)?))
            .map(|b| b.iter().rev().fold(0u64, |a, &x| a << 8 | u64::from(x)))
    };
    let fits = |o: Option<u64>, l: Option<u64>| matches!((o, l), (Some(o), Some(l)) if o.checked_add(l).is_some_and(|e| e <= n));
    // `num` entries of `ent >= min` bytes at `off`, each with an in-bounds (offset, size) at `+fo`,
    // `+fs` (or NOBITS).
    let table = |off: Option<u64>,
                 ent: Option<u64>,
                 num: Option<u64>,
                 (min, fo, fs, nobits): (u64, u64, u64, bool)| {
        let (Some(off), Some(ent), Some(num)) = (off, ent, num) else {
            return false;
        };
        (num == 0 || ent >= min)
            && fits(Some(off), ent.checked_mul(num))
            && (0..num).all(|i| {
                (nobits && rd(off + i * ent + 4, 4) == Some(8))
                    || fits(rd(off + i * ent + fo, 8), rd(off + i * ent + fs, 8))
            })
    };
    if code.starts_with(b"\x7fELF") {
        let (phnum, shnum) = (rd(ELF_PHNUM, 2), rd(ELF_SHNUM, 2));
        code.get(4..6) == Some(&[2, 1][..])
            && phnum != Some(u64::from(u16::MAX))
            && shnum != Some(0)
            && table(
                rd(ELF_PHOFF, 8),
                rd(ELF_PHENTSIZE, 2),
                phnum,
                (PHDR_BYTES, PHDR_OFFSET, PHDR_FILESZ, false),
            )
            && table(
                rd(ELF_SHOFF, 8),
                rd(ELF_SHENTSIZE, 2),
                shnum,
                (SHDR_BYTES, SHDR_OFFSET, SHDR_SIZE, true),
            )
    } else if code.starts_with(&FATBIN_MAGIC) {
        fits(rd(6, 2), rd(8, 8))
    } else if let Some(k) = code
        .starts_with(BUNDLE_MAGIC)
        .then(|| rd(BUNDLE_MAGIC.len() as u64, 8))
    {
        let mut at = Some(BUNDLE_MAGIC.len() as u64 + 8);
        k.is_some_and(|k| {
            (0..k).all(|_| {
                let (e, t) = (
                    at.unwrap_or(u64::MAX),
                    at.and_then(|a| rd(a.saturating_add(BUNDLE_ID_LEN_AT), 8)),
                );
                at = t.and_then(|t| e.saturating_add(BUNDLE_ID_AT).checked_add(t));
                fits(rd(e, 8), rd(e.saturating_add(8), 8))
                    && fits(Some(e.saturating_add(BUNDLE_ID_AT)), t)
            })
        })
    } else if REFUSED_MAGICS.iter().any(|m| code.starts_with(m)) {
        false
    } else {
        code.contains(&0)
    }
}
