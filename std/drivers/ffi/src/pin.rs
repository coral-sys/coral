//! **Pinned code bytes.** A [`PinnedBytes`] (private field: only [`PinnedBytes::check`] makes one)
//! is code whose SHA-256 (`sha256`) is a pinned digest; [`crate::DriverRuntime::register_pinned`]
//! loads only such bytes. Every function here is verified with Verus: [`PinnedBytes::check`] is
//! proved against `coral_tcb::digest::spec_sha256`, and [`module_image_fits`] is proved against
//! `spec_module_image_fits`.
use crate::checks::elf::{read_u16, read_u32, read_u64};
#[cfg(verus_keep_ghost)]
use crate::checks::elf::{u16_at, u32_at, u64_at};
use coral_tcb::digest::sha256;
#[cfg(verus_keep_ghost)]
use coral_tcb::digest::spec_sha256;
use vstd::prelude::*;

verus! {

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

/// Whether two 32-byte digests are equal, byte by byte.
fn digest_eq(a: &[u8; DIGEST_BYTES], b: &[u8; DIGEST_BYTES]) -> (r: bool)
    ensures
        r == (a@ == b@),
{
    let mut i: usize = 0;
    while i < DIGEST_BYTES
        invariant
            i <= DIGEST_BYTES,
            forall|j: int| 0 <= j < i ==> a@[j] == b@[j],
        decreases DIGEST_BYTES - i,
    {
        if a[i] != b[i] {
            assert(a@[i as int] != b@[i as int]);
            return false;
        }
        i += 1;
    }
    assert(a@ =~= b@);
    true
}

impl<'a> PinnedBytes<'a> {
    /// The pinned bytes, in specification terms.
    pub closed spec fn bytes_spec(&self) -> Seq<u8> {
        self.bytes@
    }

    /// The pinned SHA-256 digest, in specification terms.
    pub closed spec fn digest_spec(&self) -> Seq<u8> {
        self.digest@
    }

    /// Whether `self.digest` is the SHA-256 of `self.bytes`.
    pub closed spec fn is_pinned(&self) -> bool {
        self.digest@ == spec_sha256(self.bytes@)
    }

    /// `bytes`, pinned, if their SHA-256 is `expected`; otherwise the digest they have.
    pub fn check(bytes: &'a [u8], expected: &[u8; DIGEST_BYTES]) -> (r: Result<
        Self,
        [u8; DIGEST_BYTES],
    >)
        ensures
            match r {
                Ok(p) => p.is_pinned() && p.bytes_spec() == bytes@ && p.digest_spec() == expected@,
                Err(got) => got@ == spec_sha256(bytes@) && got@ != expected@,
            },
    {
        let digest = sha256(bytes);
        if digest_eq(&digest, expected) {
            Ok(PinnedBytes { bytes, digest })
        } else {
            Err(digest)
        }
    }

    /// The pinned bytes.
    pub fn bytes(&self) -> (r: &'a [u8])
        ensures
            r@ == self.bytes_spec(),
    {
        self.bytes
    }

    /// Their SHA-256: the pin they were checked against.
    pub fn digest(&self) -> (r: [u8; DIGEST_BYTES])
        ensures
            r@ == self.digest_spec(),
    {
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

/// An ELF file's magic bytes (`\x7fELF`).
const ELF_MAGIC: [u8; 4] = [0x7f, 0x45, 0x4c, 0x46];

/// A clang offload bundle's magic string (`__CLANG_OFFLOAD_BUNDLE__`); its entry count follows it.
const BUNDLE_MAGIC: [u8; 24] = [
    0x5f,
    0x5f,
    0x43,
    0x4c,
    0x41,
    0x4e,
    0x47,
    0x5f,
    0x4f,
    0x46,
    0x46,
    0x4c,
    0x4f,
    0x41,
    0x44,
    0x5f,
    0x42,
    0x55,
    0x4e,
    0x44,
    0x4c,
    0x45,
    0x5f,
    0x5f,
];

/// Byte length of [`BUNDLE_MAGIC`].
const BUNDLE_MAGIC_LEN: u64 = 24;

/// Offset, in a bundle entry's header, of the length of the entry's id. The header is the offset
/// and the size (8 bytes each) and this length; the id follows it.
const BUNDLE_ID_LEN_AT: u64 = 16;

/// Offset, from the start of a bundle entry's header, of its id.
const BUNDLE_ID_AT: u64 = 24;

/// Refused containers: the magic numbers `0x466243b1` and `0x1ee55a01`, in both byte orders, start
/// CUDA containers whose contents this check cannot bound by `code`'s length.
const REFUSED_MAGIC_0: [u8; 4] = [0xb1, 0x43, 0x62, 0x46];

const REFUSED_MAGIC_1: [u8; 4] = [0x46, 0x62, 0x43, 0xb1];

const REFUSED_MAGIC_2: [u8; 4] = [0x01, 0x5a, 0xe5, 0x1e];

const REFUSED_MAGIC_3: [u8; 4] = [0x1e, 0xe5, 0x5a, 0x01];

/// Maps `Option<u64>` into `Option<int>` for specifications.
spec fn opt_int(v: Option<u64>) -> Option<int> {
    match v {
        Some(x) => Some(x as int),
        None => None,
    }
}

/// Whether `b` begins with the bytes `p`.
spec fn spec_starts_with(b: Seq<u8>, p: Seq<u8>) -> bool {
    b.len() >= p.len() && forall|i: int| 0 <= i < p.len() ==> b[i] == #[trigger] p[i]
}

fn starts_with(b: &[u8], p: &[u8]) -> (r: bool)
    ensures
        r == spec_starts_with(b@, p@),
{
    if b.len() < p.len() {
        return false;
    }
    let mut i: usize = 0;
    while i < p.len()
        invariant
            i <= p@.len(),
            b@.len() >= p@.len(),
            forall|j: int| 0 <= j < i ==> b@[j] == #[trigger] p@[j],
        decreases p@.len() - i,
    {
        if b[i] != p[i] {
            assert(b@[i as int] != p@[i as int]);
            return false;
        }
        i += 1;
    }
    true
}

/// Whether the byte range `[o, o + l)` lies inside `[0, n)`.
spec fn spec_fits_in(n: int, o: Option<int>, l: Option<int>) -> bool {
    match (o, l) {
        (Some(o), Some(l)) => 0 <= o && 0 <= l && o + l <= n,
        _ => false,
    }
}

fn check_fits(n: u64, o: Option<u64>, l: Option<u64>) -> (r: bool)
    ensures
        r == spec_fits_in(n as int, opt_int(o), opt_int(l)),
{
    match o {
        Some(o) => match l {
            Some(l) => o <= n && l <= n - o,
            None => false,
        },
        None => false,
    }
}

/// Whether one ELF64 program- or section-header table entry at `entry_off` references bytes within
/// `b` (or is `SHT_NOBITS` when `nobits` is set).
spec fn spec_elf_entry_fits(b: Seq<u8>, entry_off: int, fo: int, fs: int, nobits: bool) -> bool {
    (nobits && u32_at(b, entry_off + 4) == Some(8int)) || spec_fits_in(
        b.len() as int,
        u64_at(b, entry_off + fo),
        u64_at(b, entry_off + fs),
    )
}

/// Whether an ELF64 header table (`num` entries of `ent >= min` bytes at `off`) and every entry's
/// payload lie inside `b`.
spec fn spec_elf_table_fits(
    b: Seq<u8>,
    off: Option<int>,
    ent: Option<int>,
    num: Option<int>,
    min: int,
    fo: int,
    fs: int,
    nobits: bool,
) -> bool {
    match (off, ent, num) {
        (Some(off), Some(ent), Some(num)) => {
            &&& num == 0 || ent >= min
            &&& spec_fits_in(b.len() as int, Some(off), Some(ent * num))
            &&& forall|i: int|
                0 <= i < num ==> #[trigger] spec_elf_entry_fits(b, off + i * ent, fo, fs, nobits)
        },
        _ => false,
    }
}

struct ElfTableShape {
    min: u64,
    fo: u64,
    fs: u64,
    nobits: bool,
}

fn elf_table_fits(
    code: &[u8],
    off_opt: Option<u64>,
    ent_opt: Option<u64>,
    num_opt: Option<u64>,
    shape: ElfTableShape,
) -> (r: bool)
    requires
        ent_opt matches Some(e) ==> e < 65536,
        num_opt matches Some(k) ==> k < 65536,
        shape.min >= 56,
        shape.fo + 8 <= shape.min,
        shape.fs + 8 <= shape.min,
    ensures
        r == spec_elf_table_fits(
            code@,
            opt_int(off_opt),
            opt_int(ent_opt),
            opt_int(num_opt),
            shape.min as int,
            shape.fo as int,
            shape.fs as int,
            shape.nobits,
        ),
{
    let (Some(off), Some(ent), Some(num)) = (off_opt, ent_opt, num_opt) else {
        return false;
    };
    if num != 0 && ent < shape.min {
        return false;
    }
    let n = code.len() as u64;
    proof {
        vstd::arithmetic::mul::lemma_mul_inequality(ent as int, 65535, num as int);
        vstd::arithmetic::mul::lemma_mul_is_commutative(65535, num as int);
        vstd::arithmetic::mul::lemma_mul_inequality(num as int, 65535, 65535);
    }
    let total = ent * num;
    if !check_fits(n, Some(off), Some(total)) {
        return false;
    }
    let mut i: u64 = 0;
    let mut at: u64 = off;
    while i < num
        invariant
            off_opt == Some(off),
            ent_opt == Some(ent),
            num_opt == Some(num),
            i <= num,
            ent < 65536,
            num < 65536,
            num == 0 || ent >= shape.min,
            shape.min >= 56,
            shape.fo + 8 <= shape.min,
            shape.fs + 8 <= shape.min,
            n == code@.len(),
            off + ent * num <= n,
            at == off + i * ent,
            forall|j: int|
                0 <= j < i ==> #[trigger] spec_elf_entry_fits(
                    code@,
                    off + j * ent,
                    shape.fo as int,
                    shape.fs as int,
                    shape.nobits,
                ),
        decreases num - i,
    {
        proof {
            vstd::arithmetic::mul::lemma_mul_is_distributive_add_other_way(ent as int, i as int, 1);
            vstd::arithmetic::mul::lemma_mul_inequality((i + 1) as int, num as int, ent as int);
            vstd::arithmetic::mul::lemma_mul_is_commutative(ent as int, num as int);
        }
        let is_nobits = shape.nobits && match read_u32(code, at + 4) {
            Some(ty) => ty == 8,
            None => false,
        };
        let entry_ok = is_nobits || check_fits(
            n,
            read_u64(code, at + shape.fo),
            read_u64(code, at + shape.fs),
        );
        if !entry_ok {
            assert(!spec_elf_entry_fits(
                code@,
                off + (i as int) * ent,
                shape.fo as int,
                shape.fs as int,
                shape.nobits,
            ));
            return false;
        }
        assert(spec_elf_entry_fits(
            code@,
            off + (i as int) * ent,
            shape.fo as int,
            shape.fs as int,
            shape.nobits,
        ));
        at += ent;
        i += 1;
    }
    true
}

/// Whether `b` is a whole little-endian ELF64 module image with standard program/section counts
/// whose tables, segments, and sections all lie inside `b`.
spec fn spec_elf64_fits(b: Seq<u8>) -> bool {
    &&& b.len() >= 6 && b[4] == 2 && b[5] == 1
    &&& u16_at(b, ELF_PHNUM as int) != Some(65535int)
    &&& u16_at(b, ELF_SHNUM as int) != Some(0int)
    &&& spec_elf_table_fits(
        b,
        u64_at(b, ELF_PHOFF as int),
        u16_at(b, ELF_PHENTSIZE as int),
        u16_at(b, ELF_PHNUM as int),
        PHDR_BYTES as int,
        PHDR_OFFSET as int,
        PHDR_FILESZ as int,
        false,
    )
    &&& spec_elf_table_fits(
        b,
        u64_at(b, ELF_SHOFF as int),
        u16_at(b, ELF_SHENTSIZE as int),
        u16_at(b, ELF_SHNUM as int),
        SHDR_BYTES as int,
        SHDR_OFFSET as int,
        SHDR_SIZE as int,
        true,
    )
}

/// Whether `rem` sequential clang offload bundle entries starting at `at` (and their payloads and
/// id strings) all lie inside `b`.
spec fn spec_bundle_entries_fit(b: Seq<u8>, at: int, rem: nat) -> bool
    decreases rem,
{
    if rem == 0 {
        true
    } else {
        match u64_at(b, at + BUNDLE_ID_LEN_AT as int) {
            Some(id_len) => {
                &&& spec_fits_in(b.len() as int, u64_at(b, at), u64_at(b, at + 8))
                &&& spec_fits_in(b.len() as int, Some(at + BUNDLE_ID_AT as int), Some(id_len))
                &&& spec_bundle_entries_fit(b, at + BUNDLE_ID_AT as int + id_len, (rem - 1) as nat)
            },
            None => false,
        }
    }
}

/// Whether a clang offload bundle's entry count and every entry lie inside `b`.
spec fn spec_bundle_fits(b: Seq<u8>) -> bool {
    match u64_at(b, BUNDLE_MAGIC_LEN as int) {
        Some(k) => spec_bundle_entries_fit(b, BUNDLE_MAGIC_LEN as int + 8, k as nat),
        None => false,
    }
}

/// Whether `u64_at` succeeds iff the 8-byte window lies inside `b`.
proof fn lemma_u64_at_bounds(b: Seq<u8>, at: int)
    ensures
        u64_at(b, at).is_some() <==> (0 <= at && at + 8 <= b.len()),
{
    reveal(u64_at);
    reveal(u32_at);
}

fn bundle_fits(code: &[u8]) -> (r: bool)
    ensures
        r == spec_bundle_fits(code@),
{
    let n = code.len() as u64;
    let Some(k) = read_u64(code, BUNDLE_MAGIC_LEN) else {
        return false;
    };
    proof {
        lemma_u64_at_bounds(code@, BUNDLE_MAGIC_LEN as int);
    }
    let mut rem: u64 = k;
    let mut at: u64 = BUNDLE_MAGIC_LEN + 8;
    while rem > 0
        invariant
            n == code@.len(),
            at <= n,
            spec_bundle_fits(code@) == spec_bundle_entries_fit(code@, at as int, rem as nat),
        decreases rem,
    {
        if n - at < BUNDLE_ID_AT {
            proof {
                lemma_u64_at_bounds(code@, at as int + BUNDLE_ID_LEN_AT as int);
            }
            return false;
        }
        let Some(id_len) = read_u64(code, at + BUNDLE_ID_LEN_AT) else {
            return false;
        };
        let payload_ok = check_fits(n, read_u64(code, at), read_u64(code, at + 8));
        let id_ok = check_fits(n, Some(at + BUNDLE_ID_AT), Some(id_len));
        if !payload_ok || !id_ok {
            return false;
        }
        at = (at + BUNDLE_ID_AT) + id_len;
        rem -= 1;
    }
    true
}

/// Whether `b` begins with one of the four refused unbounded CUDA container magics.
spec fn spec_refused_magic(b: Seq<u8>) -> bool {
    ||| spec_starts_with(b, REFUSED_MAGIC_0@)
    ||| spec_starts_with(b, REFUSED_MAGIC_1@)
    ||| spec_starts_with(b, REFUSED_MAGIC_2@)
    ||| spec_starts_with(b, REFUSED_MAGIC_3@)
}

/// Whether `b` contains at least one NUL byte (`0x00`).
spec fn spec_has_nul(b: Seq<u8>) -> bool {
    exists|i: int| 0 <= i < b.len() && b[i] == 0u8
}

fn has_nul(code: &[u8]) -> (r: bool)
    ensures
        r == spec_has_nul(code@),
{
    let mut i: usize = 0;
    while i < code.len()
        invariant
            i <= code@.len(),
            forall|j: int| 0 <= j < i ==> code@[j] != 0u8,
        decreases code@.len() - i,
    {
        if code[i] == 0 {
            assert(code@[i as int] == 0u8);
            return true;
        }
        i += 1;
    }
    false
}

/// **Specification of [`module_image_fits`]**: `b` is a whole module image whose headers, tables,
/// and payload (or NUL-terminated text) lie inside `b`, refusing unbounded CUDA container magics.
pub closed spec fn spec_module_image_fits(b: Seq<u8>) -> bool {
    if spec_starts_with(b, ELF_MAGIC@) {
        spec_elf64_fits(b)
    } else if spec_starts_with(b, FATBIN_MAGIC@) {
        spec_fits_in(b.len() as int, u16_at(b, 6), u64_at(b, 8))
    } else if spec_starts_with(b, BUNDLE_MAGIC@) {
        spec_bundle_fits(b)
    } else if spec_refused_magic(b) {
        false
    } else {
        spec_has_nul(b)
    }
}

/// **Whether `code` is a whole module image**, so a vendor loader (given no length) reads only
/// inside it: a little-endian ELF64 file (cubin, AMD code object) whose header tables, segments and
/// sections, a fatbin whose payload, or a clang offload bundle whose entries lie in `code`; other
/// bytes (PTX text) need a NUL in `code`.
pub fn module_image_fits(code: &[u8]) -> (r: bool)
    ensures
        r == spec_module_image_fits(code@),
{
    if starts_with(code, &ELF_MAGIC) {
        let phnum = read_u16(code, ELF_PHNUM);
        let shnum = read_u16(code, ELF_SHNUM);
        let phnum_ok = match phnum {
            Some(v) => v != 65535,
            None => true,
        };
        let shnum_ok = match shnum {
            Some(v) => v != 0,
            None => true,
        };
        let ph_ok = elf_table_fits(
            code,
            read_u64(code, ELF_PHOFF),
            read_u16(code, ELF_PHENTSIZE),
            phnum,
            ElfTableShape { min: PHDR_BYTES, fo: PHDR_OFFSET, fs: PHDR_FILESZ, nobits: false },
        );
        let sh_ok = elf_table_fits(
            code,
            read_u64(code, ELF_SHOFF),
            read_u16(code, ELF_SHENTSIZE),
            shnum,
            ElfTableShape { min: SHDR_BYTES, fo: SHDR_OFFSET, fs: SHDR_SIZE, nobits: true },
        );
        code.len() >= 6 && code[4] == 2 && code[5] == 1 && phnum_ok && shnum_ok && ph_ok && sh_ok
    } else if starts_with(code, &FATBIN_MAGIC) {
        check_fits(code.len() as u64, read_u16(code, 6), read_u64(code, 8))
    } else if starts_with(code, &BUNDLE_MAGIC) {
        bundle_fits(code)
    } else if starts_with(code, &REFUSED_MAGIC_0) || starts_with(code, &REFUSED_MAGIC_1)
        || starts_with(code, &REFUSED_MAGIC_2) || starts_with(code, &REFUSED_MAGIC_3) {
        false
    } else {
        has_nul(code)
    }
}

} // verus!
