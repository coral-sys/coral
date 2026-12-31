//! **Where the notes for a kernel stand in an AMD code object**: the runtime loads either an ELF
//! file or hipcc's bundle around one (`object_in`), and the file has a note of AMD's in one of its
//! sections (`note_of`).
//!
//! That AMD's runtime takes the same object out of a bundle, and reads the same note, is trusted.
#![allow(
    clippy::cast_possible_truncation,
    reason = "of a cast that does not fit Verus knows nothing, so no proof here would stand on one"
)]
#[cfg(verus_keep_ghost)]
use super::elf::{first_from, lemma_first_from, u16_at, u32_at, u64_at};
use super::elf::{read_u16, read_u32, read_u64};
use vstd::prelude::*;

verus! {

/// Bytes from one place up to another.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BytePart {
    /// The first of them.
    pub from: usize,
    /// The place behind the last one.
    pub to: usize,
}

/// Whether the bytes of `b` from `from` on, before `to`, begin with `word`.
pub closed spec fn starts(b: Seq<u8>, from: int, to: int, word: Seq<u8>) -> bool {
    &&& 0 <= from && from + word.len() <= to <= b.len()
    &&& forall|j: int| 0 <= j < word.len() ==> b[from + j] == #[trigger] word[j]
}

pub(super) fn starts_with(b: &[u8], from: usize, to: usize, word: &[u8]) -> (r: bool)
    ensures
        r == starts(b@, from as int, to as int, word@),
{
    if to > b.len() || from > to || word.len() > to - from {
        return false;
    }
    let mut j = 0;
    while j < word.len()
        invariant
            j <= word@.len(),
            from + word@.len() <= to <= b@.len(),
            b@.len() <= usize::MAX,
            forall|k: int| 0 <= k < j ==> b@[from + k] == #[trigger] word@[k],
        decreases word@.len() - j,
    {
        if b[from + j] != word[j] {
            assert(b@[from + j] != word@[j as int]);
            return false;
        }
        j += 1;
    }
    true
}

/// A word that stands somewhere lies within its bounds, and they within the bytes.
pub proof fn lemma_starts_inside(b: Seq<u8>, from: int, to: int, word: Seq<u8>)
    requires
        starts(b, from, to, word),
    ensures
        0 <= from,
        from + word.len() <= to <= b.len(),
{
}

/// Whether the bytes from `from` up to `to` are `word`.
pub closed spec fn is_word(b: Seq<u8>, from: int, to: int, word: Seq<u8>) -> bool {
    to - from == word.len() && starts(b, from, to, word)
}

// ---------------------------------------------------------------- the bundle
/// `__CLANG_OFFLOAD_BUNDLE__`.
pub closed spec fn bundle_word() -> Seq<u8> {
    seq![
        0x5fu8,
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
    ]
}

/// `hipv4-amdgcn-amd-amdhsa--` and `hip-amdgcn-amd-amdhsa--`, with which the name of an entry for
/// AMD begins.
pub closed spec fn amd_v4() -> Seq<u8> {
    seq![
        0x68u8,
        0x69,
        0x70,
        0x76,
        0x34,
        0x2d,
        0x61,
        0x6d,
        0x64,
        0x67,
        0x63,
        0x6e,
        0x2d,
        0x61,
        0x6d,
        0x64,
        0x2d,
        0x61,
        0x6d,
        0x64,
        0x68,
        0x73,
        0x61,
        0x2d,
        0x2d,
    ]
}

pub closed spec fn amd() -> Seq<u8> {
    seq![
        0x68u8,
        0x69,
        0x70,
        0x2d,
        0x61,
        0x6d,
        0x64,
        0x67,
        0x63,
        0x6e,
        0x2d,
        0x61,
        0x6d,
        0x64,
        0x2d,
        0x61,
        0x6d,
        0x64,
        0x68,
        0x73,
        0x61,
        0x2d,
        0x2d,
    ]
}

/// Where entry `i` of a bundle stands: the first behind the magic word and the count, each other
/// one behind the name of the one before.
pub closed spec fn entry_at(b: Seq<u8>, i: nat) -> Option<int>
    decreases i,
{
    if i == 0 {
        Some(32)
    } else {
        match entry_at(b, (i - 1) as nat) {
            Some(p) => match u64_at(b, p + 16) {
                Some(long) => Some(p + 24 + long),
                None => None,
            },
            None => None,
        }
    }
}

/// Whether the entry at `p` is for AMD, by its name.
#[verifier::opaque]
pub closed spec fn is_amds(b: Seq<u8>, p: int) -> bool {
    u64_at(b, p + 16) matches Some(long) && (starts(b, p + 24, p + 24 + long, amd_v4()) || starts(
        b,
        p + 24,
        p + 24 + long,
        amd(),
    ))
}

/// Whether entry `i` is for AMD.
pub closed spec fn entry_is_amds(b: Seq<u8>, i: int) -> bool {
    entry_at(b, i as nat) matches Some(p) && is_amds(b, p)
}

/// Whether `part` is where the entry at `p` says that its object lies.
pub closed spec fn lies_at(b: Seq<u8>, p: int, part: BytePart) -> bool {
    &&& u64_at(b, p) == Some(part.from as int)
    &&& u64_at(b, p + 8) == Some(part.to - part.from)
    &&& part.from <= part.to <= b.len()
}

/// **The one object for AMD in the bundle `b`**: with two the runtime would choose by the device,
/// and nobody here could know which.
pub closed spec fn is_bundled(b: Seq<u8>, part: BytePart) -> bool {
    &&& starts(b, 0, b.len() as int, bundle_word())
    &&& u64_at(b, 24) matches Some(count) && exists|i: int|
        #![trigger entry_is_amds(b, i)]
        0 <= i < count && entry_is_amds(b, i) && (forall|j: int|
            0 <= j < count && j != i ==> !#[trigger] entry_is_amds(b, j)) && lies_at(
            b,
            entry_at(b, i as nat)->0,
            part,
        )
}

fn is_bundle(b: &[u8]) -> (r: bool)
    ensures
        r == starts(b@, 0, b@.len() as int, bundle_word()),
{
    let word: [u8; 24] = [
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
    assert(word@ =~= bundle_word());
    starts_with(b, 0, b.len(), &word)
}

fn names_amd(b: &[u8], from: usize, to: usize) -> (r: bool)
    ensures
        r == (starts(b@, from as int, to as int, amd_v4()) || starts(
            b@,
            from as int,
            to as int,
            amd(),
        )),
{
    let v4: [u8; 25] = [
        0x68,
        0x69,
        0x70,
        0x76,
        0x34,
        0x2d,
        0x61,
        0x6d,
        0x64,
        0x67,
        0x63,
        0x6e,
        0x2d,
        0x61,
        0x6d,
        0x64,
        0x2d,
        0x61,
        0x6d,
        0x64,
        0x68,
        0x73,
        0x61,
        0x2d,
        0x2d,
    ];
    let plain: [u8; 23] = [
        0x68,
        0x69,
        0x70,
        0x2d,
        0x61,
        0x6d,
        0x64,
        0x67,
        0x63,
        0x6e,
        0x2d,
        0x61,
        0x6d,
        0x64,
        0x2d,
        0x61,
        0x6d,
        0x64,
        0x68,
        0x73,
        0x61,
        0x2d,
        0x2d,
    ];
    assert(v4@ =~= amd_v4());
    assert(plain@ =~= amd());
    starts_with(b, from, to, &v4) || starts_with(b, from, to, &plain)
}

/// The entry at `p`: whether it is for AMD, where its object lies, and where the next entry stands.
fn entry(b: &[u8], p: u64) -> (r: Option<(bool, BytePart, u64)>)
    ensures
        r matches Some((amds, part, next)) ==> amds == is_amds(b@, p as int) && lies_at(
            b@,
            p as int,
            part,
        ) && u64_at(b@, p + 16) == Some(next - p - 24),
{
    let n = b.len() as u64;
    if n < 24 || p > n - 24 {
        return None;
    }
    let (offset, size, long) = (read_u64(b, p)?, read_u64(b, p + 8)?, read_u64(b, p + 16)?);
    if long > n - p - 24 || offset > n || size > n - offset {
        return None;
    }
    reveal(is_amds);
    let next = p + 24 + long;
    let amds = names_amd(b, (p + 24) as usize, next as usize);
    Some((amds, BytePart { from: offset as usize, to: (offset + size) as usize }, next))
}

fn bundled(b: &[u8]) -> (r: Option<BytePart>)
    ensures
        r matches Some(part) ==> is_bundled(b@, part),
{
    if !is_bundle(b) {
        return None;
    }
    let count = read_u64(b, 24)?;
    let mut found: Option<BytePart> = None;
    let ghost mut which = 0int;
    let (mut p, mut i) = (32u64, 0u64);
    while i < count
        invariant
            i <= count,
            entry_at(b@, i as nat) == Some(p as int),
            found is None ==> forall|j: int| 0 <= j < i ==> !#[trigger] entry_is_amds(b@, j),
            found matches Some(part) ==> 0 <= which < i && entry_is_amds(b@, which) && (forall|
                j: int,
            |
                0 <= j < i && j != which ==> !#[trigger] entry_is_amds(b@, j)) && lies_at(
                b@,
                entry_at(b@, which as nat)->0,
                part,
            ),
        decreases count - i,
    {
        let (amds, part, next) = entry(b, p)?;
        assert(entry_is_amds(b@, i as int) == amds);
        if amds {
            if found.is_some() {
                return None;
            }
            found = Some(part);
            proof {
                which = i as int;
            }
        }
        assert(entry_at(b@, (i + 1) as nat) == Some(next as int));
        p = next;
        i += 1;
    }
    found
}

// ---------------------------------------------------------------- the note
/// `x` up to the next multiple of 4.
pub closed spec fn padded(x: int) -> int {
    (x + 3) / 4 * 4
}

/// `AMDGPU`, the name of the note.
pub closed spec fn note_name() -> Seq<u8> {
    seq![0x41u8, 0x4d, 0x44, 0x47, 0x50, 0x55]
}

/// Whether the bytes from `from` up to `to` are the note's name, with or without a 0 at its end.
#[verifier::opaque]
pub closed spec fn is_note_name(b: Seq<u8>, from: int, to: int) -> bool {
    is_word(b, from, to, note_name()) || (from < to <= b.len() && b[to - 1] == 0 && is_word(
        b,
        from,
        to - 1,
        note_name(),
    ))
}

/// **What the note at `at` says, before `to`**: whether it is AMD's, where its text begins and how
/// long that is. A note has three numbers, how long its name and its text are and what it is (32),
/// then the name and the text, each filled up to a multiple of 4. None where its name runs past the
/// end.
pub closed spec fn note_at(b: Seq<u8>, at: int, to: int) -> Option<(bool, int, int)> {
    if at < 0 || at + 12 > to {
        None
    } else {
        match (u32_at(b, at), u32_at(b, at + 4), u32_at(b, at + 8)) {
            (Some(name), Some(text), Some(kind)) => if name < 0 || text < 0 || at + 12 + name > to {
                None
            } else {
                Some(
                    (
                        kind == 32 && is_note_name(b, at + 12, at + 12 + name),
                        at + 12 + padded(name),
                        text,
                    ),
                )
            },
            _ => None,
        }
    }
}

/// **The first note of AMD's among those from `at` on, before `to`**. None too where one runs past
/// the end.
pub closed spec fn note_from(b: Seq<u8>, at: int, to: int) -> Option<(int, int)>
    decreases
            if at <= to {
                to - at + 1
            } else {
                0
            },
{
    match note_at(b, at, to) {
        Some((amds, begins, text)) => if !amds {
            note_from(b, begins + padded(text), to)
        } else if begins + text <= to {
            Some((begins, begins + text))
        } else {
            None
        },
        None => None,
    }
}

/// What a section header says: what it is, and where its bytes lie.
pub closed spec fn section_at(b: Seq<u8>, i: int) -> Option<(int, int, int)> {
    match (u64_at(b, 0x28), u16_at(b, 0x3a)) {
        (Some(first), Some(each)) => {
            let at = first + i * each;
            match (u32_at(b, at + 4), u64_at(b, at + 0x18), u64_at(b, at + 0x20)) {
                (Some(kind), Some(offset), Some(size)) => Some((kind, offset, offset + size)),
                _ => None,
            }
        },
        _ => None,
    }
}

/// The note of AMD's in section `i`, if that is one of notes.
pub closed spec fn note_in(b: Seq<u8>, i: int) -> Option<(int, int)> {
    match section_at(b, i) {
        Some((kind, from, to)) => if kind == 7 && to <= b.len() {
            note_from(b, from, to)
        } else {
            None
        },
        None => None,
    }
}

pub closed spec fn has_note(b: Seq<u8>) -> spec_fn(int) -> bool {
    |i: int| note_in(b, i) is Some
}

/// An ELF file of 64 bits with the lowest byte first.
pub closed spec fn is_elf(b: Seq<u8>) -> bool {
    &&& b.len() >= 6
    &&& b[0] == 0x7f && b[1] == 0x45 && b[2] == 0x4c && b[3] == 0x46
    &&& b[4] == 2 && b[5] == 1
}

/// **AMD's note in the file `b`**: the first in the first section that has one.
pub closed spec fn note_of(b: Seq<u8>) -> Option<(int, int)> {
    match u16_at(b, 0x3c) {
        Some(count) => match first_from(has_note(b), 0, count) {
            Some(i) => if is_elf(b) {
                note_in(b, i)
            } else {
                None
            },
            None => None,
        },
        None => None,
    }
}

fn padded_up(x: u64) -> (r: u64)
    requires
        x < 4294967296,
    ensures
        r == padded(x as int),
        x <= r <= x + 3,
{
    x + 3 - (x + 3) % 4
}

fn names_note(b: &[u8], from: usize, to: usize) -> (r: bool)
    ensures
        r == is_note_name(b@, from as int, to as int),
{
    reveal(is_note_name);
    let word: [u8; 6] = [0x41, 0x4d, 0x44, 0x47, 0x50, 0x55];
    assert(word@ =~= note_name());
    if to > b.len() || from > to {
        return false;
    }
    let long = to - from;
    if long == 6 {
        // A name of six bytes with a 0 at its end would be one of five.
        return starts_with(b, from, to, &word);
    }
    long == 7 && b[to - 1] == 0 && starts_with(b, from, to - 1, &word)
}

/// What stands at one place among the notes: the one of AMD's, or another, behind which the next
/// begins.
enum Note {
    Amds(BytePart),
    Other(u64),
}

/// The note at `at`, before `to`.
fn note(b: &[u8], at: u64, to: u64) -> (r: Option<Note>)
    requires
        at + 12 <= to <= b@.len(),
    ensures
        r matches Some(Note::Amds(part)) ==> part.from <= part.to <= to && note_at(
            b@,
            at as int,
            to as int,
        ) == Some((true, part.from as int, part.to - part.from)),
        r matches Some(Note::Other(next)) ==> at < next && (note_at(
            b@,
            at as int,
            to as int,
        ) matches Some((amds, begins, text)) && !amds && next == begins + padded(text)),
{
    let _n = b.len();
    let (name, text, kind) = (read_u32(b, at)?, read_u32(b, at + 4)?, read_u32(b, at + 8)?);
    let left = to - at - 12;
    if name > left {
        return None;
    }
    let (name_filled, text_filled) = (padded_up(name), padded_up(text));
    if kind == 32 && names_note(b, (at + 12) as usize, (at + 12 + name) as usize) {
        if name_filled > left || text > left - name_filled {
            return None;
        }
        let from = at + 12 + name_filled;
        return Some(Note::Amds(BytePart { from: from as usize, to: (from + text) as usize }));
    }
    if at > u64::MAX - 12 - name_filled - text_filled {
        return None;
    }
    Some(Note::Other(at + 12 + name_filled + text_filled))
}

/// The first note of AMD's from `from` up to `to`; `Some(None)` where there is none and all of them
/// are whole.
fn find_note(b: &[u8], from: u64, to: u64) -> (r: Option<Option<BytePart>>)
    requires
        from <= to <= b@.len(),
    ensures
        r matches Some(Some(part)) ==> part.from <= part.to <= b@.len() && note_from(
            b@,
            from as int,
            to as int,
        ) == Some((part.from as int, part.to as int)),
        r matches Some(None) ==> note_from(b@, from as int, to as int) is None,
{
    let mut at = from;
    while at <= to && to - at >= 12
        invariant
            to <= b@.len(),
            note_from(b@, from as int, to as int) == note_from(b@, at as int, to as int),
        decreases
                if at <= to {
                    to - at + 1
                } else {
                    0
                },
    {
        match note(b, at, to)? {
            Note::Amds(part) => return Some(Some(part)),
            Note::Other(next) => at = next,
        }
    }
    Some(None)
}

/// AMD's note in the file `b`.
pub(super) fn elf_note(b: &[u8]) -> (r: Option<BytePart>)
    ensures
        r matches Some(part) ==> part.from <= part.to <= b@.len() && note_of(b@) == Some(
            (part.from as int, part.to as int),
        ),
{
    let n = b.len() as u64;
    if !(b.len() >= 6 && b[0] == 0x7f && b[1] == 0x45 && b[2] == 0x4c && b[3] == 0x46 && b[4] == 2
        && b[5] == 1) {
        return None;
    }
    let (first, each, count) = (read_u64(b, 0x28)?, read_u16(b, 0x3a)?, read_u16(b, 0x3c)?);
    let (mut at, mut i) = (first, 0u64);
    while i < count
        invariant
            i <= count,
            is_elf(b@),
            n == b@.len(),
            u64_at(b@, 0x28) == Some(first as int),
            u16_at(b@, 0x3a) == Some(each as int),
            u16_at(b@, 0x3c) == Some(count as int),
            each < 65536,
            at == first + i * each,
            first_from(has_note(b@), 0, count as int) == first_from(
                has_note(b@),
                i as int,
                count as int,
            ),
        decreases count - i,
    {
        if at > u64::MAX - 0x20 - 65536 {
            return None;
        }
        let (kind, offset, size) = (
            read_u32(b, at + 4)?,
            read_u64(b, at + 0x18)?,
            read_u64(b, at + 0x20)?,
        );
        assert(section_at(b@, i as int) == Some((kind as int, offset as int, offset + size)));
        if kind == 7 {
            if offset > n || size > n - offset {
                return None;
            }
            if let Some(part) = find_note(b, offset, offset + size)? {
                assert(note_in(b@, i as int) == Some((part.from as int, part.to as int)));
                assert(has_note(b@)(i as int));
                proof {
                    lemma_first_from(has_note(b@), i as int, count as int);
                }
                return Some(part);
            }
        }
        assert(!has_note(b@)(i as int));
        proof {
            lemma_first_from(has_note(b@), i as int, count as int);
            vstd::arithmetic::mul::lemma_mul_is_distributive_add_other_way(
                each as int,
                i as int,
                1,
            );
        }
        at += each;
        i += 1;
    }
    None
}

/// Whether `part` is the object that the runtime takes out of `code`: the one for AMD of a bundle,
/// or all of it.
pub closed spec fn is_object_of(code: Seq<u8>, part: BytePart) -> bool {
    if starts(code, 0, code.len() as int, bundle_word()) {
        is_bundled(code, part)
    } else {
        part.from == 0 && part.to == code.len()
    }
}

/// The object that the runtime takes out of `code`.
pub(super) fn object_in(code: &[u8]) -> (r: Option<BytePart>)
    ensures
        r matches Some(part) ==> is_object_of(code@, part) && part.from <= part.to <= code@.len(),
{
    if is_bundle(code) {
        bundled(code)
    } else {
        Some(BytePart { from: 0, to: code.len() })
    }
}

} // verus!
