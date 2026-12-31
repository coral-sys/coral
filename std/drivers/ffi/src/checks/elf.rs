//! **What a shared object says of itself**, read from its bytes ([`dynamic_names`],
//! [`loadable_here`]), **and the order in which such files are loaded** ([`load_order`]).
//!
//! A driver loads a vendor's libraries one by one, each before those that need it, so that the
//! system's loader finds every needed name among what is loaded and searches no folder. So a name
//! that nobody has, a tag that would make the loader load something else, and a search path outside
//! of the file's own folder are refused before anything is loaded. That the loader reads the same
//! names out of the same bytes is trusted.
//!
//! The meaning of each is said by what stands where in the file (`says_names`, `in_order`).
#![allow(
    clippy::cast_possible_truncation,
    reason = "of a cast that does not fit Verus knows nothing, so no proof here would stand on one"
)]
use super::text::RawText;
use vstd::prelude::*;
use vstd::slice::{slice_subrange, slice_to_vec};

verus! {

/// Why a file, or a list of files, is refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ElfRefusal {
    /// It is no shared object of 64 bits with the lowest byte first.
    NotAnObject,
    /// Something lies past the file's end, or a size is none.
    Malformed,
    /// It has no dynamic section.
    NoDynamicSection,
    /// This tag is not known to leave open what is loaded.
    Tag(u64),
    /// Its names have no table.
    NoNameTable,
    /// A name does not end within the table.
    Name,
    /// A search path does not begin at the file's own folder.
    RunPath,
    /// The file with this number has no name of its own.
    Unnamed(usize),
    /// The files with these numbers have one name.
    SameName(usize, usize),
    /// The file with the first number needs its name with the second, which nobody has.
    Unmet(usize, usize),
    /// Files need each other in a circle.
    Circle,
}

/// The number in the two bytes from `at` on, the lowest first; none past the end.
#[verifier::opaque]
pub open spec fn u16_at(b: Seq<u8>, at: int) -> Option<int> {
    if 0 <= at && at + 2 <= b.len() {
        Some(b[at] + 256 * b[at + 1])
    } else {
        None
    }
}

/// The same of four bytes.
#[verifier::opaque]
pub open spec fn u32_at(b: Seq<u8>, at: int) -> Option<int> {
    if 0 <= at && at + 4 <= b.len() {
        Some(b[at] + 256 * b[at + 1] + 65536 * b[at + 2] + 16777216 * b[at + 3])
    } else {
        None
    }
}

/// The same of eight bytes.
#[verifier::opaque]
pub open spec fn u64_at(b: Seq<u8>, at: int) -> Option<int> {
    match (u32_at(b, at), u32_at(b, at + 4)) {
        (Some(low), Some(high)) => Some(low + 4294967296 * high),
        _ => None,
    }
}

/// Numbers as the meaning has them.
pub closed spec fn numbers(x: Seq<u64>) -> Seq<int> {
    Seq::new(x.len(), |i: int| x[i] as int)
}

pub(crate) fn read_u16(b: &[u8], at: u64) -> (r: Option<u64>)
    ensures
        match r {
            Some(v) => u16_at(b@, at as int) == Some(v as int),
            None => u16_at(b@, at as int) is None,
        },
        r matches Some(v) ==> v < 65536,
{
    reveal(u16_at);
    let n = b.len() as u64;
    if n < 2 || at > n - 2 {
        return None;
    }
    let i = at as usize;
    Some(b[i] as u64 + 256 * (b[i + 1] as u64))
}

pub(crate) fn read_u32(b: &[u8], at: u64) -> (r: Option<u64>)
    ensures
        match r {
            Some(v) => u32_at(b@, at as int) == Some(v as int),
            None => u32_at(b@, at as int) is None,
        },
        r matches Some(v) ==> v < 4294967296,
{
    reveal(u32_at);
    let n = b.len() as u64;
    if n < 4 || at > n - 4 {
        return None;
    }
    let i = at as usize;
    Some(
        b[i] as u64 + 256 * (b[i + 1] as u64) + 65536 * (b[i + 2] as u64) + 16777216 * (b[i
            + 3] as u64),
    )
}

pub(crate) fn read_u64(b: &[u8], at: u64) -> (r: Option<u64>)
    ensures
        match r {
            Some(v) => u64_at(b@, at as int) == Some(v as int),
            None => u64_at(b@, at as int) is None,
        },
{
    reveal(u32_at);
    reveal(u64_at);
    let _n = b.len();
    let low = read_u32(b, at)?;
    if at > u64::MAX - 4 {
        return None;
    }
    let high = read_u32(b, at + 4)?;
    Some(low + 4294967296 * high)
}

/// The first number from `i` on and below `n` that `p` holds for.
pub closed spec fn first_from(p: spec_fn(int) -> bool, i: int, n: int) -> Option<int>
    decreases n - i,
{
    if i >= n {
        None
    } else if p(i) {
        Some(i)
    } else {
        first_from(p, i + 1, n)
    }
}

/// One step of the search, for the other files here.
pub proof fn lemma_first_from(p: spec_fn(int) -> bool, i: int, n: int)
    ensures
        first_from(p, i, n) == (if i >= n {
            None
        } else if p(i) {
            Some(i)
        } else {
            first_from(p, i + 1, n)
        }),
{
}

/// A shared object (`ET_DYN`).
pub const SHARED: u64 = 3;

/// The processor x86-64 (`EM_X86_64`).
pub const X86_64: u64 = 62;

/// A piece of the file that is laid in memory (`PT_LOAD`).
pub const LOAD: u64 = 1;

/// The dynamic section (`PT_DYNAMIC`).
pub const DYNAMIC: u64 = 2;

/// The name of a library that the file needs (`DT_NEEDED`). `DT_NULL`, 0, ends the section.
pub const NEEDED: u64 = 1;

/// Where the table of names lies in memory (`DT_STRTAB`).
pub const NAME_TABLE: u64 = 5;

/// How many bytes that table has (`DT_STRSZ`).
pub const NAME_TABLE_SIZE: u64 = 10;

/// The file's own name (`DT_SONAME`).
pub const OWN_NAME: u64 = 14;

/// A search path of the older kind (`DT_RPATH`).
pub const RPATH: u64 = 15;

/// A search path (`DT_RUNPATH`).
pub const RUNPATH: u64 = 29;

/// **The tags that change neither what the loader loads nor where it looks** (`<elf.h>`): the
/// tables by which it relocates and binds the object itself, its first and last code, its versions
/// and flags. Any other tag that is not read is refused: one that names another library to load
/// (`DT_AUXILIARY`, `DT_FILTER`), an audit library (`DT_AUDIT`, `DT_DEPAUDIT`), and one that nobody
/// here knows.
pub closed spec fn is_inert(tag: int) -> bool {
    ||| 2 <= tag <= 4  // DT_PLTRELSZ, DT_PLTGOT, DT_HASH
    ||| 6 <= tag <= 9  // DT_SYMTAB, DT_RELA, DT_RELASZ, DT_RELAENT
    ||| 11 <= tag <= 13  // DT_SYMENT, DT_INIT, DT_FINI
    ||| tag == 16 || tag == 20 || tag == 21  // DT_SYMBOLIC, DT_PLTREL, DT_DEBUG
    ||| 23 <= tag
        <= 28  // DT_JMPREL, DT_BIND_NOW, DT_INIT_ARRAY, DT_FINI_ARRAY and their sizes
    ||| tag == 30  // DT_FLAGS
    ||| tag == 0x6fff_fef5 || tag == 0x6fff_fff0 || tag
        == 0x6fff_fff9  // DT_GNU_HASH, DT_VERSYM, DT_RELACOUNT
    ||| 0x6fff_fffb <= tag
        <= 0x6fff_ffff  // DT_FLAGS_1, DT_VERDEF, DT_VERDEFNUM, DT_VERNEED, DT_VERNEEDNUM

}

/// Whether a tag is read here or [`is_inert`].
#[verifier::opaque]
pub open spec fn is_known(tag: int) -> bool {
    ||| tag == NEEDED || tag == NAME_TABLE || tag == NAME_TABLE_SIZE || tag == OWN_NAME
    ||| tag == RPATH || tag == RUNPATH
    ||| is_inert(tag)
}

fn within(low: u64, x: u64, high: u64) -> (r: bool)
    ensures
        r == (low <= x <= high),
{
    low <= x && x <= high
}

fn known(tag: u64) -> (r: bool)
    ensures
        r == is_known(tag as int),
{
    reveal(is_known);
    tag == NEEDED || tag == NAME_TABLE || tag == NAME_TABLE_SIZE || tag == OWN_NAME || tag == RPATH
        || tag == RUNPATH || within(2, tag, 4) || within(6, tag, 9) || within(11, tag, 13) || tag
        == 16 || tag == 20 || tag == 21 || within(23, tag, 28) || tag == 30 || tag == 0x6fff_fef5
        || tag == 0x6fff_fff0 || tag == 0x6fff_fff9 || within(0x6fff_fffb, tag, 0x6fff_ffff)
}

/// A shared object of 64 bits with the lowest byte first.
pub closed spec fn is_object(b: Seq<u8>) -> bool {
    &&& b.len() >= 6
    &&& b[0] == 0x7f && b[1] == 0x45 && b[2] == 0x4c && b[3] == 0x46
    &&& b[4] == 2 && b[5] == 1
    &&& u16_at(b, 16) == Some(SHARED as int)
}

fn object(b: &[u8]) -> (r: bool)
    ensures
        r == is_object(b@),
{
    b.len() >= 6 && b[0] == 0x7f && b[1] == 0x45 && b[2] == 0x4c && b[3] == 0x46 && b[4] == 2
        && b[5] == 1 && match read_u16(b, 16) {
        Some(kind) => kind == SHARED,
        None => false,
    }
}

/// **A shared object that this process's loader can load**: one for x86-64. A device's code object
/// is one too, but for the GPU's machine, and so is no such file.
pub closed spec fn is_loadable_here(b: Seq<u8>) -> bool {
    is_object(b) && u16_at(b, 18) == Some(X86_64 as int)
}

/// Whether the file is a shared object that this process's loader can load, by its bytes and never
/// by its name.
pub fn loadable_here(file: &[u8]) -> (r: bool)
    ensures
        r == is_loadable_here(file@),
{
    object(file) && match read_u16(file, 18) {
        Some(machine) => machine == X86_64,
        None => false,
    }
}

/// What a program header says that counts here: what it is for, and where its bytes lie in the file
/// and in memory.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Header {
    /// What it is for ([`LOAD`], [`DYNAMIC`] or another).
    pub kind: u64,
    /// Where its bytes begin in the file.
    pub offset: u64,
    /// Where they begin in memory.
    pub address: u64,
    /// How many the file has.
    pub size: u64,
}

/// Program header `i`; none where it lies past the end.
pub closed spec fn header_at(b: Seq<u8>, i: int) -> Option<Header> {
    match (u64_at(b, 32), u16_at(b, 54)) {
        (Some(first), Some(each)) => {
            let at = first + i * each;
            match (u32_at(b, at), u64_at(b, at + 8), u64_at(b, at + 16), u64_at(b, at + 32)) {
                (Some(kind), Some(offset), Some(address), Some(size)) => Some(
                    Header {
                        kind: kind as u64,
                        offset: offset as u64,
                        address: address as u64,
                        size: size as u64,
                    },
                ),
                _ => None,
            }
        },
        _ => None,
    }
}

/// How many program headers there are.
pub closed spec fn header_count(b: Seq<u8>) -> int {
    match u16_at(b, 56) {
        Some(n) => n,
        None => 0,
    }
}

/// Each program header is there whole.
pub closed spec fn headers_there(b: Seq<u8>) -> bool {
    &&& u16_at(b, 54) matches Some(each) && each >= 56
    &&& u16_at(b, 56) is Some
    &&& forall|i: int| 0 <= i < header_count(b) ==> #[trigger] header_at(b, i) is Some
}

/// All program headers.
fn headers(b: &[u8]) -> (r: Option<Vec<Header>>)
    ensures
        r matches Some(all) ==> headers_there(b@) && all@.len() == header_count(b@) && forall|
            i: int,
        |
            0 <= i < all@.len() ==> #[trigger] header_at(b@, i) == Some(all@[i]),
{
    let first = read_u64(b, 32)?;
    let each = read_u16(b, 54)?;
    let count = read_u16(b, 56)?;
    if each < 56 {
        return None;
    }
    let mut all: Vec<Header> = Vec::new();
    let (mut at, mut i) = (first, 0u64);
    while i < count
        invariant
            i <= count,
            count == header_count(b@),
            u64_at(b@, 32) == Some(first as int),
            u16_at(b@, 54) == Some(each as int),
            each < 65536,
            at == first + i * each,
            all@.len() == i,
            forall|j: int| 0 <= j < i ==> #[trigger] header_at(b@, j) == Some(all@[j]),
        decreases count - i,
    {
        if at > u64::MAX - 32 - each {
            return None;
        }
        let h = Header {
            kind: read_u32(b, at)?,
            offset: read_u64(b, at + 8)?,
            address: read_u64(b, at + 16)?,
            size: read_u64(b, at + 32)?,
        };
        assert(header_at(b@, i as int) == Some(h));
        all.push(h);
        proof {
            vstd::arithmetic::mul::lemma_mul_is_distributive_add_other_way(
                each as int,
                i as int,
                1,
            );
        }
        at += each;
        i += 1;
    }
    Some(all)
}

/// Whether program header `i` is for `kind`.
pub closed spec fn is_kind(b: Seq<u8>, kind: u64) -> spec_fn(int) -> bool {
    |i: int| header_at(b, i) matches Some(h) && h.kind == kind
}

/// The dynamic section: the first header that is for one.
pub closed spec fn dynamic_of(b: Seq<u8>) -> Option<Header> {
    match first_from(is_kind(b, DYNAMIC), 0, header_count(b)) {
        Some(i) => header_at(b, i),
        None => None,
    }
}

fn dynamic(b: &[u8], all: &[Header]) -> (r: Option<Header>)
    requires
        all@.len() == header_count(b@),
        forall|i: int| 0 <= i < all@.len() ==> #[trigger] header_at(b@, i) == Some(all@[i]),
    ensures
        r == dynamic_of(b@),
{
    let mut i = 0;
    while i < all.len()
        invariant
            i <= all@.len(),
            all@.len() == header_count(b@),
            forall|j: int| 0 <= j < all@.len() ==> #[trigger] header_at(b@, j) == Some(all@[j]),
            first_from(is_kind(b@, DYNAMIC), 0, header_count(b@)) == first_from(
                is_kind(b@, DYNAMIC),
                i as int,
                header_count(b@),
            ),
        decreases all@.len() - i,
    {
        assert(header_at(b@, i as int) == Some(all@[i as int]));
        if all[i].kind == DYNAMIC {
            return Some(all[i]);
        }
        i += 1;
    }
    None
}

/// The tag of entry `i` of the dynamic section `d`, and its value.
pub closed spec fn tag_at(b: Seq<u8>, d: Header, i: int) -> Option<int> {
    u64_at(b, d.offset + 16 * i)
}

pub closed spec fn value_at(b: Seq<u8>, d: Header, i: int) -> Option<int> {
    u64_at(b, d.offset + 16 * i + 8)
}

/// Whether entry `i` ends the section.
pub closed spec fn is_end(b: Seq<u8>, d: Header) -> spec_fn(int) -> bool {
    |i: int| tag_at(b, d, i) == Some(0int)
}

/// How many entries the section has: those before the first with tag 0, or all that it has room
/// for.
pub closed spec fn entry_count(b: Seq<u8>, d: Header) -> int {
    match first_from(is_end(b, d), 0, d.size as int / 16) {
        Some(i) => i,
        None => d.size as int / 16,
    }
}

/// Each of the first `m` entries is there, with a tag that is known.
pub closed spec fn entries_known(b: Seq<u8>, d: Header, m: int) -> bool {
    forall|i: int|
        0 <= i < m ==> (#[trigger] tag_at(b, d, i) matches Some(tag) && is_known(tag)) && value_at(
            b,
            d,
            i,
        ) is Some
}

/// The number of entries, all of them known.
fn entries(b: &[u8], d: Header) -> (r: Result<u64, ElfRefusal>)
    ensures
        r matches Ok(m) ==> m == entry_count(b@, d) && entries_known(b@, d, m as int),
{
    let room = d.size / 16;
    let mut i = 0u64;
    while i < room
        invariant
            i <= room,
            room == d.size as int / 16,
            first_from(is_end(b@, d), 0, room as int) == first_from(
                is_end(b@, d),
                i as int,
                room as int,
            ),
            entries_known(b@, d, i as int),
        decreases room - i,
    {
        if d.offset > u64::MAX - 16 * i - 8 {
            return Err(ElfRefusal::Malformed);
        }
        let at = d.offset + 16 * i;
        let Some(tag) = read_u64(b, at) else {
            return Err(ElfRefusal::Malformed);
        };
        assert(tag_at(b@, d, i as int) == Some(tag as int));
        if tag == 0 {
            return Ok(i);
        }
        let Some(_value) = read_u64(b, at + 8) else {
            return Err(ElfRefusal::Malformed);
        };
        if !known(tag) {
            return Err(ElfRefusal::Tag(tag));
        }
        i += 1;
    }
    Ok(room)
}

/// The values of the entries with `tag` among the first `m`, in their order.
pub closed spec fn values_of(b: Seq<u8>, d: Header, tag: int, m: nat) -> Seq<int>
    decreases m,
{
    if m == 0 {
        Seq::empty()
    } else {
        let before = values_of(b, d, tag, (m - 1) as nat);
        if tag_at(b, d, m - 1) == Some(tag) {
            before.push(value_at(b, d, m - 1)->0)
        } else {
            before
        }
    }
}

fn values(b: &[u8], d: Header, tag: u64, m: u64) -> (r: Option<Vec<u64>>)
    ensures
        r matches Some(all) ==> numbers(all@) == values_of(b@, d, tag as int, m as nat),
{
    let mut all: Vec<u64> = Vec::new();
    let mut i = 0u64;
    assert(numbers(all@) =~= Seq::<int>::empty());
    while i < m
        invariant
            i <= m,
            numbers(all@) == values_of(b@, d, tag as int, i as nat),
        decreases m - i,
    {
        let step = i.checked_mul(16)?;
        let at = d.offset.checked_add(step)?;
        if at > u64::MAX - 8 {
            return None;
        }
        let own = read_u64(b, at)?;
        let value = read_u64(b, at + 8)?;
        assert(tag_at(b@, d, i as int) == Some(own as int));
        assert(value_at(b@, d, i as int) == Some(value as int));
        if own == tag {
            let ghost before = all@;
            all.push(value);
            assert(numbers(all@) =~= numbers(before).push(value as int));
        }
        i += 1;
    }
    Some(all)
}

/// Whether program header `i` is loaded and holds the address `a`.
pub closed spec fn holds(b: Seq<u8>, a: int) -> spec_fn(int) -> bool {
    |i: int|
        header_at(b, i) matches Some(h) && h.kind == LOAD && h.address <= a < h.address + h.size
}

/// Where the address `a` lies in the file: by the first loaded header that holds it.
pub closed spec fn address_in_file(b: Seq<u8>, a: int) -> Option<int> {
    match first_from(holds(b, a), 0, header_count(b)) {
        Some(i) => match header_at(b, i) {
            Some(h) => Some(a - h.address + h.offset),
            None => None,
        },
        None => None,
    }
}

fn place(b: &[u8], all: &[Header], a: u64) -> (r: Option<u64>)
    requires
        all@.len() == header_count(b@),
        forall|i: int| 0 <= i < all@.len() ==> #[trigger] header_at(b@, i) == Some(all@[i]),
    ensures
        r matches Some(at) ==> address_in_file(b@, a as int) == Some(at as int),
{
    let mut i = 0;
    while i < all.len()
        invariant
            i <= all@.len(),
            all@.len() == header_count(b@),
            forall|j: int| 0 <= j < all@.len() ==> #[trigger] header_at(b@, j) == Some(all@[j]),
            first_from(holds(b@, a as int), 0, header_count(b@)) == first_from(
                holds(b@, a as int),
                i as int,
                header_count(b@),
            ),
        decreases all@.len() - i,
    {
        let h = all[i];
        assert(header_at(b@, i as int) == Some(h));
        if h.kind == LOAD && h.address <= a && a - h.address < h.size {
            return (a - h.address).checked_add(h.offset);
        }
        i += 1;
    }
    None
}

/// Whether byte `i` is a 0.
pub closed spec fn is_zero(b: Seq<u8>) -> spec_fn(int) -> bool {
    |i: int| b[i] == 0
}

/// The end of a table of `size` bytes at `place`, no later than the file's.
pub closed spec fn table_end(b: Seq<u8>, place: int, size: int) -> int {
    if place + size <= b.len() {
        place + size
    } else {
        b.len() as int
    }
}

/// **The name at `o` of the table of `size` bytes at `place`**: what stands before the first 0,
/// which lies in the table.
pub closed spec fn name_at(b: Seq<u8>, place: int, size: int, o: int) -> Option<Seq<u8>> {
    let (from, to) = (place + o, table_end(b, place, size));
    if 0 <= place && 0 <= o < size && from <= to {
        match first_from(is_zero(b), from, to) {
            Some(end) => Some(b.subrange(from, end)),
            None => None,
        }
    } else {
        None
    }
}

fn name(b: &[u8], place: u64, size: u64, o: u64) -> (r: Option<RawText>)
    ensures
        r matches Some(w) ==> name_at(b@, place as int, size as int, o as int) == Some(w.0@),
{
    if o >= size {
        return None;
    }
    let n = b.len() as u64;
    if place > n || o > n - place {
        return None;
    }
    let to = if size <= n - place {
        place + size
    } else {
        n
    };
    let from = place + o;
    let mut i = from;
    while i < to
        invariant
            from <= i <= to,
            from == place + o,
            o < size,
            to == table_end(b@, place as int, size as int),
            to <= b@.len(),
            first_from(is_zero(b@), from as int, to as int) == first_from(
                is_zero(b@),
                i as int,
                to as int,
            ),
        decreases to - i,
    {
        if b[i as usize] == 0 {
            let w = slice_to_vec(slice_subrange(b, from as usize, i as usize));
            return Some(RawText(w));
        }
        i += 1;
    }
    None
}

/// Whether `s` has the bytes `p` from `at` on.
pub closed spec fn begins(s: Seq<u8>, at: int, p: Seq<u8>) -> bool {
    at + p.len() <= s.len() && forall|j: int| 0 <= j < p.len() ==> s[at + j] == #[trigger] p[j]
}

/// `$ORIGIN` and `${ORIGIN}`: the folder of the file itself.
pub closed spec fn origin() -> Seq<u8> {
    seq![0x24u8, 0x4f, 0x52, 0x49, 0x47, 0x49, 0x4e]
}

pub closed spec fn origin_in_braces() -> Seq<u8> {
    seq![0x24u8, 0x7b, 0x4f, 0x52, 0x49, 0x47, 0x49, 0x4e, 0x7d]
}

/// **A search path that stays with the file**: each of its parts, which stand between colons,
/// begins at the file's own folder.
pub closed spec fn stays_with_the_file(s: Seq<u8>) -> bool {
    forall|i: int|
        0 <= i <= s.len() && (i == 0 || s[i - 1] == 0x3a) ==> #[trigger] begins(s, i, origin())
            || begins(s, i, origin_in_braces())
}

fn begins_with(s: &[u8], at: usize, p: &[u8]) -> (r: bool)
    requires
        at <= s@.len(),
    ensures
        r == begins(s@, at as int, p@),
{
    if s.len() - at < p.len() {
        return false;
    }
    let mut j = 0;
    while j < p.len()
        invariant
            j <= p@.len(),
            at + p@.len() <= s@.len(),
            s@.len() <= usize::MAX,
            forall|k: int| 0 <= k < j ==> s@[at + k] == #[trigger] p@[k],
        decreases p@.len() - j,
    {
        if s[at + j] != p[j] {
            assert(s@[at + j] != p@[j as int]);
            return false;
        }
        j += 1;
    }
    true
}

fn stays(s: &[u8]) -> (r: bool)
    ensures
        r == stays_with_the_file(s@),
{
    let plain: [u8; 7] = [0x24, 0x4f, 0x52, 0x49, 0x47, 0x49, 0x4e];
    let braces: [u8; 9] = [0x24, 0x7b, 0x4f, 0x52, 0x49, 0x47, 0x49, 0x4e, 0x7d];
    assert(plain@ =~= origin());
    assert(braces@ =~= origin_in_braces());
    let mut i = 0;
    loop
        invariant
            i <= s@.len(),
            plain@ == origin(),
            braces@ == origin_in_braces(),
            forall|k: int|
                0 <= k < i && (k == 0 || s@[k - 1] == 0x3a) ==> #[trigger] begins(s@, k, origin())
                    || begins(s@, k, origin_in_braces()),
        decreases s@.len() - i,
    {
        if i == 0 || s[i - 1] == 0x3a {
            let here = begins_with(s, i, &plain) || begins_with(s, i, &braces);
            if !here {
                assert(!begins(s@, i as int, origin()));
                return false;
            }
        }
        if i == s.len() {
            return true;
        }
        i += 1;
    }
}

/// **The names of a shared object**: its own, and those of the libraries that it needs, in the
/// section's order.
#[derive(Debug)]
pub struct DynamicNames {
    /// Its own name, if it has one.
    pub soname: Option<RawText>,
    /// The names of the libraries that it needs.
    pub needed: Vec<RawText>,
}

/// Each of the search paths at `at` is a name that stays with the file.
pub closed spec fn paths_stay(b: Seq<u8>, place: int, size: int, at: Seq<int>) -> bool {
    forall|i: int|
        0 <= i < at.len() ==> (#[trigger] name_at(b, place, size, at[i]) matches Some(s)
            && stays_with_the_file(s))
}

/// **What the file says**: `v` are the names that its dynamic section gives, every entry of the
/// section is known, and no search path leaves the file's own folder. Of two names of its own the
/// last one counts, as for the loader.
pub closed spec fn says_names(b: Seq<u8>, v: DynamicNames) -> bool {
    &&& is_object(b) && headers_there(b)
    &&& dynamic_of(b) matches Some(d) && {
        let m = entry_count(b, d);
        let of = |tag: u64| values_of(b, d, tag as int, m as nat);
        let size = of(NAME_TABLE_SIZE).last();
        &&& entries_known(b, d, m)
        &&& of(NAME_TABLE).len() > 0 && of(NAME_TABLE_SIZE).len() > 0
        &&& address_in_file(b, of(NAME_TABLE).last()) matches Some(place) && {
            &&& paths_stay(b, place, size, of(RPATH)) && paths_stay(b, place, size, of(RUNPATH))
            &&& of(OWN_NAME).len() == 0 ==> v.soname is None
            &&& of(OWN_NAME).len() > 0 ==> (v.soname matches Some(own) && name_at(
                b,
                place,
                size,
                of(OWN_NAME).last(),
            ) == Some(own.0@))
            &&& v.needed@.len() == of(NEEDED).len()
            &&& forall|i: int|
                0 <= i < v.needed@.len() ==> #[trigger] name_at(b, place, size, of(NEEDED)[i])
                    == Some(v.needed@[i].0@)
        }
    }
}

fn paths(b: &[u8], place: u64, size: u64, at: &[u64]) -> (r: Result<(), ElfRefusal>)
    ensures
        r is Ok ==> paths_stay(b@, place as int, size as int, numbers(at@)),
{
    let mut i = 0;
    while i < at.len()
        invariant
            i <= at@.len(),
            forall|j: int|
                0 <= j < i ==> (#[trigger] name_at(
                    b@,
                    place as int,
                    size as int,
                    numbers(at@)[j],
                ) matches Some(s) && stays_with_the_file(s)),
        decreases at@.len() - i,
    {
        let Some(path) = name(b, place, size, at[i]) else {
            return Err(ElfRefusal::Name);
        };
        if !stays(path.0.as_slice()) {
            return Err(ElfRefusal::RunPath);
        }
        assert(numbers(at@)[i as int] == at@[i as int]);
        i += 1;
    }
    Ok(())
}

/// **The names in a shared object's dynamic section**, or why it is refused.
pub fn dynamic_names(file: &[u8]) -> (r: Result<DynamicNames, ElfRefusal>)
    ensures
        r matches Ok(v) ==> says_names(file@, v),
{
    if !object(file) {
        return Err(ElfRefusal::NotAnObject);
    }
    let Some(all) = headers(file) else {
        return Err(ElfRefusal::Malformed);
    };
    let Some(d) = dynamic(file, all.as_slice()) else {
        return Err(ElfRefusal::NoDynamicSection);
    };
    let m = entries(file, d)?;
    let (Some(tables), Some(sizes), Some(needs), Some(own), Some(rpath), Some(runpath)) = (
        values(file, d, NAME_TABLE, m),
        values(file, d, NAME_TABLE_SIZE, m),
        values(file, d, NEEDED, m),
        values(file, d, OWN_NAME, m),
        values(file, d, RPATH, m),
        values(file, d, RUNPATH, m),
    ) else {
        return Err(ElfRefusal::Malformed);
    };
    if tables.is_empty() || sizes.is_empty() {
        return Err(ElfRefusal::NoNameTable);
    }
    let size = sizes[sizes.len() - 1];
    let Some(at) = place(file, all.as_slice(), tables[tables.len() - 1]) else {
        return Err(ElfRefusal::NoNameTable);
    };
    paths(file, at, size, rpath.as_slice())?;
    paths(file, at, size, runpath.as_slice())?;
    let soname = if own.is_empty() {
        None
    } else {
        match name(file, at, size, own[own.len() - 1]) {
            Some(w) => Some(w),
            None => return Err(ElfRefusal::Name),
        }
    };
    let mut needed: Vec<RawText> = Vec::new();
    let mut i = 0;
    while i < needs.len()
        invariant
            i <= needs@.len(),
            needed@.len() == i,
            forall|j: int|
                0 <= j < i ==> #[trigger] name_at(file@, at as int, size as int, numbers(needs@)[j])
                    == Some(needed@[j].0@),
        decreases needs@.len() - i,
    {
        let Some(w) = name(file, at, size, needs[i]) else {
            return Err(ElfRefusal::Name);
        };
        assert(numbers(needs@)[i as int] == needs@[i as int]);
        needed.push(w);
        i += 1;
    }
    Ok(DynamicNames { soname, needed })
}

/// Whether the file `lib` has the name `n`.
pub closed spec fn goes_by(lib: DynamicNames, n: Seq<u8>) -> bool {
    lib.soname matches Some(own) && own.0@ == n
}

/// Whether `n` is one of `words`.
pub closed spec fn has_text(words: Seq<RawText>, n: Seq<u8>) -> bool {
    exists|j: int| 0 <= j < words.len() && (#[trigger] words[j]).0@ == n
}

/// Whether the file at place `p` of the order `o` finds the name `n`: a file before it has the
/// name, or none of all has it and it is one of `outside`.
pub closed spec fn is_met(
    libs: Seq<DynamicNames>,
    outside: Seq<RawText>,
    o: Seq<usize>,
    p: int,
    n: Seq<u8>,
) -> bool {
    ||| exists|q: int| 0 <= q < p && goes_by(#[trigger] libs[o[q] as int], n)
    ||| has_text(outside, n) && forall|i: int|
        0 <= i < libs.len() ==> !goes_by(#[trigger] libs[i], n)
}

/// Each file of the order `o` finds each name that it needs.
pub closed spec fn all_met(libs: Seq<DynamicNames>, outside: Seq<RawText>, o: Seq<usize>) -> bool {
    forall|p: int, k: int|
        0 <= p < o.len() && 0 <= k < libs[o[p] as int].needed@.len() ==> is_met(
            libs,
            outside,
            o,
            p,
            (#[trigger] libs[o[p] as int].needed@[k]).0@,
        )
}

/// The files before the first `n` have names, all different.
pub closed spec fn names_differ(libs: Seq<DynamicNames>, n: int) -> bool {
    &&& forall|i: int| 0 <= i < n ==> (#[trigger] libs[i]).soname is Some
    &&& forall|i: int, j: int|
        0 <= i < j < n ==> !goes_by(#[trigger] libs[i], ((#[trigger] libs[j]).soname->0).0@)
}

/// **`o` is an order in which the files can be loaded**: it has each file once, the files have
/// different names, and each finds all that it needs among those before it or `outside`.
pub closed spec fn in_order(libs: Seq<DynamicNames>, outside: Seq<RawText>, o: Seq<usize>) -> bool {
    &&& o.len() == libs.len() && o.no_duplicates()
    &&& forall|p: int| 0 <= p < o.len() ==> #[trigger] o[p] < libs.len()
    &&& names_differ(libs, libs.len() as int)
    &&& all_met(libs, outside, o)
}

/// The first file with the name `n`.
fn with_name(libs: &[DynamicNames], n: &RawText) -> (r: Option<usize>)
    ensures
        match r {
            Some(i) => i < libs@.len() && goes_by(libs@[i as int], n.0@) && forall|j: int|
                0 <= j < i ==> !goes_by(#[trigger] libs@[j], n.0@),
            None => forall|j: int| 0 <= j < libs@.len() ==> !goes_by(#[trigger] libs@[j], n.0@),
        },
{
    let mut i = 0;
    while i < libs.len()
        invariant
            i <= libs@.len(),
            forall|j: int| 0 <= j < i ==> !goes_by(#[trigger] libs@[j], n.0@),
        decreases libs@.len() - i,
    {
        if let Some(own) = &libs[i].soname {
            if own.same(n) {
                return Some(i);
            }
        }
        i += 1;
    }
    None
}

fn is_listed(words: &[RawText], n: &RawText) -> (r: bool)
    ensures
        r ==> has_text(words@, n.0@),
{
    let mut i = 0;
    while i < words.len()
        invariant
            i <= words@.len(),
        decreases words@.len() - i,
    {
        if words[i].same(n) {
            assert(words@[i as int].0@ == n.0@);
            return true;
        }
        i += 1;
    }
    false
}

/// `placed` says of each file whether the order `o` has it.
spec fn is_placed(o: Seq<usize>, placed: Seq<bool>) -> bool {
    &&& forall|p: int| 0 <= p < o.len() ==> #[trigger] o[p] < placed.len() && placed[o[p] as int]
    &&& forall|i: int| 0 <= i < placed.len() && #[trigger] placed[i] ==> o.contains(i as usize)
}

/// Where the order `o` has the file `i`.
proof fn lemma_place_in(o: Seq<usize>, i: usize) -> (p: int)
    requires
        o.contains(i),
    ensures
        0 <= p < o.len(),
        o[p] == i,
{
    choose|p: int| 0 <= p < o.len() && o[p] == i
}

/// Whether file `i` finds all that it needs behind the order `o`.
fn is_ready(
    libs: &[DynamicNames],
    outside: &[RawText],
    o: Ghost<Seq<usize>>,
    placed: &[bool],
    i: usize,
) -> (r: bool)
    requires
        i < libs@.len(),
        libs@.len() <= usize::MAX,
        placed@.len() == libs@.len(),
        is_placed(o@, placed@),
    ensures
        r ==> forall|k: int|
            0 <= k < libs@[i as int].needed@.len() ==> is_met(
                libs@,
                outside@,
                o@,
                o@.len() as int,
                (#[trigger] libs@[i as int].needed@[k]).0@,
            ),
{
    let mut k = 0;
    while k < libs[i].needed.len()
        invariant
            i < libs@.len(),
            k <= libs@[i as int].needed@.len(),
            placed@.len() == libs@.len(),
            is_placed(o@, placed@),
            forall|j: int|
                0 <= j < k ==> is_met(
                    libs@,
                    outside@,
                    o@,
                    o@.len() as int,
                    (#[trigger] libs@[i as int].needed@[j]).0@,
                ),
        decreases libs@[i as int].needed@.len() - k,
    {
        let n = &libs[i].needed[k];
        match with_name(libs, n) {
            Some(j) => {
                if !placed[j] {
                    return false;
                }
                proof {
                    assert(placed@[j as int]);
                    let q = lemma_place_in(o@, j);
                    assert(goes_by(libs@[o@[q] as int], n.0@));
                }
            },
            None => {
                if !is_listed(outside, n) {
                    return false;
                }
            },
        }
        k += 1;
    }
    true
}

/// A name that is found stays found where the order goes on.
proof fn lemma_met_stays(
    libs: Seq<DynamicNames>,
    outside: Seq<RawText>,
    o: Seq<usize>,
    more: usize,
    p: int,
    n: Seq<u8>,
)
    requires
        0 <= p <= o.len(),
        is_met(libs, outside, o, p, n),
    ensures
        is_met(libs, outside, o.push(more), p, n),
{
    if exists|q: int| 0 <= q < p && goes_by(#[trigger] libs[o[q] as int], n) {
        let q = choose|q: int| 0 <= q < p && goes_by(#[trigger] libs[o[q] as int], n);
        assert(goes_by(libs[o.push(more)[q] as int], n));
    }
}

/// The file `i`, which is not in the order `o` and finds all that it needs behind it, can be the
/// next.
proof fn lemma_one_more(
    libs: Seq<DynamicNames>,
    outside: Seq<RawText>,
    o: Seq<usize>,
    placed: Seq<bool>,
    i: usize,
)
    requires
        libs.len() == placed.len() <= usize::MAX,
        i < placed.len(),
        !placed[i as int],
        is_placed(o, placed),
        o.no_duplicates(),
        all_met(libs, outside, o),
        forall|k: int|
            0 <= k < libs[i as int].needed@.len() ==> is_met(
                libs,
                outside,
                o,
                o.len() as int,
                (#[trigger] libs[i as int].needed@[k]).0@,
            ),
    ensures
        is_placed(o.push(i), placed.update(i as int, true)),
        o.push(i).no_duplicates(),
        all_met(libs, outside, o.push(i)),
{
    let next = o.push(i);
    let now = placed.update(i as int, true);
    assert(next[o.len() as int] == i);
    assert forall|j: int| 0 <= j < now.len() && #[trigger] now[j] implies next.contains(
        j as usize,
    ) by {
        if j != i {
            assert(placed[j]);
            let p = lemma_place_in(o, j as usize);
            assert(next[p] == j as usize);
        }
    }
    assert forall|p: int, k: int|
        0 <= p < next.len() && 0 <= k < libs[next[p] as int].needed@.len() implies is_met(
        libs,
        outside,
        next,
        p,
        (#[trigger] libs[next[p] as int].needed@[k]).0@,
    ) by {
        let n = libs[next[p] as int].needed@[k].0@;
        if p < o.len() {
            assert(next[p] == o[p]);
            assert(is_met(libs, outside, o, p, libs[o[p] as int].needed@[k].0@));
        }
        lemma_met_stays(libs, outside, o, i, p, n);
    }
}

/// Why no file can be taken next: one needs a name that nobody has, or they need each other.
fn why_none(libs: &[DynamicNames], outside: &[RawText]) -> ElfRefusal {
    let mut i = 0;
    while i < libs.len()
        decreases libs@.len() - i,
    {
        let mut k = 0;
        while k < libs[i].needed.len()
            invariant
                i < libs@.len(),
            decreases libs@[i as int].needed@.len() - k,
        {
            let n = &libs[i].needed[k];
            if with_name(libs, n).is_none() && !is_listed(outside, n) {
                return ElfRefusal::Unmet(i, k);
            }
            k += 1;
        }
        i += 1;
    }
    ElfRefusal::Circle
}

/// Refuses files without a name of their own, and two with one name.
fn check_names(libs: &[DynamicNames]) -> (r: Result<(), ElfRefusal>)
    ensures
        r is Ok ==> names_differ(libs@, libs@.len() as int),
{
    let mut i = 0;
    while i < libs.len()
        invariant
            i <= libs@.len(),
            names_differ(libs@, i as int),
        decreases libs@.len() - i,
    {
        let Some(own) = &libs[i].soname else {
            return Err(ElfRefusal::Unnamed(i));
        };
        if let Some(first) = with_name(libs, own) {
            if first < i {
                return Err(ElfRefusal::SameName(first, i));
            }
        }
        i += 1;
    }
    Ok(())
}

/// **An order in which the files `libs` can be loaded**, each behind all that it needs; `outside`
/// are the names that the system has. Of files that could go next the first of the list goes. Or
/// why there is none.
pub fn load_order(libs: &[DynamicNames], outside: &[RawText]) -> (r: Result<Vec<usize>, ElfRefusal>)
    ensures
        r matches Ok(o) ==> in_order(libs@, outside@, o@),
{
    check_names(libs)?;
    let n = libs.len();
    let mut placed: Vec<bool> = Vec::new();
    while placed.len() < n
        invariant
            placed@.len() <= n,
            forall|i: int| 0 <= i < placed@.len() ==> !#[trigger] placed@[i],
        decreases n - placed@.len(),
    {
        placed.push(false);
    }
    let mut o: Vec<usize> = Vec::new();
    while o.len() < n
        invariant
            n == libs@.len(),
            o@.len() <= n,
            placed@.len() == n,
            is_placed(o@, placed@),
            o@.no_duplicates(),
            all_met(libs@, outside@, o@),
        decreases n - o@.len(),
    {
        let mut i = 0;
        while i < n && (placed[i] || !is_ready(libs, outside, Ghost(o@), placed.as_slice(), i))
            invariant
                n == libs@.len(),
                i <= n,
                placed@.len() == n,
                is_placed(o@, placed@),
            decreases n - i,
        {
            i += 1;
        }
        if i == n {
            return Err(why_none(libs, outside));
        }
        // Asked once more, for a loop's condition tells the proof nothing of its last answer.

        if !is_ready(libs, outside, Ghost(o@), placed.as_slice(), i) {
            return Err(ElfRefusal::Circle);
        }
        proof {
            lemma_one_more(libs@, outside@, o@, placed@, i);
        }
        o.push(i);
        placed.set(i, true);
    }
    Ok(o)
}

} // verus!
