//! **The reader of the field table of a struct passed by value**, in verified code. The table
//! stands beside a kernel's manifest (`structs/<entry>.fields`). Most tables are generated when the
//! kernel is built, from the struct layout of the vendor's compiler or from the kernel's PTX; a few
//! are written by hand, as their own header comment says. A table has a line for each run of the
//! struct's bytes, in their order, with its words separated by single spaces.
//!
//! ```text
//! field <param> <first byte> ptr <path> <multiple> <index64|range32>
//! field <param> <first byte> owned <path> <table|buffer|multicast|flags>
//! field <param> <first byte> <i64|u64|f64|i32|u32|f32|bool|tmap|tmap_unread> <path>
//! pad <param> <first byte> <bytes>
//! # a comment
//! ```
//!
//! A pointer's line ends in two more words. The first is a number that the address must be a
//! multiple of; it divides 256, and 1 requires nothing. The second says how the kernel computes
//! offsets from the pointer: in 64 bits (`index64`), or in 32 (`range32`), so that it reaches at
//! most 2 GiB. A pointer line that lacks either word is refused; it is never taken for a 64-bit
//! one. The run records both ([`Holds`]), and the launch digest covers the runs.
//!
//! An `owned` field is an address that the backend supplies, not the plan; its last word names the
//! address's role. A `bool` is a flag, one byte that is 0 or 1. A line of any other form is
//! refused, for example a field of kind `unread`, whose line does not give its size, or a number of
//! 1 or 2 bytes, which no committed table has.
#![allow(
    missing_docs,
    reason = "Verus generates undocumented accessors for variants that carry data"
)]
use crate::layout::{ByteRun, Holds, OwnedRole};
use crate::lt::lines::fields;
#[cfg(verus_keep_ghost)]
use crate::lt::lines::spec_fields;
use crate::layout::words::{is_word, Word};
#[cfg(verus_keep_ghost)]
use crate::layout::words::word_is;
use coral_kernel_manifest::{eq_bytes, number};
#[cfg(verus_keep_ghost)]
use coral_kernel_manifest::{spec_number, tok_eq};
use vstd::prelude::*;

verus! {

/// What one accepted line says about the parameter asked for.
#[derive(Clone, Copy)]
enum LineSays {
    /// Nothing: an empty line, a comment, or another parameter's run.
    Else,
    /// A run of its bytes.
    Run(ByteRun),
}

/// The length and the content of a field whose kind is the word at `f`, other than `ptr` and
/// `owned`; `None` for a word that is no such kind.
spec fn kind_says(b: Seq<u8>, f: (int, int)) -> Option<(u32, Holds)> {
    if word_is(b, f, Word::I64) || word_is(b, f, Word::U64) || word_is(b, f, Word::F64) {
        Some((8, Holds::Number))
    } else if word_is(b, f, Word::I32) || word_is(b, f, Word::U32) || word_is(b, f, Word::F32) {
        Some((4, Holds::Number))
    } else if word_is(b, f, Word::Bool) {
        Some((1, Holds::Flag))
    } else if word_is(b, f, Word::Tmap) {
        Some((128, Holds::Map))
    } else if word_is(b, f, Word::TmapUnread) {
        Some((128, Holds::Unread))
    } else {
        None
    }
}

/// The role that the last word of an `owned` field names.
spec fn role_says(b: Seq<u8>, f: (int, int)) -> Option<OwnedRole> {
    if word_is(b, f, Word::Table) {
        Some(OwnedRole::Table)
    } else if word_is(b, f, Word::Buffer) {
        Some(OwnedRole::Buffer)
    } else if word_is(b, f, Word::Multicast) {
        Some(OwnedRole::Multicast)
    } else if word_is(b, f, Word::Flags) {
        Some(OwnedRole::Flags)
    } else {
        None
    }
}

/// The length and the content of a field, from its line's words. After its path, a pointer has two
/// words: the number that it is a multiple of, and how it is indexed. An address that the backend
/// supplies has one: its role. Any other kind has none, and the kind alone decides.
spec fn field_says(b: Seq<u8>, f: Seq<(int, int)>) -> Option<(u32, Holds)> {
    if word_is(b, f[3], Word::Ptr) {
        if f.len() != 7 {
            None
        } else {
            match spec_number(b, f[5].0, f[5].1, 256) {
                Some(n) => if n == 0 || 256u64 % n != 0 {
                    None
                } else if word_is(b, f[6], Word::Index64) {
                    Some((8, Holds::Pointer { near: false, multiple: n }))
                } else if word_is(b, f[6], Word::Range32) {
                    Some((8, Holds::Pointer { near: true, multiple: n }))
                } else {
                    None
                },
                None => None,
            }
        }
    } else if word_is(b, f[3], Word::Owned) {
        if f.len() != 6 {
            None
        } else {
            match role_says(b, f[5]) {
                Some(role) => Some((8, Holds::Owned { role })),
                None => None,
            }
        }
    } else if f.len() == 5 {
        kind_says(b, f[3])
    } else {
        None
    }
}

/// What a line with the words `f` says of parameter `name`; `None` for a malformed line, which
/// includes one whose parameter name or path is empty.
spec fn words_say(b: Seq<u8>, f: Seq<(int, int)>, name: Seq<u8>) -> Option<LineSays> {
    let run = if f.len() == 4 && f[1].0 < f[1].1 && word_is(b, f[0], Word::Pad) {
        match (
            spec_number(b, f[2].0, f[2].1, u32::MAX as u64),
            spec_number(b, f[3].0, f[3].1, u32::MAX as u64),
        ) {
            (Some(at), Some(bytes)) => Some(
                ByteRun { at: at as u32, bytes: bytes as u32, run: Holds::Pad },
            ),
            _ => None,
        }
    } else if f.len() >= 5 && f[1].0 < f[1].1 && f[4].0 < f[4].1 && word_is(b, f[0], Word::Field) {
        match (spec_number(b, f[2].0, f[2].1, u32::MAX as u64), field_says(b, f)) {
            (Some(at), Some((bytes, run))) => Some(ByteRun { at: at as u32, bytes, run }),
            _ => None,
        }
    } else {
        None
    };
    match run {
        Some(x) => if tok_eq(b, f[1].0, f[1].1, name) {
            Some(LineSays::Run(x))
        } else {
            Some(LineSays::Else)
        },
        None => None,
    }
}

/// What line `b[s..e]` says of parameter `name`.
spec fn line_says(b: Seq<u8>, s: int, e: int, name: Seq<u8>) -> Option<LineSays> {
    if s >= e || b[s] == 35 {
        Some(LineSays::Else)
    } else {
        words_say(b, spec_fields(b, s, e), name)
    }
}

/// The end of the line that contains byte `i`: the next line break, or the end of the table.
pub(crate) closed spec fn line_end(b: Seq<u8>, i: int) -> int
    decreases b.len() - i,
{
    if i >= b.len() || b[i] == 10 {
        i
    } else {
        line_end(b, i + 1)
    }
}

/// `a` followed by `rest`; `None` if `rest` is.
spec fn then(a: Seq<ByteRun>, rest: Option<Seq<ByteRun>>) -> Option<Seq<ByteRun>> {
    match rest {
        Some(r) => Some(a + r),
        None => None,
    }
}

/// The runs of parameter `name` in the lines from byte `i` on, in their order; `None` when a line
/// is malformed.
spec fn rows_from(b: Seq<u8>, i: int, name: Seq<u8>) -> Option<Seq<ByteRun>>
    decreases b.len() + 1 - i,
{
    if i >= b.len() || !(i <= line_end(b, i) <= b.len()) {
        Some(Seq::empty())
    } else {
        let e = line_end(b, i);
        match line_says(b, i, e, name) {
            Some(LineSays::Else) => rows_from(b, e + 1, name),
            Some(LineSays::Run(x)) => then(seq![x], rows_from(b, e + 1, name)),
            None => None,
        }
    }
}

/// **The runs that table `b` gives parameter `name`**, in the order of the lines; `None` when any
/// line of the table is malformed.
pub closed spec fn table_says(b: Seq<u8>, name: Seq<u8>) -> Option<Seq<ByteRun>> {
    rows_from(b, 0, name)
}

/// Executable form of `kind_says`.
fn kind_of(b: &[u8], f: (usize, usize)) -> (r: Option<(u32, Holds)>)
    requires
        f.0 <= f.1 <= b@.len(),
    ensures
        r == kind_says(b@, (f.0 as int, f.1 as int)),
{
    if is_word(b, f, Word::I64) || is_word(b, f, Word::U64) || is_word(b, f, Word::F64) {
        Some((8, Holds::Number))
    } else if is_word(b, f, Word::I32) || is_word(b, f, Word::U32) || is_word(b, f, Word::F32) {
        Some((4, Holds::Number))
    } else if is_word(b, f, Word::Bool) {
        Some((1, Holds::Flag))
    } else if is_word(b, f, Word::Tmap) {
        Some((128, Holds::Map))
    } else if is_word(b, f, Word::TmapUnread) {
        Some((128, Holds::Unread))
    } else {
        None
    }
}

/// The positions `f` of words, as `int`s.
spec fn places(f: Seq<(usize, usize)>) -> Seq<(int, int)> {
    f.map_values(|x: (usize, usize)| (x.0 as int, x.1 as int))
}

/// Executable form of `role_says`.
fn role_of(b: &[u8], f: (usize, usize)) -> (r: Option<OwnedRole>)
    requires
        f.0 <= f.1 <= b@.len(),
    ensures
        r == role_says(b@, (f.0 as int, f.1 as int)),
{
    if is_word(b, f, Word::Table) {
        Some(OwnedRole::Table)
    } else if is_word(b, f, Word::Buffer) {
        Some(OwnedRole::Buffer)
    } else if is_word(b, f, Word::Multicast) {
        Some(OwnedRole::Multicast)
    } else if is_word(b, f, Word::Flags) {
        Some(OwnedRole::Flags)
    } else {
        None
    }
}

/// Executable form of `field_says`.
fn field_of(b: &[u8], f: &[(usize, usize)]) -> (r: Option<(u32, Holds)>)
    requires
        f@.len() >= 5,
        forall|i: int| 0 <= i < f@.len() ==> (#[trigger] f@[i]).0 <= f@[i].1 <= b@.len(),
    ensures
        r == field_says(b@, places(f@)),
{
    if !is_word(b, f[3], Word::Ptr) {
        if is_word(b, f[3], Word::Owned) {
            if f.len() != 6 {
                return None;
            }
            let role = role_of(b, f[5])?;
            return Some((8, Holds::Owned { role }));
        }
        return if f.len() == 5 {
            kind_of(b, f[3])
        } else {
            None
        };
    }
    if f.len() != 7 {
        return None;
    }
    match number(b, f[5].0, f[5].1, 256) {
        Some(n) => if n == 0 || 256 % n != 0 {
            None
        } else if is_word(b, f[6], Word::Index64) {
            Some((8, Holds::Pointer { near: false, multiple: n }))
        } else if is_word(b, f[6], Word::Range32) {
            Some((8, Holds::Pointer { near: true, multiple: n }))
        } else {
            None
        },
        None => None,
    }
}

/// Executable form of `words_say`.
fn words_of(b: &[u8], f: &[(usize, usize)], name: &[u8]) -> (r: Option<LineSays>)
    requires
        forall|i: int| 0 <= i < f@.len() ==> (#[trigger] f@[i]).0 <= f@[i].1 <= b@.len(),
    ensures
        r == words_say(b@, places(f@), name@),
{
    let max = u32::MAX as u64;
    let x = if f.len() == 4 && f[1].0 < f[1].1 && is_word(b, f[0], Word::Pad) {
        match (number(b, f[2].0, f[2].1, max), number(b, f[3].0, f[3].1, max)) {
            (Some(at), Some(bytes)) => ByteRun {
                at: at as u32,
                bytes: bytes as u32,
                run: Holds::Pad,
            },
            _ => return None,
        }
    } else if f.len() >= 5 && f[1].0 < f[1].1 && f[4].0 < f[4].1 && is_word(b, f[0], Word::Field) {
        match (number(b, f[2].0, f[2].1, max), field_of(b, f)) {
            (Some(at), Some((bytes, run))) => ByteRun { at: at as u32, bytes, run },
            _ => return None,
        }
    } else {
        return None;
    };
    if eq_bytes(b, f[1].0, f[1].1, name) {
        Some(LineSays::Run(x))
    } else {
        Some(LineSays::Else)
    }
}

/// Executable form of `line_says`.
fn line_of(b: &[u8], s: usize, e: usize, name: &[u8]) -> (r: Option<LineSays>)
    requires
        s <= e <= b@.len(),
    ensures
        r == line_says(b@, s as int, e as int, name@),
{
    if s >= e || b[s] == 35 {
        return Some(LineSays::Else);
    }
    let f = fields(b, s, e);
    assert(places(f@) =~= spec_fields(b@, s as int, e as int));
    words_of(b, f.as_slice(), name)
}

/// Executable form of `line_end`.
pub(crate) fn end_of_line(b: &[u8], i: usize) -> (e: usize)
    requires
        i <= b@.len(),
    ensures
        i <= e <= b@.len() && e == line_end(b@, i as int),
{
    let mut e = i;
    while e < b.len() && b[e] != 10
        invariant
            i <= e <= b@.len(),
            line_end(b@, i as int) == line_end(b@, e as int),
        decreases b@.len() - e,
    {
        e += 1;
    }
    e
}

/// Before any line is read, the runs read so far are empty and the rest is the whole table.
proof fn lemma_no_line(b: Seq<u8>, name: Seq<u8>)
    ensures
        rows_from(b, 0, name) == then(Seq::empty(), rows_from(b, 0, name)),
{
    match rows_from(b, 0, name) {
        Some(r) => assert(Seq::<ByteRun>::empty() + r =~= r),
        None => {},
    }
}

/// Reading one more line, bytes `i` to `e`, which says `said`, after lines that gave `out`: a
/// malformed line refuses the table; any other adds at most its run, and the rest starts after its
/// line break.
proof fn lemma_line(
    b: Seq<u8>,
    i: int,
    e: int,
    name: Seq<u8>,
    out: Seq<ByteRun>,
    said: Option<LineSays>,
)
    requires
        0 <= i < b.len() && i <= e <= b.len() && e == line_end(b, i),
        said == line_says(b, i, e, name),
        table_says(b, name) == then(out, rows_from(b, i, name)),
    ensures
        said is None ==> table_says(b, name) is None,
        said matches Some(LineSays::Else) ==> table_says(b, name) == then(
            out,
            rows_from(b, e + 1, name),
        ),
        said matches Some(LineSays::Run(x)) ==> table_says(b, name) == then(
            out.push(x),
            rows_from(b, e + 1, name),
        ),
{
    if let Some(LineSays::Run(x)) = said {
        if let Some(r) = rows_from(b, e + 1, name) {
            assert(out + (seq![x] + r) =~= out.push(x) + r);
        }
    }
}

/// Once no line is left, the runs read so far are what the table says.
proof fn lemma_last_line(b: Seq<u8>, i: int, name: Seq<u8>, out: Seq<ByteRun>)
    requires
        i >= b.len(),
        table_says(b, name) == then(out, rows_from(b, i, name)),
    ensures
        table_says(b, name) == Some(out),
{
    assert(out + Seq::<ByteRun>::empty() =~= out);
}

/// **The runs of parameter `name` in table `b`**: exactly `table_says`.
pub fn table_of(b: &[u8], name: &[u8]) -> (r: Option<Vec<ByteRun>>)
    ensures
        r is Some <==> table_says(b@, name@) is Some,
        r matches Some(x) ==> table_says(b@, name@) == Some(x@),
{
    hide(rows_from);
    hide(line_says);
    hide(then);
    let mut out: Vec<ByteRun> = Vec::new();
    let mut i: usize = 0;
    proof {
        lemma_no_line(b@, name@);
        assert(out@ =~= Seq::<ByteRun>::empty());
        assert(table_says(b@, name@) == rows_from(b@, 0, name@));
    }
    while i < b.len()
        invariant
            i <= b@.len(),
            table_says(b@, name@) == then(out@, rows_from(b@, i as int, name@)),
        decreases b@.len() - i,
    {
        let e = end_of_line(b, i);
        let said = line_of(b, i, e, name);
        proof {
            lemma_line(b@, i as int, e as int, name@, out@, said);
        }
        match said {
            None => return None,
            Some(LineSays::Else) => {},
            Some(LineSays::Run(x)) => out.push(x),
        }
        if e == b.len() {
            proof {
                lemma_last_line(b@, e + 1, name@, out@);
            }
            return Some(out);
        }
        i = e + 1;
    }
    proof {
        lemma_last_line(b@, i as int, name@, out@);
    }
    Some(out)
}

} // verus!
#[cfg(test)]
mod tests;
