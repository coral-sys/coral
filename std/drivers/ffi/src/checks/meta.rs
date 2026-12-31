//! **The sizes of a kernel's parameters, read out of an AMD code object** ([`param_sizes`]). HIP
//! has no call that tells them, and every launch is held against them, as on CUDA against what its
//! driver says.
//!
//! The runtime loads either an ELF file or hipcc's bundle around one. The file has a note of AMD's,
//! in MessagePack, a form in which a value's first byte says how long it is. The note lists the
//! kernels, and of each its arguments with their sizes and places. Those that the runtime adds
//! itself, whose kind begins with `hidden_`, are no parameters.
//!
//! **What a value is, is said by where it ends** (`end_of`): so an entry of a list, or the value
//! under a word, has its place in the note, and a size is read there. That AMD's runtime places the
//! arguments as the note says is trusted. Where the note stands is found by [`super::code_object`].
#![allow(
    clippy::cast_possible_truncation,
    reason = "of a cast that does not fit Verus knows nothing, so no proof here would stand on one"
)]
use super::code_object::{elf_note, object_in, starts_with};
#[cfg(verus_keep_ghost)]
use super::code_object::{is_object_of, lemma_starts_inside, note_of, starts, BytePart};
#[cfg(verus_keep_ghost)]
use super::elf::{first_from, lemma_first_from};
use vstd::prelude::*;
use vstd::slice::{slice_subrange, slice_to_vec};

verus! {

/// Why the sizes are refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MetaRefusal {
    /// It is no ELF file of 64 bits with the lowest byte first, nor a bundle with one such file for
    /// AMD.
    NoObject,
    /// It has no note of AMD's, or something in the notes lies past the end.
    NoNote,
    /// The note is not in the form that AMD writes.
    Malformed,
    /// It lists no kernel of this name.
    NoKernel,
    /// Two arguments share bytes, one has none, or they are out of order.
    Overlap,
}

// ---------------------------------------------------------------- MessagePack
/// The number in `n` bytes from `at` on, the highest first.
#[verifier::opaque]
pub closed spec fn number_at(b: Seq<u8>, at: int, n: nat) -> Option<int>
    decreases n,
{
    if at < 0 || at + n > b.len() {
        None
    } else if n == 0 {
        Some(0)
    } else {
        match number_at(b, at, (n - 1) as nat) {
            Some(high) => Some(256 * high + b[at + n - 1]),
            None => None,
        }
    }
}

/// What a value is, as far as it counts here.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PackedForm {
    /// A whole number that is not below 0: its first byte, or the bytes behind it.
    Number,
    /// Text of so many bytes.
    Text,
    /// A list of so many values.
    List,
    /// A map of so many pairs, a word and a value.
    Map,
    /// Anything else, of so many bytes.
    Other,
}

/// The first bytes of a value: what it is, where the rest begins, and how many bytes, values or
/// pairs that has.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ValueHead {
    /// What the value is.
    pub kind: PackedForm,
    /// Where the rest begins.
    pub rest: usize,
    /// How many bytes, values or pairs the rest has.
    pub many: usize,
}

/// A head whose count stands in `n` bytes behind the first one.
pub closed spec fn counted(b: Seq<u8>, at: int, kind: PackedForm, n: nat) -> Option<
    (PackedForm, int, int),
> {
    match number_at(b, at + 1, n) {
        Some(many) => Some((kind, at + 1 + n, many)),
        None => None,
    }
}

/// What a value with the first byte `t` is, and in how many bytes it stands behind it, where the
/// first byte alone says so.
#[verifier::opaque]
pub closed spec fn plain_bytes(t: u8) -> Option<(PackedForm, nat)> {
    if t == 0xca {
        Some((PackedForm::Other, 4))
    } else if t == 0xcb {
        Some((PackedForm::Other, 8))
    } else if t == 0xcc || t == 0xd0 {
        Some((PackedForm::Number, 1))
    } else if t == 0xcd || t == 0xd1 {
        Some((PackedForm::Number, 2))
    } else if t == 0xce || t == 0xd2 {
        Some((PackedForm::Number, 4))
    } else if t == 0xcf || t == 0xd3 {
        Some((PackedForm::Number, 8))
    } else {
        None
    }
}

/// What a value with the first byte `t` is, and in how many bytes behind it its count stands.
#[verifier::opaque]
pub closed spec fn count_bytes(t: u8) -> Option<(PackedForm, nat)> {
    if t == 0xc4 {
        Some((PackedForm::Other, 1))
    } else if t == 0xc5 {
        Some((PackedForm::Other, 2))
    } else if t == 0xc6 {
        Some((PackedForm::Other, 4))
    } else if t == 0xd9 {
        Some((PackedForm::Text, 1))
    } else if t == 0xda {
        Some((PackedForm::Text, 2))
    } else if t == 0xdb {
        Some((PackedForm::Text, 4))
    } else if t == 0xdc {
        Some((PackedForm::List, 2))
    } else if t == 0xdd {
        Some((PackedForm::List, 4))
    } else if t == 0xde {
        Some((PackedForm::Map, 2))
    } else if t == 0xdf {
        Some((PackedForm::Map, 4))
    } else {
        None
    }
}

/// The head of the value at `at`; none for a form that AMD's notes do not have.
#[verifier::opaque]
pub closed spec fn head_at(b: Seq<u8>, at: int) -> Option<(PackedForm, int, int)> {
    if at < 0 || at >= b.len() {
        None
    } else {
        let t = b[at];
        if t <= 0x7f {
            Some((PackedForm::Number, at + 1, 0))
        } else if t <= 0x8f {
            Some((PackedForm::Map, at + 1, t - 0x80))
        } else if t <= 0x9f {
            Some((PackedForm::List, at + 1, t - 0x90))
        } else if t <= 0xbf {
            Some((PackedForm::Text, at + 1, t - 0xa0))
        } else if t == 0xc0 || t == 0xc2 || t == 0xc3 || t >= 0xe0 {
            Some((PackedForm::Other, at + 1, 0))
        } else {
            match (plain_bytes(t), count_bytes(t)) {
                (Some((kind, n)), _) => Some((kind, at + 1, n as int)),
                (None, Some((kind, n))) => counted(b, at, kind, n),
                (None, None) => None,
            }
        }
    }
}

/// How deep values may stand in each other: AMD's notes have four levels.
pub const DEEPEST: u32 = 16;

/// **Where the value at `at` ends**, which has values in it no deeper than `deep`; none where it
/// runs past the end.
pub closed spec fn end_of(b: Seq<u8>, at: int, deep: nat) -> Option<int>
    decreases deep, 0nat,
{
    match head_at(b, at) {
        None => None,
        Some((kind, rest, many)) => match kind {
            PackedForm::List | PackedForm::Map => if deep == 0 {
                None
            } else {
                let values = if kind == PackedForm::List {
                    many
                } else {
                    2 * many
                };
                end_of_many(b, rest, values as nat, (deep - 1) as nat)
            },
            _ => if rest + many <= b.len() {
                Some(rest + many)
            } else {
                None
            },
        },
    }
}

/// Where the last of `n` values ends that stand one behind another from `at` on.
pub closed spec fn end_of_many(b: Seq<u8>, at: int, n: nat, deep: nat) -> Option<int>
    decreases deep, n + 1,
{
    if n == 0 {
        Some(at)
    } else {
        match end_of_many(b, at, (n - 1) as nat, deep) {
            Some(last) => end_of(b, last, deep),
            None => None,
        }
    }
}

/// Where a value ends inside a note.
pub closed spec fn ends(b: Seq<u8>, at: int) -> Option<int> {
    end_of(b, at, DEEPEST as nat)
}

/// Where value `n` stands of those from `at` on.
pub closed spec fn nth(b: Seq<u8>, at: int, n: nat) -> Option<int> {
    end_of_many(b, at, n, DEEPEST as nat)
}

/// Whether the value at `at` is the text `word`.
pub closed spec fn is_text(b: Seq<u8>, at: int, word: Seq<u8>) -> bool {
    head_at(b, at) matches Some((kind, rest, many)) && kind == PackedForm::Text && many
        == word.len() && starts(b, rest, rest + many, word)
}

/// The value of the whole number at `at` that is not below 0.
pub closed spec fn whole_at(b: Seq<u8>, at: int) -> Option<int> {
    match head_at(b, at) {
        Some((kind, rest, many)) => if kind != PackedForm::Number {
            None
        } else if many == 0 {
            Some(b[at] as int)
        } else if b[at] >= 0xd0 && !(rest < b.len() && b[rest] < 0x80) {
            None
        } else {
            number_at(b, rest, many as nat)
        },
        None => None,
    }
}

/// The value behind the first of `left` pairs from `at` on whose word is `word`.
pub closed spec fn behind_word(b: Seq<u8>, at: int, left: nat, word: Seq<u8>) -> Option<int>
    decreases left,
{
    if left == 0 {
        None
    } else {
        match ends(b, at) {
            None => None,
            Some(value) => if is_text(b, at, word) {
                Some(value)
            } else {
                match ends(b, value) {
                    Some(next) => behind_word(b, next, (left - 1) as nat, word),
                    None => None,
                }
            },
        }
    }
}

/// **Where the value stands that the map at `at` has under `word`**: the first one, if the word
/// stands twice.
pub closed spec fn under(b: Seq<u8>, at: int, word: Seq<u8>) -> Option<int> {
    match head_at(b, at) {
        Some((kind, rest, many)) => if kind == PackedForm::Map {
            behind_word(b, rest, many as nat, word)
        } else {
            None
        },
        None => None,
    }
}

/// A place as the meaning has it.
pub closed spec fn place(x: Option<usize>) -> Option<int> {
    match x {
        Some(x) => Some(x as int),
        None => None,
    }
}

fn number(b: &[u8], at: usize, n: usize) -> (r: Option<u64>)
    requires
        n <= 8,
    ensures
        r matches Some(x) ==> number_at(b@, at as int, n as nat) == Some(x as int),
        r matches Some(x) ==> n <= 4 ==> x <= 0xffff_ffff,
        r is None ==> number_at(b@, at as int, n as nat) is None,
{
    if n > b.len() || at > b.len() - n {
        proof {
            reveal_with_fuel(number_at, 1);
        }
        return None;
    }
    let mut x = 0u64;
    let mut i = 0usize;
    let ghost mut bound = 1int;
    proof {
        reveal_with_fuel(number_at, 1);
    }
    while i < n
        invariant
            i <= n <= 8,
            at + n <= b@.len() <= usize::MAX,
            number_at(b@, at as int, i as nat) == Some(x as int),
            x < bound,
            i == 0 ==> bound == 1,
            i == 1 ==> bound == 0x100,
            i == 2 ==> bound == 0x1_0000,
            i == 3 ==> bound == 0x100_0000,
            i == 4 ==> bound == 0x1_0000_0000,
            i == 5 ==> bound == 0x100_0000_0000,
            i == 6 ==> bound == 0x1_0000_0000_0000,
            i == 7 ==> bound == 0x100_0000_0000_0000,
            i == 8 ==> bound == 0x1_0000_0000_0000_0000,
        decreases n - i,
    {
        let next = b[at + i];
        proof {
            reveal_with_fuel(number_at, 2);
            bound = bound * 256;
        }
        x = 256 * x + next as u64;
        i += 1;
    }
    Some(x)
}

/// A head as the meaning has it.
pub closed spec fn head_said(h: Option<ValueHead>) -> Option<(PackedForm, int, int)> {
    match h {
        Some(h) => Some((h.kind, h.rest as int, h.many as int)),
        None => None,
    }
}

fn with_count(b: &[u8], at: usize, kind: PackedForm, n: usize) -> (r: Option<ValueHead>)
    requires
        at < b@.len(),
        n <= 4,
    ensures
        head_said(r) == counted(b@, at as int, kind, n as nat),
        r matches Some(h) ==> at < h.rest <= b@.len() && h.kind == kind,
{
    let _n = b.len();
    let many = number(b, at + 1, n)?;
    proof {
        reveal_with_fuel(number_at, 1);
    }
    Some(ValueHead { kind, rest: at + 1 + n, many: many as usize })
}

/// A table's row as the meaning has it.
pub closed spec fn row_said(x: Option<(PackedForm, usize)>) -> Option<(PackedForm, nat)> {
    match x {
        Some((kind, n)) => Some((kind, n as nat)),
        None => None,
    }
}

fn plain(t: u8) -> (r: Option<(PackedForm, usize)>)
    ensures
        row_said(r) == plain_bytes(t),
        r matches Some((_, n)) ==> n <= 8,
{
    reveal(plain_bytes);
    if t == 0xca {
        Some((PackedForm::Other, 4))
    } else if t == 0xcb {
        Some((PackedForm::Other, 8))
    } else if t == 0xcc || t == 0xd0 {
        Some((PackedForm::Number, 1))
    } else if t == 0xcd || t == 0xd1 {
        Some((PackedForm::Number, 2))
    } else if t == 0xce || t == 0xd2 {
        Some((PackedForm::Number, 4))
    } else if t == 0xcf || t == 0xd3 {
        Some((PackedForm::Number, 8))
    } else {
        None
    }
}

fn count(t: u8) -> (r: Option<(PackedForm, usize)>)
    ensures
        row_said(r) == count_bytes(t),
        r matches Some((kind, n)) ==> n <= 4 && kind != PackedForm::Number,
{
    reveal(count_bytes);
    if t == 0xc4 {
        Some((PackedForm::Other, 1))
    } else if t == 0xc5 {
        Some((PackedForm::Other, 2))
    } else if t == 0xc6 {
        Some((PackedForm::Other, 4))
    } else if t == 0xd9 {
        Some((PackedForm::Text, 1))
    } else if t == 0xda {
        Some((PackedForm::Text, 2))
    } else if t == 0xdb {
        Some((PackedForm::Text, 4))
    } else if t == 0xdc {
        Some((PackedForm::List, 2))
    } else if t == 0xdd {
        Some((PackedForm::List, 4))
    } else if t == 0xde {
        Some((PackedForm::Map, 2))
    } else if t == 0xdf {
        Some((PackedForm::Map, 4))
    } else {
        None
    }
}

fn head(b: &[u8], at: usize) -> (r: Option<ValueHead>)
    ensures
        head_said(r) == head_at(b@, at as int),
        r matches Some(h) ==> at < h.rest <= b@.len() && (h.kind == PackedForm::Number ==> h.many
            <= 8),
{
    reveal(head_at);
    if at >= b.len() {
        return None;
    }
    let t = b[at];
    let rest = at + 1;
    if t <= 0x7f {
        Some(ValueHead { kind: PackedForm::Number, rest, many: 0 })
    } else if t <= 0x8f {
        Some(ValueHead { kind: PackedForm::Map, rest, many: (t - 0x80) as usize })
    } else if t <= 0x9f {
        Some(ValueHead { kind: PackedForm::List, rest, many: (t - 0x90) as usize })
    } else if t <= 0xbf {
        Some(ValueHead { kind: PackedForm::Text, rest, many: (t - 0xa0) as usize })
    } else if t == 0xc0 || t == 0xc2 || t == 0xc3 || t >= 0xe0 {
        Some(ValueHead { kind: PackedForm::Other, rest, many: 0 })
    } else if let Some((kind, many)) = plain(t) {
        Some(ValueHead { kind, rest, many })
    } else {
        let (kind, n) = count(t)?;
        with_count(b, at, kind, n)
    }
}

/// The end of the value at `at`; nothing where the note is not whole there.
fn end(b: &[u8], at: usize, deep: u32) -> (r: Option<usize>)
    ensures
        r is Some ==> place(r) == end_of(b@, at as int, deep as nat),
        r matches Some(e) ==> e <= b@.len(),
    decreases deep, 0nat,
{
    let h = head(b, at)?;
    let values = match h.kind {
        PackedForm::List => h.many,
        PackedForm::Map => {
            if h.many > usize::MAX / 2 {
                return None;
            }
            2 * h.many
        },
        PackedForm::Number | PackedForm::Text | PackedForm::Other => {
            if h.many > b.len() - h.rest {
                return None;
            }
            return Some(h.rest + h.many);
        },
    };
    if deep == 0 {
        return None;
    }
    let mut last = h.rest;
    let mut i = 0usize;
    while i < values
        invariant
            i <= values,
            deep > 0,
            last <= b@.len(),
            end_of_many(b@, h.rest as int, i as nat, (deep - 1) as nat) == Some(last as int),
        decreases values - i,
    {
        last = end(b, last, deep - 1)?;
        i += 1;
    }
    Some(last)
}

/// Whether the value at `at` is the text `word`.
fn text_is(b: &[u8], at: usize, word: &[u8]) -> (r: bool)
    ensures
        r == is_text(b@, at as int, word@),
{
    let Some(h) = head(b, at) else {
        return false;
    };
    match h.kind {
        PackedForm::Text => {
            proof {
                if starts(b@, h.rest as int, h.rest + h.many, word@) {
                    lemma_starts_inside(b@, h.rest as int, h.rest + h.many, word@);
                }
            }
            h.many == word.len() && h.many <= b.len() - h.rest && starts_with(
                b,
                h.rest,
                h.rest + h.many,
                word,
            )
        },
        PackedForm::Number | PackedForm::List | PackedForm::Map | PackedForm::Other => false,
    }
}

/// The whole number at `at`.
fn whole(b: &[u8], at: usize) -> (r: Option<u64>)
    ensures
        r matches Some(x) ==> whole_at(b@, at as int) == Some(x as int),
{
    let h = head(b, at)?;
    match h.kind {
        PackedForm::Number => {},
        PackedForm::Text | PackedForm::List | PackedForm::Map | PackedForm::Other => return None,
    }
    let t = b[at];
    if h.many == 0 {
        return Some(t as u64);
    }
    if t >= 0xd0 && !(h.rest < b.len() && b[h.rest] < 0x80) {
        return None;
    }
    number(b, h.rest, h.many)
}

/// Where the value stands under `word` in the map at `at`; `Ok(None)` where the map has no such
/// word.
fn find(b: &[u8], at: usize, word: &[u8]) -> (r: Result<Option<usize>, MetaRefusal>)
    ensures
        r matches Ok(v) ==> place(v) == under(b@, at as int, word@),
        r matches Ok(Some(v)) ==> v <= b@.len(),
{
    let Some(h) = head(b, at) else {
        return Ok(None);
    };
    match h.kind {
        PackedForm::Map => {},
        PackedForm::Number | PackedForm::Text | PackedForm::List | PackedForm::Other => return Ok(
            None,
        ),
    }
    let mut last = h.rest;
    let mut left = h.many;
    while left > 0
        invariant
            last <= b@.len(),
            under(b@, at as int, word@) == behind_word(b@, last as int, left as nat, word@),
        decreases left,
    {
        let Some(value) = end(b, last, DEEPEST) else {
            return Err(MetaRefusal::Malformed);
        };
        if text_is(b, last, word) {
            return Ok(Some(value));
        }
        let Some(next) = end(b, value, DEEPEST) else {
            return Err(MetaRefusal::Malformed);
        };
        last = next;
        left -= 1;
    }
    Ok(None)
}

// ---------------------------------------------------------------- a kernel and its arguments
/// The words of the note that are read: `amdhsa.kernels`, `.name`, `.symbol`, `.kd` behind a
/// symbol, `.args`, `.value_kind`, `hidden_`, `.size`, `.offset`.
pub closed spec fn w_kernels() -> Seq<u8> {
    seq![0x61u8, 0x6d, 0x64, 0x68, 0x73, 0x61, 0x2e, 0x6b, 0x65, 0x72, 0x6e, 0x65, 0x6c, 0x73]
}

pub closed spec fn w_name() -> Seq<u8> {
    seq![0x2eu8, 0x6e, 0x61, 0x6d, 0x65]
}

pub closed spec fn w_symbol() -> Seq<u8> {
    seq![0x2eu8, 0x73, 0x79, 0x6d, 0x62, 0x6f, 0x6c]
}

pub closed spec fn w_kd() -> Seq<u8> {
    seq![0x2eu8, 0x6b, 0x64]
}

pub closed spec fn w_args() -> Seq<u8> {
    seq![0x2eu8, 0x61, 0x72, 0x67, 0x73]
}

pub closed spec fn w_value_kind() -> Seq<u8> {
    seq![0x2eu8, 0x76, 0x61, 0x6c, 0x75, 0x65, 0x5f, 0x6b, 0x69, 0x6e, 0x64]
}

pub closed spec fn w_hidden() -> Seq<u8> {
    seq![0x68u8, 0x69, 0x64, 0x64, 0x65, 0x6e, 0x5f]
}

pub closed spec fn w_size() -> Seq<u8> {
    seq![0x2eu8, 0x73, 0x69, 0x7a, 0x65]
}

pub closed spec fn w_offset() -> Seq<u8> {
    seq![0x2eu8, 0x6f, 0x66, 0x66, 0x73, 0x65, 0x74]
}

/// Whether the entry at `at` is the kernel `name`: by its name, or by its symbol, which has `.kd`
/// behind it.
pub closed spec fn is_kernel(b: Seq<u8>, at: int, name: Seq<u8>) -> bool {
    ||| under(b, at, w_name()) matches Some(v) && is_text(b, v, name)
    ||| under(b, at, w_symbol()) matches Some(v) && is_text(b, v, name + w_kd())
}

fn kernel_is(b: &[u8], at: usize, name: &[u8], symbol: &[u8]) -> (r: Result<bool, MetaRefusal>)
    requires
        symbol@ == name@ + w_kd(),
    ensures
        r matches Ok(yes) ==> yes == is_kernel(b@, at as int, name@),
{
    let (own, other): ([u8; 5], [u8; 7]) = (
        [0x2e, 0x6e, 0x61, 0x6d, 0x65],
        [0x2e, 0x73, 0x79, 0x6d, 0x62, 0x6f, 0x6c],
    );
    assert(own@ =~= w_name());
    assert(other@ =~= w_symbol());
    if let Some(v) = find(b, at, &own)? {
        if text_is(b, v, name) {
            return Ok(true);
        }
    }
    if let Some(v) = find(b, at, &other)? {
        return Ok(text_is(b, v, symbol));
    }
    Ok(false)
}

/// Whether value `i` of those from `first` on is the kernel `name`.
pub closed spec fn nth_is_kernel(b: Seq<u8>, first: int, name: Seq<u8>) -> spec_fn(int) -> bool {
    |i: int| nth(b, first, i as nat) matches Some(at) && is_kernel(b, at, name)
}

/// The list that the map at `at` has under `word`: where its first value stands, and how many there
/// are.
pub closed spec fn list_under(b: Seq<u8>, at: int, word: Seq<u8>) -> Option<(int, int)> {
    match under(b, at, word) {
        Some(v) => match head_at(b, v) {
            Some((kind, rest, many)) => if kind == PackedForm::List {
                Some((rest, many))
            } else {
                None
            },
            None => None,
        },
        None => None,
    }
}

fn find_list(b: &[u8], at: usize, word: &[u8]) -> (r: Result<ValueHead, MetaRefusal>)
    ensures
        r matches Ok(h) ==> list_under(b@, at as int, word@) == Some((h.rest as int, h.many as int))
            && h.rest <= b@.len(),
{
    let Some(v) = find(b, at, word)? else {
        return Err(MetaRefusal::Malformed);
    };
    match head(b, v) {
        Some(h) => match h.kind {
            PackedForm::List => Ok(h),
            PackedForm::Number | PackedForm::Text | PackedForm::Map | PackedForm::Other => Err(
                MetaRefusal::Malformed,
            ),
        },
        None => Err(MetaRefusal::Malformed),
    }
}

/// **Where the kernel `name` stands**: the first entry of the note's list that is it.
pub closed spec fn kernel_at(b: Seq<u8>, name: Seq<u8>) -> Option<int> {
    match list_under(b, 0, w_kernels()) {
        Some((first, many)) => match first_from(nth_is_kernel(b, first, name), 0, many) {
            Some(i) => nth(b, first, i as nat),
            None => None,
        },
        None => None,
    }
}

fn kernel(b: &[u8], name: &[u8], symbol: &[u8]) -> (r: Result<usize, MetaRefusal>)
    requires
        symbol@ == name@ + w_kd(),
    ensures
        r matches Ok(at) ==> kernel_at(b@, name@) == Some(at as int) && at <= b@.len(),
{
    let word: [u8; 14] = [
        0x61,
        0x6d,
        0x64,
        0x68,
        0x73,
        0x61,
        0x2e,
        0x6b,
        0x65,
        0x72,
        0x6e,
        0x65,
        0x6c,
        0x73,
    ];
    assert(word@ =~= w_kernels());
    let list = find_list(b, 0, &word)?;
    let mut last = list.rest;
    let mut i = 0usize;
    while i < list.many
        invariant
            i <= list.many,
            last <= b@.len(),
            symbol@ == name@ + w_kd(),
            list_under(b@, 0, w_kernels()) == Some((list.rest as int, list.many as int)),
            nth(b@, list.rest as int, i as nat) == Some(last as int),
            first_from(nth_is_kernel(b@, list.rest as int, name@), 0, list.many as int)
                == first_from(
                nth_is_kernel(b@, list.rest as int, name@),
                i as int,
                list.many as int,
            ),
        decreases list.many - i,
    {
        let yes = kernel_is(b, last, name, symbol)?;
        assert(nth_is_kernel(b@, list.rest as int, name@)(i as int) == yes);
        proof {
            lemma_first_from(
                nth_is_kernel(b@, list.rest as int, name@),
                i as int,
                list.many as int,
            );
        }
        if yes {
            return Ok(last);
        }
        let Some(next) = end(b, last, DEEPEST) else {
            return Err(MetaRefusal::Malformed);
        };
        assert(nth(b@, list.rest as int, (i + 1) as nat) == Some(next as int));
        last = next;
        i += 1;
    }
    Err(MetaRefusal::NoKernel)
}

/// The sizes of the arguments so far, and where the last one ends.
pub ghost struct ArgumentSizes {
    /// The sizes, in order.
    pub all: Seq<int>,
    /// Where the last argument ends.
    pub end: int,
}

/// Whether the runtime adds the argument at `at` itself, by its kind.
pub closed spec fn is_hidden(b: Seq<u8>, at: int) -> Option<bool> {
    match under(b, at, w_value_kind()) {
        Some(v) => match head_at(b, v) {
            Some((kind, rest, many)) => if kind == PackedForm::Text {
                Some(starts(b, rest, rest + many, w_hidden()))
            } else {
                None
            },
            None => None,
        },
        None => None,
    }
}

/// The whole number that the map at `at` has under `word`.
pub closed spec fn whole_under(b: Seq<u8>, at: int, word: Seq<u8>) -> Option<int> {
    match under(b, at, word) {
        Some(v) => whole_at(b, v),
        None => None,
    }
}

/// What the argument at `at` adds: nothing if the runtime adds it itself, else its size, if it has
/// a byte and lies at or behind the end of the one before.
pub closed spec fn with_argument(b: Seq<u8>, at: int, before: ArgumentSizes) -> Option<
    ArgumentSizes,
> {
    match is_hidden(b, at) {
        Some(true) => Some(before),
        Some(false) => match (whole_under(b, at, w_size()), whole_under(b, at, w_offset())) {
            (Some(size), Some(offset)) => if size > 0 && offset >= before.end {
                Some(ArgumentSizes { all: before.all.push(size), end: offset + size })
            } else {
                None
            },
            _ => None,
        },
        None => None,
    }
}

/// **The sizes of the first `n` arguments from `first` on**, but for those that the runtime adds
/// itself.
pub closed spec fn sizes_of(b: Seq<u8>, first: int, n: nat) -> Option<ArgumentSizes>
    decreases n,
{
    if n == 0 {
        Some(ArgumentSizes { all: Seq::empty(), end: 0 })
    } else {
        match (sizes_of(b, first, (n - 1) as nat), nth(b, first, (n - 1) as nat)) {
            (Some(before), Some(at)) => with_argument(b, at, before),
            _ => None,
        }
    }
}

/// Sizes as the meaning has them.
pub closed spec fn sizes_said(x: Seq<usize>) -> Seq<int> {
    Seq::new(x.len(), |i: int| x[i] as int)
}

fn hidden(b: &[u8], at: usize) -> (r: Result<bool, MetaRefusal>)
    ensures
        r matches Ok(yes) ==> is_hidden(b@, at as int) == Some(yes),
{
    let what: [u8; 11] = [0x2e, 0x76, 0x61, 0x6c, 0x75, 0x65, 0x5f, 0x6b, 0x69, 0x6e, 0x64];
    let word: [u8; 7] = [0x68, 0x69, 0x64, 0x64, 0x65, 0x6e, 0x5f];
    assert(what@ =~= w_value_kind());
    assert(word@ =~= w_hidden());
    let Some(v) = find(b, at, &what)? else {
        return Err(MetaRefusal::Malformed);
    };
    let Some(h) = head(b, v) else {
        return Err(MetaRefusal::Malformed);
    };
    match h.kind {
        PackedForm::Text => {},
        PackedForm::Number | PackedForm::List | PackedForm::Map | PackedForm::Other => return Err(
            MetaRefusal::Malformed,
        ),
    }
    if h.many > b.len() - h.rest {
        return Err(MetaRefusal::Malformed);
    }
    Ok(starts_with(b, h.rest, h.rest + h.many, &word))
}

fn find_whole(b: &[u8], at: usize, word: &[u8]) -> (r: Result<u64, MetaRefusal>)
    ensures
        r matches Ok(x) ==> whole_under(b@, at as int, word@) == Some(x as int),
{
    let Some(v) = find(b, at, word)? else {
        return Err(MetaRefusal::Malformed);
    };
    match whole(b, v) {
        Some(x) => Ok(x),
        None => Err(MetaRefusal::Malformed),
    }
}

/// One argument more behind `all`, whose last one ends at `last`; the new end.
fn argument(b: &[u8], at: usize, all: &mut Vec<usize>, last: usize) -> (r: Result<
    usize,
    MetaRefusal,
>)
    ensures
        r matches Ok(next) ==> with_argument(
            b@,
            at as int,
            ArgumentSizes { all: sizes_said(old(all)@), end: last as int },
        ) == Some(ArgumentSizes { all: sizes_said(final(all)@), end: next as int }),
{
    if hidden(b, at)? {
        return Ok(last);
    }
    let size: [u8; 5] = [0x2e, 0x73, 0x69, 0x7a, 0x65];
    let offset: [u8; 7] = [0x2e, 0x6f, 0x66, 0x66, 0x73, 0x65, 0x74];
    assert(size@ =~= w_size());
    assert(offset@ =~= w_offset());
    let (size, offset) = (find_whole(b, at, &size)?, find_whole(b, at, &offset)?);
    if size == 0 || offset < last as u64 || size > usize::MAX as u64 || offset > usize::MAX as u64
        - size {
        return Err(MetaRefusal::Overlap);
    }
    let ghost before = all@;
    all.push(size as usize);
    assert(sizes_said(all@) =~= sizes_said(before).push(size as int));
    Ok((offset + size) as usize)
}

/// The sizes of the `many` arguments from `first` on.
fn arguments(b: &[u8], first: usize, many: usize) -> (r: Result<Vec<usize>, MetaRefusal>)
    requires
        first <= b@.len(),
    ensures
        r matches Ok(all) ==> (sizes_of(b@, first as int, many as nat) matches Some(sizes)
            && sizes.all == sizes_said(all@)),
{
    let mut all: Vec<usize> = Vec::new();
    assert(sizes_said(all@) =~= Seq::<int>::empty());
    let (mut place, mut last, mut i) = (first, 0usize, 0usize);
    while i < many
        invariant
            i <= many,
            place <= b@.len(),
            nth(b@, first as int, i as nat) == Some(place as int),
            sizes_of(b@, first as int, i as nat) == Some(
                ArgumentSizes { all: sizes_said(all@), end: last as int },
            ),
        decreases many - i,
    {
        last = argument(b, place, &mut all, last)?;
        let Some(next) = end(b, place, DEEPEST) else {
            return Err(MetaRefusal::Malformed);
        };
        assert(nth(b@, first as int, (i + 1) as nat) == Some(next as int));
        assert(sizes_of(b@, first as int, (i + 1) as nat) == Some(
            ArgumentSizes { all: sizes_said(all@), end: last as int },
        ));
        place = next;
        i += 1;
    }
    Ok(all)
}

/// **The sizes that the note `b` gives for the kernel `name`**; the whole note has to be one value.
pub closed spec fn sizes_in(b: Seq<u8>, name: Seq<u8>) -> Option<Seq<int>> {
    match kernel_at(b, name) {
        Some(at) => match list_under(b, at, w_args()) {
            Some((first, many)) => match sizes_of(b, first, many as nat) {
                Some(sizes) => if ends(b, 0) is Some {
                    Some(sizes.all)
                } else {
                    None
                },
                None => None,
            },
            None => None,
        },
        None => None,
    }
}

fn read_sizes(b: &[u8], name: &[u8]) -> (r: Result<Vec<usize>, MetaRefusal>)
    ensures
        r matches Ok(all) ==> sizes_in(b@, name@) == Some(sizes_said(all@)),
{
    if end(b, 0, DEEPEST).is_none() {
        return Err(MetaRefusal::Malformed);
    }
    let mut symbol = slice_to_vec(name);
    symbol.push(0x2e);
    symbol.push(0x6b);
    symbol.push(0x64);
    assert(symbol@ =~= name@ + w_kd());
    let at = kernel(b, name, symbol.as_slice())?;
    let word: [u8; 5] = [0x2e, 0x61, 0x72, 0x67, 0x73];
    assert(word@ =~= w_args());
    let list = find_list(b, at, &word)?;
    arguments(b, list.rest, list.many)
}

/// **What the code object `code` says of the kernel `name`**: `sizes` are those of its parameters,
/// in order, by the note of the object that the runtime takes.
pub closed spec fn says_sizes(code: Seq<u8>, name: Seq<u8>, sizes: Seq<int>) -> bool {
    exists|part: BytePart|
        #![trigger is_object_of(code, part)]
        is_object_of(code, part) && {
            let object = code.subrange(part.from as int, part.to as int);
            note_of(object) matches Some((from, to)) && sizes_in(object.subrange(from, to), name)
                == Some(sizes)
        }
}

/// **The sizes in bytes of the parameters of the kernel `name`, in order**, out of the bytes of the
/// code object that is loaded, bare or bundled; or why they are refused.
pub fn param_sizes(code: &[u8], name: &[u8]) -> (r: Result<Vec<usize>, MetaRefusal>)
    ensures
        r matches Ok(all) ==> says_sizes(code@, name@, sizes_said(all@)),
{
    let Some(part) = object_in(code) else {
        return Err(MetaRefusal::NoObject);
    };
    let object = slice_subrange(code, part.from, part.to);
    let Some(note) = elf_note(object) else {
        return Err(MetaRefusal::NoNote);
    };
    read_sizes(slice_subrange(object, note.from, note.to), name)
}

} // verus!
