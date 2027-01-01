//! **What V4's index says of a text's entries**: the scores that `coral/block-choice-part` chooses
//! by, for the entries of one part of each text, which chip `d` of the eight reads out of its own
//! copy of the index.
//!
//! A text's entries lie in its listed pages, and page `k` of a text belongs to part `k mod parts`.
//! So a chip has `places` entries of each text at the most, and which entry of the text stands at a
//! place is [`Scored::number`]. A page that is not listed is read all the same; what it has counts
//! nowhere, for behind a row's last closed entry the scores are made 0 and are not
//! [`Scored::seen`].
//!
//! **The score is the contract's times the root of `heads * width`**: that is one number for all
//! entries, the best are the same without it, and with it no score would be exact.
//!
//! The rows are scored `many` at a time, each with the entries of its own text beside it.
#[cfg(verus_keep_ghost)]
use crate::builder::{one_i32, part_of, sliced_from, together};
use crate::builder::{same_shape, ModuleBuilder};
use crate::ir::{BinaryOperation, Element, Fold, Number, Order, Val};
#[cfg(verus_keep_ghost)]
use crate::ir::Ty;
#[cfg(verus_keep_ghost)]
use crate::meaning::{means, num::*, ops::*, HloMeaning, RunStart};
#[cfg(verus_keep_ghost)]
use crate::proofs::{
    search_entries::*, search_list::*, search_places::*, search_rows::*, search_scores::*,
};
use crate::proofs::{search_entries::IndexSizes, search_places::PlacesText, search_scores::ScoreSizes};
use crate::why::EmitError;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::{
    div_mod::lemma_fundamental_div_mod,
    mul::{
        lemma_mul_basics, lemma_mul_inequality, lemma_mul_is_commutative,
        lemma_mul_is_distributive_add_other_way,
    },
};
use vstd::prelude::*;
use vstd::slice::slice_to_vec;

#[cfg(test)]
pub(super) mod tests;

verus! {

/// The index as every chip has it.
#[derive(Clone, Copy, Debug)]
pub struct SearchIndex {
    /// `[pages, entries of a page, width]`: codes of FP8, as that or as bytes.
    pub codes: Val,
    /// `[pages, entries of a page]`: each entry's one scale, a number or the exponent of an f32.
    pub scales: Val,
    /// `[texts, listed pages]`, i32: the pages of each text, the oldest first.
    pub lists: Val,
    /// How many parts a text is cut into.
    pub parts: u64,
}

/// What the rows of a step ask.
#[derive(Clone, Copy, Debug)]
pub struct SearchAsked {
    /// `[rows, heads, width]`.
    pub query: Val,
    /// `[rows, heads]`: each head's weight.
    pub weights: Val,
    /// `[rows]`, i32: which text is the row's.
    pub text: Val,
    /// `[rows]`, i32: how many entries of its text the row may read.
    pub closed: Val,
}

/// The entries of this chip's part, for each row those of its text.
#[derive(Clone, Copy, Debug)]
pub struct Scored {
    /// `[rows, places]`, f32: **the chip's node of scores**, at place `j` the score of entry
    /// `number[j]` of the row's text, and 0 where no closed entry is. The 0 says nothing of a
    /// score, which may be below 0: who may be chosen is `seen` alone.
    pub score: Val,
    /// `[rows, places]`, truth values: the entry is there and closed.
    pub seen: Val,
    /// `[places]`, i32: which entry of the text it is. It rises with the place, and no two chips
    /// have one number.
    pub number: Val,
    /// The number of the chip's part, i32.
    pub part: Val,
}

fn refuse<T>(why: &'static str) -> (r: Result<T, EmitError>)
    ensures
        r is Err,
{
    Err(EmitError::Shape { at: "block-choice-part", why })
}

/// The sizes of an index whose arrays have these types.
// verus-lint: allow(no-new-open-spec): what the text promises of its index and its scores, which the promise of a public function names
pub open(crate) spec fn sizes_of(codes: Ty, lists: Ty, parts: u64) -> IndexSizes {
    IndexSizes {
        stored: codes.shape[0],
        each: codes.shape[1],
        width: codes.shape[2],
        texts: lists.shape[0],
        pages: (lists.shape[1] / parts) as u64,
        parts,
    }
}

/// The index, by what its values are.
// verus-lint: allow(no-new-open-spec): what the text promises of its index and its scores, which the promise of a public function names
pub open(crate) spec fn arrays_of(b: ModuleBuilder, index: SearchIndex) -> IndexArrays {
    IndexArrays {
        codes: b.m(index.codes),
        scales: b.m(index.scales),
        lists: b.m(index.lists),
        kept: (b.type_of(index.codes).element, b.type_of(index.scales).element),
    }
}

/// What the rows ask of these entries.
pub(crate) open spec fn values_of(
    b: ModuleBuilder,
    asked: SearchAsked,
    entries: HloMeaning,
) -> AskedValues {
    AskedValues {
        query: b.m(asked.query),
        weights: b.m(asked.weights),
        text: b.m(asked.text),
        entries,
    }
}

/// The module has the rows' values and the entries, each of its type.
pub(crate) open spec fn asked_laid(
    b: ModuleBuilder,
    asked: SearchAsked,
    entries: Val,
    (s, texts): (ScoreSizes, u64),
) -> bool {
    &&& b.has(asked.query) && b.has(asked.weights) && b.has(asked.text) && b.has(entries)
    &&& b.type_of(asked.query).shape == seq![s.rows, s.heads, s.width]
    &&& b.type_of(asked.weights).shape == seq![s.rows, s.heads]
    &&& b.type_of(asked.text).shape == seq![s.rows]
    &&& b.type_of(entries).shape == seq![texts, s.places, s.width]
}

/// How the chips have the scores of a step.
// verus-lint: allow(no-new-open-spec): what the text promises of its index and its scores, which the promise of a public function names
pub open(crate) spec fn sizes_scored(query: Ty, z: IndexSizes) -> ScoreSizes {
    ScoreSizes {
        rows: query.shape[0],
        heads: query.shape[1],
        width: query.shape[2],
        places: z.places() as u64,
    }
}

/// What the scores are made of, by what the values are.
// verus-lint: allow(no-new-open-spec): what the text promises of its index and its scores, which the promise of a public function names
pub open(crate) spec fn given_of(
    b: ModuleBuilder,
    index: SearchIndex,
    asked: SearchAsked,
) -> GivenScores {
    GivenScores {
        query: b.m(asked.query),
        weights: b.m(asked.weights),
        text: b.m(asked.text),
        closed: b.m(asked.closed),
        index: arrays_of(b, index),
        part: part_of((b.on() / index.parts) as i64),
    }
}

/// The entries of part `part` of every text as numbers, `[texts, places, width]` in bf16. A
/// code has 4 binary digits and a scale is a power of two, so each number is exact.
///
/// # Errors
/// Arrays that do not fit, or lists that are not cut evenly.
pub fn entries(b: &mut ModuleBuilder, index: SearchIndex, part: Val) -> (r: Result<Val, EmitError>)
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        old(b).wf() && old(b).type_of(part) == one_i32() ==> (r matches Ok(v) ==> {
            let (codes, lists) = (old(b).type_of(index.codes), old(b).type_of(index.lists));
            let z = sizes_of(codes, lists, index.parts);
            &&& index_laid(*old(b), index, z) && z.fit() && old(b).has(part)
            &&& final(b).has(v) && final(b).type_of(v) == z.placed(Element::Bf16)
            &&& entries_stand(z, arrays_of(*old(b), index), old(b).m(part), final(b).m(v))
        }),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    if !b.knows(index.codes) || !b.knows(index.scales) || !b.knows(index.lists) {
        return refuse("an index that the module does not have");
    }
    let (codes, lists) = (slice_to_vec(b.shape(index.codes)), slice_to_vec(b.shape(index.lists)));
    if codes.len() != 3 || lists.len() != 2 || !same_shape(
        b.shape(index.scales),
        &[codes[0], codes[1]],
    ) {
        return refuse("the index is not [pages, entries, width] with a scale for each entry");
    }
    let (each, width, texts, listed) = (codes[1], codes[2], lists[0], lists[1]);
    if each == 0 || index.parts == 0 || listed % index.parts != 0 {
        return refuse("no entry in a page, or listed pages that are not cut evenly into the parts");
    }
    let pages = listed / index.parts;
    let places = match pages.checked_mul(each) {
        Some(places) => places,
        None => return refuse("more entries than there are numbers"),
    };
    let ghost was = *b;
    let ghost z = sizes_of(b.type_of(index.codes), b.type_of(index.lists), index.parts);
    proof {
        lemma_fundamental_div_mod(listed as int, index.parts as int);
        lemma_mul_is_commutative(index.parts as int, pages as int);
        if was.wf() {
            assert(was.type_of(index.codes).shape =~= seq![z.stored, z.each, z.width]);
            assert(was.type_of(index.lists).shape =~= seq![z.texts, (z.pages * z.parts) as u64]);
        }
    }
    let own = own_part(b, index, part, Ghost(z))?;
    let ghost m_own = b.m(own);
    let codes = codes_of(b, index, own, Ghost(z))?;
    let ghost m_codes = b.m(codes);
    let scales = b.take_rows(index.scales, own)?;
    let ghost m_kept = b.m(scales);
    let scales = numbers_of(b, scales)?;
    let ghost m_scales = b.m(scales);
    let scales = b.broadcast(scales, &[texts, pages, each, width], &[0, 1, 2])?;
    let numbers = b.binary(BinaryOperation::Multiply, codes, scales)?;
    let made = b.reshape(numbers, &[texts, places, width])?;
    proof {
        if was.wf() && was.type_of(part) == one_i32() {
            let (x, from) = (arrays_of(was, index), was.type_of(index.codes).element);
            let (two, one) = (z.own().shape, was.type_of(index.scales).shape);
            assert(one =~= seq![z.stored, z.each]);
            assert(two + one.skip(1) =~= z.lines(x.kept.1).shape);
            assert([texts, pages, each, width]@ =~= z.paged(Element::Bf16).shape);
            assert([texts, places, width]@ =~= z.placed(Element::Bf16).shape);
            assert([0usize, 1, 2]@ =~= seq![0usize, 1, 2]);
            assert(m_kept == means::take_rows(x.scales, m_own, z.lines(x.kept.1)));
            assert(b.m(made) == entries_made(z, (m_codes, m_scales)));
            lemma_entries_all(was, index, part, z, m_scales);
        }
    }
    Ok(made)
}

/// The codes of the chip's pages as numbers of bf16, `[texts, pages, entries, width]`.
fn codes_of(b: &mut ModuleBuilder, index: SearchIndex, own: Val, z: Ghost<IndexSizes>) -> (r:
    Result<Val, EmitError>)
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        old(b).wf() && old(b).has(index.codes) && old(b).has(own) && old(b).type_of(own) == z@.own()
            && old(b).type_of(index.codes).shape == seq![z@.stored, z@.each, z@.width] ==> (
        r matches Ok(v) ==> {
            let from = old(b).type_of(index.codes).element;
            let taken = means::take_rows(old(b).m(index.codes), old(b).m(own), z@.paged(from));
            &&& 0 < z@.stored
            &&& final(b).has_as(v, z@.paged(Element::Bf16), codes_made(z@, from, taken))
        }),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    let ghost was = *b;
    let taken = b.take_rows(index.codes, own)?;
    let codes = if matches!(b.element(taken), Element::F8E4M3Fn) {
        taken
    } else {
        b.bits_as(taken, Element::F8E4M3Fn)?
    };
    proof {
        assert(z@.own().shape + seq![z@.stored, z@.each, z@.width].skip(1) =~= z@.paged(
            Element::Bf16,
        ).shape);
    }
    b.convert(codes, Element::Bf16)
}

/// The module has the index, and each array has its lengths.
// verus-lint: allow(no-new-open-spec): what the text promises of its index and its scores, which the promise of a public function names
pub open(crate) spec fn index_laid(b: ModuleBuilder, index: SearchIndex, z: IndexSizes) -> bool {
    &&& b.has(index.codes) && b.has(index.scales) && b.has(index.lists)
    &&& b.type_of(index.codes).shape == seq![z.stored, z.each, z.width]
    &&& b.type_of(index.scales).shape == seq![z.stored, z.each]
    &&& b.type_of(index.lists) == (Ty {
        element: Element::I32,
        shape: seq![z.texts, (z.pages * z.parts) as u64],
    })
}

/// The pages of the chip's part, `[texts, pages]`.
fn own_part(b: &mut ModuleBuilder, index: SearchIndex, part: Val, z: Ghost<IndexSizes>) -> (r:
    Result<Val, EmitError>)
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        old(b).wf() && old(b).type_of(part) == one_i32() && old(b).type_of(index.lists).shape
            == seq![z@.texts, (z@.pages * z@.parts) as u64] && index.parts == z@.parts && 0
            < z@.parts && z@.pages * z@.parts <= u64::MAX ==> (r matches Ok(v) ==> {
            &&& old(b).has(part) && old(b).type_of(index.lists).element == Element::I32
            &&& final(b).has_as(v, z@.own(), own_pages(z@, old(b).m(index.lists), old(b).m(part)))
        }),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    if !b.knows(index.lists) || !b.knows(part) {
        return refuse("lists that the module does not have");
    }
    let lists = slice_to_vec(b.shape(index.lists));
    if lists.len() != 2 || index.parts == 0 || !matches!(b.element(index.lists), Element::I32) {
        return refuse("no list of pages in i32 for each text");
    }
    let laid = [lists[0], lists[1] / index.parts, index.parts];
    let in_turns = b.reshape(index.lists, &laid)?;
    let by_part = b.transpose(in_turns, &[2, 0, 1])?;
    let own = b.take_rows(by_part, part)?;
    proof {
        let t = old(b).type_of(index.lists);
        if old(b).wf() && old(b).type_of(part) == one_i32() && t.shape == seq![
            z@.texts,
            (z@.pages * z@.parts) as u64,
        ] && index.parts == z@.parts && 0 < z@.parts && z@.pages * z@.parts <= u64::MAX {
            let (turns, perm) = (seq![z@.texts, z@.pages, z@.parts], seq![2usize, 0, 1]);
            vstd::arithmetic::div_mod::lemma_div_by_multiple(z@.pages as int, z@.parts as int);
            assert(laid@ =~= turns && t.shape.len() != laid@.len());
            assert([2usize, 0, 1]@ =~= perm);
            let turned = seq![z@.parts, z@.texts, z@.pages];
            assert(lengths(turns, perm) =~= turned);
            assert(Seq::<u64>::empty() + turned.skip(1) =~= z@.own().shape);
        }
    }
    Ok(own)
}

/// What [`entries`] made is the entries, in every run and at every place.
proof fn lemma_entries_all(
    b: ModuleBuilder,
    index: SearchIndex,
    part: Val,
    z: IndexSizes,
    scales: HloMeaning,
)
    requires
        b.wf() && b.has(part) && b.type_of(part) == one_i32() && index_laid(b, index, z) && z.fit(),
        ({
            let (x, own) = (arrays_of(b, index), own_pages(z, b.m(index.lists), b.m(part)));
            scales_read(x.kept.1, scales, means::take_rows(x.scales, own, z.lines(x.kept.1)))
        }),
    ensures
        ({
            let (x, own) = (arrays_of(b, index), own_pages(z, b.m(index.lists), b.m(part)));
            let taken = means::take_rows(x.codes, own, z.paged(x.kept.0));
            entries_stand(
                z,
                x,
                b.m(part),
                entries_made(z, (codes_made(z, x.kept.0, taken), scales)),
            )
        }),
{
    let (x, own) = (arrays_of(b, index), own_pages(z, b.m(index.lists), b.m(part)));
    let taken = means::take_rows(x.codes, own, z.paged(x.kept.0));
    let out = entries_made(z, (codes_made(z, x.kept.0, taken), scales));
    assert forall|at: (RunStart, int), of: (int, int), i: (int, int, int)| #[trigger]
        entry_stands(z, x, b.m(part), out, at, of, i) by {
        b.lemma_typed(index.codes, at.0);
        b.lemma_typed(index.scales, at.0);
        b.lemma_typed(index.lists, at.0);
        b.lemma_typed(part, at.0);
        lemma_entry_at(z, x, (b.m(part), scales), at, of, i);
    }
    reveal(entries_stand);
}

/// Scales as numbers of bf16. A byte is the exponent of an f32; byte 0 stands for `2^-127`. Whole
/// numbers of 32 bits are the bits of f32 numbers, as a store that several programs write has them.
fn numbers_of(b: &mut ModuleBuilder, scales: Val) -> (r: Result<Val, EmitError>)
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        old(b).wf() && old(b).has(scales) ==> (r matches Ok(v) ==> {
            let t = old(b).type_of(scales);
            &&& final(b).has(v) && final(b).type_of(v) == (Ty {
                element: Element::Bf16,
                shape: t.shape,
            })
            &&& scales_read(t.element, final(b).m(v), old(b).m(scales))
        }),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    let ghost (was, t, x) = (*b, b.type_of(scales), b.m(scales));
    let shape = slice_to_vec(b.shape(scales));
    let of = b.element(scales);
    let made = match of {
        Element::Bf16 => scales,
        Element::U8 => {
            let wide = b.convert(scales, Element::U32)?;
            let place = b.constant(Number::Int(0x80_0000), Element::U32, &shape)?;
            let bits = b.binary(BinaryOperation::Multiply, wide, place)?;
            let least = b.constant(Number::Int(0x40_0000), Element::U32, &shape)?;
            let bits = b.binary(BinaryOperation::Maximum, bits, least)?;
            let ghost m_bits = b.m(bits);
            let numbers = b.bits_as(bits, Element::F32)?;
            let made = b.convert(numbers, Element::Bf16)?;
            proof {
                if was.wf() && was.has(scales) {
                    let u = Ty { element: Element::U32, shape: t.shape };
                    assert forall|w: RunStart, c: int, i: HloIndex| w.exact implies #[trigger] (b.m(
                        made,
                    )(w).at)(c, i) == scale_read(w, t.element, (x(w).at)(c, i)) by {
                        assert((m_bits(w).at)(c, i) == exponent_bits((x(w).at)(c, i)));
                        assert(m_bits(w).ty == u);
                    }
                }
            }
            made
        },
        Element::U32 => {
            let numbers = b.bits_as(scales, Element::F32)?;
            let made = b.convert(numbers, Element::Bf16)?;
            proof {
                if was.wf() && was.has(scales) {
                    assert forall|w: RunStart, c: int, i: HloIndex| w.exact implies #[trigger] (b.m(
                        made,
                    )(w).at)(c, i) == scale_read(w, t.element, (x(w).at)(c, i)) by {
                        was.lemma_typed(scales, w);
                    }
                }
            }
            made
        },
        _ => b.convert(scales, Element::Bf16)?,
    };
    proof {
        if was.wf() && was.has(scales) {
            reveal(scales_read);
        }
    }
    Ok(made)
}

/// The scores of the entries of this chip's part, `many` rows at a time.
///
/// # Errors
/// Shapes that do not fit, or a number of rows that `many` does not divide.
pub fn scored(b: &mut ModuleBuilder, index: SearchIndex, asked: SearchAsked, many: u64) -> (r:
    Result<Scored, EmitError>)
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        old(b).wf() ==> (r matches Ok(v) ==> {
            let (codes, lists) = (old(b).type_of(index.codes), old(b).type_of(index.lists));
            let z = sizes_of(codes, lists, index.parts);
            let s = sizes_scored(old(b).type_of(asked.query), z);
            let given = given_of(*old(b), index, asked);
            &&& index_laid(*old(b), index, z) && rows_laid(*old(b), asked, s) && scores_fit(s, z)
            &&& old(b).on() % index.parts == 0
            &&& final(b).has(v.score) && final(b).type_of(v.score) == s.all()
            &&& scores_made((s, z), given, final(b).m(v.score))
            &&& final(b).has_as(
                v.seen,
                Ty { element: Element::Bool, shape: s.all().shape },
                seen_entries(places_text(s, z), (given.closed, given.part)),
            )
        }),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    if !b.knows(asked.query) || !b.knows(asked.weights) || !b.knows(asked.text) || !b.knows(
        asked.closed,
    ) || !b.knows(index.codes) || !b.knows(index.scales) || !b.knows(index.lists) {
        return refuse("a value that the module does not have");
    }
    let (query, codes) = (slice_to_vec(b.shape(asked.query)), slice_to_vec(b.shape(index.codes)));
    if query.len() != 3 || codes.len() != 3 || query[2] != codes[2] {
        return refuse("the queries are not [rows, heads, width] of the entries' width");
    }
    let (rows, each) = (query[0], codes[1]);
    if !same_shape(b.shape(asked.weights), &[rows, query[1]]) || !same_shape(
        b.shape(asked.text),
        &[rows],
    ) || !same_shape(b.shape(asked.closed), &[rows]) {
        return refuse("not a weight for each head, or not a text and an end for each row");
    }
    if many == 0 || rows == 0 || rows % many != 0 {
        return refuse("the rows are not cut evenly");
    }
    // The one place where the text says whose part a chip's is: its own number, from which come
    // both the pages that it reads and the numbers of the entries on them.

    let part = b.part_index(index.parts)?;
    let ghost (was, right) = (*old(b), old(b).wf());
    let entries = entries(b, index, part)?;
    let laid = slice_to_vec(b.shape(entries));
    if laid.len() != 3 {
        return refuse("no entries");
    }
    let ghost z = sizes_of(was.type_of(index.codes), was.type_of(index.lists), index.parts);
    let ghost s = sizes_scored(was.type_of(asked.query), z);
    let ghost mid = *b;
    proof {
        if right {
            assert(was.type_of(index.codes).shape =~= codes@ && codes@[1] == z.each);
            assert(was.type_of(asked.query).shape =~= seq![s.rows, s.heads, s.width]);
            assert(was.type_of(asked.weights).shape =~= seq![s.rows, s.heads]);
            assert(was.type_of(asked.text).shape =~= seq![s.rows]);
            assert(was.type_of(asked.closed).shape =~= seq![s.rows]);
            assert(laid@ =~= z.placed(Element::Bf16).shape);
            assert(asked_laid(mid, asked, entries, (s, z.texts)));
        }
    }
    let raw = by_pieces(b, (asked, entries), (rows, many), Ghost((s, z.texts)))?;
    let ghost m_raw = b.m(raw);
    let (seen, number) = seen(b, (asked.closed, part), index.parts, each, laid[1])?;
    let ghost (after, m_seen) = (*b, b.m(seen));
    // What stands behind the last closed entry is made 0, whatever was read there.
    let laid = slice_to_vec(b.shape(raw));
    let nothing = b.constant(Number::Int(0), Element::F32, &laid)?;
    let score = b.select(seen, raw, nothing)?;
    proof {
        if right {
            let given = given_of(was, index, asked);
            lemma_places_whole(z);
            assert(laid@ =~= s.all().shape);
            assert(b.m(score) == scores_kept(s, m_raw, m_seen));
            after.lemma_typed_as(raw);
            lemma_way_shown((s, z), given, (mid.m(entries), m_raw), b.m(score));
        }
    }
    Ok(Scored { score, seen, number, part })
}

/// The module has the rows' values, each of its lengths, and whole numbers where they name.
// verus-lint: allow(no-new-open-spec): what the text promises of its index and its scores, which the promise of a public function names
pub open(crate) spec fn rows_laid(b: ModuleBuilder, asked: SearchAsked, s: ScoreSizes) -> bool {
    &&& b.has(asked.query) && b.has(asked.weights) && b.has(asked.text) && b.has(asked.closed)
    &&& b.type_of(asked.query).shape == seq![s.rows, s.heads, s.width]
    &&& b.type_of(asked.weights).shape == seq![s.rows, s.heads]
    &&& b.type_of(asked.text) == (Ty { element: Element::I32, shape: seq![s.rows] })
    &&& b.type_of(asked.closed) == (Ty { element: Element::I32, shape: seq![s.rows] })
}

/// A part is whole pages.
proof fn lemma_places_whole(z: IndexSizes)
    requires
        z.fit(),
    ensures
        z.places() as u64 == z.places(),
        z.places() % z.each as int == 0,
{
    vstd::arithmetic::mul::lemma_mul_nonnegative(z.pages as int, z.each as int);
    vstd::arithmetic::div_mod::lemma_mod_multiples_basic(z.pages as int, z.each as int);
}

/// The way of a text is one that shows its scores.
proof fn lemma_way_shown(
    of: (ScoreSizes, IndexSizes),
    x: GivenScores,
    way: (HloMeaning, HloMeaning),
    score: HloMeaning,
)
    requires
        made_by_way(of, x, way, score),
    ensures
        scores_made(of, x, score),
{
    reveal(scores_made);
}

/// The scores of all rows, `many` at a time, one piece behind the other.
fn by_pieces(
    b: &mut ModuleBuilder,
    (asked, entries): (SearchAsked, Val),
    (rows, many): (u64, u64),
    of: Ghost<(ScoreSizes, u64)>,
) -> (r: Result<Val, EmitError>)
    requires
        0 < many && rows % many == 0,
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        old(b).wf() && asked_laid(*old(b), asked, entries, of@) && rows == of@.0.rows && 0 < rows
            ==> (r matches Ok(v) ==> {
            let x = values_of(*old(b), asked, old(b).m(entries));
            &&& old(b).type_of(asked.text).element == Element::I32
            &&& final(b).has(v) && final(b).type_of(v) == of@.0.all()
            &&& rows_right(of@.0, of@.1, x, (0, rows as int), final(b).m(v))
        }),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    let ghost was = *b;
    let ghost right = was.wf() && asked_laid(was, asked, entries, of@) && rows == of@.0.rows;
    let ghost (s, x) = (of@.0, values_of(was, asked, was.m(entries)));
    let ghost one = Ty { element: Element::F32, shape: seq![many, s.places] };
    let mut pieces: Vec<Val> = Vec::new();
    let mut from: u64 = 0;
    proof {
        lemma_mul_basics(many as int);
    }
    while from < rows
        invariant
            0 < many && rows % many == 0 && from <= rows && from == pieces@.len() * many,
            was == *old(b),
            was.wf() ==> b.grows(was),
            right == (was.wf() && asked_laid(was, asked, entries, of@) && rows == of@.0.rows),
            s == of@.0 && x == values_of(was, asked, was.m(entries)),
            one == (Ty { element: Element::F32, shape: seq![many, s.places] }),
            right && 0 < pieces@.len() ==> was.type_of(asked.text).element == Element::I32,
            right ==> forall|k: int|
                0 <= k < pieces@.len() ==> b.has(#[trigger] pieces@[k]) && b.type_of(pieces@[k])
                    == one && rows_right(s, of@.1, x, (k * many, many as int), b.m(pieces@[k])),
        decreases rows - from,
    {
        broadcast use {
            ModuleBuilder::lemma_keeps,
            ModuleBuilder::lemma_keeps_itself,
            ModuleBuilder::lemma_keeps_through,
        };

        proof {
            lemma_next_piece(rows as int, many as int, pieces@.len() as int);
        }
        let to = from + many;
        let ghost before = *b;
        let piece = of_rows(b, asked, entries, (from, to), of)?;
        proof {
            if right {
                assert(rows_right(s, of@.1, x, (from as int, many as int), b.m(piece)));
            }
        }
        pieces.push(piece);
        from = to;
    }
    let ghost mid = *b;
    let made = b.concatenate(&pieces, 0)?;
    proof {
        if right && 0 < rows {
            lemma_pieces_right(mid, pieces@, (s, of@.1), x, many);
            let tys = pieces@.map_values(|p: Val| mid.type_of(p));
            assert(b.type_of(made).shape =~= s.all().shape);
        }
    }
    Ok(made)
}

/// The next piece ends at or before the last row.
proof fn lemma_next_piece(rows: int, many: int, k: int)
    requires
        0 < many && rows % many == 0 && k * many < rows && 0 <= k,
    ensures
        (k + 1) * many <= rows,
        (k + 1) * many == k * many + many,
{
    let q = rows / many;
    lemma_fundamental_div_mod(rows, many);
    lemma_mul_is_commutative(many, q);
    if q <= k {
        lemma_mul_inequality(q, k, many);
    }
    lemma_mul_inequality(k + 1, q, many);
    lemma_mul_is_distributive_add_other_way(many, k, 1);
    lemma_mul_basics(many);
}

/// The pieces that the module has are all rows' scores.
proof fn lemma_pieces_right(
    b: ModuleBuilder,
    pieces: Seq<Val>,
    (s, texts): (ScoreSizes, u64),
    x: AskedValues,
    many: u64,
)
    requires
        b.wf() && 0 < many && 0 < pieces.len() && s.rows == pieces.len() * many,
        forall|k: int|
            0 <= k < pieces.len() ==> b.has(#[trigger] pieces[k]) && b.type_of(pieces[k]) == (Ty {
                element: Element::F32,
                shape: seq![many, s.places],
            }) && rows_right(s, texts, x, (k * many, many as int), b.m(pieces[k])),
    ensures
        ({
            let (tys, ms) = (
                pieces.map_values(|p: Val| b.type_of(p)),
                pieces.map_values(|p: Val| b.m(p)),
            );
            &&& together(tys, 0) == s.rows
            &&& tys[0] == (Ty { element: Element::F32, shape: seq![many, s.places] })
            &&& rows_right(s, texts, x, (0, s.rows as int), means::concatenate(0, ms, s.all()))
        }),
{
    let (tys, ms) = (pieces.map_values(|p: Val| b.type_of(p)), pieces.map_values(|p: Val| b.m(p)));
    assert forall|k: int| 0 <= k < tys.len() implies (#[trigger] tys[k]).shape[0] == many by {
        assert(tys[k] == b.type_of(pieces[k]));
    }
    lemma_equal_together(tys, many as int);
    assert forall|k: int, w: RunStart| 0 <= k < ms.len() implies (#[trigger] ms[k](w)).ty == (Ty {
        element: Element::F32,
        shape: seq![many, s.places],
    }) by {
        assert(ms[k] == b.m(pieces[k]));
        b.lemma_typed(pieces[k], w);
    }
    assert forall|k: int| #![trigger ms[k]] 0 <= k < ms.len() implies rows_right(
        s,
        texts,
        x,
        (k * many, many as int),
        ms[k],
    ) by {
        assert(ms[k] == b.m(pieces[k]));
    }
    lemma_all_rows_right((s, texts), x, (ms, many));
}

/// The scores of rows `from..to`: over the heads the sum of what is above 0 of the query times the
/// entry, times the head's weight.
fn of_rows(
    b: &mut ModuleBuilder,
    asked: SearchAsked,
    entries: Val,
    (from, to): (u64, u64),
    of: Ghost<(ScoreSizes, u64)>,
) -> (r: Result<Val, EmitError>)
    requires
        from <= to,
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        old(b).wf() && asked_laid(*old(b), asked, entries, of@) ==> (r matches Ok(v) ==> {
            let (s, x) = (of@.0, values_of(*old(b), asked, old(b).m(entries)));
            &&& old(b).type_of(asked.text).element == Element::I32
            &&& final(b).has(v) && final(b).type_of(v) == (Ty {
                element: Element::F32,
                shape: seq![(to - from) as u64, s.places],
            })
            &&& rows_right(s, of@.1, x, (from as int, to - from), final(b).m(v))
        }),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    let ghost was = *b;
    let ghost n = (to - from) as u64;
    let ghost (s, texts) = of@;
    let ghost y = ScoreSizes { rows: n, ..s };
    let (query, weights, own) = taken_rows(b, asked, entries, (from, to), of)?;
    let ghost (m_query, m_cut, m_own) = (b.m(query), b.m(weights), b.m(own));
    let found = above_none(b, (query, own), Ghost(y))?;
    let ghost m_found = b.m(found);
    let made = weighed_up(b, (found, weights), Ghost(y))?;
    proof {
        if was.wf() && asked_laid(was, asked, entries, of@) {
            let x = values_of(was, asked, was.m(entries));
            let of = (was.type_of(asked.query).element, was.type_of(asked.weights).element);
            assert(b.m(made) == rows_scored(y, piece_of(s, x, (from, n), of)));
            lemma_asked_typed(was, asked, entries, (s, texts));
            lemma_piece_right((s, texts), x, ((from, n), of));
        }
    }
    Ok(made)
}

/// In every run the rows' values and the entries have their types.
proof fn lemma_asked_typed(
    b: ModuleBuilder,
    asked: SearchAsked,
    entries: Val,
    (s, texts): (ScoreSizes, u64),
)
    requires
        b.wf() && asked_laid(b, asked, entries, (s, texts)),
        b.type_of(asked.text).element == Element::I32,
        b.type_of(entries).element == b.type_of(asked.query).element,
    ensures
        ({
            let of = (b.type_of(asked.query).element, b.type_of(asked.weights).element);
            forall|w: RunStart| #[trigger]
                asked_typed(s, texts, values_of(b, asked, b.m(entries)), of, w)
        }),
{
    let of = (b.type_of(asked.query).element, b.type_of(asked.weights).element);
    assert forall|w: RunStart| #[trigger]
        asked_typed(s, texts, values_of(b, asked, b.m(entries)), of, w) by {
        b.lemma_typed(asked.query, w);
        b.lemma_typed(asked.weights, w);
        b.lemma_typed(asked.text, w);
        b.lemma_typed(entries, w);
    }
}

/// The queries and the weights of rows `from..to`, and beside each the entries of its text.
fn taken_rows(
    b: &mut ModuleBuilder,
    asked: SearchAsked,
    entries: Val,
    (from, to): (u64, u64),
    of: Ghost<(ScoreSizes, u64)>,
) -> (r: Result<(Val, Val, Val), EmitError>)
    requires
        from <= to,
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        old(b).wf() && asked_laid(*old(b), asked, entries, of@) ==> (r matches Ok(v) ==> {
            let (s, n) = (of@.0, (to - from) as u64);
            let (e, f) = (
                old(b).type_of(asked.query).element,
                old(b).type_of(asked.weights).element,
            );
            let one = Ty { element: Element::I32, shape: seq![n] };
            let beside = Ty {
                element: old(b).type_of(entries).element,
                shape: seq![n, s.places, s.width],
            };
            &&& to <= s.rows && old(b).type_of(asked.text).element == Element::I32
            &&& final(b).has_as(
                v.0,
                Ty { element: e, shape: seq![n, s.heads, s.width] },
                means::slice(
                    sliced_from(3, 0, from),
                    old(b).m(asked.query),
                    Ty { element: e, shape: seq![n, s.heads, s.width] },
                ),
            )
            &&& final(b).has_as(
                v.1,
                Ty { element: f, shape: seq![n, s.heads] },
                means::slice(
                    sliced_from(2, 0, from),
                    old(b).m(asked.weights),
                    Ty { element: f, shape: seq![n, s.heads] },
                ),
            )
            &&& final(b).has_as(
                v.2,
                beside,
                means::take_rows(
                    old(b).m(entries),
                    means::slice(sliced_from(1, 0, from), old(b).m(asked.text), one),
                    beside,
                ),
            )
        }),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    let ghost was = *b;
    let query = b.slice(asked.query, 0, from, to)?;
    let weights = b.slice(asked.weights, 0, from, to)?;
    let text = b.slice(asked.text, 0, from, to)?;
    let own = b.take_rows(entries, text)?;
    proof {
        if was.wf() && asked_laid(was, asked, entries, of@) {
            let (s, n) = (of@.0, (to - from) as u64);
            assert(was.type_of(asked.query).shape.update(0, n) =~= seq![n, s.heads, s.width]);
            assert(was.type_of(asked.weights).shape.update(0, n) =~= seq![n, s.heads]);
            assert(was.type_of(asked.text).shape.update(0, n) =~= seq![n]);
            assert(seq![n] + was.type_of(entries).shape.skip(1) =~= seq![n, s.places, s.width]);
        }
    }
    Ok((query, weights, own))
}

/// Each head's product with each entry, and 0 where that is below it, `[rows, heads, places]`.
fn above_none(b: &mut ModuleBuilder, (query, own): (Val, Val), y: Ghost<ScoreSizes>) -> (r: Result<
    Val,
    EmitError,
>)
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        old(b).wf() && old(b).type_of(query).shape == seq![y@.rows, y@.heads, y@.width] && old(
            b,
        ).type_of(own).shape == seq![y@.rows, y@.places, y@.width] ==> (r matches Ok(v) ==> {
            let t = y@.by_head();
            &&& old(b).type_of(own).element == old(b).type_of(query).element
            &&& final(b).has_as(
                v,
                t,
                means::binary(
                    BinaryOperation::Maximum,
                    found_by_heads(y@, (old(b).m(query), old(b).m(own))),
                    means::constant(Number::Int(0), t),
                    t,
                ),
            )
        }),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    let ghost was = *b;
    proof {
        lemma_heads_left(y@.rows, y@.heads, y@.width);
        lemma_heads_left(y@.rows, y@.places, y@.width);
        assert([0usize]@ =~= seq![0usize] && [2usize]@ =~= seq![2usize]);
    }
    let found = b.dot(query, own, (&[0], &[0]), (&[2], &[2]), Element::F32)?;
    let shape = slice_to_vec(b.shape(found));
    let nothing = b.constant(Number::Int(0), Element::F32, &shape)?;
    proof {
        if was.wf() && was.type_of(query).shape == seq![y@.rows, y@.heads, y@.width] && was.type_of(
            own,
        ).shape == seq![y@.rows, y@.places, y@.width] {
            assert(shape@ =~= y@.by_head().shape);
        }
    }
    b.binary(BinaryOperation::Maximum, found, nothing)
}

/// The same times each head's weight, summed over the heads, `[rows, places]`.
fn weighed_up(b: &mut ModuleBuilder, (found, weights): (Val, Val), y: Ghost<ScoreSizes>) -> (r:
    Result<Val, EmitError>)
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        old(b).wf() && old(b).has(found) && old(b).has(weights) && old(b).type_of(found)
            == y@.by_head() && old(b).type_of(weights).shape == seq![y@.rows, y@.heads] ==> (
        r matches Ok(v) ==> {
            let (t, cut) = (y@.by_head(), old(b).m(weights));
            let as_f32 = Ty { element: Element::F32, shape: seq![y@.rows, y@.heads] };
            let numbers = if old(b).type_of(weights).element is F32 {
                cut
            } else {
                means::convert(cut, as_f32)
            };
            final(b).has_as(
                v,
                y@.all(),
                means::reduce(
                    Fold::Add,
                    seq![1usize],
                    means::binary(
                        BinaryOperation::Multiply,
                        old(b).m(found),
                        means::broadcast(seq![0usize, 1usize], numbers, t),
                        t,
                    ),
                    y@.all(),
                ),
            )
        }),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    let shape = slice_to_vec(b.shape(found));
    let weights = if matches!(b.element(weights), Element::F32) {
        weights
    } else {
        b.convert(weights, Element::F32)?
    };
    proof {
        lemma_heads_left(y@.rows, y@.heads, y@.places);
        assert([1usize]@ =~= seq![1usize] && [0usize, 1]@ =~= seq![0usize, 1usize]);
    }
    let weights = b.broadcast(weights, &shape, &[0, 1])?;
    let weighed = b.binary(BinaryOperation::Multiply, found, weights)?;
    b.reduce(Fold::Add, weighed, &[1])
}

/// Which entry of a text stands at each of this chip's `places`, and which of them each row may
/// read. Place `j` is entry `j % each` of the text's page `j / each * parts + part`.
fn seen(
    b: &mut ModuleBuilder,
    (closed, part): (Val, Val),
    parts: u64,
    each: u64,
    places: u64,
) -> (r: Result<(Val, Val), EmitError>)
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        old(b).wf() && old(b).has(closed) && old(b).has(part) && old(b).type_of(part) == one_i32()
            ==> (r matches Ok((seen, _)) ==> {
            let t = old(b).type_of(closed);
            let z = PlacesText { rows: t.shape[0], places, parts, each };
            &&& t == (Ty { element: Element::I32, shape: seq![z.rows] })
            &&& 0 < each <= i32::MAX && parts <= i32::MAX && places * parts <= i32::MAX
            &&& final(b).has_as(
                seen,
                z.laid(Element::Bool),
                seen_entries(z, (old(b).m(closed), old(b).m(part))),
            )
        }),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    let ghost was = *b;
    let rows = slice_to_vec(b.shape(closed));
    let most = i32::MAX as u64;
    if rows.len() != 1 || each == 0 || each > most || parts > most {
        return refuse("no rows, or pages without entries");
    }
    match places.checked_mul(parts) {
        Some(all) if all <= most => {},
        _ => return refuse("a text of more entries than an i32 counts"),
    }
    let ghost z = PlacesText { rows: rows@[0], places, parts, each };
    let number = numbers_there(b, part, parts, (each, places), Ghost(z))?;
    let ghost m_number = b.m(number);
    let laid = [rows[0], places];
    let numbers = b.broadcast(number, &laid, &[1])?;
    let ends = b.broadcast(closed, &laid, &[0])?;
    let seen = b.compare(Order::Lt, numbers, ends)?;
    proof {
        if was.wf() && was.has(closed) && was.has(part) && was.type_of(part) == one_i32() {
            assert(laid@ =~= z.laid(Element::I32).shape);
            assert([1usize]@ =~= seq![1usize] && [0usize]@ =~= seq![0usize]);
            assert(m_number == entry_numbers(z, was.m(part)));
            assert(was.type_of(closed).shape =~= seq![z.rows]);
            assert(b.type_of(seen) == z.laid(Element::Bool));
        }
    }
    Ok((seen, number))
}

/// Which entry of a text stands at each of this chip's `places`, `[places]` in i32.
fn numbers_there(
    b: &mut ModuleBuilder,
    part: Val,
    parts: u64,
    (each, places): (u64, u64),
    z: Ghost<PlacesText>,
) -> (r: Result<Val, EmitError>)
    requires
        each <= i32::MAX && parts <= i32::MAX,
        z@.each == each && z@.parts == parts && z@.places == places,
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        old(b).wf() && old(b).has(part) && old(b).type_of(part) == one_i32() ==> (r matches Ok(v)
            ==> final(b).has_as(v, z@.line(), entry_numbers(z@, old(b).m(part)))),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    let ghost was = *b;
    let line = [places];
    let empty: [usize; 0] = [];
    let place = b.iota(Element::I32, &line, 0)?;
    let of_page = b.constant(Number::Int(each as i64), Element::I32, &line)?;
    let page = b.binary(BinaryOperation::Divide, place, of_page)?;
    let ghost m_page = b.m(page);
    let begins = b.binary(BinaryOperation::Multiply, page, of_page)?;
    let within = b.binary(BinaryOperation::Subtract, place, begins)?;
    let ghost m_within = b.m(within);
    let turns = b.constant(Number::Int(parts as i64), Element::I32, &line)?;
    let before = b.binary(BinaryOperation::Multiply, page, turns)?;
    let own = b.broadcast(part, &line, &empty)?;
    let page = b.binary(BinaryOperation::Add, before, own)?;
    let ghost m_of_text = b.m(page);
    let begins = b.binary(BinaryOperation::Multiply, page, of_page)?;
    let number = b.binary(BinaryOperation::Add, begins, within)?;
    proof {
        if was.wf() && was.has(part) && was.type_of(part) == one_i32() {
            assert(empty@ =~= Seq::<usize>::empty());
            assert(line@ =~= z@.line().shape);
            assert(m_page == page_of_place(z@));
            assert(m_within == place_within(z@));
            assert(m_of_text == page_of_text(z@, was.m(part)));
        }
    }
    Ok(number)
}

} // verus!
