//! **A chip's part of a search, as two nodes of the plan have it**: its scores ([`part_scores`])
//! and how many entries it has ([`part_count`]). For the scores the rows' queries are cut by heads,
//! the text of each row comes out of the starts of the requests, and the part's entries are scored
//! ([`super::search`]); the count is of the places that the scores found to have an entry
//! ([`super::lists::entries_of_part`]). Each note says all of it of the node's own operands.
use super::lists::{entries_of_part, requests_of};
use super::search::{scored, SearchAsked, SearchIndex};
#[cfg(verus_keep_ghost)]
use super::search::{given_of, sizes_of, sizes_scored};
use crate::builder::ModuleBuilder;
#[cfg(verus_keep_ghost)]
use crate::builder::part_of;
use crate::checked::{
    note::LoweringNote,
    part_scores::{count::PartCountNote, PartScoresNote},
};
#[cfg(verus_keep_ghost)]
use crate::checked::part_scores::heads_cut;
#[cfg(verus_keep_ghost)]
use crate::checked::note::ModuleValues;
use crate::ir::Val;
#[cfg(verus_keep_ghost)]
use crate::ir::{float_format, Element, Ty};
#[cfg(verus_keep_ghost)]
use crate::meaning::{means, ops::*, HloMeaning, RunStart};
#[cfg(verus_keep_ghost)]
use crate::proofs::{
    counted_list::counted_up,
    indices::lemma_two,
    last_rows::number_at,
    request_found::requests_found,
    rows::{cell, typed_as},
    rows_stand::line_of_i32,
    search_entries::*,
    search_list::*,
    search_scores::*,
};
use crate::why::EmitError;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::mul::{
    lemma_mul_basics, lemma_mul_inequality, lemma_mul_is_associative,
    lemma_mul_is_distributive_add_other_way, lemma_mul_nonnegative,
};
use vstd::prelude::*;
use vstd::slice::slice_to_vec;

verus! {

/// What the rows of a step ask, as the node's operands and the launch's tables have it.
#[derive(Clone, Copy, Debug)]
pub struct StepAsked {
    /// The queries, one head behind the other, `[rows, heads * width]`.
    pub flat: Val,
    /// `[rows, heads]`.
    pub weights: Val,
    /// `[texts + 1]`, i32: the first row of each request, and behind the last one's how many.
    pub starts: Val,
    /// i32: how many entries of its text each row may read, for as many rows as a step may have.
    pub closed: Val,
}

fn refuse<T>(why: &'static str) -> (r: Result<T, EmitError>)
    ensures
        r is Err,
{
    Err(EmitError::Shape { at: "block-scores", why })
}

/// The queries cut by heads.
proof fn lemma_cut_by_heads(s: ScoreSizes, flat: HloMeaning, of: Element)
    requires
        s.heads * s.width <= u64::MAX && float_format(of),
        typed_as(flat, Ty { element: of, shape: seq![s.rows, (s.heads * s.width) as u64] }),
    ensures
        heads_cut(
            s,
            means::reshape(flat, Ty { element: of, shape: seq![s.rows, s.heads, s.width] }),
            flat,
        ),
{
    let (long, by) = ((s.heads * s.width) as u64, seq![s.rows, s.heads, s.width]);
    let query = means::reshape(flat, Ty { element: of, shape: by });
    assert forall|w: RunStart, c: int, t: int|
        w.exact && 0 <= t < s.rows implies #[trigger] query_in_heads(s, query, flat, (w, c), t) by {
        assert(flat(w).ty.shape == seq![s.rows, long] && flat(w).ty.element == of) by {
            reveal(typed_as);
        }
        assert forall|h: int, e: int|
            0 <= h < s.heads && 0 <= e < s.width implies #[trigger] number_at(
            query(w),
            c,
            (t, h),
            e,
        ) == cell(flat(w), c, t, h * s.width + e) by {
            let (width, heads) = (s.width as int, s.heads as int);
            lemma_flat_three(by, seq![t, h, e]);
            lemma_mul_inequality(h + 1, heads, width);
            lemma_mul_is_distributive_add_other_way(width, h, 1);
            lemma_mul_basics(width);
            lemma_mul_nonnegative(h, width);
            lemma_mul_is_distributive_add_other_way(width, t * heads, h);
            lemma_mul_is_associative(t, heads, width);
            lemma_two(s.rows, long, t, h * width + e);
        }
    }
    reveal(heads_cut);
}

/// What the rows ask, out of the step's tables: the queries cut by heads, the text of each row, and
/// how many entries it may read, for the step's `rows` rows of the `all` that the table has.
///
/// # Errors
/// A cut that the queries do not have, or a table with fewer rows.
fn brought(
    b: &mut ModuleBuilder,
    of: StepAsked,
    (rows, heads, width): (u64, u64, u64),
    (long, all): (u64, u64),
) -> (r: Result<SearchAsked, EmitError>)
    requires
        old(b).wf() && old(b).has(of.flat) && old(b).has(of.closed) && old(b).has(of.starts),
        long == heads * width && old(b).type_of(of.flat).shape == seq![rows, long],
        float_format(old(b).type_of(of.flat).element),
        old(b).type_of(of.closed).shape == seq![all],
    ensures
        final(b).grows(*old(b)),
        r matches Ok(a) ==> {
            let (was, now, e) = (*old(b), *final(b), old(b).type_of(of.flat).element);
            let s = ScoreSizes { rows, heads, width, places: 0 };
            let requests = (was.type_of(of.starts).shape[0] - 1) as u64;
            &&& a.weights == of.weights && now.has(a.query) && now.has(a.text) && now.has(a.closed)
            &&& was.type_of(of.starts) == line_of_i32((requests + 1) as u64)
            &&& now.type_of(a.query) == (Ty { element: e, shape: seq![rows, heads, width] })
            &&& heads_cut(s, now.m(a.query), was.m(of.flat))
            &&& now.type_of(a.text) == line_of_i32(rows) && now.m(a.text) == requests_found(
                was.m(of.starts),
                (rows, requests),
            )
            &&& now.type_of(a.closed) == (Ty {
                element: was.type_of(of.closed).element,
                shape: seq![rows],
            })
        },
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    let ghost was = *b;
    let query = b.reshape(of.flat, &[rows, heads, width])?;
    let text = requests_of(b, of.starts, rows)?;
    let closed = if all == rows {
        of.closed
    } else {
        b.slice(of.closed, 0, 0, rows)?
    };
    proof {
        let e = was.type_of(of.flat).element;
        let ty = Ty { element: e, shape: seq![rows, heads, width] };
        assert([rows, heads, width]@ =~= ty.shape && seq![rows, long].len() != ty.shape.len());
        was.lemma_typed_as(of.flat);
        lemma_cut_by_heads(ScoreSizes { rows, heads, width, places: 0 }, was.m(of.flat), e);
        assert(seq![all].update(0, (rows - 0) as u64) =~= seq![rows]);
        let now = *b;
        assert(now.has(query) && now.type_of(query) == ty);
        assert(now.m(query) == means::reshape(was.m(of.flat), ty));
        assert(now.has(text) && now.type_of(text) == line_of_i32(rows));
        assert(now.has(closed) && now.type_of(closed).shape == seq![rows]);
        assert(now.type_of(closed).element == was.type_of(of.closed).element);
    }
    Ok(SearchAsked { query, weights: of.weights, text, closed })
}

/// The cut of the queries asks nothing of the places.
proof fn lemma_cut_for_all(s: ScoreSizes, places: u64, query: HloMeaning, flat: HloMeaning)
    requires
        heads_cut(ScoreSizes { places: 0, ..s }, query, flat),
    ensures
        heads_cut(ScoreSizes { places, ..s }, query, flat),
{
    reveal(heads_cut);
    let (one, two) = (ScoreSizes { places: 0, ..s }, ScoreSizes { places, ..s });
    assert forall|w: RunStart, c: int, t: int|
        w.exact && 0 <= t < s.rows implies #[trigger] query_in_heads(
        two,
        query,
        flat,
        (w, c),
        t,
    ) by {
        assert(query_in_heads(one, query, flat, (w, c), t));
    }
}

/// **`coral/block-scores` of the chip's part**, `[rows, places]` in f32, for `heads` heads and
/// blocks of `block` positions; `many` rows are scored at a time. How long a block is changes
/// nothing in the text.
///
/// # Errors
/// Arrays that do not fit each other, parts that are not the chips, or rows that are not cut
/// evenly.
pub fn part_scores(
    b: &mut ModuleBuilder,
    index: SearchIndex,
    of: StepAsked,
    (heads, block): (u64, u64),
    many: u64,
) -> (r: Result<Val, EmitError>)
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    if !b.knows(of.flat) || !b.knows(of.weights) || !b.knows(of.starts) || !b.knows(of.closed)
        || !b.knows(index.codes) || !b.knows(index.lists) {
        return refuse("a value that the module does not have");
    }
    let (flat, codes) = (slice_to_vec(b.shape(of.flat)), slice_to_vec(b.shape(index.codes)));
    let (starts, lists) = (slice_to_vec(b.shape(of.starts)), slice_to_vec(b.shape(index.lists)));
    let all = slice_to_vec(b.shape(of.closed));
    if flat.len() != 2 || codes.len() != 3 || starts.len() != 1 || lists.len() != 2 || all.len()
        != 1 {
        return refuse("queries, an index or tables of another shape");
    }
    proof {
        assert(flat@ =~= seq![flat@[0], flat@[1]] && all@ =~= seq![all@[0]]);
    }
    let (rows, width, texts) = (flat[0], codes[2], lists[0]);
    let long = match heads.checked_mul(width) {
        Some(long) if long == flat[1] && 0 < width => long,
        _ => return refuse("queries that are not as many heads of an entry's width"),
    };
    if texts == 0 || texts == u64::MAX || starts[0] != texts + 1 || b.chips() != index.parts {
        return refuse("no first row for each text, or parts that are not the chips");
    }
    let (of_flat, of_weights) = (b.element(of.flat), b.element(of.weights));
    if !crate::ir::is_float(of_flat) || !crate::ir::is_float(of_weights) {
        return refuse("queries or weights that are no numbers of a float type");
    }
    b.has_right_books();
    let ghost was = *b;
    let asked = brought(b, of, (rows, heads, width), (long, all[0]))?;
    let (query, text, closed) = (asked.query, asked.text, asked.closed);
    let ghost mid = *b;
    let part = scored(b, index, asked, many)?;
    let (each, listed) = (codes[1], lists[1]);
    if index.parts == 0 {
        return refuse("no part");
    }
    let shape = slice_to_vec(b.shape(part.score));
    if shape.len() != 2 || shape[1] == u64::MAX {
        return refuse("no scores");
    }
    let note = PartScoresNote {
        heads,
        width,
        block,
        each,
        parts: index.parts,
        pages: listed / index.parts,
        places: shape[1],
        rows,
        texts,
        stored: codes[0],
        flat: of.flat,
        query,
        weights: of.weights,
        codes: index.codes,
        scales: index.scales,
        lists: index.lists,
        starts: of.starts,
        text,
        closed,
        seen: part.seen,
        score: part.score,
    };
    proof {
        let (s, z, now) = (note.sizes(), note.of_index(), b.values());
        lemma_cut_for_all(s, s.places, mid.m(query), was.m(of.flat));
        assert(mid.type_of(index.codes) == was.type_of(index.codes));
        assert(z == sizes_of(mid.type_of(index.codes), mid.type_of(index.lists), index.parts));
        assert(shape@ =~= s.all().shape);
        assert(s == sizes_scored(mid.type_of(query), z));
        vstd::arithmetic::div_mod::lemma_div_by_self(index.parts as int);
        assert(note.given(now) == given_of(mid, index, asked));
        assert(note.typed(now));
        assert(note.holds(now));
        assert(LoweringNote::PartScores(note).holds(now)) by {
            reveal(LoweringNote::holds);
        }
    }
    b.note(LoweringNote::PartScores(note));
    Ok(part.score)
}

/// The note of a count is true, where the value counts the places that the scores' note names.
proof fn lemma_count_noted(n: PartCountNote, now: ModuleValues, was: ModuleValues)
    requires
        n.of.holds(was) && now.keep(was) && now.has(n.value),
        ({
            let places = was.ty(n.of.seen).shape;
            &&& places[1] <= 0x100_0000
            &&& now.ty(n.value) == (Ty { element: Element::F32, shape: seq![places[0], 1] })
            &&& (now.m)(n.value) == counted_up((was.m)(n.of.seen), (places[0], places[1]))
        }),
    ensures
        LoweringNote::PartCount(n).holds(now),
{
    n.of.lemma_kept(now, was);
    assert(was.has(n.of.seen) && was.ty(n.of.seen).shape == seq![n.of.rows, n.of.places]);
    assert((now.m)(n.of.seen) == (was.m)(n.of.seen)) by {
        reveal(ModuleValues::keep);
    }
    reveal(LoweringNote::holds);
}

/// **`coral/entries-of-part` of the chip's part**, `[rows, 1]`, a whole number in f32: how many
/// entries the part has whose scores note `at` is of.
///
/// # Errors
/// No such note, or more places than an f32 counts.
pub fn part_count(b: &mut ModuleBuilder, at: usize) -> (r: Result<Val, EmitError>)
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    b.has_right_books();
    let of = match b.note_at(at) {
        Some(LoweringNote::PartScores(of)) => *of,
        _ => return refuse("a count of a part without its scores"),
    };
    let ghost was = *b;
    let value = entries_of_part(b, of.seen)?;
    let note = PartCountNote { of, value };
    proof {
        assert(of.holds(was.values())) by {
            reveal(LoweringNote::holds);
        }
        b.lemma_values_kept(was);
        lemma_count_noted(note, b.values(), was.values());
    }
    b.note(LoweringNote::PartCount(note));
    Ok(value)
}

} // verus!
