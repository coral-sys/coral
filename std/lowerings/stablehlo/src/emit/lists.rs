//! **The entries of a text by their parts, as the nodes of the plan have them**: how many entries a
//! part has ([`entries_of_part`], `coral/entries-of-part`), and the choice among all parts
//! ([`choice_by_scores`]). The choice takes one list for each part, its scores ([`super::search`])
//! with their number at the end, and goes by the lists alone: one exchange gives each chip all
//! parts' lists of its own rows, and for those it chooses by itself ([`super::chosen`]). So the
//! nodes share nothing that the plan does not say.
#[cfg(verus_keep_ghost)]
use crate::builder::sliced_from;
use crate::builder::{same_shape, ModuleBuilder};
use crate::checked::note::LoweringNote;
use crate::emit::chosen::{chosen, Taken};
use crate::ir::{Element, Fold, Number, Order, Val};
#[cfg(verus_keep_ghost)]
use crate::ir::Ty;
#[cfg(verus_keep_ghost)]
use crate::meaning::means;
use crate::layout::Cut;
#[cfg(verus_keep_ghost)]
use crate::proofs::{
    choice_at_home::*, counted_list::*, fronts::lines::long_of, joins::joins,
    norm::lemma_one_line_left, request_found::*, rows_stand::*,
};
use crate::proofs::operators::ProvedOperator;
use crate::why::EmitError;
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::attr_words;
#[cfg(verus_keep_ghost)]
use coral_op_dense::choice_by_scores::ChoiceByScores;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::{
    div_mod::{lemma_div_by_multiple, lemma_fundamental_div_mod},
    mul::lemma_mul_is_commutative,
};
use vstd::prelude::*;
use vstd::slice::slice_to_vec;

#[cfg(test)]
mod tests;

verus! {

/// The most places of a list: an f32 has every whole number up to here, so the number at a list's
/// end is exact.
const MOST: u64 = 0x100_0000;

/// The most places of all parts' lists that one choice goes over.
const ALL: u64 = 0x10_0000;

fn refuse<T>(at: &'static str, why: &'static str) -> (r: Result<T, EmitError>)
    ensures
        r is Err,
{
    Err(EmitError::Shape { at, why })
}

/// `coral/entries-of-part` for the chip's part: of each row how many of its places have an entry,
/// `[rows, 1]`, a whole number in f32. `seen` has a truth for each row and place.
///
/// # Errors
/// No truth for each row and place, or more places than an f32 counts.
pub fn entries_of_part(b: &mut ModuleBuilder, seen: Val) -> (r: Result<Val, EmitError>)
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        old(b).wf() ==> (r matches Ok(v) ==> {
            let (rows, places) = (old(b).type_of(seen).shape[0], old(b).type_of(seen).shape[1]);
            &&& old(b).has(seen) && old(b).type_of(seen).shape == seq![rows, places] && places
                <= 0x100_0000
            &&& final(b).has_as(
                v,
                Ty { element: Element::F32, shape: seq![rows, 1] },
                counted_up(old(b).m(seen), (rows, places)),
            )
        }),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    let at = "entries-of-part";
    if !b.knows(seen) {
        return refuse(at, "a value that the module does not have");
    }
    let shape = slice_to_vec(b.shape(seen));
    if shape.len() != 2 || !matches!(b.element(seen), Element::Bool) {
        return refuse(at, "not a truth for each row and place");
    }
    if shape[1] > MOST {
        return refuse(at, "more places than an f32 counts one by one");
    }
    let ghost was = *b;
    let ghost (rows, places) = (shape@[0], shape@[1]);
    let one = b.constant(Number::Int(1), Element::I32, &shape)?;
    let none = b.constant(Number::Int(0), Element::I32, &shape)?;
    let there = b.select(seen, one, none)?;
    let ghost m_there = b.m(there);
    let many = b.reduce(Fold::Add, there, &[1])?;
    let many = b.convert(many, Element::F32)?;
    let many = b.reshape(many, &[shape[0], 1])?;
    proof {
        if was.wf() {
            let one = seq![rows, 1u64];
            assert(shape@ =~= seq![rows, places]);
            assert([1usize]@ =~= seq![1usize] && [rows, 1u64]@ =~= one);
            lemma_one_line_left(rows, places);
            assert(seq![rows].len() != one.len());
            assert(m_there == ones_of(was.m(seen), (rows, places)));
            assert(b.m(many) == counted_up(was.m(seen), (rows, places)));
        }
    }
    Ok(many)
}

/// The request of each of the step's `rows` rows, `[rows]` in i32: how many end at or before it.
/// `starts` says where each begins and, at its end, where the last one ends. Of a row behind the
/// last request nothing is said.
///
/// # Errors
/// No such table.
pub fn requests_of(b: &mut ModuleBuilder, starts: Val, rows: u64) -> (r: Result<Val, EmitError>)
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        old(b).wf() ==> (r matches Ok(v) ==> {
            let requests = (old(b).type_of(starts).shape[0] - 1) as u64;
            &&& old(b).has(starts) && 0 < requests < u64::MAX
            &&& old(b).type_of(starts) == line_of_i32((requests + 1) as u64)
            &&& final(b).has_as(
                v,
                line_of_i32(rows),
                requests_found(old(b).m(starts), (rows, requests)),
            )
        }),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    let at = "block-scores";
    if !b.knows(starts) {
        return refuse(at, "a value that the module does not have");
    }
    let shape = slice_to_vec(b.shape(starts));
    if shape.len() != 1 || shape[0] < 2 || !matches!(b.element(starts), Element::I32) {
        return refuse(at, "no table of where each request begins");
    }
    let ghost was = *b;
    let requests = shape[0] - 1;
    let laid = [rows, requests];
    let ends = b.slice(starts, 0, 1, shape[0])?;
    let ghost m_ends = b.m(ends);
    let ends = b.broadcast(ends, &laid, &[1])?;
    let row = b.iota(Element::I32, &laid, 0)?;
    let over = b.compare(Order::Le, ends, row)?;
    let one = b.constant(Number::Int(1), Element::I32, &laid)?;
    let none = b.constant(Number::Int(0), Element::I32, &laid)?;
    let over = b.select(over, one, none)?;
    let ghost m_over = b.m(over);
    let made = b.reduce(Fold::Add, over, &[1])?;
    proof {
        if was.wf() {
            let t = was.type_of(starts);
            lemma_one_line_left(rows, requests);
            assert(laid@ =~= seq![rows, requests] && [1usize]@ =~= seq![1usize]);
            assert(t.shape =~= line_of_i32((requests + 1) as u64).shape);
            assert(t.shape.update(0, requests) =~= seq![requests]);
            assert(sliced_from(1, 0, 1) =~= seq![1u64]);
            assert(m_ends == means::slice(seq![1u64], was.m(starts), line_of_i32(requests)));
            assert(m_over == ended_before(was.m(starts), (rows, requests)));
        }
    }
    Ok(made)
}

/// Every chip sends chip `c` its part's lists of the rows `c * own` to `c * own + own - 1`. Gives
/// the scores that lie there, `[own, places of all parts]` in f32, the parts one behind the other,
/// and which of the places have an entry.
fn lists_at_home(b: &mut ModuleBuilder, list: Val, (own, places, parts): (u64, u64, u64)) -> (r:
    Result<(Val, Val), EmitError>)
    requires
        ({
            let s = HomeSizes { own, pages: (places / 32) as u64, parts };
            s.fit() && s.places() == places
        }),
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        ({
            let s = HomeSizes { own, pages: (places / 32) as u64, parts };
            old(b).wf() && old(b).has(list) && old(b).type_of(list) == long_of(
                Element::F32,
                s.rows(),
                (places + 1) as u64,
            ) ==> (r matches Ok((score, there)) ==> {
                &&& final(b).has_as(
                    score,
                    long_of(Element::F32, own, s.all()),
                    scores_by(old(b).m(list), s),
                )
                &&& final(b).has_as(
                    there,
                    long_of(Element::Bool, own, s.all()),
                    there_by(old(b).m(list), s),
                )
            })
        }),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    let ghost s = HomeSizes { own, pages: (places / 32) as u64, parts };
    proof {
        lemma_sizes(s);
        lemma_sizes_of(s, (s.rows(), places, s.all()));
    }
    let all = parts * places;
    proof {
        let rows = s.rows();
        lemma_div_by_multiple(own as int, parts as int);
        assert([own, parts, (places + 1) as u64]@ =~= seq![own, parts, (places + 1) as u64]);
        assert([own, all]@ =~= seq![own, all] && [own, parts]@ =~= seq![own, parts]);
        assert([own, parts, places]@ =~= seq![own, parts, places]);
        assert([0usize, 1usize]@ =~= seq![0usize, 1usize]);
        let (wide, deep) = (seq![own, s.wide()], seq![own, parts, (places + 1) as u64]);
        assert(deep.update(2, places) =~= seq![own, parts, places]);
        assert(deep.update(2, 1u64) =~= seq![own, parts, 1u64]);
        assert(deep.len() != wide.len() && deep.len() != seq![own, all].len());
        assert(seq![rows, (places + 1) as u64].update(0, own).update(1, s.wide()) =~= wide);
    }
    let lists = b.all_to_all(list, Cut { axis: 1, parts }, 0)?;
    let lists = b.reshape(lists, &[own, parts, places + 1])?;
    let score = b.slice(lists, 2, 0, places)?;
    let score = b.reshape(score, &[own, all])?;
    let many = b.slice(lists, 2, places, places + 1)?;
    let many = b.reshape(many, &[own, parts])?;
    let laid = [own, parts, places];
    let many = b.broadcast(many, &laid, &[0, 1])?;
    let place = b.iota(Element::I32, &laid, 2)?;
    let place = b.convert(place, Element::F32)?;
    let there = b.compare(Order::Lt, place, many)?;
    let there = b.reshape(there, &[own, all])?;
    Ok((score, there))
}

/// The sizes of a choice with these words for `rows` rows on `chips` chips: the rows of a chip, how
/// many entries are taken, the places of a part, the parts.
fn sizes_of_choice(words: &[u64], rows: u64, chips: u64) -> (r: Result<
    (u64, u64, u64, u64),
    EmitError,
>)
    ensures
        r matches Ok((own, most, places, parts)) ==> {
            let s = HomeSizes { own, pages: (places / 32) as u64, parts };
            &&& words@.len() == 4 && words@ == seq![parts, most, 32, places]
            &&& s.fit() && s.places() == places && s.rows() == rows && parts == chips
            &&& 1 <= most <= i32::MAX && places <= MOST
        },
{
    let at = "choice-by-scores";
    if words.len() != 4 || words[2] != 32 {
        return refuse(at, "not four words, or runs of another length than 32");
    }
    let (parts, most, places) = (words[0], words[1], words[3]);
    if parts != chips || places == 0 || places > MOST {
        return refuse(at, "not a part for each chip, or places that no f32 counts");
    }
    if !places.is_multiple_of(32) || most == 0 || most > i32::MAX as u64 {
        return refuse(at, "no whole runs of 32, or no entry to take, or more than an i32 counts");
    }
    let all = match parts.checked_mul(places) {
        Some(all) => all,
        None => return refuse(at, "more places in all than there are numbers"),
    };
    if parts < 2 || all > ALL {
        return refuse(at, "one part alone, or more places in all than the cut counts");
    }
    if !rows.is_multiple_of(parts) {
        return refuse(at, "rows that the chips do not divide");
    }
    let own = rows / parts;
    proof {
        let s = HomeSizes { own, pages: (places / 32) as u64, parts };
        lemma_fundamental_div_mod(rows as int, parts as int);
        lemma_fundamental_div_mod(places as int, 32);
        lemma_mul_is_commutative(parts as int, own as int);
        lemma_sizes_of(s, (rows, places, all));
        assert(words@ =~= seq![parts, most, 32, places]);
    }
    Ok((own, most, places, parts))
}

/// The note that `value` is the choice with these words of all chips' lists.
fn notes_choice(b: &mut ModuleBuilder, words: &[u64], rows: u64, (list, value): (Val, Val))
    requires
        old(b).wf() && old(b).has(list) && old(b).has(value),
        old(b).type_of(value).shape.len() == 2 && old(b).type_of(value).shape[0] == rows,
        joins::<ChoiceByScores>(
            attr_words(words@),
            old(b).on() as int,
            rows as int,
            old(b).m(list),
            old(b).m(value),
        ),
    ensures
        final(b).grows(*old(b)),
{
    let note = LoweringNote::Joined {
        of: ProvedOperator::ChoiceByScores,
        words: slice_to_vec(words),
        rows,
        parts: list,
        value,
    };
    assert(note.holds(b.values())) by {
        reveal(LoweringNote::holds);
    }
    b.note(note);
}

/// `coral/choice-by-scores` with these words, `[rows, runs of all parts]` in u32, the same on every
/// chip, and noted as that. `list` is the chip's own part's, `[rows, places + 1]` in f32.
///
/// Chip `c` chooses for the rows from `c * rows / parts` on, `rows / parts` of them: every chip
/// sends it its part's lists of these rows, and they lie there in the order of the parts.
///
/// # Errors
/// Words that do not fit the chips or the list; rows that the chips do not divide; one part alone;
/// or more than 2^20 places in all, which the cut's numbers do not hold.
pub fn choice_by_scores(b: &mut ModuleBuilder, words: &[u64], rows: u64, list: Val) -> (r: Result<
    Val,
    EmitError,
>)
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    let at = "choice-by-scores";
    b.has_right_books();
    let (own, most, places, parts) = sizes_of_choice(words, rows, b.chips())?;
    if !b.knows(list) {
        return refuse(at, "a value that the module does not have");
    }
    if !same_shape(b.shape(list), &[rows, places + 1]) || !matches!(b.element(list), Element::F32) {
        return refuse(at, "not a list in f32 of the places and one number more for each row");
    }
    let ghost was = *b;
    let ghost s = HomeSizes { own, pages: (places / 32) as u64, parts };
    proof {
        lemma_sizes(s);
        lemma_sizes_of(s, (rows, places, s.all()));
        assert(was.type_of(list).shape =~= seq![rows, (places + 1) as u64]);
    }
    let (score, there) = lists_at_home(b, list, (own, places, parts))?;
    let value = chosen(b, score, there, Taken { most, parts })?;
    proof {
        if was.wf() {
            was.lemma_typed_as(list);
            lemma_home_joins(was.m(list), s, most as nat);
            assert(attr_words(words@) =~= words_of_choice(s, most as nat));
        }
    }
    notes_choice(b, words, rows, (list, value));
    Ok(value)
}

} // verus!
