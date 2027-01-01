//! Operators that move numbers and compute none: the result has the elements of an input, in its
//! element type.
use super::super::{have_all, OperatorInput};
#[cfg(verus_keep_ghost)]
use super::super::{all_had, meanings};
use super::{flat_value, refuse, row_value, times};
#[cfg(verus_keep_ghost)]
use crate::builder::{alike, together};
use crate::builder::{same_element, same_shape, ModuleBuilder};
use crate::checked::note::LoweringNote;
use crate::ir::{BinaryOperation, Element, Number, Order, Val};
#[cfg(verus_keep_ghost)]
use crate::ir::Ty;
#[cfg(verus_keep_ghost)]
use crate::meaning::{means, RunStart};
#[cfg(verus_keep_ghost)]
use crate::proofs::{feed::*, lookup::*, moves::*, norm::*, rows::*};
use crate::why::EmitError;
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::attr_words;
#[cfg(verus_keep_ghost)]
use coral_op_dense::{
    copy::{width_upto, Concat, Lookup, RepeatSlice, Slice},
    feed_token::FeedToken,
};
use vstd::prelude::*;
use vstd::slice::slice_to_vec;

verus! {

/// `coral/lookup`, words places, rows, width: the table's row at each number, and zeros where the
/// number is outside the table.
pub fn lookup(b: &mut ModuleBuilder, words: &[u64], rows: u64, inputs: &[OperatorInput]) -> (r:
    Result<Val, EmitError>)
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        old(b).wf() ==> (r matches Ok(v) ==> {
            let (numbers, table) = (inputs@[0].val(), inputs@[1].val());
            let s = LookupSizes { rows, places: words@[0], entries: words@[1], width: words@[2] };
            &&& words@.len() == 3 && inputs@.len() == 2
            &&& final(b).has(v) && final(b).type_of(v) == (Ty {
                element: old(b).type_of(table).element,
                shape: seq![rows, (words@[0] * words@[2]) as u64],
            })
            &&& looks_up(final(b).m(v), old(b).m(numbers), old(b).m(table), s)
            &&& lowers::<Lookup>(
                attr_words(words@),
                rows as int,
                meanings(*old(b), inputs@),
                final(b).m(v),
            )
        }),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    if words.len() != 3 || inputs.len() != 2 {
        return refuse("lookup", "not three words and two inputs");
    }
    let (places, entries, width) = (words[0], words[1], words[2]);
    let ghost was = *b;
    let ghost s = LookupSizes { rows, places, entries, width };
    let numbers = row_value(b, "lookup", inputs[0], rows, places)?;
    let table = flat_value(b, "lookup", inputs[1], &[entries, width])?;
    let integer = matches!(b.element(numbers), Element::I32 | Element::I64);
    if !integer || entries > i32::MAX as u64 {
        return refuse(
            "lookup",
            "row numbers that are no i32 or i64, or a table of more rows than an i32 counts",
        );
    }
    let all = times("lookup", &[rows, places])?;
    let each = b.reshape(numbers, &[all])?;
    let ghost m_each = b.m(each);
    let inside = within(b, each, entries)?;
    let ghost m_inside = b.m(inside);
    let inside = b.broadcast(inside, &[all, width], &[0])?;
    // A number outside the table takes some row of it here, which is not used.
    let at = b.convert(each, Element::I32)?;
    let ghost m_at = b.m(at);
    let found = b.take_rows(table, at)?;
    let zeros = b.constant(Number::Int(0), b.element(table), &[all, width])?;
    let result = b.select(inside, found, zeros)?;
    let ghost m_lines = b.m(result);
    let length = times("lookup", &[places, width])?;
    let made = b.reshape(result, &[rows, length])?;
    proof {
        if was.wf() {
            lemma_sizes(rows, places);
            lemma_sizes(places, width);
            let to = (was.type_of(numbers), was.type_of(table));
            assert([all]@ =~= seq![all] && [0usize]@ =~= seq![0usize]);
            assert([all, width]@ =~= seq![all, width]);
            assert([entries, width]@ =~= seq![entries, width]);
            assert([rows, length]@ =~= rows_of(rows, places, width));
            assert(seq![all] + seq![entries, width].skip(1) =~= seq![all, width]);
            assert(to.0.shape.len() != seq![all].len());
            was.lemma_typed_as(numbers);
            was.lemma_typed_as(table);
            b.lemma_typed_as(each);
            b.lemma_typed_as(at);
            b.lemma_typed_as(result);
            b.lemma_typed_as(made);
            let v = LookupValues {
                numbers: was.m(numbers),
                table: was.m(table),
                each: m_each,
                inside: m_inside,
                at: m_at,
                lines: m_lines,
                out: b.m(made),
            };
            lemma_looked_up(v, s, to);
            let ws = attr_words(words@);
            assert(ws =~= seq![places as nat, entries as nat, width as nat]);
            lemma_lookup(ws, s, (v.numbers, v.table, v.out), to);
            assert(meanings(was, inputs@) =~= seq![
                OperandMeaning::Rows(v.numbers),
                OperandMeaning::Flat(v.table),
            ]);
        }
    }
    Ok(made)
}

/// The largest vocabulary that `coral/feed-word` has.
const MOST_TOKENS: u64 = 0x40_0000;

/// `coral/feed-word`, words vocab: the token that each of `rows` rows takes in, `[rows, 1]` in i32,
/// one on all chips. `given`: the host's token `leaf`, `[rows, 1]` in i32; the last step's pick
/// `fed`, `[rows, 1]` in i64; and the word `has`, `[rows]`. It is the pick where the word is not 0,
/// else the host's. **Each is the first chip's**: what another chip has in the place of the picks
/// means nothing.
///
/// **It is a token of the vocabulary whatever they hold**: 0 stands for every other number. A
/// sampler gives -1 or -2 where it chose none, and the host puts a filler where it leaves the token
/// to the chips. Only the chips have seen such a pick when the next step starts, and nothing else
/// keeps it from the embedding.
///
/// # Errors
/// Inputs that do not fit.
pub(crate) fn feed_word(
    b: &mut ModuleBuilder,
    words: &[u64],
    rows: u64,
    given: (Val, Val, Val),
) -> (r: Result<Val, EmitError>)
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        old(b).wf() ==> (r matches Ok(v) ==> {
            let of = FedValues {
                leaf: old(b).m(given.0),
                picks: old(b).m(given.1),
                has: old(b).m(given.2),
            };
            &&& final(b).has(v) && final(b).type_of(v) == (Ty {
                element: Element::I32,
                shape: seq![rows, 1],
            })
            &&& lowers::<FeedToken>(
                attr_words(words@),
                rows as int,
                feed_operands(old(b).on() as int, of),
                final(b).m(v),
            )
            &&& in_vocabulary(final(b).m(v), of, old(b).on() as int, words@[0] as int, rows as int)
        }),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    let (leaf, fed, has) = given;
    b.has_right_books();
    let ghost was = *b;
    if words.len() != 1 {
        return refuse("feed-word", "not one word");
    }
    let vocab = words[0];
    if vocab == 0 || vocab > MOST_TOKENS {
        return refuse("feed-word", "no vocabulary, or a larger one than the operator has");
    }
    if !b.knows(leaf) || !b.knows(fed) || !b.knows(has) {
        return refuse("feed-word", "tokens that the module has not");
    }
    let whole = same_element(b.element(leaf), Element::I32) && same_element(
        b.element(fed),
        Element::I64,
    );
    if !whole || !same_element(b.element(has), Element::I32) {
        return refuse("feed-word", "tokens or words of another type");
    }
    let one_each = [rows, 1];
    if !same_shape(b.shape(leaf), &one_each) || !same_shape(b.shape(fed), &one_each) || !same_shape(
        b.shape(has),
        &[rows],
    ) {
        return refuse("feed-word", "not one token a row");
    }
    let is_fed = b.reshape(has, &one_each)?;
    let zero = b.constant(Number::Int(0), Element::I32, &one_each)?;
    let by_chip = b.compare(Order::Ne, is_fed, zero)?;
    let wide = b.convert(leaf, Element::I64)?;
    let token = b.select(by_chip, fed, wide)?;
    let ghost m_token = b.m(token);
    let is_token = within(b, token, vocab)?;
    let ghost m_inside = b.m(is_token);
    let first = b.constant(Number::Int(0), Element::I64, &one_each)?;
    let token = b.select(is_token, token, first)?;
    let made = b.convert(token, Element::I32)?;
    let ghost m_made = b.m(made);
    let all = b.given_by_the_first_chip(made)?;
    proof {
        if was.wf() {
            let of = FedValues { leaf: was.m(leaf), picks: was.m(fed), has: was.m(has) };
            assert(one_each@ =~= seq![rows, 1]);
            assert([rows]@ =~= seq![rows]);
            assert(seq![rows].len() != seq![rows, 1u64].len());
            was.lemma_typed_as(leaf);
            was.lemma_typed_as(fed);
            was.lemma_typed_as(has);
            b.lemma_typed_as(made);
            b.lemma_typed_as(all);
            assert(m_token == chosen(of, seq![rows, 1]));
            assert(m_made == as_token(m_token, m_inside, seq![rows, 1]));
            lemma_takes_tokens(of, m_inside, vocab, rows);
            assert(attr_words(words@) =~= seq![vocab as nat]);
            lemma_in_vocabulary(of, m_made, b.m(all), was.on() as int, vocab, rows);
            lemma_feed_token(
                attr_words(words@),
                of,
                m_made,
                b.m(all),
                was.on() as int,
                vocab,
                rows,
            );
        }
    }
    let note = LoweringNote::Fed {
        words: slice_to_vec(words),
        rows,
        leaf,
        picks: fed,
        has,
        value: all,
    };
    proof {
        reveal(LoweringNote::holds);
        let (token, pick) = (
            Ty { element: Element::I32, shape: seq![rows, 1] },
            Ty { element: Element::I64, shape: seq![rows, 1] },
        );
        assert(was.type_of(leaf) == token && was.type_of(fed) == pick);
        assert(was.type_of(has) == (Ty { element: Element::I32, shape: seq![rows] }));
    }
    b.note(note);
    Ok(all)
}

/// Whether each integer of `x` is one of `0..end`.
///
/// # Errors
/// `end` is over what fits in an i32.
pub fn within(b: &mut ModuleBuilder, x: Val, end: u64) -> (r: Result<Val, EmitError>)
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        old(b).wf() && old(b).has(x) && (old(b).type_of(x).element is I32 || old(b).type_of(
            x,
        ).element is I64) ==> (r matches Ok(v) ==> {
            &&& final(b).has(v) && final(b).type_of(v) == (Ty {
                element: Element::Bool,
                shape: old(b).type_of(x).shape,
            })
            &&& tells_inside(final(b).m(v), old(b).m(x), end as int)
        }),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    if end > i32::MAX as u64 {
        return refuse("within", "an end over what an i32 holds");
    }
    let element = b.element(x);
    let shape = slice_to_vec(b.shape(x));
    let zero = b.constant(Number::Int(0), element, &shape)?;
    let end_of_each = b.constant(Number::Int(end as i64), element, &shape)?;
    let from_zero = b.compare(Order::Ge, x, zero)?;
    let below = b.compare(Order::Lt, x, end_of_each)?;
    let r = b.binary(BinaryOperation::And, from_zero, below);
    proof {
        if r is Ok && old(b).wf() && old(b).has(x) && (old(b).type_of(x).element is I32 || old(
            b,
        ).type_of(x).element is I64) {
            lemma_tells_inside(old(b).m(x), old(b).type_of(x), end);
        }
    }
    r
}

/// `coral/slice`, words rows, columns, first, count: columns `first .. first + count` of each row.
pub fn slice(b: &mut ModuleBuilder, words: &[u64], rows: u64, inputs: &[OperatorInput]) -> (r:
    Result<Val, EmitError>)
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        old(b).wf() ==> (r matches Ok(v) ==> {
            let xs = seq![old(b).m(inputs@[0].val())];
            let long = words@[0] * words@[3];
            &&& words@.len() == 4 && inputs@.len() == 1
            &&& final(b).has(v) && final(b).type_of(v) == (Ty {
                element: old(b).type_of(inputs@[0].val()).element,
                shape: seq![rows, long as u64],
            })
            &&& words@[2] + words@[3] <= words@[1] && long <= u64::MAX
            &&& moved(
                final(b).m(v),
                xs,
                rows as int,
                long,
                run_from(words@[1] as int, words@[2] as int, words@[3] as int),
            )
            &&& moves::<Slice>(attr_words(words@), rows as int, xs, final(b).m(v))
            &&& lowers::<Slice>(
                attr_words(words@),
                rows as int,
                meanings(*old(b), inputs@),
                final(b).m(v),
            )
        }),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    if words.len() != 4 || inputs.len() != 1 {
        return refuse("slice", "not four words and one input");
    }
    let (lines, columns, first, some) = (words[0], words[1], words[2], words[3]);
    let Some(end) = first.checked_add(some) else {
        return refuse("slice", "a run that ends past every row");
    };
    let ghost was = *b;
    let x = row_value(b, "slice", inputs[0], rows, times("slice", &[lines, columns])?)?;
    let all = times("slice", &[rows, lines])?;
    let in_lines = b.reshape(x, &[all, columns])?;
    let ghost m_lines = b.m(in_lines);
    let part = b.slice(in_lines, 1, first, end)?;
    let ghost m_part = b.m(part);
    let length = times("slice", &[lines, some])?;
    let made = b.reshape(part, &[rows, length])?;
    proof {
        if was.wf() {
            lemma_sizes(lines, columns);
            lemma_sizes(rows, lines);
            lemma_sizes(lines, some);
            assert([all, columns]@ =~= lines_shape(rows, lines, columns));
            assert([rows, length]@ =~= rows_of(rows, lines, some));
            assert(lines_shape(rows, lines, columns).update(1, (end - first) as u64)
                =~= lines_shape(rows, lines, some));
            was.lemma_typed_as(x);
            b.lemma_typed_as(in_lines);
            b.lemma_typed_as(part);
            b.lemma_typed_as(made);
            let (element, to) = (was.type_of(x).element, b.type_of(made));
            assert(was.type_of(x).shape == rows_of(rows, lines, columns));
            assert(was.type_of(x) == (Ty { element, shape: rows_of(rows, lines, columns) }));
            lemma_sliced(
                SliceValues { x: was.m(x), lines: m_lines, part: m_part, out: b.m(made) },
                LinedRows { rows, places: lines, width: columns },
                first,
                some,
                element,
            );
            let ws = attr_words(words@);
            lemma_slice_picks(ws);
            reveal(typed_as);
            lemma_moves::<Slice>(
                ws,
                rows as int,
                seq![was.m(x)],
                b.m(made),
                to,
                run_from(columns as int, first as int, some as int),
            );
            assert(meanings(was, inputs@) =~= as_rows(seq![was.m(x)]));
        }
    }
    Ok(made)
}

/// `coral/repeat-slice`, words width, start, length, times: elements `start .. start + length`, so
/// many times one behind the other.
pub fn repeat_slice(
    b: &mut ModuleBuilder,
    words: &[u64],
    rows: u64,
    inputs: &[OperatorInput],
) -> (r: Result<Val, EmitError>)
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        old(b).wf() ==> (r matches Ok(v) ==> {
            let xs = seq![old(b).m(inputs@[0].val())];
            let long = words@[3] * words@[2];
            &&& words@.len() == 4 && inputs@.len() == 1
            &&& final(b).has(v) && final(b).type_of(v) == (Ty {
                element: old(b).type_of(inputs@[0].val()).element,
                shape: seq![rows, long as u64],
            })
            &&& moved(
                final(b).m(v),
                xs,
                rows as int,
                long,
                run_again(words@[1] as int, words@[2] as int),
            )
            &&& moves::<RepeatSlice>(attr_words(words@), rows as int, xs, final(b).m(v))
            &&& lowers::<RepeatSlice>(
                attr_words(words@),
                rows as int,
                meanings(*old(b), inputs@),
                final(b).m(v),
            )
        }),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    if words.len() != 4 || inputs.len() != 1 {
        return refuse("repeat-slice", "not four words and one input");
    }
    let (width, start, length, copies) = (words[0], words[1], words[2], words[3]);
    let Some(end) = start.checked_add(length) else {
        return refuse("repeat-slice", "a run that ends past every row");
    };
    let ghost was = *b;
    let x = row_value(b, "repeat-slice", inputs[0], rows, width)?;
    let part = b.slice(x, 1, start, end)?;
    let ghost m_part = b.m(part);
    let all = b.broadcast(part, &[rows, copies, length], &[0, 2])?;
    let ghost m_all = b.m(all);
    let long = times("repeat-slice", &[copies, length])?;
    let made = b.reshape(all, &[rows, long])?;
    proof {
        if was.wf() {
            lemma_sizes(copies, length);
            assert([rows, copies, length]@ =~= copies_shape(rows, copies, length));
            assert([0usize, 2usize]@ =~= seq![0usize, 2usize]);
            assert([rows, long]@ =~= rows_of(rows, copies, length));
            assert(copies_shape(rows, copies, length).len() != rows_of(rows, copies, length).len());
            assert(seq![rows, width].update(1, (end - start) as u64) =~= seq![rows, length]);
            was.lemma_typed_as(x);
            b.lemma_typed_as(all);
            b.lemma_typed_as(made);
            let (element, to) = (was.type_of(x).element, b.type_of(made));
            assert(was.type_of(x) == (Ty { element, shape: seq![rows, width] }));
            lemma_repeated(
                RepeatValues { x: was.m(x), part: m_part, all: m_all, out: b.m(made) },
                rows,
                (width, start, length, copies),
                element,
            );
            let ws = attr_words(words@);
            lemma_repeat_picks(ws);
            reveal(typed_as);
            lemma_moves::<RepeatSlice>(
                ws,
                rows as int,
                seq![was.m(x)],
                b.m(made),
                to,
                run_again(start as int, length as int),
            );
            assert(meanings(was, inputs@) =~= as_rows(seq![was.m(x)]));
        }
    }
    Ok(made)
}

/// Each input `[rows, places * width]` as lines, one a place, with its own width.
fn as_lines(
    b: &mut ModuleBuilder,
    words: &[u64],
    rows: u64,
    all: u64,
    inputs: &[OperatorInput],
) -> (r: Result<Vec<Val>, EmitError>)
    requires
        words@.len() == inputs@.len() + 1,
        all == rows * words@[0],
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        old(b).wf() && all_had(*old(b), inputs@) ==> (r matches Ok(parts) ==> {
            &&& parts@.len() == inputs@.len()
            &&& forall|k: int|
                0 <= k < inputs@.len() ==> #[trigger] is_lined(
                    *old(b),
                    *final(b),
                    inputs@[k],
                    parts@[k],
                    (rows, words@[0], words@[k + 1]),
                )
        }),
{
    let ghost was = *b;
    let mut parts: Vec<Val> = Vec::new();
    let mut k: usize = 0;
    proof {
        b.lemma_keeps_itself();
    }
    while k < inputs.len()
        invariant
            k <= inputs@.len(),
            words@.len() == inputs@.len() + 1,
            all == rows * words@[0],
            was == *old(b),
            parts@.len() == k,
            was.wf() ==> b.grows(was),
            was.wf() && all_had(was, inputs@) ==> forall|j: int|
                0 <= j < k ==> #[trigger] is_lined(
                    was,
                    *b,
                    inputs@[j],
                    parts@[j],
                    (rows, words@[0], words@[j + 1]),
                ),
        decreases inputs@.len() - k,
    {
        broadcast use {
            ModuleBuilder::lemma_keeps,
            ModuleBuilder::lemma_keeps_itself,
            ModuleBuilder::lemma_keeps_through,
        };

        let width = words[k + 1];
        let ghost before = *b;
        let ghost had = parts@;
        let x = row_value(b, "concat", inputs[k], rows, times("concat", &[words[0], width])?)?;
        let part = b.reshape(x, &[all, width])?;
        parts.push(part);
        proof {
            if was.wf() {
                b.lemma_keeps_through(before, was);
                if all_had(was, inputs@) {
                    lemma_sizes(words@[0], width);
                    lemma_sizes(rows, words@[0]);
                    assert([all, width]@ =~= lines_shape(rows, words@[0], width));
                    assert(was.has(x)) by {
                        reveal(all_had);
                        assert(was.has(inputs@[k as int].val()));
                    }
                    lemma_lined(was, before, *b, inputs@[k as int], part, (rows, words@[0], width));
                    assert forall|j: int| 0 <= j < k + 1 implies #[trigger] is_lined(
                        was,
                        *b,
                        inputs@[j],
                        parts@[j],
                        (rows, words@[0], words@[j + 1]),
                    ) by {
                        if j < k {
                            assert(parts@[j] == had[j]);
                            assert(is_lined(
                                was,
                                before,
                                inputs@[j],
                                had[j],
                                (rows, words@[0], words@[j + 1]),
                            ));
                            reveal(is_lined);
                            b.lemma_keeps(before, had[j]);
                        }
                    }
                }
            }
        }
        k += 1;
    }
    Ok(parts)
}

/// `coral/concat`, words places and one width an input: at each place the inputs' rows one behind
/// the other.
pub fn concat(b: &mut ModuleBuilder, words: &[u64], rows: u64, inputs: &[OperatorInput]) -> (r:
    Result<Val, EmitError>)
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        old(b).wf() ==> (r matches Ok(v) ==> {
            let ws = attr_words(words@);
            let xs = inputs@.map_values(|x: OperatorInput| old(b).m(x.val()));
            let width = width_upto(ws, inputs@.len());
            &&& words@.len() == inputs@.len() + 1
            &&& final(b).has(v) && final(b).type_of(v) == (Ty {
                element: old(b).type_of(inputs@[0].val()).element,
                shape: seq![rows, (words@[0] * width) as u64],
            })
            &&& moved(
                final(b).m(v),
                xs,
                rows as int,
                words@[0] * width,
                one_behind_the_other(widths_of(ws), width as int),
            )
            &&& moves::<Concat>(ws, rows as int, xs, final(b).m(v))
            &&& lowers::<Concat>(ws, rows as int, meanings(*old(b), inputs@), final(b).m(v))
        }),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    if words.is_empty() {
        return refuse("concat", "no words");
    }
    if words.len() - 1 != inputs.len() {
        return refuse("concat", "not one width an input");
    }
    if !have_all(b, inputs) {
        return refuse("concat", "the module has no such value");
    }
    let places = words[0];
    let ghost was = *b;
    let all = times("concat", &[rows, places])?;
    proof {
        lemma_sizes(rows, places);
    }
    let parts = as_lines(b, words, rows, all, inputs)?;
    let ghost lined_there = *b;
    let joined = b.concatenate(&parts, 1)?;
    let joined_shape = b.shape(joined);
    if joined_shape.len() != 2 {
        return refuse("concat", "lines of more than one dimension");
    }
    let width = joined_shape[1];
    let length = times("concat", &[places, width])?;
    let made = b.reshape(joined, &[rows, length])?;
    proof {
        if was.wf() {
            lemma_sizes(places, width);
            assert([rows, length]@ =~= rows_of(rows, places, width));
            lemma_concat_made(
                (was, lined_there, *b),
                inputs@,
                parts@,
                words@,
                rows,
                width,
                (joined, made),
            );
        }
    }
    Ok(made)
}

/// **What `concat` made is the operands' rows one behind the other**: `of` is the module before it,
/// with the operands as lines, and at the end.
proof fn lemma_concat_made(
    of: (ModuleBuilder, ModuleBuilder, ModuleBuilder),
    inputs: Seq<OperatorInput>,
    parts: Seq<Val>,
    words: Seq<u64>,
    rows: u64,
    width: u64,
    made: (Val, Val),
)
    requires
        of.2.wf() && of.2.has(made.0) && of.2.has(made.1),
        words.len() == inputs.len() + 1 && parts.len() == inputs.len() && parts.len() > 0,
        rows * words[0] <= u64::MAX && words[0] * width <= u64::MAX,
        forall|k: int|
            0 <= k < inputs.len() ==> #[trigger] is_lined(
                of.0,
                of.1,
                inputs[k],
                parts[k],
                (rows, words[0], words[k + 1]),
            ),
        ({
            let tys = parts.map_values(|p: Val| of.1.type_of(p));
            let to = Ty {
                element: tys[0].element,
                shape: tys[0].shape.update(1, together(tys, 1) as u64),
            };
            &&& forall|k: int| 0 <= k < parts.len() ==> #[trigger] alike(tys[0], tys[k], 1)
            &&& together(tys, 1) <= u64::MAX && of.2.type_of(made.0) == to && to.shape[1] == width
            &&& of.2.m(made.0) == means::concatenate(1, parts.map_values(|p: Val| of.1.m(p)), to)
        }),
        ({
            let to = Ty {
                element: of.2.type_of(made.0).element,
                shape: rows_of(rows, words[0], width),
            };
            of.2.type_of(made.1) == to && regrouped(
                of.2.m(made.1),
                of.2.m(made.0),
                of.2.type_of(made.0).shape,
                to,
            )
        }),
    ensures
        ({
            let ws = attr_words(words);
            let xs = inputs.map_values(|x: OperatorInput| of.0.m(x.val()));
            let from = one_behind_the_other(widths_of(ws), width as int);
            &&& width == width_upto(ws, inputs.len())
            &&& of.2.type_of(made.1).element == of.0.type_of(inputs[0].val()).element
            &&& moved(of.2.m(made.1), xs, rows as int, words[0] * width, from)
            &&& moves::<Concat>(ws, rows as int, xs, of.2.m(made.1))
            &&& lowers::<Concat>(ws, rows as int, meanings(of.0, inputs), of.2.m(made.1))
        }),
{
    let (was, mid, now) = of;
    let xs = inputs.map_values(|x: OperatorInput| was.m(x.val()));
    let ms = parts.map_values(|p: Val| mid.m(p));
    let ws = attr_words(words);
    let element = was.type_of(inputs[0].val()).element;
    lemma_operands_fit(was, mid, inputs, parts, words, rows);
    assert(now.type_of(made.0).shape =~= lines_shape(rows, words[0], width));
    now.lemma_typed_as(made.0);
    now.lemma_typed_as(made.1);
    assert(ws =~= words.map_values(|n: u64| n as nat));
    lemma_joined(
        ConcatValues { xs, parts: ms, joined: now.m(made.0), out: now.m(made.1) },
        words,
        rows,
        width,
        element,
    );
    lemma_concat_picks(ws);
    lemma_moves::<Concat>(
        ws,
        rows as int,
        xs,
        now.m(made.1),
        now.type_of(made.1),
        one_behind_the_other(widths_of(ws), width as int),
    );
}

/// What the operands of a join are, once each is lines and the builder took them together.
proof fn lemma_operands_fit(
    was: ModuleBuilder,
    now: ModuleBuilder,
    inputs: Seq<OperatorInput>,
    parts: Seq<Val>,
    words: Seq<u64>,
    rows: u64,
)
    requires
        words.len() == inputs.len() + 1 && parts.len() == inputs.len() && parts.len() > 0,
        forall|k: int|
            0 <= k < inputs.len() ==> #[trigger] is_lined(
                was,
                now,
                inputs[k],
                parts[k],
                (rows, words[0], words[k + 1]),
            ),
        ({
            let tys = parts.map_values(|p: Val| now.type_of(p));
            forall|k: int| 0 <= k < parts.len() ==> #[trigger] alike(tys[0], tys[k], 1)
        }),
    ensures
        ({
            let xs = inputs.map_values(|x: OperatorInput| was.m(x.val()));
            let ms = parts.map_values(|p: Val| now.m(p));
            let tys = parts.map_values(|p: Val| now.type_of(p));
            let element = was.type_of(inputs[0].val()).element;
            &&& forall|k: int|
                0 <= k < xs.len() ==> lined(
                    #[trigger] xs[k],
                    ms[k],
                    rows,
                    words[0],
                    words[k + 1],
                    element,
                )
            &&& forall|a: int, w: RunStart|
                0 <= a < xs.len() ==> (#[trigger] xs[a](w)).ty.element == element
            &&& tys[0] == (Ty { element, shape: lines_shape(rows, words[0], words[1]) })
            &&& together(tys, 1) == width_upto(attr_words(words), inputs.len())
            &&& meanings(was, inputs) == as_rows(xs)
        }),
{
    let xs = inputs.map_values(|x: OperatorInput| was.m(x.val()));
    let ms = parts.map_values(|p: Val| now.m(p));
    let tys = parts.map_values(|p: Val| now.type_of(p));
    let element = was.type_of(inputs[0].val()).element;
    reveal(is_lined);
    let k = 0int;
    assert(is_lined(was, now, inputs[k], parts[k], (rows, words[0], words[k + 1])));
    assert forall|k: int| 0 <= k < xs.len() implies lined(
        #[trigger] xs[k],
        ms[k],
        rows,
        words[0],
        words[k + 1],
        element,
    ) by {
        assert(is_lined(was, now, inputs[k], parts[k], (rows, words[0], words[k + 1])));
        assert(alike(tys[0], tys[k], 1));
        reveal(alike);
    }
    assert forall|a: int, w: RunStart| 0 <= a < xs.len() implies (#[trigger] xs[a](w)).ty.element
        == element by {
        assert(lined(xs[a], ms[a], rows, words[0], words[a + 1], element));
        reveal(lined);
        reveal(typed_as);
    }
    let ws = attr_words(words);
    assert forall|k: int| 0 <= k < tys.len() implies (#[trigger] tys[k]).shape[1] == ws[k + 1] by {
        assert(is_lined(was, now, inputs[k], parts[k], (rows, words[0], words[k + 1])));
    }
    lemma_together(tys, ws);
    assert forall|k: int| 0 <= k < inputs.len() implies (#[trigger] inputs[k]) is Rows by {
        assert(is_lined(was, now, inputs[k], parts[k], (rows, words[0], words[k + 1])));
    }
    assert(meanings(was, inputs) =~= as_rows(xs));
}

/// `part` of `now` is the rows `x` that `was` had, `of.0` of them, as lines: `of.1` a row, of
/// `of.2` elements.
#[verifier::opaque]
spec fn is_lined(
    was: ModuleBuilder,
    now: ModuleBuilder,
    x: OperatorInput,
    part: Val,
    of: (u64, u64, u64),
) -> bool {
    let given = was.type_of(x.val());
    &&& x is Rows && was.has(x.val()) && now.has(part)
    &&& given.shape == rows_of(of.0, of.1, of.2)
    &&& now.type_of(part) == (Ty { element: given.element, shape: lines_shape(of.0, of.1, of.2) })
    &&& lined(was.m(x.val()), now.m(part), of.0, of.1, of.2, given.element)
}

/// What the builder says of rows that were taken as lines.
proof fn lemma_lined(
    was: ModuleBuilder,
    before: ModuleBuilder,
    now: ModuleBuilder,
    x: OperatorInput,
    part: Val,
    of: (u64, u64, u64),
)
    requires
        was.wf() && before.grows(was) && now.grows(before),
        x is Rows && was.has(x.val()) && of.1 * of.2 <= u64::MAX,
        before.type_of(x.val()).shape == rows_of(of.0, of.1, of.2),
        ({
            let to = Ty {
                element: before.type_of(x.val()).element,
                shape: lines_shape(of.0, of.1, of.2),
            };
            if before.type_of(x.val()).shape == to.shape {
                part == x.val()
            } else {
                now.has_as(part, to, means::reshape(before.m(x.val()), to))
            }
        }),
    ensures
        is_lined(was, now, x, part, of),
{
    before.lemma_keeps(was, x.val());
    now.lemma_keeps(before, x.val());
    was.lemma_typed_as(x.val());
    now.lemma_typed_as(part);
    reveal(lined);
    reveal(is_lined);
}

} // verus!
/// `coral/lookup-or-auxiliary`, words vocab, width, numerator, denominator, places, format: of a
/// word below `vocab` that row of the table, `[vocab, width]`, times the quotient; of the word
/// `vocab + k` row `k` of `picture`, `[places, width]`, the bits of its numbers, as they are.
/// Without a picture no word is such a one: the contract says so (`embeds_none_auxiliary`), and the
/// text does not look. Nothing is proved of this function as a whole.
///
/// # Errors
/// Inputs that do not fit.
pub(crate) fn word_or_picture(
    b: &mut ModuleBuilder,
    words: &[u64],
    rows: u64,
    (word, table, picture): (Val, Val, Option<Val>),
) -> Result<Val, EmitError> {
    const AT: &str = "lookup-or-auxiliary";
    let &[vocab, width, over, under, places, stored] = words else {
        return refuse(AT, "not six words");
    };
    let table = [OperatorInput::Rows(word), OperatorInput::Flat(table)];
    let found = lookup(b, &[1, vocab, width], rows, &table)?;
    let scaled = super::scale::scale(
        b,
        &[width, over, under, stored],
        rows,
        &[OperatorInput::Rows(found)],
    )?;
    let Some(picture) = picture else {
        return Ok(scaled);
    };
    let bits = b.element(picture);
    if b.shape(picture) != [places, width] || b.shape(word) != [rows, 1] || bits != Element::U16 {
        return refuse(AT, "a picture or words of another shape");
    }
    let element = b.element(word);
    let first = b.constant(Number::Int(vocab as i64), element, &[rows, 1])?;
    let row = b.binary(BinaryOperation::Subtract, word, first)?;
    let theirs = lookup(
        b,
        &[1, places, width],
        rows,
        &[OperatorInput::Rows(row), OperatorInput::Flat(picture)],
    )?;
    let row = b.reshape(row, &[rows])?;
    let is = within(b, row, places)?;
    let is = b.broadcast(is, &[rows, width], &[0])?;
    let numbers = b.element(scaled);
    let scaled = b.bits_as(scaled, bits)?;
    let made = b.select(is, theirs, scaled)?;
    b.bits_as(made, numbers)
}
