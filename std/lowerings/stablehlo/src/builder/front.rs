//! **The front of a row's ranking** ([`Operation::Front`]): the tokens before which less than a
//! limit stands. The text has it as the lines of [`front_lines`], which count and add and sort
//! nothing; the printer writes them from here, so there is no second list of them.
use super::numbers::{each, lines_on, with, MOST_TOKENS};
use super::{refuse, ModuleBuilder};
use crate::ir::{BinaryOperation, Element, Fold, Instruction, Number, Operation, Order, Type, Val};
#[cfg(verus_keep_ghost)]
use crate::ir::Ty;
#[cfg(verus_keep_ghost)]
use crate::meaning::{means, values, RunStart};
#[cfg(verus_keep_ghost)]
use crate::proofs::fronts::lines::*;
#[cfg(verus_keep_ghost)]
use crate::proofs::{module::specs, norm::lemma_one_line_left};
use crate::why::EmitError;
use vstd::prelude::*;
use vstd::slice::slice_to_vec;

verus! {

/// How many of the numbers above 0 that 4 bits write: with these bounds one look at a row settles 4
/// bits of a key.
const BOUNDS: u64 = 15;

/// The tokens of a run ([`count_before`]).
const RUN: u64 = 256;

/// These are operands of a front.
pub(crate) open spec fn are_front_operands(b: ModuleBuilder, of: (Val, Val, Val, Val)) -> bool {
    let (tk, tm) = (b.type_of(of.0), b.type_of(of.2));
    &&& b.has(of.0) && b.has(of.1) && b.has(of.2) && b.has(of.3)
    &&& tk.element is U32 && tk.shape.len() == 2
    &&& tm.element is I32 || tm.element is I64
    &&& b.type_of(of.1) == (Ty { element: Element::Bool, shape: tk.shape })
    &&& tm.shape == tk.shape
    &&& b.type_of(of.3) == (Ty { element: tm.element, shape: seq![tk.shape[0]] })
}

/// Which of the tokens `among`, `[rows, vocab]`, have less than `limit`, `[rows]` and at least 1,
/// before them: the sum of `measure`, no element of it below 0, over those of `among` with a
/// larger `key`, or with the same and a lower index. Tokens with one key have one measure.
///
/// The sum over the keys from `u` on falls as `u` grows. So there is a largest `u` at which it
/// still reaches the limit, the edge: larger keys are kept, smaller ones are not. A token at the
/// edge has before it what is above the edge, and as often its own measure as there are tokens at
/// the edge with a lower index.
pub(crate) fn front(
    b: &mut ModuleBuilder,
    key: Val,
    key_bits: u32,
    among: Val,
    measure: Val,
    limit: Val,
) -> (r: Result<Val, EmitError>)
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        ({
            let (tk, tm) = (old(b).type_of(key), old(b).type_of(measure));
            let size = (tk.shape[0], tk.shape[1]);
            let of = (old(b).m(key), old(b).m(among), old(b).m(measure), old(b).m(limit));
            old(b).wf() && are_front_operands(*old(b), (key, among, measure, limit)) ==> (
            r matches Ok(v) ==> final(b).has_as(
                v,
                long_of(Element::Bool, size.0, size.1),
                front_by(of, size, key_bits as int, tm.element),
            ))
        }),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    let shape = b.shape(key);
    if shape.len() != 2 {
        return refuse("sample", "no rows of keys");
    }
    let (rows, vocab) = (shape[0], shape[1]);
    let element = b.element(measure);
    let ghost (size, of) = ((rows, vocab), (b.m(key), b.m(among), b.m(measure), b.m(limit)));
    let ghost right = b.wf() && are_front_operands(*b, (key, among, measure, limit));
    assert(right ==> b.type_of(key).shape =~= seq![rows, vocab]);
    let (measure, nothing) = masked(b, among, measure, (rows, vocab))?;
    let edge = edge_of(b, (rows, vocab, key_bits), measure, key, limit)?;
    let (above, at_edge) = against_edge(b, key, edge, (rows, vocab))?;
    let before = sum_above(b, above, measure, nothing)?;
    let tied = b.binary(BinaryOperation::And, among, at_edge)?;
    let has_room = room_at_edge(b, tied, measure, before, limit)?;
    let r = those_kept(b, among, above, tied, has_room)?;
    assert(right ==> b.m(r) == front_by(of, size, key_bits as int, element));
    Ok(r)
}

/// The measures of the places that are `among`, 0 for the others, and 0 everywhere.
fn masked(b: &mut ModuleBuilder, among: Val, measure: Val, size: (u64, u64)) -> (r: Result<
    (Val, Val),
    EmitError,
>)
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        ({
            let e = old(b).type_of(measure).element;
            let to = long_of(e, size.0, size.1);
            old(b).wf() && old(b).has(among) && old(b).has(measure) && old(b).type_of(measure) == to
                ==> (r matches Ok(v) ==> {
                &&& final(b).has_as(v.0, to, masked_of(old(b).m(among), old(b).m(measure), size, e))
                &&& final(b).has_as(v.1, to, same_everywhere(0, to))
            })
        }),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    let (rows, vocab) = size;
    let element = b.element(measure);
    let nothing = b.constant(Number::Int(0), element, &[rows, vocab])?;
    proof {
        assert([rows, vocab]@ =~= seq![rows, vocab]);
    }
    let kept = b.select(among, measure, nothing)?;
    Ok((kept, nothing))
}

/// Which keys are above the edge of their row, and which are at it.
fn against_edge(b: &mut ModuleBuilder, key: Val, edge: Val, size: (u64, u64)) -> (r: Result<
    (Val, Val),
    EmitError,
>)
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        ({
            let on = long_of(Element::Bool, size.0, size.1);
            let (k, u) = (old(b).m(key), old(b).m(edge));
            old(b).wf() && old(b).has(key) && old(b).type_of(key) == long_of(
                Element::U32,
                size.0,
                size.1,
            ) && old(b).has(edge) && old(b).type_of(edge) == short_of(Element::U32, size.0) ==> (
            r matches Ok(v) ==> {
                &&& final(b).has_as(v.0, on, stands_by(Order::Gt, k, u, size))
                &&& final(b).has_as(v.1, on, stands_by(Order::Eq, k, u, size))
            })
        }),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    let edge = each(b, edge, size.1)?;
    let above = b.compare(Order::Gt, key, edge)?;
    let at_edge = b.compare(Order::Eq, key, edge)?;
    Ok((above, at_edge))
}

/// The places among them that are above the edge, and those `tied` at it that have room.
fn those_kept(b: &mut ModuleBuilder, among: Val, above: Val, tied: Val, has_room: Val) -> (r:
    Result<Val, EmitError>)
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        ({
            let on = old(b).type_of(among);
            let size = (on.shape[0], on.shape[1]);
            old(b).wf() && old(b).has(among) && old(b).has(above) && old(b).has(tied) && old(b).has(
                has_room,
            ) && on == long_of(Element::Bool, size.0, size.1) && old(b).type_of(tied) == on ==> (
            r matches Ok(v) ==> final(b).has_as(
                v,
                on,
                kept_of(old(b).m(among), old(b).m(above), old(b).m(tied), old(b).m(has_room), size),
            ))
        }),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    let kept_at_edge = b.binary(BinaryOperation::And, tied, has_room)?;
    let kept_above = b.binary(BinaryOperation::And, among, above)?;
    b.binary(BinaryOperation::Or, kept_above, kept_at_edge)
}

/// For each row the measures of the places that are `above` the edge. `nothing` is 0 everywhere.
fn sum_above(b: &mut ModuleBuilder, above: Val, measure: Val, nothing: Val) -> (r: Result<
    Val,
    EmitError,
>)
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        ({
            let to = old(b).type_of(measure);
            let size = (to.shape[0], to.shape[1]);
            old(b).wf() && old(b).has(above) && old(b).has(measure) && old(b).has(nothing)
                && to.shape == seq![size.0, size.1] && old(b).m(nothing) == same_everywhere(0, to)
                ==> (r matches Ok(v) ==> final(b).has_as(
                v,
                short_of(to.element, size.0),
                sum_above_by(old(b).m(above), old(b).m(measure), size, to.element),
            ))
        }),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    let ghost to = b.type_of(measure);
    let before = b.select(above, measure, nothing)?;
    proof {
        assert([1usize]@ =~= seq![1usize]);
        lemma_one_line_left(to.shape[0], to.shape[1]);
    }
    b.reduce(Fold::Add, before, &[1])
}

/// Whether a place at the edge has room: what stands above, `before` for each row, and the measures
/// of the places `tied` with it that stand before it, come to less than the limit.
fn room_at_edge(b: &mut ModuleBuilder, tied: Val, measure: Val, before: Val, limit: Val) -> (r:
    Result<Val, EmitError>)
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        ({
            let to = old(b).type_of(measure);
            let (size, e) = ((to.shape[0], to.shape[1]), to.element);
            old(b).wf() && old(b).has(tied) && old(b).has(measure) && old(b).has(before) && old(
                b,
            ).has(limit) && to.shape == seq![size.0, size.1] && !(e is F32) && old(b).type_of(tied)
                == long_of(Element::Bool, size.0, size.1) && old(b).type_of(before) == short_of(
                e,
                size.0,
            ) && old(b).type_of(limit) == short_of(e, size.0) ==> (r matches Ok(v)
                ==> final(b).has_as(
                v,
                long_of(Element::Bool, size.0, size.1),
                room_by(
                    old(b).m(tied),
                    old(b).m(measure),
                    old(b).m(before),
                    old(b).m(limit),
                    size,
                    e,
                ),
            ))
        }),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    let shape = b.shape(measure);
    if shape.len() != 2 {
        return refuse("sample", "no rows");
    }
    let vocab = shape[1];
    let element = b.element(measure);
    let earlier = count_before(b, tied)?;
    let earlier = b.convert(earlier, element)?;
    let of_equals = b.binary(BinaryOperation::Multiply, earlier, measure)?;
    let before = each(b, before, vocab)?;
    let before = b.binary(BinaryOperation::Add, before, of_equals)?;
    let limits = each(b, limit, vocab)?;
    b.compare(Order::Lt, before, limits)
}

/// For each place of `x`, `[rows, n]` with `n` at most 2^20, how many of the places before it in
/// its row are true, f32.
///
/// A row is cut into runs of 256. The places before one are those of its own run and the whole runs
/// before that, and both counts are products with a triangle of ones, which is what the chips
/// are fastest at. **They are exact**: the factors are 0, 1 and the counts of runs, whole numbers
/// up to 256, which a bf16 has; and every sum on the way, in whatever order it is made, is a
/// whole number of at most `n`, where an f32 has all up to 2^24. So where equal logits lie across a
/// cut, as many of them stay as there is room for, those with the lowest indices.
fn count_before(b: &mut ModuleBuilder, x: Val) -> (r: Result<Val, EmitError>)
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        old(b).wf() && old(b).has(x) && old(b).type_of(x).element is Bool ==> (r matches Ok(v) ==> {
            let size = (old(b).type_of(x).shape[0], old(b).type_of(x).shape[1]);
            final(b).has_as(v, long_of(Element::F32, size.0, size.1), count_by(old(b).m(x), size))
        }),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    let shape = b.shape(x);
    if shape.len() != 2 {
        return refuse("sample", "no rows");
    }
    let (rows, n) = (shape[0], shape[1]);
    if n > MOST_TOKENS {
        return refuse("sample", "rows of more than 2^20 tokens");
    }
    let runs = runs(n);
    let ghost right = b.wf() && b.has(x) && b.type_of(x).element is Bool;
    assert(right ==> b.type_of(x).shape =~= seq![rows, n]);
    let all = both_counts(b, x, (rows, n), runs)?;
    let all = b.reshape(all, &[rows, runs * RUN])?;
    let r = b.slice(all, 1, 0, n)?;
    proof {
        assert([rows, (runs * RUN) as u64]@ =~= seq![rows, (runs * 256) as u64]);
        assert(seq![rows, runs, 256u64].len() != seq![rows, (runs * 256) as u64].len());
        assert(seq![rows, (runs * 256) as u64].update(1, n) =~= seq![rows, n]);
    }
    Ok(r)
}

/// The truth values `x`, `[rows, n]`, as 0 and 1 in runs, `[rows, runs, 256]`, with 0 behind them.
fn in_blocks(b: &mut ModuleBuilder, x: Val, size: (u64, u64), runs: u64) -> (r: Result<
    Val,
    EmitError,
>)
    requires
        size.1 <= MOST_TOKENS && runs == runs_of(size.1),
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        old(b).wf() && old(b).has(x) && old(b).type_of(x) == long_of(Element::Bool, size.0, size.1)
            ==> (r matches Ok(v) ==> final(b).has_as(
            v,
            deep_of(Element::Bf16, size.0, runs, 256),
            blocks_by(old(b).m(x), size),
        )),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    let (rows, n) = size;
    let ones = padded(b, x, rows, n)?;
    proof {
        assert([rows, runs, RUN]@ =~= seq![rows, runs, 256u64]);
        assert(seq![rows, runs, 256u64].len() != seq![rows, (runs * 256) as u64].len());
    }
    b.reshape(ones, &[rows, runs, RUN])
}

/// The same for each place of each run, `[rows, runs, 256]`: what stands before it in its own run,
/// and in the runs before that.
fn both_counts(b: &mut ModuleBuilder, x: Val, size: (u64, u64), runs: u64) -> (r: Result<
    Val,
    EmitError,
>)
    requires
        size.1 <= MOST_TOKENS && runs == runs_of(size.1),
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        old(b).wf() && old(b).has(x) && old(b).type_of(x) == long_of(Element::Bool, size.0, size.1)
            ==> (r matches Ok(v) ==> final(b).has_as(
            v,
            deep_of(Element::F32, size.0, runs, 256),
            both_counts_by(old(b).m(x), size),
        )),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    let rows = size.0;
    let ones = in_blocks(b, x, size, runs)?;
    proof {
        assert([rows, runs, RUN]@ =~= seq![rows, runs, 256u64]);
        assert([0usize, 1usize]@ =~= seq![0usize, 1usize]);
    }
    let in_run = counted_in_runs(b, ones, rows, runs)?;
    let in_front = counted_before_runs(b, ones, rows, runs)?;
    let in_front = b.broadcast(in_front, &[rows, runs, RUN], &[0, 1])?;
    b.binary(BinaryOperation::Add, in_front, in_run)
}

/// The runs of a row of `n` places, the last one filled in part.
fn runs(n: u64) -> (r: u64)
    requires
        n <= MOST_TOKENS,
    ensures
        r == runs_of(n) && n <= r * 256 < n + 256,
{
    if n.is_multiple_of(RUN) {
        n / RUN
    } else {
        n / RUN + 1
    }
}

/// The truth values `x`, `[rows, n]`, as 0 and 1 in bf16, with 0 behind them up to whole runs.
fn padded(b: &mut ModuleBuilder, x: Val, rows: u64, n: u64) -> (r: Result<Val, EmitError>)
    requires
        n <= MOST_TOKENS,
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        old(b).wf() && old(b).has(x) && old(b).type_of(x) == long_of(Element::Bool, rows, n) ==> (
        r matches Ok(v) ==> final(b).has_as(
            v,
            long_of(Element::Bf16, rows, (runs_of(n) * 256) as u64),
            padded_by(old(b).m(x), (rows, n)),
        )),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    let ones = b.convert(x, Element::Bf16)?;
    let rest = n % RUN;
    if rest == 0 {
        assert(runs_of(n) * 256 == n);
        return Ok(ones);
    }
    let more = b.constant(Number::Int(0), Element::Bf16, &[rows, RUN - rest])?;
    let ghost (before, parts) = (*b, [ones, more]@);
    let r = b.concatenate(&[ones, more], 1);
    proof {
        if old(b).wf() && old(b).has(x) && old(b).type_of(x) == long_of(Element::Bool, rows, n) {
            let (tys, all) = (parts.map_values(|p: Val| before.type_of(p)), runs_of(n) * 256);
            assert([rows, (RUN - rest) as u64]@ =~= seq![rows, (256 - rest) as u64]);
            assert(tys =~= seq![
                long_of(Element::Bf16, rows, n),
                long_of(Element::Bf16, rows, (256 - rest) as u64),
            ]);
            reveal_with_fuel(super::together, 3);
            assert(tys.drop_last() =~= seq![long_of(Element::Bf16, rows, n)]);
            assert(super::together(tys, 1) == all);
            assert(seq![rows, n].update(1, all as u64) =~= seq![rows, all as u64]);
            assert(parts.map_values(|p: Val| before.m(p)) =~= seq![
                before.m(parts[0]),
                before.m(parts[1]),
            ]);
        }
    }
    r
}

/// For each place of each run of `ones`, `[rows, runs, 256]`, how many of the run before it are 1.
fn counted_in_runs(b: &mut ModuleBuilder, ones: Val, rows: u64, runs: u64) -> (r: Result<
    Val,
    EmitError,
>)
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        old(b).wf() && old(b).has(ones) && old(b).type_of(ones) == deep_of(
            Element::Bf16,
            rows,
            runs,
            256,
        ) ==> (r matches Ok(v) ==> final(b).has_as(
            v,
            deep_of(Element::F32, rows, runs, 256),
            in_run_by(old(b).m(ones), rows, runs),
        )),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    let none: [usize; 0] = [];
    let first: [usize; 1] = [0];
    let last: [usize; 1] = [2];
    let triangle = lower_ones(b, RUN)?;
    proof {
        assert(none@ =~= Seq::<usize>::empty());
        assert(first@ =~= seq![0usize] && last@ =~= seq![2usize]);
        lemma_product_types(rows, runs, 256);
    }
    b.dot(ones, triangle, (&none, &none), (&last, &first), Element::F32)
}

/// How many of each run are 1, `[rows, runs]` in bf16: at most 256, which it has exactly.
fn counted_by_run(b: &mut ModuleBuilder, ones: Val, rows: u64, runs: u64) -> (r: Result<
    Val,
    EmitError,
>)
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        old(b).wf() && old(b).has(ones) && old(b).type_of(ones) == deep_of(
            Element::Bf16,
            rows,
            runs,
            256,
        ) ==> (r matches Ok(v) ==> final(b).has_as(
            v,
            long_of(Element::Bf16, rows, runs),
            by_run(old(b).m(ones), rows, runs),
        )),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    proof {
        assert([2usize]@ =~= seq![2usize]);
        lemma_two_left(rows, runs, 256);
    }
    let wide = b.convert(ones, Element::F32)?;
    let of_run = b.reduce(Fold::Add, wide, &[2])?;
    b.convert(of_run, Element::Bf16)
}

/// For each run how many of the runs before it are 1, `[rows, runs]`.
fn counted_before_runs(b: &mut ModuleBuilder, ones: Val, rows: u64, runs: u64) -> (r: Result<
    Val,
    EmitError,
>)
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        old(b).wf() && old(b).has(ones) && old(b).type_of(ones) == deep_of(
            Element::Bf16,
            rows,
            runs,
            256,
        ) ==> (r matches Ok(v) ==> final(b).has_as(
            v,
            long_of(Element::F32, rows, runs),
            in_front_by(old(b).m(ones), rows, runs),
        )),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    let none: [usize; 0] = [];
    let first: [usize; 1] = [0];
    let second: [usize; 1] = [1];
    proof {
        assert(none@ =~= Seq::<usize>::empty());
        assert(first@ =~= seq![0usize] && second@ =~= seq![1usize]);
        lemma_product_types(rows, runs, runs);
    }
    let of_run = counted_by_run(b, ones, rows, runs)?;
    let triangle = lower_ones(b, runs)?;
    b.dot(of_run, triangle, (&none, &none), (&second, &first), Element::F32)
}

/// `[n, n]` in bf16: 1 where the row's number is below the column's, else 0.
fn lower_ones(b: &mut ModuleBuilder, n: u64) -> (r: Result<Val, EmitError>)
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        old(b).wf() ==> (r matches Ok(v) ==> final(b).has_as(
            v,
            long_of(Element::Bf16, n, n),
            lower_ones_by(n),
        )),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    let row = b.iota(Element::I32, &[n, n], 0)?;
    let column = b.iota(Element::I32, &[n, n], 1)?;
    let before = b.compare(Order::Lt, row, column)?;
    proof {
        assert([n, n]@ =~= seq![n, n]);
    }
    b.convert(before, Element::Bf16)
}

/// These are measures, keys and limits.
spec fn are_searched(b: ModuleBuilder, measure: Val, key: Val, limit: Val) -> bool {
    &&& b.has(measure) && b.has(key) && b.has(limit)
    &&& b.type_of(key).element is U32 && b.type_of(limit).element == b.type_of(measure).element
}

/// For each row the largest number `u` of `size.2` bits from which on the keys' `measure` adds up
/// to `limit` or more, u32, or 0 if none above 0 has that. It is found 4 bits at a time from the
/// highest: what holds of a number holds of every smaller one but 0.
fn edge_of(b: &mut ModuleBuilder, size: (u64, u64, u32), measure: Val, key: Val, limit: Val) -> (r:
    Result<Val, EmitError>)
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        ({
            let (n, e) = ((size.0, size.1), old(b).type_of(measure).element);
            old(b).wf() && are_searched(*old(b), measure, key, limit) ==> (r matches Ok(v)
                ==> final(b).has_as(
                v,
                short_of(Element::U32, n.0),
                edge_by(old(b).m(measure), old(b).m(key), old(b).m(limit), n, size.2 as int, e),
            ))
        }),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    let (rows, vocab, bits) = size;
    let mut step: i64 = match bits {
        16 => 0x1000,
        32 => 0x1000_0000,
        _ => return refuse("sample", "keys of neither 16 nor 32 bits"),
    };
    let ghost right = b.wf() && are_searched(*b, measure, key, limit);
    let ghost (n, e) = ((rows, vocab), b.type_of(measure).element);
    let ghost (m, k, l) = (b.m(measure), b.m(key), b.m(limit));
    let mut found = b.constant(Number::Int(0), Element::U32, &[rows])?;
    proof {
        assert([rows]@ =~= seq![rows]);
    }
    while step > 0
        invariant
            step >= 0 && size == (rows, vocab, bits) && n == (rows, vocab),
            old(b).wf() ==> b.grows(*old(b)),
            right == (old(b).wf() && are_searched(*old(b), measure, key, limit)),
            e == old(b).type_of(measure).element,
            m == old(b).m(measure) && k == old(b).m(key) && l == old(b).m(limit),
            right ==> b.has(found) && b.type_of(found) == short_of(Element::U32, rows),
            right ==> search_by(m, k, l, b.m(found), step as int, n, e) == edge_by(
                m,
                k,
                l,
                n,
                bits as int,
                e,
            ),
        decreases step,
    {
        broadcast use {
            ModuleBuilder::lemma_keeps,
            ModuleBuilder::lemma_keeps_itself,
            ModuleBuilder::lemma_keeps_through,
        };

        let ghost m_found = b.m(found);
        found = one_round(b, (measure, key, limit), found, step, (rows, vocab))?;
        proof {
            reveal_with_fuel(search_by, 2);
            assert(right ==> b.m(found) == step_by(m, k, l, m_found, step as int, n, e));
        }
        step /= 16;
    }
    proof {
        reveal(search_by);
    }
    Ok(found)
}

/// The 15 numbers a `step` apart behind the ones `found`, `[rows, 15]`.
fn bounds_behind(b: &mut ModuleBuilder, found: Val, step: i64, rows: u64) -> (r: Result<
    Val,
    EmitError,
>)
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        old(b).wf() && old(b).has(found) && old(b).type_of(found) == short_of(Element::U32, rows)
            ==> (r matches Ok(v) ==> final(b).has_as(
            v,
            long_of(Element::U32, rows, 15),
            bounds_by(old(b).m(found), step as int, rows),
        )),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    proof {
        assert([rows, BOUNDS]@ =~= seq![rows, 15u64]);
        assert([0usize]@ =~= seq![0usize]);
    }
    let nth = b.iota(Element::U32, &[rows, BOUNDS], 1)?;
    let nth = with(b, BinaryOperation::Add, nth, 1)?;
    let ahead = with(b, BinaryOperation::Multiply, nth, step)?;
    let from = b.broadcast(found, &[rows, BOUNDS], &[0])?;
    b.binary(BinaryOperation::Add, from, ahead)
}

/// For each row at how many of its bounds the sum still reaches the limit, `[rows]` in u32.
fn bounds_held(b: &mut ModuleBuilder, sums: Val, limit: Val, rows: u64) -> (r: Result<
    Val,
    EmitError,
>)
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        ({
            let e = old(b).type_of(sums).element;
            old(b).wf() && old(b).has(sums) && old(b).has(limit) && old(b).type_of(sums) == long_of(
                e,
                rows,
                15,
            ) && old(b).type_of(limit).element == e ==> (r matches Ok(v) ==> final(b).has_as(
                v,
                short_of(Element::U32, rows),
                held_by(old(b).m(sums), old(b).m(limit), rows, e),
            ))
        }),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    proof {
        assert([rows, BOUNDS]@ =~= seq![rows, 15u64]);
        assert([0usize]@ =~= seq![0usize] && [1usize]@ =~= seq![1usize]);
        lemma_one_line_left(rows, 15);
    }
    let limits = b.broadcast(limit, &[rows, BOUNDS], &[0])?;
    let held = b.compare(Order::Ge, sums, limits)?;
    let held = b.convert(held, Element::U32)?;
    b.reduce(Fold::Add, held, &[1])
}

/// One look at 15 keys: how far the edge is behind the ones `found`, in whole steps. `of` are the
/// measures, the keys and the limits.
fn one_round(
    b: &mut ModuleBuilder,
    of: (Val, Val, Val),
    found: Val,
    step: i64,
    size: (u64, u64),
) -> (r: Result<Val, EmitError>)
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        ({
            let e = old(b).type_of(of.0).element;
            old(b).wf() && are_searched(*old(b), of.0, of.1, of.2) && old(b).has(found) && old(
                b,
            ).type_of(found) == short_of(Element::U32, size.0) ==> (r matches Ok(v)
                ==> final(b).has_as(
                v,
                short_of(Element::U32, size.0),
                step_by(
                    old(b).m(of.0),
                    old(b).m(of.1),
                    old(b).m(of.2),
                    old(b).m(found),
                    step as int,
                    size,
                    e,
                ),
            ))
        }),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    let (rows, vocab) = size;
    let (measure, key, limit) = of;
    let bounds = bounds_behind(b, found, step, rows)?;
    let sums = sums_from(b, (rows, vocab), measure, key, bounds)?;
    let held = bounds_held(b, sums, limit, rows)?;
    let held = with(b, BinaryOperation::Multiply, held, step)?;
    b.binary(BinaryOperation::Add, found, held)
}

/// For each of a row's `bounds`, `[rows, BOUNDS]`: the sum of `measure` over the tokens whose `key`
/// is at least that.
fn sums_from(b: &mut ModuleBuilder, size: (u64, u64), measure: Val, key: Val, bounds: Val) -> (r:
    Result<Val, EmitError>)
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        ({
            let e = old(b).type_of(measure).element;
            old(b).wf() && old(b).has(measure) && old(b).has(key) && old(b).has(bounds) && old(
                b,
            ).type_of(key).element is U32 && old(b).type_of(bounds).element is U32 ==> (
            r matches Ok(v) ==> final(b).has_as(
                v,
                long_of(e, size.0, 15),
                sums_from_by(old(b).m(measure), old(b).m(key), old(b).m(bounds), size, e),
            ))
        }),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    let (rows, vocab) = size;
    proof {
        assert([rows, BOUNDS, vocab]@ =~= seq![rows, 15u64, vocab]);
        assert([0usize, 2usize]@ =~= seq![0usize, 2usize]);
        assert([0usize, 1usize]@ =~= seq![0usize, 1usize] && [2usize]@ =~= seq![2usize]);
        lemma_two_left(rows, 15, vocab);
    }
    let key = b.broadcast(key, &[rows, BOUNDS, vocab], &[0, 2])?;
    let bounds = b.broadcast(bounds, &[rows, BOUNDS, vocab], &[0, 1])?;
    let counts = b.compare(Order::Ge, key, bounds)?;
    let measure = b.broadcast(measure, &[rows, BOUNDS, vocab], &[0, 2])?;
    let element = b.element(measure);
    let nothing = b.constant(Number::Int(0), element, &[rows, BOUNDS, vocab])?;
    let counted = b.select(counts, measure, nothing)?;
    b.reduce(Fold::Add, counted, &[2])
}

/// The lines of a front of keys of `bits` bits, for operands of these four types.
///
/// # Errors
/// Operands that no front has.
pub(crate) fn front_lines(of: &[Type], bits: u32) -> (r: Result<(Vec<Instruction>, Val), EmitError>)
    ensures
        r matches Ok((steps, v)) ==> are_front_lines(steps@, v, specs(of@), bits as int),
{
    if of.len() != 4 || !has_front_types((&of[0], &of[1], &of[2], &of[3])) {
        return refuse("front", "operands that are no keys, truth values, counts and limit");
    }
    if of[0].shape[1] == 0 || (bits != 16 && bits != 32) {
        return refuse("front", "a row of no places, or keys of another width");
    }
    let mut b = lines_on(of);
    let ghost was = b;
    proof {
        reveal(ModuleBuilder::is_empty);
    }
    let v = front(&mut b, Val(0), bits, Val(1), Val(2), Val(3))?;
    if !b.calls.is_empty() {
        return refuse("front", "a call of a kernel");
    }
    proof {
        let tys = specs(of@);
        assert(tys[0] == of@[0].spec() && tys[1] == of@[1].spec());
        assert(tys[2] == of@[2].spec() && tys[3] == of@[3].spec());
        assert(are_front_types(tys));
        assert(was.types_kept() == tys);
        assert(was.has(Val(0)) && was.has(Val(1)) && was.has(Val(2)) && was.has(Val(3)));
        assert(are_front_operands(was, (Val(0), Val(1), Val(2), Val(3))));
        assert(b.calls@ =~= Seq::empty());
        let size = (tys[0].shape[0], tys[0].shape[1]);
        let m = b.m(v);
        assert(m == front_by(given_operands(tys), size, bits as int, tys[2].element));
        assert forall|w: RunStart| #[trigger]
            values(w, tys, Seq::empty(), b.steps@)[v.0 as int] == m(w) by {}
        reveal(are_lines_of_front);
        lemma_are_front_lines(b.steps@, v, tys, bits as int);
    }
    Ok((b.steps, v))
}

/// A front of values of these types is one: keys and truth values of one shape `[rows, n]` with at
/// most 2^20 places a row, a measure of that shape in i32 or i64, and a limit of its type for each
/// row.
fn has_front_types(of: (&Type, &Type, &Type, &Type)) -> (r: bool)
    ensures
        r ==> {
            let shape = of.0.spec().shape;
            &&& of.0.element is U32 && of.1.element is Bool
            &&& of.2.element is I32 || of.2.element is I64
            &&& of.3.element == of.2.element
            &&& of.1.spec().shape == shape && of.2.spec().shape == shape
            &&& shape.len() == 2 && shape[1] <= MOST_TOKENS && of.3.spec().shape == seq![shape[0]]
        },
{
    let (key, among, measure, limit) = of;
    let counts =
        matches!(
        (measure.element, limit.element),
        (Element::I32, Element::I32) | (Element::I64, Element::I64)
    );
    let known = matches!((key.element, among.element), (Element::U32, Element::Bool));
    let r = counts && known && super::same_shape(&key.shape, &among.shape) && super::same_shape(
        &key.shape,
        &measure.shape,
    ) && key.shape.len() == 2 && key.shape[1] <= MOST_TOKENS && limit.shape.len() == 1
        && limit.shape[0] == key.shape[0];
    proof {
        if r {
            assert(limit.shape@ =~= seq![key.shape@[0]]);
        }
    }
    r
}

impl ModuleBuilder {
    /// The places of each row that are `among` and before which `measure` comes to less than the
    /// row's `limit`, when the row is ranked by `key`, the largest first and of equal ones the
    /// first. Its meaning is `meaning::drawn::front`.
    pub(crate) fn front(&mut self, key: Val, bits: u32, among: Val, measure: Val, limit: Val) -> (r:
        Result<Val, EmitError>)
        ensures
            old(self).wf() ==> final(self).grows(*old(self)),
            old(self).wf() && r is Ok ==> old(self).has(key) && old(self).has(among) && old(
                self,
            ).has(measure) && old(self).has(limit),
            old(self).wf() ==> (r matches Ok(v) ==> {
                let to = Ty { element: Element::Bool, shape: old(self).type_of(key).shape };
                final(self).has_as(
                    v,
                    to,
                    means::front(
                        bits as int,
                        (
                            old(self).m(key),
                            old(self).m(among),
                            old(self).m(measure),
                            old(self).m(limit),
                        ),
                        to,
                    ),
                )
            }),
    {
        proof {
            reveal(crate::meaning::result);
            reveal(ModuleBuilder::keeps);
        }
        if !self.knows(key) || !self.knows(among) || !self.knows(measure) || !self.knows(limit) {
            return refuse("value", "the module has no such value");
        }
        let of =
            vec![
            super::copied(self.ty(key)),
            super::copied(self.ty(among)),
            super::copied(self.ty(measure)),
            super::copied(self.ty(limit)),
        ];
        // The printer asks for these lines again, and they are there then too.
        front_lines(&of, bits)?;
        let shape = slice_to_vec(self.shape(key));
        let operands = vec![key, among, measure, limit];
        let r = self.push(Operation::Front { bits }, operands, Element::Bool, shape);
        proof {
            if r is Ok && old(self).wf() {
                let to = Ty { element: Element::Bool, shape: old(self).type_of(key).shape };
                let xs = (
                    old(self).m(key),
                    old(self).m(among),
                    old(self).m(measure),
                    old(self).m(limit),
                );
                assert(self.m(r->Ok_0) =~= means::front(bits as int, xs, to));
            }
        }
        r
    }
}

} // verus!
