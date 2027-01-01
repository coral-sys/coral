//! **The calls of a front as they stand in `crate::builder::front`**, and what is asked of them
//! (`lines_do_front`): on keys that are integers they give what `meaning::drawn::front` says.
//! The proof is cut in three that need nothing of each other: the search for the edge
//! ([`super::search`]), the count of the places before one ([`super::count`]), and that a row is
//! cut at one key ([`super::cut`]).
#[cfg(verus_keep_ghost)]
use crate::ir::{BinaryOperation, Element, Fold, Instruction, Number, Order, Ty, Val};
#[cfg(verus_keep_ghost)]
use crate::meaning::{drawn::is_key, means, num::*, ops::*, values, RunStart};
use crate::meaning::HloMeaning;
#[cfg(verus_keep_ghost)]
use crate::proofs::{module::input, rows::cell};
use vstd::prelude::*;

verus! {

/// The same integer everywhere.
pub(crate) open spec fn same_everywhere(n: int, to: Ty) -> HloMeaning {
    means::constant(Number::Int(n as i64), to)
}

/// One number for each of `rows`.
pub(crate) open spec fn short_of(e: Element, rows: u64) -> Ty {
    Ty { element: e, shape: seq![rows] }
}

/// So many for each.
pub(crate) open spec fn long_of(e: Element, rows: u64, n: u64) -> Ty {
    Ty { element: e, shape: seq![rows, n] }
}

/// And so many again for each of these.
pub(crate) open spec fn deep_of(e: Element, rows: u64, m: u64, n: u64) -> Ty {
    Ty { element: e, shape: seq![rows, m, n] }
}

/// The calls of `sums_from`: for each of a row's 15 bounds the measures of the places whose key is
/// at least that.
pub(crate) open spec fn sums_from_by(
    measure: HloMeaning,
    key: HloMeaning,
    bounds: HloMeaning,
    size: (u64, u64),
    e: Element,
) -> HloMeaning {
    let words = deep_of(Element::U32, size.0, 15, size.1);
    let to = deep_of(e, size.0, 15, size.1);
    let counts = means::compare(
        Order::Ge,
        means::broadcast(seq![0usize, 2usize], key, words),
        means::broadcast(seq![0usize, 1usize], bounds, words),
        deep_of(Element::Bool, size.0, 15, size.1),
    );
    let measure = means::broadcast(seq![0usize, 2usize], measure, to);
    let counted = means::select(counts, measure, same_everywhere(0, to), to);
    means::reduce(Fold::Add, seq![2usize], counted, long_of(e, size.0, 15))
}

/// The bounds of one look: 15 numbers a step apart behind the one found so far.
pub(crate) open spec fn bounds_by(found: HloMeaning, step: int, rows: u64) -> HloMeaning {
    let to = long_of(Element::U32, rows, 15);
    let nth = means::binary(BinaryOperation::Add, means::iota(1, to), same_everywhere(1, to), to);
    let ahead = means::binary(BinaryOperation::Multiply, nth, same_everywhere(step, to), to);
    means::binary(BinaryOperation::Add, means::broadcast(seq![0usize], found, to), ahead, to)
}

/// The calls of `bounds_held`: at how many of its bounds a row's sum still reaches the limit.
pub(crate) open spec fn held_by(
    sums: HloMeaning,
    limit: HloMeaning,
    rows: u64,
    e: Element,
) -> HloMeaning {
    let limits = means::broadcast(seq![0usize], limit, long_of(e, rows, 15));
    let held = means::compare(Order::Ge, sums, limits, long_of(Element::Bool, rows, 15));
    means::reduce(
        Fold::Add,
        seq![1usize],
        means::convert(held, long_of(Element::U32, rows, 15)),
        short_of(Element::U32, rows),
    )
}

/// One round of the loop of `edge_of`.
pub(crate) open spec fn step_by(
    measure: HloMeaning,
    key: HloMeaning,
    limit: HloMeaning,
    found: HloMeaning,
    step: int,
    size: (u64, u64),
    e: Element,
) -> HloMeaning {
    let word = short_of(Element::U32, size.0);
    let sums = sums_from_by(measure, key, bounds_by(found, step, size.0), size, e);
    let held = held_by(sums, limit, size.0, e);
    let held = means::binary(BinaryOperation::Multiply, held, same_everywhere(step, word), word);
    means::binary(BinaryOperation::Add, found, held, word)
}

/// The rounds from `step` on, each with a step 16 times smaller.
#[verifier::opaque]
pub(crate) open spec fn search_by(
    measure: HloMeaning,
    key: HloMeaning,
    limit: HloMeaning,
    found: HloMeaning,
    step: int,
    size: (u64, u64),
    e: Element,
) -> HloMeaning
    decreases step,
{
    if step <= 0 {
        found
    } else {
        search_by(
            measure,
            key,
            limit,
            step_by(measure, key, limit, found, step, size, e),
            step / 16,
            size,
            e,
        )
    }
}

/// The first step for keys of `bits` bits.
pub(crate) open spec fn first_step(bits: int) -> int {
    if bits == 16 {
        0x1000
    } else {
        0x1000_0000
    }
}

/// The calls of `edge_of`.
pub(crate) open spec fn edge_by(
    measure: HloMeaning,
    key: HloMeaning,
    limit: HloMeaning,
    size: (u64, u64),
    bits: int,
    e: Element,
) -> HloMeaning {
    let none = same_everywhere(0, short_of(Element::U32, size.0));
    search_by(measure, key, limit, none, first_step(bits), size, e)
}

/// The runs of 256 places that `n` places fill, the last one in part.
pub(crate) open spec fn runs_of(n: u64) -> u64 {
    if n % 256 == 0 {
        n / 256
    } else {
        (n / 256 + 1) as u64
    }
}

/// The calls of `lower_ones`.
pub(crate) open spec fn lower_ones_by(n: u64) -> HloMeaning {
    let ints = long_of(Element::I32, n, n);
    let before = means::compare(
        Order::Lt,
        means::iota(0, ints),
        means::iota(1, ints),
        long_of(Element::Bool, n, n),
    );
    means::convert(before, long_of(Element::Bf16, n, n))
}

/// The truth values as 0 and 1, in whole runs.
pub(crate) open spec fn padded_by(x: HloMeaning, size: (u64, u64)) -> HloMeaning {
    let ones = means::convert(x, long_of(Element::Bf16, size.0, size.1));
    let rest = size.1 % 256;
    if rest == 0 {
        ones
    } else {
        let more = same_everywhere(0, long_of(Element::Bf16, size.0, (256 - rest) as u64));
        means::concatenate(
            1,
            seq![ones, more],
            long_of(Element::Bf16, size.0, (runs_of(size.1) * 256) as u64),
        )
    }
}

/// The rows as runs of 256.
pub(crate) open spec fn blocks_by(x: HloMeaning, size: (u64, u64)) -> HloMeaning {
    means::reshape(padded_by(x, size), deep_of(Element::Bf16, size.0, runs_of(size.1), 256))
}

/// The calls of `counted_in_runs`: how many of its run are true before each place.
pub(crate) open spec fn in_run_by(ones: HloMeaning, rows: u64, runs: u64) -> HloMeaning {
    means::dot(
        (Seq::empty(), Seq::empty()),
        (seq![2usize], seq![0usize]),
        ones,
        lower_ones_by(256),
        deep_of(Element::F32, rows, runs, 256),
    )
}

/// The calls of `counted_by_run`: how many of each run are true.
pub(crate) open spec fn by_run(ones: HloMeaning, rows: u64, runs: u64) -> HloMeaning {
    let of_run = means::reduce(
        Fold::Add,
        seq![2usize],
        means::convert(ones, deep_of(Element::F32, rows, runs, 256)),
        long_of(Element::F32, rows, runs),
    );
    means::convert(of_run, long_of(Element::Bf16, rows, runs))
}

/// The calls of `counted_before_runs`: how many are true in the runs before each run.
pub(crate) open spec fn in_front_by(ones: HloMeaning, rows: u64, runs: u64) -> HloMeaning {
    means::dot(
        (Seq::empty(), Seq::empty()),
        (seq![1usize], seq![0usize]),
        by_run(ones, rows, runs),
        lower_ones_by(runs),
        long_of(Element::F32, rows, runs),
    )
}

/// Both together, for each place of each run.
pub(crate) open spec fn both_counts_by(x: HloMeaning, size: (u64, u64)) -> HloMeaning {
    let (rows, runs) = (size.0, runs_of(size.1));
    let to = deep_of(Element::F32, rows, runs, 256);
    let ones = blocks_by(x, size);
    means::binary(
        BinaryOperation::Add,
        means::broadcast(seq![0usize, 1usize], in_front_by(ones, rows, runs), to),
        in_run_by(ones, rows, runs),
        to,
    )
}

/// The calls of `count_before`.
pub(crate) open spec fn count_by(x: HloMeaning, size: (u64, u64)) -> HloMeaning {
    let (rows, n) = size;
    let all = means::reshape(
        both_counts_by(x, size),
        long_of(Element::F32, rows, (runs_of(n) * 256) as u64),
    );
    means::slice(crate::builder::sliced_from(2, 1, 0), all, long_of(Element::F32, rows, n))
}

/// Folding away the last of three dimensions leaves the first two.
pub(crate) proof fn lemma_two_left(a: u64, b: u64, c: u64)
    ensures
        crate::builder::lengths_left(seq![a, b, c], seq![2usize]) == seq![a, b],
{
    reveal_with_fuel(left_of, 4);
    let dims = seq![2usize];
    assert(dims[0] == 2usize);
    assert(dims.contains(2usize) && !dims.contains(0usize) && !dims.contains(1usize));
    assert(left_of(1, dims) =~= seq![0int]);
    assert(left_of(2, dims) =~= seq![0int, 1]);
    assert(crate::builder::lengths_left(seq![a, b, c], dims) =~= seq![a, b]);
}

/// The type of the products of the runs with a triangle: the runs, and the triangle's columns.
pub(crate) proof fn lemma_product_types(rows: u64, runs: u64, n: u64)
    ensures
        ({
            let (none, first) = (Seq::<usize>::empty(), seq![0usize]);
            let (deep, long, square) = (seq![rows, runs, 256u64], seq![rows, runs], seq![n, n]);
            let left = |s: Seq<u64>, d: Seq<usize>| crate::builder::lengths_left(s, none + d);
            &&& lengths(deep, none) + left(deep, seq![2usize]) + left(square, first) == seq![
                rows,
                runs,
                n,
            ]
            &&& lengths(long, none) + left(long, seq![1usize]) + left(square, first) == seq![
                rows,
                n,
            ]
        }),
{
    let none = Seq::<usize>::empty();
    let (d0, d1, d2) = (seq![0usize], seq![1usize], seq![2usize]);
    assert(none + d0 =~= d0 && none + d1 =~= d1 && none + d2 =~= d2);
    lemma_two_left(rows, runs, 256);
    crate::proofs::norm::lemma_one_line_left(rows, runs);
    reveal_with_fuel(left_of, 3);
    assert(d0[0] == 0usize);
    assert(d0.contains(0usize) && !d0.contains(1usize));
    assert(left_of(1, d0) =~= Seq::<int>::empty());
    assert(left_of(2, d0) =~= seq![1int]);
    assert(crate::builder::lengths_left(seq![n, n], d0) =~= seq![n]);
    assert(lengths(seq![rows, runs, 256u64], none) =~= Seq::<u64>::empty());
    assert(lengths(seq![rows, runs], none) =~= Seq::<u64>::empty());
    assert(Seq::<u64>::empty() + seq![rows, runs] + seq![n] =~= seq![rows, runs, n]);
    assert(Seq::<u64>::empty() + seq![rows] + seq![n] =~= seq![rows, n]);
}

/// The operands of a front: the keys, which places take part, their measures, and each row's limit.
pub type FrontOperands = (HloMeaning, HloMeaning, HloMeaning, HloMeaning);

/// The measures of those that are among them, and 0 for the others.
pub(crate) open spec fn masked_of(
    among: HloMeaning,
    measure: HloMeaning,
    size: (u64, u64),
    e: Element,
) -> HloMeaning {
    let to = long_of(e, size.0, size.1);
    means::select(among, measure, same_everywhere(0, to), to)
}

/// It of the operands.
pub(crate) open spec fn masked_by(of: FrontOperands, size: (u64, u64), e: Element) -> HloMeaning {
    masked_of(of.1, of.2, size, e)
}

/// How the keys stand to the edge at each place: the calls of `against_edge`.
pub(crate) open spec fn stands_by(
    order: Order,
    key: HloMeaning,
    edge: HloMeaning,
    size: (u64, u64),
) -> HloMeaning {
    means::compare(
        order,
        key,
        means::broadcast(seq![0usize], edge, long_of(Element::U32, size.0, size.1)),
        long_of(Element::Bool, size.0, size.1),
    )
}

/// The calls of `those_kept`: above the edge, or at it with room.
pub(crate) open spec fn kept_of(
    among: HloMeaning,
    above: HloMeaning,
    tied: HloMeaning,
    has_room: HloMeaning,
    size: (u64, u64),
) -> HloMeaning {
    let on = long_of(Element::Bool, size.0, size.1);
    means::binary(
        BinaryOperation::Or,
        means::binary(BinaryOperation::And, among, above, on),
        means::binary(BinaryOperation::And, tied, has_room, on),
        on,
    )
}

/// The calls of `room_at_edge`: whether what stands above the edge, `above` for each row, and the
/// measures of the places at it that stand before a place, come to less than the limit.
pub(crate) open spec fn room_by(
    tied: HloMeaning,
    measure: HloMeaning,
    above: HloMeaning,
    limit: HloMeaning,
    size: (u64, u64),
    e: Element,
) -> HloMeaning {
    let to = long_of(e, size.0, size.1);
    let earlier = means::convert(count_by(tied, size), to);
    let of_equals = means::binary(BinaryOperation::Multiply, earlier, measure, to);
    let before = means::binary(
        BinaryOperation::Add,
        means::broadcast(seq![0usize], above, to),
        of_equals,
        to,
    );
    means::compare(
        Order::Lt,
        before,
        means::broadcast(seq![0usize], limit, to),
        long_of(Element::Bool, size.0, size.1),
    )
}

/// The calls of `sum_above`.
pub(crate) open spec fn sum_above_by(
    above: HloMeaning,
    measure: HloMeaning,
    size: (u64, u64),
    e: Element,
) -> HloMeaning {
    let to = long_of(e, size.0, size.1);
    means::reduce(
        Fold::Add,
        seq![1usize],
        means::select(above, measure, same_everywhere(0, to), to),
        short_of(e, size.0),
    )
}

/// **The calls of `front`**, for measures of type `e`.
pub(crate) open spec fn front_by(
    of: FrontOperands,
    size: (u64, u64),
    bits: int,
    e: Element,
) -> HloMeaning {
    let measure = masked_by(of, size, e);
    let edge = edge_by(measure, of.0, of.3, size, bits, e);
    let above = stands_by(Order::Gt, of.0, edge, size);
    let tied = means::binary(
        BinaryOperation::And,
        of.1,
        stands_by(Order::Eq, of.0, edge, size),
        long_of(Element::Bool, size.0, size.1),
    );
    let has_room = room_by(tied, measure, sum_above_by(above, measure, size, e), of.3, size, e);
    kept_of(of.1, above, tied, has_room, size)
}

/// Four values that a front takes, by their types.
pub(crate) open spec fn are_front_types(tys: Seq<Ty>) -> bool {
    &&& tys.len() == 4 && tys[0].element is U32 && tys[0].shape.len() == 2
    &&& tys[1] == (Ty { element: Element::Bool, shape: tys[0].shape })
    &&& (tys[2].element is I32 || tys[2].element is I64) && tys[2].shape == tys[0].shape
    &&& tys[3] == (Ty { element: tys[2].element, shape: seq![tys[0].shape[0]] })
}

/// The inputs of the module that has the lines alone.
pub(crate) open spec fn given_operands(tys: Seq<Ty>) -> FrontOperands {
    (input(0, tys[0]), input(1, tys[1]), input(2, tys[2]), input(3, tys[3]))
}

/// **The printed lines are those calls** of the four operands.
#[verifier::opaque]
pub(crate) open spec fn are_lines_of_front(
    steps: Seq<Instruction>,
    v: Val,
    tys: Seq<Ty>,
    size: (u64, u64),
    bits: int,
    e: Element,
) -> bool {
    forall|w: RunStart| #[trigger]
        values(w, tys, Seq::empty(), steps)[v.0 as int] == front_by(
            given_operands(tys),
            size,
            bits,
            e,
        )(w)
}

/// **The lines of a front of keys of `bits` bits**, which read values of the types `of`: a row in
/// the table of abbreviations ([`crate::meaning::lines`]). In every run they give what the calls of
/// `front_by` give, and of these `theorem_front_lines` says that they are what
/// `meaning::drawn::front` says.
pub closed spec fn are_front_lines(
    steps: Seq<Instruction>,
    v: Val,
    of: Seq<Ty>,
    bits: int,
) -> bool {
    let size = (of[0].shape[0], of[0].shape[1]);
    &&& are_front_types(of) && 1 <= size.1 <= 0x10_0000 && (bits == 16 || bits == 32)
    &&& are_lines_of_front(steps, v, of, size, bits, of[2].element)
}

/// Lines that are the calls of a front are a front's lines, if the types and sizes are a front's.
pub(crate) proof fn lemma_are_front_lines(steps: Seq<Instruction>, v: Val, of: Seq<Ty>, bits: int)
    requires
        are_front_types(of),
        1 <= of[0].shape[1] <= 0x10_0000,
        bits == 16 || bits == 32,
        are_lines_of_front(steps, v, of, (of[0].shape[0], of[0].shape[1]), bits, of[2].element),
    ensures
        are_front_lines(steps, v, of, bits),
{
}

/// The operands are of a front's types, and row `r` of chip `c` has integers for keys.
#[verifier::opaque]
pub(crate) open spec fn has_integer_keys(
    of: FrontOperands,
    size: (u64, u64),
    bits: int,
    e: Element,
    w: RunStart,
    at: (int, int),
) -> bool {
    &&& of.0(w).ty == long_of(Element::U32, size.0, size.1)
    &&& of.1(w).ty == long_of(Element::Bool, size.0, size.1)
    &&& of.2(w).ty == long_of(e, size.0, size.1) && of.3(w).ty == short_of(e, size.0)
    &&& w.exact && 0 <= at.1 < size.0
    &&& forall|k: int|
        0 <= k < size.1 ==> (#[trigger] cell(of.0(w), at.0, at.1, k)) is Int && is_key(
            bits,
            cell(of.0(w), at.0, at.1, k),
        )
}

/// **The calls of a front of these sizes give what `front` says**, wherever that says something, in
/// each row whose keys are integers. Keys that stand in the order of numbers (`HloNum::Ranked`) are
/// integers on a chip, and they give what these give (`lemma_order_is_enough`).
#[verifier::opaque]
pub(crate) open spec fn lines_do_front(size: (u64, u64), bits: int, e: Element) -> bool {
    forall|of: FrontOperands, w: RunStart, c: int, r: int, t: int|
        #![trigger cell(front_by(of, size, bits, e)(w), c, r, t)]
        has_integer_keys(of, size, bits, e, w, (c, r)) && 0 <= t < size.1 ==> ({
            let said = cell(
                means::front(bits, of, long_of(Element::Bool, size.0, size.1))(w),
                c,
                r,
                t,
            );
            said is Int ==> cell(front_by(of, size, bits, e)(w), c, r, t) == said
        })
}

/// **The printed lines of every front that a sampler has do what its meaning says**
/// (`theorem_front_lines`).
pub(crate) open spec fn front_lines_are_right() -> bool {
    forall|size: (u64, u64), bits: int, e: Element|
        1 <= size.1 <= 0x10_0000 && (bits == 16 || bits == 32) && (e is I32 || e is I64)
            ==> #[trigger] lines_do_front(size, bits, e)
}

} // verus!
