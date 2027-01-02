//! **A text's value: a function of one element.** `value(text, start, v, chip, place)` is what
//! value `v` of the text has on that chip at that place, from what the program is given.
//!
//! - `of_line` is one line alone: what it makes of its operands' elements. It has no recursion.
//! - `value` is `of_line` with the operands' own values (`lemma_value`).
//!
//! A place is one number a dimension. Each line that moves elements has a named function from a
//! place of the result to the operand's. `value` says something at every place; what is asked of it
//! are places inside the shape.
#[cfg(verus_keep_ghost)]
use crate::lines::{BinaryOp, Reduction, ExternalKernel, Line, Comparison, UnaryOp, ProgramValue};
use crate::number::{Meaning, ElementValue};
#[cfg(verus_keep_ghost)]
use crate::number::{
    as_float, compared, constant_by, converted, gathered, gathered_over, holds, in_range, is_float,
    is_of_type, is_signed, of_pattern, one, pattern, patterns, range, said, same_bits, truth, two,
};
use coral_tpu_words::shapes::Element;
#[cfg(verus_keep_ghost)]
use coral_tpu_words::shapes::{flat, inside, unflat, volume};
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- Arrays and what a run is given
/// The type of an array on one chip.
pub ghost struct ArrayType {
    /// The type of its elements.
    pub element: Element,
    /// Its lengths.
    pub shape: Seq<u64>,
}

/// What each chip has of an array: by the chip and the place.
pub type ChipElements = spec_fn(int, Seq<int>) -> ElementValue;

/// An array as one chip has it.
pub ghost struct Array {
    /// Its type.
    pub kind: ArrayType,
    /// Its element at each place.
    pub at: spec_fn(Seq<int>) -> ElementValue,
}

/// Result `which` of an external kernel, by its name and its own text, from the arrays that the
/// chip hands it. The model says nothing of what these functions are.
pub type KernelResults = spec_fn(Seq<u8>, Seq<u8>, Seq<Array>, int) -> spec_fn(
    Seq<int>,
) -> ElementValue;

/// The order in which a sort puts a line: by the sort's first value, the line's place without its
/// last number, and its keys.
pub type Orders = spec_fn(int, Seq<int>, Seq<ElementValue>) -> Seq<int>;

/// Element `place` of operand `k` on a chip.
pub type OperandElements = spec_fn(int, int, Seq<int>) -> ElementValue;

/// What a run has where a line says nothing: by the value, the chip, the place, and **all that the
/// line is given**, whole, on every chip. For a chip number outside the run's chips it is told
/// nothing (`told_on`).
pub type Others = spec_fn(int, int, Seq<int>, OperandElements) -> ElementValue;

/// **What a run of a text starts from, and what it does not work out itself.** Nothing of it hangs
/// on the chip but the arguments and `other`.
pub ghost struct RunInputs {
    /// How many chips run the program.
    pub chips: nat,
    /// The functions, and how the run rounds.
    pub meaning: Meaning,
    /// The program's arguments, by their number.
    pub arguments: spec_fn(int) -> ChipElements,
    /// What each external kernel gives.
    pub kernels: KernelResults,
    /// A whole number of which nothing is known: by the value, the place, and what enters.
    pub guess: spec_fn(int, Seq<int>, Seq<ElementValue>) -> int,
    /// The order in which each sort puts its elements.
    pub orders: Orders,
    /// The number where nothing is known and nobody has named what it can be made of.
    pub other: Others,
}

/// `o` has each place below `n` once.
#[verifier::opaque]
pub open spec fn is_order(o: Seq<int>, n: nat) -> bool {
    &&& o.len() == n && o.no_duplicates()
    &&& forall|j: int| 0 <= j < n ==> 0 <= #[trigger] o[j] < n
}

/// Key `a` is larger than key `b`.
#[verifier::opaque]
pub open spec fn is_larger(a: ElementValue, b: ElementValue) -> bool {
    compared(Comparison::Gt, a, b) == ElementValue::Int(1)
}

/// Every two keys can be compared.
#[verifier::opaque]
pub open spec fn comparable(keys: Seq<ElementValue>) -> bool {
    forall|a: int, b: int|
        0 <= a < keys.len() && 0 <= b < keys.len() ==> compared(
            Comparison::Eq,
            #[trigger] keys[a],
            #[trigger] keys[b],
        ) is Int
}

/// Every key is a whole number.
#[verifier::opaque]
pub open spec fn all_wholes(keys: Seq<ElementValue>) -> bool {
    forall|a: int| 0 <= a < keys.len() ==> (#[trigger] keys[a]) is Int
}

/// **The sorts of a run are sorts**: each place once; from the largest key on, where the keys can
/// be compared; and of equal WHOLE numbers the one that stood first comes first. Equal floats come
/// in any order, since 0 and minus 0 are one number here.
#[verifier::opaque]
pub open spec fn sorts_fairly(orders: Orders) -> bool {
    forall|v: int, line: Seq<int>, keys: Seq<ElementValue>|
        is_sorted(keys, #[trigger] orders(v, line, keys))
}

/// `o` is an order of these keys, as `sorts_fairly` asks.
#[verifier::opaque]
pub open spec fn is_sorted(keys: Seq<ElementValue>, o: Seq<int>) -> bool {
    &&& is_order(o, keys.len())
    &&& comparable(keys) ==> forall|j: int, k: int|
        0 <= j < k < o.len() ==> !is_larger(keys[#[trigger] o[k]], keys[#[trigger] o[j]])
    &&& all_wholes(keys) ==> forall|j: int, k: int|
        0 <= j < k < o.len() && keys[#[trigger] o[j]] == keys[#[trigger] o[k]] ==> o[j] < o[k]
}

// ---------------------------------------------------------------- Places
/// The same element in the same flat order.
#[verifier::opaque]
pub open spec fn reshaped(from: Seq<u64>, to: Seq<u64>, i: Seq<int>) -> Seq<int> {
    unflat(from, flat(to, i))
}

/// Dimension `p` of the result is dimension `perm[p]` of the operand.
#[verifier::opaque]
pub open spec fn transposed(perm: Seq<u64>, i: Seq<int>) -> Seq<int> {
    Seq::new(perm.len(), |d: int| i[perm.index_of(d as u64)])
}

/// Dimension `p` of the operand, of the shape `from`, is dimension `to[p]` of the result; one of
/// size 1 is repeated.
#[verifier::opaque]
pub open spec fn stretched(from: Seq<u64>, to: Seq<u64>, i: Seq<int>) -> Seq<int> {
    Seq::new(
        from.len(),
        |p: int|
            if from[p] == 1 {
                0
            } else {
                i[to[p] as int]
            },
    )
}

/// The place that lies `starts` further on.
#[verifier::opaque]
pub open spec fn moved(starts: Seq<u64>, i: Seq<int>) -> Seq<int> {
    Seq::new(starts.len(), |d: int| i[d] + starts[d])
}

/// In which of the parts of these lengths, one behind the other, place `x` is, and where there.
#[verifier::opaque]
pub open spec fn part_of(lengths: Seq<int>, x: int) -> (int, int)
    decreases lengths.len(),
{
    if lengths.len() == 0 || x < lengths[0] {
        (0, x)
    } else {
        let (k, rest) = part_of(lengths.drop_first(), x - lengths[0]);
        (k + 1, rest)
    }
}

/// How many dimensions below `d` are not in `used`.
#[verifier::opaque]
pub open spec fn free_below(used: Seq<u64>, d: nat) -> nat
    decreases d,
{
    if d == 0 {
        0
    } else if used.contains((d - 1) as u64) {
        free_below(used, (d - 1) as nat)
    } else {
        free_below(used, (d - 1) as nat) + 1
    }
}

/// **The place of an operand of `axes` dimensions in a product**: its batch dimensions are the
/// result's first ones, the summed ones are at `k`, and the others are the result's from `first`
/// on.
#[verifier::opaque]
pub open spec fn in_product(
    axes: nat,
    (batch, sum): (Seq<u64>, Seq<u64>),
    first: int,
    i: Seq<int>,
    k: Seq<int>,
) -> Seq<int> {
    Seq::new(
        axes,
        |d: int|
            if batch.contains(d as u64) {
                i[batch.index_of(d as u64)]
            } else if sum.contains(d as u64) {
                k[sum.index_of(d as u64)]
            } else {
                i[first + free_below(batch + sum, d as nat)]
            },
    )
}

/// The place of the operand of a reduction over `dims`, which are at `k`.
#[verifier::opaque]
pub open spec fn in_reduction(axes: nat, dims: Seq<u64>, i: Seq<int>, k: Seq<int>) -> Seq<int> {
    in_product(axes, (Seq::empty(), dims), 0, i, k)
}

/// The lengths of the dimensions `dims` of a shape.
#[verifier::opaque]
pub open spec fn lengths_of(s: Seq<u64>, dims: Seq<u64>) -> Seq<u64> {
    Seq::new(dims.len(), |p: int| s[dims[p] as int])
}

/// `n` taken to the nearest number of `0 .. rows`.
#[verifier::opaque]
pub open spec fn clamped(n: int, rows: int) -> int {
    if n < 0 {
        0
    } else if n >= rows {
        rows - 1
    } else {
        n
    }
}

// ---------------------------------------------------------------- Put, and take
/// Row `u` is put at place `x`.
#[verifier::opaque]
pub open spec fn stands_at(target: spec_fn(int) -> int, rows: int, u: int, x: int) -> bool {
    0 <= u < rows && target(u) == x
}

/// At most one row is put at place `x`.
#[verifier::opaque]
pub open spec fn one_at_most(target: spec_fn(int) -> int, rows: int, x: int) -> bool {
    forall|u: int, w: int| #[trigger]
        stands_at(target, rows, u, x) && #[trigger] stands_at(target, rows, w, x) ==> u == w
}

/// **Element `x` behind a put**: the new one of the row that is put there, else the old one. It is
/// asked where one row at most is put there (`made`).
#[verifier::opaque]
pub open spec fn stored<A>(
    target: spec_fn(int) -> int,
    rows: int,
    old: spec_fn(int) -> A,
    new: spec_fn(int) -> A,
    x: int,
) -> A {
    if exists|u: int| stands_at(target, rows, u, x) {
        new(choose|u: int| stands_at(target, rows, u, x))
    } else {
        old(x)
    }
}

/// The whole number that an element is, and 0 of any other.
#[verifier::opaque]
pub open spec fn whole_of(x: ElementValue) -> int {
    match x {
        ElementValue::Int(n) => n,
        _ => 0,
    }
}

/// Number `a` of row `u` of a list of places.
#[verifier::opaque]
pub open spec fn number_of(list: ChipElements, c: int, u: int, a: int) -> ElementValue {
    list(c, seq![u, a])
}

/// On chip `c` each number of the first `rows` rows of a list is a whole one, `k` in a row.
#[verifier::opaque]
pub open spec fn all_whole(list: ChipElements, c: int, rows: int, k: nat) -> bool {
    forall|u: int, a: int|
        0 <= u < rows && 0 <= a < k ==> #[trigger] number_of(list, c, u, a) is Int
}

/// The `k` numbers of row `u`.
#[verifier::opaque]
pub open spec fn named_by(list: ChipElements, c: int, u: int, k: nat) -> Seq<int> {
    Seq::new(k, |a: int| whole_of(number_of(list, c, u, a)))
}

/// And no two rows have the same, also of those that name no place.
#[verifier::opaque]
pub open spec fn all_differ(list: ChipElements, c: int, rows: int, k: nat) -> bool {
    forall|u: int, w: int|
        0 <= u < w < rows ==> #[trigger] named_by(list, c, u, k) != #[trigger] named_by(
            list,
            c,
            w,
            k,
        )
}

/// **A place of these dimensions as one number**, the last fastest; -1 if one of its numbers is out
/// of range. Not by the numbers counted together: page 1, place -1 is the last place of page 0 by
/// its count, and is nowhere.
#[verifier::opaque]
pub open spec fn place_in(first: Seq<u64>, at: Seq<int>) -> int {
    if inside(first, at) {
        flat(first, at)
    } else {
        -1
    }
}

// ---------------------------------------------------------------- One line
/// The values that a line reads, in order.
#[verifier::opaque]
pub open spec fn operands(line: Line) -> Seq<usize> {
    match line {
        Line::Argument(_)
        | Line::Part { .. }
        | Line::Constant(_)
        | Line::Iota { .. }
        | Line::ChipIndex => Seq::empty(),
        Line::Convert(x)
        | Line::BitcastConvert(x)
        | Line::IsFinite(x)
        | Line::Unary(_, x)
        | Line::Reshape(x)
        | Line::Barrier(x)
        | Line::AllReduce(x) => seq![x],
        Line::Transpose { x, .. }
        | Line::Broadcast { x, .. }
        | Line::Slice { x, .. }
        | Line::Reduce { x, .. }
        | Line::AllGather { x, .. }
        | Line::AllToAll { x, .. } => seq![x],
        Line::Binary(_, x, y) | Line::Compare(_, x, y) => seq![x, y],
        Line::Dot { x, y, .. } => seq![x, y],
        Line::TakeRows { x, at } | Line::TakeAlong { x, at } => seq![x, at],
        Line::Select(on, yes, no) => seq![on, yes, no],
        Line::PutRows { x, at, new, .. } => seq![x, at, new],
        Line::Concatenate { xs, .. } | Line::Sort { xs } | Line::Call { xs, .. } => xs@,
    }
}

// Each function that a line hands on has a name, so that a lemma can speak of it.
/// The list of a put, on each chip.
#[verifier::opaque]
pub open spec fn listed(given: OperandElements) -> ChipElements {
    |c: int, u: Seq<int>| given(1, c, u)
}

/// The place that row `u` is put at, of the dimensions `first`.
#[verifier::opaque]
pub open spec fn slots_given(given: OperandElements, c: int, first: Seq<u64>) -> spec_fn(
    int,
) -> int {
    |u: int| place_in(first, named_by(listed(given), c, u, first.len()))
}

/// The element at `i` of the array as it was: `x` is its own place, and the only one asked.
#[verifier::opaque]
pub open spec fn old_rows(given: OperandElements, c: int, i: Seq<int>) -> spec_fn(
    int,
) -> ElementValue {
    |x: int| given(0, c, i)
}

/// The element at `i` of the new rows, in row `u`.
#[verifier::opaque]
pub open spec fn new_rows(given: OperandElements, c: int, i: Seq<int>, k: nat) -> spec_fn(
    int,
) -> ElementValue {
    |u: int| given(2, c, seq![u] + i.skip(k as int))
}

/// The place that a take reads: the `k` numbers that stand at `p`, each held inside its range.
#[verifier::opaque]
pub open spec fn held_inside(
    given: OperandElements,
    c: int,
    s: Seq<u64>,
    p: Seq<int>,
    k: nat,
) -> Seq<int> {
    Seq::new(k, |a: int| clamped(whole_of(given(1, c, p.push(a))), s[a] as int))
}

/// A product's term, by the place in the summed dimensions. Of each operand: how many dimensions it
/// has, its batch and its summed ones, and where its others begin in the result.
#[verifier::opaque]
pub open spec fn product_at(
    given: OperandElements,
    c: int,
    i: Seq<int>,
    x: (nat, Seq<u64>, Seq<u64>, int),
    y: (nat, Seq<u64>, Seq<u64>, int),
    e: Element,
) -> spec_fn(Seq<int>) -> ElementValue {
    |k: Seq<int>|
        two(
            BinaryOp::Multiply,
            e,
            given(0, c, in_product(x.0, (x.1, x.2), x.3, i, k)),
            given(1, c, in_product(y.0, (y.1, y.2), y.3, i, k)),
        )
}

/// What a reduction gathers, by the place in the dimensions that go.
#[verifier::opaque]
pub open spec fn reduced_at(
    given: OperandElements,
    c: int,
    i: Seq<int>,
    axes: nat,
    dims: Seq<u64>,
) -> spec_fn(Seq<int>) -> ElementValue {
    |k: Seq<int>| given(0, c, in_reduction(axes, dims, i, k))
}

/// What a sum over the chips gathers.
#[verifier::opaque]
pub open spec fn on_each_chip(given: OperandElements, i: Seq<int>) -> spec_fn(int) -> ElementValue {
    |p: int| given(0, p, i)
}

/// **What a line makes of its operands' elements, as far as it is known**: result `which` of
/// `line`, of type `to`, on chip `c` at place `i`. `xs` are the operands' types, `v` the value that
/// the line stands at.
#[verifier::opaque]
pub open spec fn made(
    s: RunInputs,
    kernels: Seq<ExternalKernel>,
    (v, line, which): (int, Line, int),
    to: ArrayType,
    xs: Seq<ArrayType>,
    given: OperandElements,
    c: int,
    i: Seq<int>,
) -> ElementValue {
    let (m, e) = (s.meaning, to.element);
    match line {
        Line::Argument(n) => (s.arguments)(n as int)(c, i),
        Line::Part { .. } => ElementValue::Unknown,
        Line::Constant(n) => constant_by(m.of, n, e),
        Line::Iota { dim } => converted(ElementValue::Int(i[dim as int]), e),
        Line::ChipIndex => ElementValue::Int(c),
        Line::Convert(_) => converted(given(0, c, i), e),
        Line::BitcastConvert(_) => same_bits(m, given(0, c, i), xs[0].element, e),
        Line::IsFinite(_) => truth(given(0, c, i) is Real),
        Line::Unary(op, _) => one(m, op, e, given(0, c, i)),
        Line::Binary(op, _, _) => two(op, e, given(0, c, i), given(1, c, i)),
        Line::Compare(order, _, _) => compared(order, given(0, c, i), given(1, c, i)),
        Line::Select(_, _, _) => match given(0, c, i) {
            ElementValue::Int(b) => if b != 0 {
                given(1, c, i)
            } else {
                given(2, c, i)
            },
            _ => ElementValue::Unknown,
        },
        Line::Reshape(_) => given(0, c, reshaped(xs[0].shape, to.shape, i)),
        Line::Barrier(_) => given(0, c, i),
        Line::Transpose { from, .. } => given(0, c, transposed(from@, i)),
        Line::Broadcast { to: dims, .. } => given(0, c, stretched(xs[0].shape, dims@, i)),
        Line::Slice { starts, .. } => given(0, c, moved(starts@, i)),
        Line::Concatenate { dim, .. } => {
            let d = dim as int;
            let (k, x) = part_of(Seq::new(xs.len(), |k: int| xs[k].shape[d] as int), i[d]);
            given(k, c, i.update(d, x))
        },
        Line::Dot { batch_x, batch_y, sum_x, sum_y, .. } => {
            let (bx, by, kx, ky) = (batch_x@, batch_y@, sum_x@, sum_y@);
            let (rx, ry) = (xs[0].shape.len(), xs[1].shape.len());
            let rest = rx - kx.len();
            gathered_over(
                Reduction::Add,
                e,
                lengths_of(xs[0].shape, kx),
                product_at(given, c, i, (rx, bx, kx, bx.len() as int), (ry, by, ky, rest), e),
            )
        },
        Line::TakeRows { .. } => {
            let (r, k) = (xs[1].shape.len() - 1, xs[1].shape.last() as nat);
            if forall|a: int| 0 <= a < k ==> #[trigger] given(1, c, i.take(r).push(a)) is Int {
                given(0, c, held_inside(given, c, xs[0].shape, i.take(r), k) + i.skip(r))
            } else {
                ElementValue::Unknown
            }
        },
        Line::TakeAlong { .. } => match given(1, c, i) {
            ElementValue::Int(n) => given(
                0,
                c,
                i.drop_last().push(clamped(n, xs[0].shape.last() as int)),
            ),
            _ => ElementValue::Unknown,
        },
        Line::PutRows { differ, .. } => {
            let (rows, k) = (xs[1].shape[0] as int, xs[1].shape[1] as nat);
            let first = xs[0].shape.take(k as int);
            // A promise to the compiler that is false on one chip leaves nothing known on any.
            // And without the promise two rows at one place leave either: in which order a machine
            // puts them the StableHLO specification does not say.
            if all_whole(listed(given), c, rows, k) && (differ ==> forall|d: int|
                0 <= d < s.chips ==> #[trigger] all_differ(listed(given), d, rows, k)) && (!differ
                ==> one_at_most(
                slots_given(given, c, first),
                rows,
                place_in(first, i.take(k as int)),
            )) {
                stored(
                    slots_given(given, c, first),
                    rows,
                    old_rows(given, c, i),
                    new_rows(given, c, i, k),
                    place_in(first, i.take(k as int)),
                )
            } else {
                ElementValue::Unknown
            }
        },
        Line::Reduce { by, dims, .. } => gathered_over(
            by,
            e,
            lengths_of(xs[0].shape, dims@),
            reduced_at(given, c, i, xs[0].shape.len(), dims@),
        ),
        Line::Sort { .. } => {
            let (at, n) = (i.drop_last(), xs[0].shape.last());
            let keys = Seq::new(n as nat, |a: int| given(0, c, at.push(a)));
            given(which, c, at.push((s.orders)(v, at, keys)[i.last()]))
        },
        Line::AllReduce(_) => gathered(Reduction::Add, e, s.chips, on_each_chip(given, i)),
        Line::AllGather { dim, .. } => {
            let (d, own) = (dim as int, xs[0].shape[dim as int] as int);
            given(0, i[d] / own, i.update(d, i[d] % own))
        },
        Line::AllToAll { concat, split, .. } => {
            let (a, b, chips) = (concat as int, split as int, s.chips as int);
            let (own, piece) = (to.shape[a] as int / chips, xs[0].shape[b] as int / chips);
            let j = i.update(a, i[a] % own);
            given(0, i[a] / own, j.update(b, j[b] + c * piece))
        },
        Line::Call { kernel, .. } => {
            let of = kernels[kernel as int];
            let all = Seq::new(
                xs.len(),
                |k: int| Array { kind: xs[k], at: |i: Seq<int>| given(k, c, i) },
            );
            (s.kernels)(of.name@, of.text@, all, which)(i)
        },
    }
}

/// **A term of a product as it enters**: two factors, and if one is the number 0 and the other is a
/// number too, then 0 and 0. 0 times a number is 0, and adding it changes nothing. So what stands
/// beside a share of 0 is not seen, but that it is a number.
#[verifier::opaque]
pub open spec fn as_term(x: ElementValue, y: ElementValue) -> (ElementValue, ElementValue) {
    if x is Real && y is Real && (x == ElementValue::Real(0real) || y == ElementValue::Real(
        0real,
    )) {
        (ElementValue::Real(0real), ElementValue::Real(0real))
    } else {
        (x, y)
    }
}

/// **The numbers that enter**: just those of its operands' elements that a line reads for the
/// element at `i` of chip `c`. What a run rounds, or picks where nothing is known, hangs on these.
#[verifier::opaque]
pub open spec fn entering(
    chips: nat,
    line: Line,
    to: ArrayType,
    xs: Seq<ArrayType>,
    given: OperandElements,
    c: int,
    i: Seq<int>,
) -> Seq<ElementValue> {
    match line {
        Line::Dot { batch_x, batch_y, sum_x, sum_y, .. } => {
            let (bx, by, kx, ky) = (batch_x@, batch_y@, sum_x@, sum_y@);
            let (rx, ry) = (xs[0].shape.len(), xs[1].shape.len());
            let sizes = lengths_of(xs[0].shape, kx);
            let n = volume(sizes) as nat;
            let term = |k: int|
                as_term(
                    given(0, c, in_product(rx, (bx, kx), bx.len() as int, i, unflat(sizes, k))),
                    given(1, c, in_product(ry, (by, ky), rx - kx.len(), i, unflat(sizes, k))),
                );
            Seq::new(n, |k: int| term(k).0) + Seq::new(n, |k: int| term(k).1)
        },
        Line::Reduce { dims, .. } => {
            let sizes = lengths_of(xs[0].shape, dims@);
            Seq::new(
                volume(sizes) as nat,
                |k: int| given(0, c, in_reduction(xs[0].shape.len(), dims@, i, unflat(sizes, k))),
            )
        },
        Line::AllReduce(_) => Seq::new(chips, |p: int| given(0, p, i)),
        Line::Convert(_) | Line::BitcastConvert(_) | Line::Unary(..) => seq![given(0, c, i)],
        Line::Binary(..) | Line::Compare(..) => seq![given(0, c, i), given(1, c, i)],
        _ => Seq::empty(),
    }
}

/// **`entering` names all that a number of this line can be made of.** Of a line that is not here
/// that is not said, so where nothing is known of it, it may be made of anything that the line is
/// given (`RunInputs::other`): a take whose place is no whole number, a put whose promise is
/// broken. Any number may stand there, also one that depends on other rows of the operands.
#[verifier::opaque]
pub open spec fn names_all(line: Line) -> bool {
    match line {
        Line::Dot { .. }
        | Line::Reduce { .. }
        | Line::AllReduce(_)
        | Line::Convert(_)
        | Line::BitcastConvert(_)
        | Line::Unary(..)
        | Line::Binary(..)
        | Line::Compare(..) => true,
        _ => false,
    }
}

/// What a run may make up a number of on chip `c`: all that the line is given, or nothing if the
/// run has no chip `c`. So what it makes up there is the same from every memory.
#[verifier::opaque]
pub open spec fn told_on(chips: nat, c: int, given: OperandElements) -> OperandElements {
    if 0 <= c < chips {
        given
    } else {
        |k: int, d: int, j: Seq<int>| ElementValue::Unknown
    }
}

/// On each chip of the run this is all that the line is given.
pub proof fn lemma_told_all(chips: nat, c: int, given: OperandElements)
    ensures
        0 <= c < chips ==> told_on(chips, c, given) == given,
{
    reveal(told_on);
}

/// **One line**: what it makes, as an element of its type. `own` is the value that it is: what it
/// works out is rounded in that value's name.
#[verifier::opaque]
pub open spec fn of_line(
    s: RunInputs,
    kernels: Seq<ExternalKernel>,
    (v, line, which, own): (int, Line, int, int),
    to: ArrayType,
    xs: Seq<ArrayType>,
    given: OperandElements,
    c: int,
    i: Seq<int>,
) -> ElementValue {
    let says = made(s, kernels, (v, line, which), to, xs, given, c, i);
    let n = if says is Unknown && !names_all(line) {
        (s.other)(own, c, i, told_on(s.chips, c, given))
    } else {
        says
    };
    let enter = entering(s.chips, line, to, xs, given, c, i);
    said(
        to.element,
        n,
        works_out(line, xs, to.element) && !is_just_so(line, to.element, n),
        (s.meaning.round)(own, i, enter, n),
        (s.guess)(own, i, enter),
    )
}

/// Every number of format `from` is one of format `to` too.
#[verifier::opaque]
pub open spec fn widens(from: Element, to: Element) -> bool {
    from == to || from is F8E4M3Fn || from is Bf16 && to is F32 || from is F16 && to is F32
}

/// **The line works a float out**, and so rounds. One that moves it, takes the larger of two, or
/// turns its sign does not.
#[verifier::opaque]
pub open spec fn works_out(line: Line, xs: Seq<ArrayType>, to: Element) -> bool {
    match line {
        Line::Constant(_) | Line::Iota { .. } | Line::Dot { .. } | Line::AllReduce(_) => true,
        Line::Convert(_) => !widens(xs[0].element, to),
        Line::Unary(op, _) => !(op is Negate),
        Line::Binary(op, _, _) => !(op is Maximum || op is Minimum),
        Line::Reduce { by, .. } => by is Add,
        _ => false,
    }
}

/// **But what only writes a number down rounds nothing where the format holds it just so**: a
/// constant, a place's own number, a cast. So the 0 of a mask is 0 and the infinity below every
/// score is that, in every run. The StableHLO specification says so of a cast.
#[verifier::opaque]
pub open spec fn is_just_so(line: Line, to: Element, n: ElementValue) -> bool {
    (line is Constant || line is Iota || line is Convert) && holds(to, n)
}

// ---------------------------------------------------------------- The text
/// The type of a value.
#[verifier::opaque]
pub open spec fn kind_of(x: ProgramValue) -> ArrayType {
    ArrayType { element: x.element, shape: x.shape@ }
}

/// The line that makes value `v`, at which value it stands, and which of its results `v` is.
#[verifier::opaque]
pub open spec fn line_of(values: Seq<ProgramValue>, v: int) -> (int, Line, int) {
    match values[v].line {
        Line::Part { of, which } => (of as int, values[of as int].line, which as int),
        line => (v, line, 0),
    }
}

/// The types of the values that value `v` is made of.
#[verifier::opaque]
pub open spec fn kinds_read(values: Seq<ProgramValue>, v: int) -> Seq<ArrayType> {
    operands(line_of(values, v).1).map_values(|x: usize| kind_of(values[x as int]))
}

/// Value `v` is made of values before it alone.
#[verifier::opaque]
pub open spec fn reads_back(values: Seq<ProgramValue>, v: int) -> bool {
    &&& 0 <= v < values.len() && 0 <= line_of(values, v).0 <= v
    &&& forall|k: int|
        0 <= k < operands(line_of(values, v).1).len() ==> (#[trigger] operands(
            line_of(values, v).1,
        )[k]) < v
}

/// **Element `i` of value `v` on chip `c`.**
#[verifier::opaque]
pub open spec fn value(
    values: Seq<ProgramValue>,
    kernels: Seq<ExternalKernel>,
    s: RunInputs,
    v: int,
    c: int,
    i: Seq<int>,
) -> ElementValue
    decreases v, 2int,
{
    if 0 <= v < values.len() {
        let (at, line, which) = line_of(values, v);
        of_line(
            s,
            kernels,
            (at, line, which, v),
            kind_of(values[v]),
            kinds_read(values, v),
            given_to(values, kernels, s, v),
            c,
            i,
        )
    } else {
        ElementValue::Unknown
    }
}

/// What the operands of value `v` have.
#[verifier::opaque]
pub open spec fn given_to(
    values: Seq<ProgramValue>,
    kernels: Seq<ExternalKernel>,
    s: RunInputs,
    v: int,
) -> OperandElements
    decreases v, 1int,
{
    |k: int, c: int, i: Seq<int>| read(values, kernels, s, v, k, c, i)
}

/// Element `i` of the `k`-th value that value `v` is made of.
#[verifier::opaque]
pub open spec fn read(
    values: Seq<ProgramValue>,
    kernels: Seq<ExternalKernel>,
    s: RunInputs,
    v: int,
    k: int,
    c: int,
    i: Seq<int>,
) -> ElementValue
    decreases v, 0int,
{
    let all = operands(line_of(values, v).1);
    if 0 <= k < all.len() && all[k] < v {
        value(values, kernels, s, all[k] as int, c, i)
    } else {
        ElementValue::Unknown
    }
}

/// **A value is its line, over the values that it reads.** No proof has to unfold `value`.
pub proof fn lemma_value(
    values: Seq<ProgramValue>,
    kernels: Seq<ExternalKernel>,
    s: RunInputs,
    v: int,
    c: int,
    i: Seq<int>,
)
    requires
        0 <= v < values.len(),
    ensures
        ({
            let (at, line, which) = line_of(values, v);
            value(values, kernels, s, v, c, i) == of_line(
                s,
                kernels,
                (at, line, which, v),
                kind_of(values[v]),
                kinds_read(values, v),
                given_to(values, kernels, s, v),
                c,
                i,
            )
        }),
{
    // `value` names these two inside its recursion, so they have to be open too.
    reveal(given_to);
    reveal(read);
    reveal(value);
}

/// **Every element is one of its value's type**, in every run, whatever a kernel or the run's own
/// guess says. So two memories with its bytes have the same number.
pub proof fn lemma_of_its_type(
    values: Seq<ProgramValue>,
    kernels: Seq<ExternalKernel>,
    s: RunInputs,
    v: int,
    c: int,
    i: Seq<int>,
)
    requires
        0 <= v < values.len(),
    ensures
        is_of_type(values[v].element, value(values, kernels, s, v, c, i)),
{
    lemma_value(values, kernels, s, v, c, i);
    reveal(kind_of);
    reveal(of_line);
    reveal(said);
    reveal(as_float);
    reveal(is_of_type);
    lemma_guess_of_type(
        values[v].element,
        (s.guess)(
            v,
            i,
            entering(
                s.chips,
                line_of(values, v).1,
                kind_of(values[v]),
                kinds_read(values, v),
                given_to(values, kernels, s, v),
                c,
                i,
            ),
        ),
    );
}

/// The whole number that a run names is one of the type.
proof fn lemma_guess_of_type(e: Element, guess: int)
    ensures
        in_range(e, of_pattern(e, pattern(e, guess))) || is_float(e),
{
    reveal(of_pattern);
    reveal(pattern);
    reveal(in_range);
    reveal(range);
    reveal(patterns);
    reveal(is_signed);
    reveal(is_float);
    reveal(coral_tpu_words::shapes::width);
}

/// And what its line is given are those values.
pub proof fn lemma_given(
    values: Seq<ProgramValue>,
    kernels: Seq<ExternalKernel>,
    s: RunInputs,
    v: int,
    k: int,
    c: int,
    i: Seq<int>,
)
    requires
        reads_back(values, v),
        0 <= k < operands(line_of(values, v).1).len(),
    ensures
        given_to(values, kernels, s, v)(k, c, i) == value(
            values,
            kernels,
            s,
            operands(line_of(values, v).1)[k] as int,
            c,
            i,
        ),
{
    reveal(reads_back);
    // `read` names `value` inside the recursion, so that has to be open too.
    reveal(value);
    reveal_with_fuel(given_to, 2);
    reveal_with_fuel(read, 2);
    assert(given_to(values, kernels, s, v)(k, c, i) == read(values, kernels, s, v, k, c, i));
}

} // verus!
