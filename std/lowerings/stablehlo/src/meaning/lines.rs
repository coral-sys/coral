//! **A module with a line for each step** (`is_written_out`): each step that is one line stands as
//! it is, and each abbreviation, a step that stands for several lines, is replaced by its lines,
//! which are written down here one by one (`lines_are`). The values keep their order and get new
//! numbers.
//!
//! The text of a module is that of its lines: `text_of(l)` for an `l` that is `m` written out
//! ([`crate::meaning::text`]).
//! **What an abbreviation says is what its lines give, whatever number of its type each element
//! holds**, also one of which nothing is known here: one lemma for each abbreviation
//! (`lemma_clamp_lines`, `lemma_none_lines`). What is believed beside it is that an element always
//! holds some number of its type.
//!
//! **The rows have two forms.** A clamp and "is no number" have their four lines word for word. A
//! draw, a key and a front have up to some hundreds, and of these the row says what they compute.
//! So a module with one of them can be written out in more than one way, and each is right.
//!
//! The rows of these three are for the reading over the exact reals. In the other nothing is said
//! of a float, and there these operations themselves say nothing ([`crate::meaning::drawn`]).
#[cfg(verus_keep_ghost)]
use crate::builder::nonfinite::reads_bits;
#[cfg(verus_keep_ghost)]
use crate::builder::{luck::are_luck_lines, rank::are_key_lines};
#[cfg(verus_keep_ghost)]
use crate::ir::{BinaryOperation, Element, Instruction, Module, Number, Operation, Order, Ty, Val};
#[cfg(verus_keep_ghost)]
use crate::meaning::{num::*, ops::*, values, RunStart};
#[cfg(verus_keep_ghost)]
use crate::meaning::text::*;
#[cfg(verus_keep_ghost)]
use crate::proofs::{fronts::lines::are_front_lines, module::specs};
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- The table of abbreviations
/// The step stands for several lines. A new abbreviation has a row here, one in
/// `lines_are`, and its lemma.
// verus-lint: allow(no-new-open-spec): the words of a promise, which a reader has to see
pub open spec fn is_abbreviation(op: Operation) -> bool {
    op is Clamp || op is IsNone || op is Luck || op is RankKey || op is Front
}

/// Which of the step's operands the lines read, in order: all, but of a key the bits alone. Of its
/// first operand they take only the format.
// verus-lint: allow(no-new-open-spec): the words of a promise, which a reader has to see
pub open spec fn read_by_lines(op: Operation, operands: Seq<Val>) -> Seq<Val> {
    if op is RankKey {
        operands.skip(1)
    } else {
        operands
    }
}

/// A line of an abbreviation is none itself, and it calls no kernel.
// verus-lint: allow(no-new-open-spec): the words of a promise, which a reader has to see
pub open spec fn is_plain(op: Operation) -> bool {
    !is_abbreviation(op) && !(op is Call)
}

/// Line `b` is `op` of these values, and gives one value of type `to`.
// verus-lint: allow(no-new-open-spec): the words of a promise, which a reader has to see
pub open spec fn one_of(b: Instruction, op: Operation, reads: Seq<Val>, to: Ty) -> bool {
    b.op == op && b.operands@ == reads && specs(b.results@) == seq![to]
}

/// **The lines of a clamp** of integers of type `of`, which are value 0: the largest that it gives,
/// the smaller of the two, the least, the larger of the two.
#[verifier::opaque]
pub open spec fn are_clamp_lines(
    steps: Seq<Instruction>,
    v: Val,
    of: Ty,
    (least, most): (i64, i64),
) -> bool {
    &&& steps.len() == 4 && v == Val(4)
    &&& one_of(steps[0], Operation::Constant(Number::Int(most)), Seq::empty(), of)
    &&& one_of(steps[1], Operation::Binary(BinaryOperation::Minimum), seq![Val(0), Val(1)], of)
    &&& one_of(steps[2], Operation::Constant(Number::Int(least)), Seq::empty(), of)
    &&& one_of(steps[3], Operation::Binary(BinaryOperation::Maximum), seq![Val(2), Val(3)], of)
}

/// The bits of plus infinity, all ones in the exponent, in integers of type `e`: those of a bf16 or
/// of an f32.
// verus-lint: allow(no-new-open-spec): the words of a promise, which a reader has to see
pub open spec fn infinite_bits(e: Element) -> i64 {
    if e is U16 {
        0x7F80
    } else {
        0x7F80_0000
    }
}

/// The truth values of an array's shape.
// verus-lint: allow(no-new-open-spec): the words of a promise, which a reader has to see
pub open spec fn truths_of(of: Ty) -> Ty {
    Ty { element: Element::Bool, shape: of.shape }
}

/// **The lines of "is no number"** of integers of type `of`, which are value 0 and the bits of
/// floats: all ones in the exponent, the exponent of each, the ones again, and whether the two are
/// equal.
#[verifier::opaque]
pub open spec fn are_none_lines(steps: Seq<Instruction>, v: Val, of: Ty) -> bool {
    let ones = Operation::Constant(Number::Int(infinite_bits(of.element)));
    &&& of.element is U16 || of.element is U32
    &&& steps.len() == 4 && v == Val(4)
    &&& one_of(steps[0], ones, Seq::empty(), of)
    &&& one_of(steps[1], Operation::Binary(BinaryOperation::And), seq![Val(0), Val(1)], of)
    &&& one_of(steps[2], ones, Seq::empty(), of)
    &&& one_of(steps[3], Operation::Compare(Order::Eq), seq![Val(2), Val(3)], truths_of(of))
}

/// **The lines of an abbreviation** whose operands are of the types `of`; the first values of the
/// lines are what they read of these ([`read_by_lines`]), and `v`, of type `to`, is the result.
///
/// **What the row of a draw leaves open**: which random words they are. Lines that give every row
/// the same word would satisfy this too. That the words are those of the request's seed and
/// position is held by the check, which writes the text anew and compares the bytes, and is claimed
/// of no answer.
#[verifier::opaque]
pub open spec fn lines_are(
    op: Operation,
    steps: Seq<Instruction>,
    v: Val,
    (of, to): (Seq<Ty>, Ty),
) -> bool {
    match op {
        Operation::Clamp { least, most } => of.len() == 1 && to == of[0] && are_clamp_lines(
            steps,
            v,
            of[0],
            (least, most),
        ),
        Operation::IsNone => of.len() == 1 && to == truths_of(of[0]) && are_none_lines(
            steps,
            v,
            of[0],
        ),
        Operation::Luck => are_luck_lines(steps, v, of, to),
        Operation::RankKey { none_first } => of.len() == 2 && to == of[1] && are_key_lines(
            steps,
            v,
            of,
            none_first,
        ),
        Operation::Front { bits } => to == truths_of(of[0]) && are_front_lines(
            steps,
            v,
            of,
            bits as int,
        ),
        _ => false,
    }
}

// ---------------------------------------------------------------- One step
/// The two operations are the same, word for word.
#[verifier::opaque]
pub open spec fn same_form(a: Operation, b: Operation) -> bool {
    match (a, b) {
        (Operation::Transpose { perm: p }, Operation::Transpose { perm: q }) => p@ == q@,
        (Operation::BroadcastInDim { dims: p }, Operation::BroadcastInDim { dims: q }) => p@ == q@,
        (Operation::Slice { from: p, to: r }, Operation::Slice { from: q, to: s }) => p@ == q@ && r@
            == s@,
        (
            Operation::DotGeneral { batch: p, contract: r },
            Operation::DotGeneral { batch: q, contract: s },
        ) => p.first@ == q.first@ && p.second@ == q.second@ && r.first@ == s.first@ && r.second@
            == s.second@,
        (Operation::Reduce { fold: f, dims: p }, Operation::Reduce { fold: g, dims: q }) => f == g
            && p@ == q@,
        _ => a == b,
    }
}

/// Where the module's steps and values are in the lines.
pub ghost struct LinePlaces {
    /// The first line of each step, and behind the last step the number of lines.
    pub line: Seq<int>,
    /// The number of each value.
    pub value: Seq<int>,
}

/// The types of the values before step `s` of `steps`.
// verus-lint: allow(no-new-open-spec): the words of a promise, which a reader has to see
pub open spec fn types_before(m: Module, steps: Seq<Instruction>, s: int) -> Seq<Ty> {
    types_made(specs(m.inputs@), steps.take(s))
}

/// How many they are. The lines have the module's inputs.
// verus-lint: allow(no-new-open-spec): the words of a promise, which a reader has to see
pub open spec fn values_before(m: Module, steps: Seq<Instruction>, s: int) -> int {
    types_before(m, steps, s).len() as int
}

/// The new number of each value, by the list of them.
// verus-lint: allow(no-new-open-spec): the words of a promise, which a reader has to see
pub open spec fn by_number(value: Seq<int>) -> spec_fn(int) -> int {
    |u: int| value[u]
}

/// Line `b` is step `a` with its operands' new numbers.
#[verifier::opaque]
pub open spec fn is_line(b: Instruction, a: Instruction, place: spec_fn(int) -> int) -> bool {
    &&& same_form(a.op, b.op) && specs(b.results@) == specs(a.results@)
    &&& b.operands@.len() == a.operands@.len()
    &&& forall|j: int|
        0 <= j < a.operands@.len() ==> (#[trigger] b.operands@[j]).0 == place(
            a.operands@[j].0 as int,
        )
}

/// Where value `u` of an abbreviation's lines is: first come the values that they read, which are
/// at `xs`, and then each line gives one more, from `next` on.
// verus-lint: allow(no-new-open-spec): the words of a promise, which a reader has to see
pub open spec fn inner_place(xs: Seq<int>, next: int) -> spec_fn(int) -> int {
    |u: int|
        if u < xs.len() {
            xs[u]
        } else {
            next + u - xs.len()
        }
}

/// The new numbers of these values, by the list of all.
// verus-lint: allow(no-new-open-spec): the words of a promise, which a reader has to see
pub open spec fn placed(vs: Seq<Val>, value: Seq<int>) -> Seq<int> {
    Seq::new(vs.len(), |j: int| value[vs[j].0 as int])
}

/// Value `v` is made by one of these lines, which read `many` values, and has type `to`.
// verus-lint: allow(no-new-open-spec): the words of a promise, which a reader has to see
pub open spec fn is_made(own: Seq<Instruction>, many: nat, v: Val, to: Ty) -> bool {
    many <= v.0 < many + own.len() && specs(own[v.0 - many].results@) == seq![to]
}

/// Line `b` is line `a` of an abbreviation by its new numbers; it gives one value.
// verus-lint: allow(no-new-open-spec): the words of a promise, which a reader has to see
pub open spec fn is_own_line(b: Instruction, a: Instruction, place: spec_fn(int) -> int) -> bool {
    a.results@.len() == 1 && is_plain(a.op) && is_line(b, a, place)
}

/// Step `s` of `m` is an abbreviation, and `own`, whose result is `v`, are its lines among `lines`.
#[verifier::opaque]
pub open spec fn replaced_by(
    m: Module,
    lines: Seq<Instruction>,
    z: LinePlaces,
    s: int,
    own: Seq<Instruction>,
    v: Val,
) -> bool {
    let (a, from) = (m.steps@[s], z.line[s]);
    let (of, to) = (picked(types_before(m, m.steps@, s), a.operands@), a.results@[0].spec());
    let read = read_by_lines(a.op, a.operands@);
    let place = inner_place(placed(read, z.value), values_before(m, lines, from));
    &&& a.results@.len() == 1 && lines_are(a.op, own, v, (of, to))
    &&& is_made(own, read.len(), v, to) && z.line[s + 1] == from + own.len()
    &&& forall|j: int| 0 <= j < own.len() ==> is_own_line(#[trigger] lines[from + j], own[j], place)
    &&& z.value[values_before(m, m.steps@, s)] == place(v.0 as int)
}

/// Step `s` of `m` stands among `lines` as one line, or as the lines of its abbreviation.
#[verifier::opaque]
pub open spec fn step_stands(m: Module, lines: Seq<Instruction>, z: LinePlaces, s: int) -> bool {
    let (a, from) = (m.steps@[s], z.line[s]);
    if is_abbreviation(a.op) {
        exists|own: Seq<Instruction>, v: Val| #[trigger] replaced_by(m, lines, z, s, own, v)
    } else {
        &&& z.line[s + 1] == from + 1 && is_line(lines[from], a, by_number(z.value))
        &&& forall|k: int|
            0 <= k < a.results@.len() ==> z.value[#[trigger] (values_before(m, m.steps@, s) + k)]
                == values_before(m, lines, from) + k
    }
}

/// Step `s` reads values that are made before it.
#[verifier::opaque]
pub open spec fn reads_made(m: Module, s: int) -> bool {
    forall|j: int|
        0 <= j < m.steps@[s].operands@.len() ==> (#[trigger] m.steps@[s].operands@[j]).0
            < values_before(m, m.steps@, s)
}

/// Each step stands in its place, and each output is the value that it was.
#[verifier::opaque]
pub open spec fn all_stand(m: Module, l: Module, z: LinePlaces) -> bool {
    let n = m.steps@.len() as int;
    &&& z.line.len() == n + 1 && z.line[0] == 0 && z.line[n] == l.steps@.len()
    &&& z.value.len() == values_before(m, m.steps@, n)
    &&& forall|i: int| 0 <= i < m.inputs@.len() ==> #[trigger] z.value[i] == i
    &&& forall|s: int| 0 <= s < n ==> #[trigger] step_stands(m, l.steps@, z, s) && reads_made(m, s)
    &&& l.outputs@.len() == m.outputs@.len()
    &&& forall|o: int|
        #![trigger l.outputs@[o]]
        0 <= o < m.outputs@.len() ==> m.outputs@[o].0 < z.value.len() && l.outputs@[o].0
            == z.value[m.outputs@[o].0 as int]
}

/// **`l` is `m` with its abbreviations written out**: the same chips, arrays, types and kernels,
/// and each step in its place.
#[verifier::opaque]
pub open spec fn is_written_out(m: Module, l: Module) -> bool {
    &&& l.chips == m.chips && l.takes == m.takes && l.gives == m.gives && l.inputs == m.inputs
    &&& l.in_place == m.in_place && l.calls == m.calls
    &&& exists|z: LinePlaces| #[trigger] all_stand(m, l, z)
}

// ---------------------------------------------------------------- What an abbreviation is worth
/// **`held` is a number of its type at each place of `x`**, and the one that is known where one is.
/// That there is always such a number is the one thing that is believed here.
#[verifier::opaque]
pub open spec fn is_held(x: HloValue, held: spec_fn(int, HloIndex) -> int) -> bool {
    forall|c: int, i: HloIndex|
        range(x.ty.element).0 <= #[trigger] held(c, i) <= range(x.ty.element).1 && ((x.at)(
            c,
            i,
        ) matches HloNum::Int(n) ==> n == held(c, i))
}

/// The run of an abbreviation's lines on what the elements hold.
#[verifier::opaque]
pub open spec fn runs_on(run: RunStart, held: spec_fn(int, HloIndex) -> int) -> bool {
    run.inputs.len() == 1 && forall|c: int, i: HloIndex| #[trigger]
        (run.inputs[0])(c, i) == HloNum::Int(held(c, i))
}

/// **A clamp is worth what its lines give**, at each place and whatever number each element holds.
/// In the meaning `w` is the module's run, `at` the number of the clamp's result, and the run's own
/// integers there are the numbers that are held.
#[verifier::opaque]
pub open spec fn clamp_is_its_lines(
    (steps, v): (Seq<Instruction>, Val),
    of: Ty,
    bounds: (i64, i64),
    (x, held): (HloValue, spec_fn(int, HloIndex) -> int),
    (w, at): (RunStart, int),
    run: RunStart,
) -> bool {
    let ends = (bounds.0 as int, bounds.1 as int);
    are_clamp_lines(steps, v, of, bounds) && are_bounds(of.element, ends) && x.ty == of && is_held(
        x,
        held,
    ) && runs_on(run, held) && (forall|c: int, i: HloIndex| #[trigger]
        (w.own.integers)(at, c, i) == held(c, i)) ==> forall|c: int, i: HloIndex| #[trigger]
        (values(run, seq![of], Seq::empty(), steps)[v.0 as int].at)(c, i) == (clamp(
            w,
            at,
            ends,
            x,
            of,
        ).at)(c, i)
}

/// `held` are bits that each element which is known by its float's number can have: they decode to
/// that number.
#[verifier::opaque]
pub open spec fn decodes(w: RunStart, x: HloValue, held: spec_fn(int, HloIndex) -> int) -> bool {
    forall|c: int, i: HloIndex|
        (#[trigger] (x.at)(c, i)) matches HloNum::Held(f, r) ==> (w.decode)(f, held(c, i))
            == HloNum::Real(r)
}

/// **What "is no number" says is what its lines give**, at each place and whatever bits each
/// element holds: where it says nothing, the lines may give either. `w` is the module's run, whose
/// decoding reads the bits of a bf16 and of an f32 as they are.
#[verifier::opaque]
pub(crate) open spec fn none_is_its_lines(
    steps: Seq<Instruction>,
    v: Val,
    of: Ty,
    x: HloValue,
    held: spec_fn(int, HloIndex) -> int,
    w: RunStart,
    run: RunStart,
) -> bool {
    are_none_lines(steps, v, of) && x.ty == of && is_held(x, held) && decodes(w, x, held)
        && reads_bits(w.decode, Element::Bf16, Element::U16) && reads_bits(
        w.decode,
        Element::F32,
        Element::U32,
    ) && runs_on(run, held) ==> forall|c: int, i: HloIndex|
        {
            let said = (is_none(w, x, truths_of(of)).at)(c, i);
            said is Unknown || #[trigger] (values(
                run,
                seq![of],
                Seq::empty(),
                steps,
            )[v.0 as int].at)(c, i) == said
        }
}

} // verus!
