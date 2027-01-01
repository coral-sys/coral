//! **Where a value of the module stands in the program's arguments**, read backwards from the
//! module's own steps: an argument, a part of one, under another shape, its bits read as numbers,
//! or rows of one that whole numbers of another argument name. The walk that made the steps is not
//! asked. Here are the words (`is_origin`, `is_made_by`) and who made which value; the way back
//! itself is in [`super::traced`], its arithmetic in [`super::places`].
#![cfg_attr(
    verus_keep_ghost,
    allow(
        missing_docs,
        reason = "Verus adds undocumented accessors for the data of each variant"
    )
)]
#[cfg(verus_keep_ghost)]
use crate::builder::finished::{typed, values_of};
#[cfg(verus_keep_ghost)]
use super::note::ModuleValues;
use crate::ir::{Element, Module, Operation, Type, Val};
#[cfg(verus_keep_ghost)]
use crate::builder::{lemma_pushed, lemma_result_typed};
#[cfg(verus_keep_ghost)]
use crate::ir::{float_format, Instruction, Ty};
#[cfg(verus_keep_ghost)]
use crate::meaning::{
    border::*, means, num::HloNum, ops::*, result, unit::launch_of, values, HloMeaning, RunStart,
};
#[cfg(verus_keep_ghost)]
use crate::proofs::{array_places::*, compose::*, module::*, stored::is_argument};
use coral_plan_schema::program::ProgramPlaceWire;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::mul::lemma_mul_basics;
use vstd::prelude::*;

verus! {

/// Numbers of an argument: at index `i` of `shape` stands number `origin + sum(i * strides)` of the
/// array.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct ArgumentNumbers {
    /// Which of the program's arguments.
    pub take: usize,
    /// The type that its numbers are read as.
    pub element: Element,
    /// The type that the array has.
    pub kept: Element,
    /// The value's shape.
    pub shape: Vec<u64>,
    /// How far each dimension goes from one index to the next.
    pub strides: Vec<u64>,
    /// The place of the first.
    pub origin: u64,
}

/// What a value is of the arguments.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum Origin {
    /// Numbers at their places.
    Placed(ArgumentNumbers),
    /// Row `i` is the row of `of` that number `i` of `by` names.
    Picked {
        /// The rows to choose from.
        of: ArgumentNumbers,
        /// The numbers.
        by: ArgumentNumbers,
    },
}

// ---------------------------------------------------------------- What it means
/// The place of index `i`: `origin + sum(i * strides)`.
pub(crate) open spec fn strided(origin: int, strides: Seq<u64>, i: HloIndex) -> int
    decreases strides.len(),
{
    if strides.len() == 0 || i.len() != strides.len() {
        origin
    } else {
        strided(origin, strides.drop_last(), i.drop_last()) + i.last() * strides.last()
    }
}

impl ArgumentNumbers {
    /// The place in the array of the number at index `i`.
    pub(crate) open spec fn place(self, i: HloIndex) -> int {
        strided(self.origin as int, self.strides@, i)
    }

    /// The place of element `e` of row `i`, for numbers of two dimensions.
    pub(crate) open spec fn element_at(self, i: int, e: int) -> int {
        self.place(seq![i, e])
    }

    /// The array that it stands in, read as numbers of its type, where `a` is that array.
    pub(crate) open spec fn read(self, a: ArrayIn) -> ArrayIn {
        ArrayIn { buffer: a.buffer, start: a.start, element: self.element }
    }

    /// `a` is the array that the launch gives this argument.
    pub(crate) open spec fn is_in(self, u: Lowered, a: ArrayIn) -> bool {
        &&& self.take < u.p.takes.len() && a.element == self.kept
        &&& points_to(launch_of(u.k), u.p.takes[self.take as int].slot, a)
    }
}

/// **Value `x` is on chip `chip` these numbers of the argument**, wherever the launch has the
/// array: in each run what stands at index `i` is the array's number at `p.place(i)`, read as a
/// number of type `p.element` (`numbers_of`).
#[verifier::opaque]
pub(crate) open spec fn is_placed(
    program: Program,
    x: HloMeaning,
    chip: int,
    p: ArgumentNumbers,
) -> bool {
    forall|u: Lowered, a: ArrayIn|
        u.p == program && #[trigger] p.is_in(u, a) ==> numbers_of(
            x,
            u,
            p.read(a),
            chip,
            p.shape@,
            |i: HloIndex| p.place(i),
        )
}

/// **Row `i` of value `x` is on chip `chip` the row of `of` that number `i` of `by` names**, in
/// each run where memory has that number and it names a row that `of` has. Of the others nothing is
/// said.
#[verifier::opaque]
pub(crate) open spec fn is_picked(
    program: Program,
    x: HloMeaning,
    chip: int,
    of: ArgumentNumbers,
    by: ArgumentNumbers,
) -> bool {
    &&& of.shape@.len() > 0 && by.shape@.len() == 1
    &&& forall|u: Lowered, a: ArrayIn, t: ArrayIn, r: ProgramLaunch|
        u.p == program && #[trigger] of.is_in(u, a) && #[trigger] by.is_in(u, t)
            && #[trigger] u.happened(r) ==> {
            let to = Ty { element: of.element, shape: by.shape@ + of.shape@.drop_first() };
            &&& x(u.start(r)).ty == to
            &&& forall|i: HloIndex| #[trigger]
                inside(by.shape@ + of.shape@.drop_first(), i) ==> (number_in(
                    by.read(t),
                    u,
                    r,
                    by.place(seq![i[0]]),
                ) matches HloNum::Int(n) ==> 0 <= n < of.shape@[0] && n <= i32::MAX ==> (x(
                    u.start(r),
                ).at)(chip, i) == number_in(of.read(a), u, r, of.place(i.update(0, n))))
        }
}

/// **Row `i` of value `x` is on chip `chip` the row of `of` that lies nearest to number `i` of
/// `by`**, in each run where memory has that number: a gather takes a number that names no row to
/// the nearest one. So where `is_picked` is silent, in a row that no item has too, the value is
/// still a row of the array. Of every number that an i32 has.
#[verifier::opaque]
pub(crate) open spec fn is_nearest_picked(
    program: Program,
    x: HloMeaning,
    chip: int,
    of: ArgumentNumbers,
    by: ArgumentNumbers,
) -> bool {
    of.shape@.len() > 0 && of.shape@[0] > 0 && by.shape@.len() == 1 ==> forall|
        u: Lowered,
        a: ArrayIn,
        t: ArrayIn,
        r: ProgramLaunch,
    |
        u.p == program && #[trigger] of.is_in(u, a) && #[trigger] by.is_in(u, t)
            && #[trigger] u.happened(r) ==> forall|i: HloIndex| #[trigger]
            inside(by.shape@ + of.shape@.drop_first(), i) ==> (number_in(
                by.read(t),
                u,
                r,
                by.place(seq![i[0]]),
            ) matches HloNum::Int(n) ==> i32::MIN <= n <= i32::MAX ==> (x(u.start(r)).at)(chip, i)
                == number_in(
                of.read(a),
                u,
                r,
                of.place(i.update(0, clamped(n, of.shape@[0] as int))),
            ))
}

/// Value `x` is on chip `chip` an argument of the program, number `v` of the text, that keeps
/// integers of the type that `p` has: what a copy is made of.
#[verifier::opaque]
pub(crate) open spec fn keeps_integers(
    program: Program,
    chip: int,
    p: ArgumentNumbers,
    v: int,
) -> bool {
    let ty = program.takes[p.take as int].array.ty;
    &&& is_argument(program, (p.take as int, v), ty, chip)
    &&& ty.element == p.kept && p.element == p.kept && !float_format(p.kept)
    &&& p.shape@.len() == p.strides@.len()
}

/// The argument's element at the place of index `i`, whatever a run starts from.
pub(crate) open spec fn kept_at(
    program: Program,
    w: RunStart,
    chip: int,
    p: ArgumentNumbers,
    v: int,
    i: HloIndex,
) -> HloNum {
    let ty = program.takes[p.take as int].array.ty;
    (input(v, ty)(w).at)(chip, unflat(ty.shape, p.place(i)))
}

/// **To the bit**: value `x` is the argument's elements at those places, in either reading of the
/// floats.
#[verifier::opaque]
pub(crate) open spec fn is_kept(
    program: Program,
    x: HloMeaning,
    chip: int,
    p: ArgumentNumbers,
) -> bool {
    p.element == p.kept && !float_format(p.kept) ==> exists|v: int| #[trigger]
        keeps_integers(program, chip, p, v) && forall|w: RunStart, i: HloIndex|
            #![trigger (x(w).at)(chip, i)]
            inside(p.shape@, i) && 0 <= p.place(i) < volume(
                program.takes[p.take as int].array.ty.shape,
            ) ==> (x(w).at)(chip, i) == kept_at(program, w, chip, p, v, i)
}

/// The value of the program that such an array is of.
pub(crate) proof fn lemma_which_kept(
    program: Program,
    x: HloMeaning,
    chip: int,
    p: ArgumentNumbers,
) -> (v: int)
    requires
        is_kept(program, x, chip, p),
        p.element == p.kept && !float_format(p.kept),
    ensures
        keeps_integers(program, chip, p, v),
        forall|w: RunStart, i: HloIndex|
            #![trigger (x(w).at)(chip, i)]
            inside(p.shape@, i) && 0 <= p.place(i) < volume(
                program.takes[p.take as int].array.ty.shape,
            ) ==> (x(w).at)(chip, i) == kept_at(program, w, chip, p, v, i),
{
    reveal(is_kept);
    choose|v: int| #[trigger]
        keeps_integers(program, chip, p, v) && forall|w: RunStart, i: HloIndex|
            #![trigger (x(w).at)(chip, i)]
            inside(p.shape@, i) && 0 <= p.place(i) < volume(
                program.takes[p.take as int].array.ty.shape,
            ) ==> (x(w).at)(chip, i) == kept_at(program, w, chip, p, v, i)
}

/// **The same of picked rows**: row `i` is, element by element, the row that number `i` names,
/// where it names one.
#[verifier::opaque]
pub(crate) open spec fn is_picked_kept(
    program: Program,
    x: HloMeaning,
    chip: int,
    of: ArgumentNumbers,
    by: ArgumentNumbers,
) -> bool {
    of.element == of.kept && !float_format(of.kept) && by.element == by.kept && !float_format(
        by.kept,
    ) ==> exists|v: (int, int)| #[trigger]
        keeps_integers(program, chip, of, v.0) && #[trigger] keeps_integers(program, chip, by, v.1)
            && forall|w: RunStart, i: HloIndex|
            #![trigger (x(w).at)(chip, i)]
            inside(by.shape@ + of.shape@.drop_first(), i) ==> (kept_at(
                program,
                w,
                chip,
                by,
                v.1,
                seq![i[0]],
            ) matches HloNum::Int(n) ==> 0 <= n < of.shape@[0] && n <= i32::MAX ==> (x(w).at)(
                chip,
                i,
            ) == kept_at(program, w, chip, of, v.0, i.update(0, n)))
}

/// The numbers `at` are `count` ones side by side for each of their rows, which begin `width`
/// apart, the first at `origin`.
pub(crate) fn are_rows(at: &ArgumentNumbers, width: u64, origin: u64, count: u64) -> (r: bool)
    ensures
        r ==> at.shape@.len() == 2 && at.shape@[1] == count && forall|i: int, e: int|
            0 <= i < at.shape@[0] && 0 <= e < count ==> #[trigger] at.element_at(i, e) == origin + i
                * width + e,
{
    if at.shape.len() != 2 || at.strides.len() != 2 || at.shape[1] != count || at.origin != origin {
        return false;
    }
    let same = (at.shape[0] <= 1 || at.strides[0] == width) && (count <= 1 || at.strides[1] == 1);
    proof {
        if same {
            assert forall|i: int, e: int|
                0 <= i < at.shape@[0] && 0 <= e < count implies #[trigger] at.element_at(i, e)
                == origin + i * width + e by {
                lemma_two_strides(origin as int, at.strides@, i, e);
                lemma_mul_basics(at.strides@[0] as int);
                lemma_mul_basics(width as int);
                lemma_mul_basics(at.strides@[1] as int);
                lemma_mul_basics(e);
            }
        }
    }
    same
}

/// The place of an index of two dimensions.
pub(crate) proof fn lemma_two_strides(origin: int, strides: Seq<u64>, i: int, e: int)
    requires
        strides.len() == 2,
    ensures
        strided(origin, strides, seq![i, e]) == origin + i * strides[0] + e * strides[1],
{
    let (one, at) = (strides.drop_last(), seq![i, e].drop_last());
    assert(at =~= seq![i]);
    assert(one.len() == 1 && one.last() == strides[0] && at.last() == i);
    assert(strided(origin, one.drop_last(), at.drop_last()) == origin);
    assert(strided(origin, one, at) == origin + i * strides[0]);
}

/// **What the walk back finds is so**: what `Steps::origin` promises where it says `Ok`.
pub(crate) open spec fn is_origin(
    program: Program,
    x: HloMeaning,
    chip: int,
    origin: Origin,
) -> bool {
    match origin {
        Origin::Placed(p) => is_placed(program, x, chip, p) && is_kept(program, x, chip, p),
        Origin::Picked { of, by } => {
            &&& is_picked(program, x, chip, of, by)
            &&& is_picked_kept(program, x, chip, of, by)
            &&& is_nearest_picked(program, x, chip, of, by)
        },
    }
}

/// **Value `v` of the module is what operation `op` makes of the values `from`**: what
/// [`Steps::maker`] promises. It holds of every step with one result, which is then value `v`
/// of the run too: by that number the run has what it chose for itself.
pub(crate) open spec fn is_made_by(
    module: Module,
    v: Val,
    op: Operation,
    from: Seq<Val>,
    to: Ty,
) -> bool {
    module.m(v) == |w: RunStart|
        result(
            w,
            op,
            module.calls@,
            means::all_in(from.map_values(|x: Val| module.m(x)), w),
            (v.0 as int, 0),
            to,
        )
}

/// The steps of a module by the values that they make.
pub(crate) struct Steps<'a> {
    module: &'a Module,
    types: &'a [Type],
    /// Of each value that is no input the step that makes it, and which of its results it is.
    made: Vec<(usize, usize)>,
}

/// The number of values that the first `s` steps make.
pub(crate) open spec fn made_before(steps: Seq<Instruction>, s: int) -> int
    decreases s,
{
    if s <= 0 {
        0
    } else {
        made_before(steps, s - 1) + steps[s - 1].results@.len()
    }
}

impl<'a> Steps<'a> {
    /// The module.
    pub(crate) closed spec fn it(self) -> Module {
        *self.module
    }

    /// The types of its values.
    pub(crate) closed spec fn kept_types(self) -> Seq<Type> {
        self.types@
    }

    /// Its values, as a finished module has them.
    pub(crate) open spec fn values(self) -> ModuleValues {
        values_of(self.it(), self.kept_types())
    }

    /// The list says of each value which step makes it, and each value has its type in every run.
    /// [`Steps::of`] gives it, and every other promise here is under it.
    pub(crate) closed spec fn right(self) -> bool {
        &&& self.module.right() && typed(*self.module, self.types@)
        &&& self.made@.len() == made_before(self.module.steps@, self.module.steps@.len() as int)
        &&& forall|n: int|
            0 <= n < self.made@.len() ==> {
                let (s, k) = #[trigger] self.made@[n];
                &&& s < self.module.steps@.len() && k < self.module.steps@[s as int].results@.len()
                &&& n == made_before(self.module.steps@, s as int) + k
            }
    }
}

// ---------------------------------------------------------------- Who made what
/// More steps change none of the values before.
proof fn lemma_values_before(module: Module, w: RunStart, n: int)
    requires
        0 <= n <= module.steps@.len(),
    ensures
        ({
            let (inputs, calls) = (specs(module.inputs@), module.calls@);
            let before = values(w, inputs, calls, module.steps@.take(n));
            &&& before.len() == inputs.len() + made_before(module.steps@, n)
            &&& before.len() <= module.all_values(w).len()
            &&& forall|x: int|
                0 <= x < before.len() ==> #[trigger] before[x] == module.all_values(w)[x]
        }),
    decreases module.steps@.len() - n,
{
    let (inputs, calls, steps) = (specs(module.inputs@), module.calls@, module.steps@);
    lemma_count_before(module, w, n);
    if n < steps.len() {
        lemma_pushed(w, inputs, calls, steps.take(n), steps[n]);
        assert(steps.take(n + 1) =~= steps.take(n).push(steps[n]));
        lemma_values_before(module, w, n + 1);
        let before = values(w, inputs, calls, steps.take(n));
        let next = values(w, inputs, calls, steps.take(n + 1));
        assert forall|x: int| 0 <= x < before.len() implies #[trigger] before[x]
            == module.all_values(w)[x] by {
            assert(next[x] == before[x]);
        }
    } else {
        assert(steps.take(n) =~= steps);
    }
}

/// How many values the first `n` steps leave.
proof fn lemma_count_before(module: Module, w: RunStart, n: int)
    requires
        0 <= n <= module.steps@.len(),
    ensures
        values(w, specs(module.inputs@), module.calls@, module.steps@.take(n)).len() == specs(
            module.inputs@,
        ).len() + made_before(module.steps@, n),
    decreases n,
{
    let steps = module.steps@;
    if n > 0 {
        lemma_count_before(module, w, n - 1);
        lemma_pushed(w, specs(module.inputs@), module.calls@, steps.take(n - 1), steps[n - 1]);
        assert(steps.take(n) =~= steps.take(n - 1).push(steps[n - 1]));
    } else {
        reveal(values);
        assert(steps.take(0) =~= Seq::empty());
    }
}

/// **The one result of step `s` is what its operation makes of its operands**, if each of them is
/// an earlier value.
proof fn lemma_made_by(module: Module, s: int, v: Val)
    requires
        0 <= s < module.steps@.len() && module.steps@[s].results@.len() == 1,
        v.0 == specs(module.inputs@).len() + made_before(module.steps@, s),
        forall|j: int|
            0 <= j < module.steps@[s].operands@.len() ==> (
            #[trigger] module.steps@[s].operands@[j]).0 < v.0,
    ensures
        is_made_by(
            module,
            v,
            module.steps@[s].op,
            module.steps@[s].operands@,
            module.steps@[s].results@[0].spec(),
        ),
{
    let (inputs, calls, steps, step) = (
        specs(module.inputs@),
        module.calls@,
        module.steps@,
        module.steps@[s],
    );
    let to = step.results@[0].spec();
    let xs = step.operands@.map_values(|x: Val| module.m(x));
    let made = |w: RunStart| result(w, step.op, calls, means::all_in(xs, w), (v.0 as int, 0), to);
    assert forall|w: RunStart| #[trigger] module.m(v)(w) == made(w) by {
        let before = values(w, inputs, calls, steps.take(s));
        lemma_values_before(module, w, s);
        lemma_values_before(module, w, s + 1);
        lemma_pushed(w, inputs, calls, steps.take(s), step);
        assert(steps.take(s + 1) =~= steps.take(s).push(step));
        let after = values(w, inputs, calls, steps.take(s + 1));
        let k = 0int;
        assert(after[before.len() + k] == result(
            w,
            step.op,
            calls,
            Seq::new(step.operands@.len(), |j: int| before[step.operands@[j].0 as int]),
            (before.len() as int, k),
            step.results@[k].spec(),
        ));
        assert(before.len() == v.0);
        assert(after[before.len() + k] == module.all_values(w)[v.0 as int]);
        assert(Seq::new(step.operands@.len(), |j: int| before[step.operands@[j].0 as int])
            =~= means::all_in(xs, w)) by {
            assert forall|j: int| 0 <= j < step.operands@.len() implies before[(
            #[trigger] step.operands@[j]).0 as int] == xs[j](w) by {
                assert(before[step.operands@[j].0 as int] == module.all_values(
                    w,
                )[step.operands@[j].0 as int]);
            }
        }
    }
    assert(module.m(v) =~= made);
}

/// More steps make more values.
proof fn lemma_more_made(steps: Seq<Instruction>, s: int, t: int)
    requires
        0 <= s <= t <= steps.len(),
    ensures
        0 <= made_before(steps, s) <= made_before(steps, t),
    decreases t,
{
    if t > s {
        lemma_more_made(steps, s, t - 1);
    } else if t > 0 {
        lemma_more_made(steps, t - 1, t - 1);
    }
}

// ---------------------------------------------------------------- Which argument
/// The arrays of a chip among the first `n` are its first ones among all.
proof fn lemma_first_on(arrays: Seq<Array>, n: int, c: int)
    requires
        0 <= n <= arrays.len(),
    ensures
        those_on(arrays.take(n), c).len() <= those_on(arrays, c).len(),
        forall|x: int|
            0 <= x < those_on(arrays.take(n), c).len() ==> #[trigger] those_on(arrays, c)[x]
                == those_on(arrays.take(n), c)[x],
    decreases arrays.len(),
{
    if n == arrays.len() {
        assert(arrays.take(n) =~= arrays);
    } else {
        let front = arrays.drop_last();
        lemma_first_on(front, n, c);
        assert(front.take(n) =~= arrays.take(n));
        assert forall|x: int|
            0 <= x < those_on(arrays.take(n), c).len() implies #[trigger] those_on(arrays, c)[x]
            == those_on(arrays.take(n), c)[x] by {
            assert(those_on(front, c)[x] == those_on(arrays.take(n), c)[x]);
        }
    }
}

/// **Input `v` of the text is on chip `c` its array there**, whole, and its value is what the run
/// starts from.
proof fn lemma_argument(module: Module, v: Val, c: int, t: int)
    requires
        module.right(),
        0 <= c < module.chips && 0 <= t < module.takes@.len(),
        v.0 < those_on(taken_arrays(module.program()), c).len(),
        those_on(taken_arrays(module.program()), c)[v.0 as int] == t,
        !(module.program().takes[t].array.place is Parts),
    ensures
        is_argument(module.program(), (t, v.0 as int), module.program().takes[t].array.ty, c),
        module.m(v) == input(v.0 as int, module.program().takes[t].array.ty),
        v.0 < module.inputs@.len(),
{
    let (p, inputs) = (module.program(), specs(module.inputs@));
    let arrays = arrays_taken(module.takes@);
    assert(arrays =~= taken_arrays(p));
    let ty = p.takes[t].array.ty;
    let w0 = arbitrary::<RunStart>();
    assert(own_types_are(arrays, c, inputs) && own_types_are(arrays, 0, inputs)) by {
        reveal(Module::right);
        assert(module.right_in(w0));
        reveal(Module::right_in);
        reveal(border_is);
        reveal(types_on_all);
    }
    reveal(own_types_are);
    assert(inputs[v.0 as int] == own_type(arrays[t]));
    assert(own_type(arrays[t]) == ty);
    reveal(is_argument);
    assert forall|w: RunStart| #[trigger] module.m(v)(w) == input(v.0 as int, ty)(w) by {
        lemma_values_before(module, w, 0);
        assert(module.steps@.take(0) =~= Seq::empty());
        reveal(values);
        let first = values(w, inputs, module.calls@, module.steps@.take(0));
        assert(first[v.0 as int] == module.all_values(w)[v.0 as int]);
    }
    assert(module.m(v) =~= input(v.0 as int, ty));
}

impl<'a> Steps<'a> {
    /// Those of `module`, whose values have these types.
    pub(crate) fn of(module: &'a Module, types: &'a [Type]) -> (r: Self)
        requires
            module.right() && typed(*module, types@),
        ensures
            r.right() && r.it() == *module && r.kept_types() == types@,
    {
        let mut made: Vec<(usize, usize)> = Vec::new();
        let mut s: usize = 0;
        while s < module.steps.len()
            invariant
                s <= module.steps@.len(),
                made@.len() == made_before(module.steps@, s as int),
                forall|n: int|
                    0 <= n < made@.len() ==> {
                        let (t, k) = #[trigger] made@[n];
                        &&& t < module.steps@.len() && k < module.steps@[t as int].results@.len()
                        &&& n == made_before(module.steps@, t as int) + k
                    },
            decreases module.steps@.len() - s,
        {
            let mut k: usize = 0;
            while k < module.steps[s].results.len()
                invariant
                    s < module.steps@.len(),
                    k <= module.steps@[s as int].results@.len(),
                    made@.len() == made_before(module.steps@, s as int) + k,
                    forall|n: int|
                        0 <= n < made@.len() ==> {
                            let (t, k) = #[trigger] made@[n];
                            &&& t < module.steps@.len() && k
                                < module.steps@[t as int].results@.len()
                            &&& n == made_before(module.steps@, t as int) + k
                        },
                decreases module.steps@[s as int].results@.len() - k,
            {
                made.push((s, k));
                k += 1;
            }
            s += 1;
        }
        Steps { module, types, made }
    }

    /// The module is right, and its values have these types.
    pub(crate) proof fn lemma_right(self)
        requires
            self.right(),
        ensures
            self.it().right() && typed(self.it(), self.kept_types()),
    {
    }

    /// The type of a value.
    pub(crate) fn ty(&self, v: Val) -> (r: Option<&'a Type>)
        ensures
            r matches Some(t) ==> v.0 < self.kept_types().len() && *t
                == self.kept_types()[v.0 as int],
    {
        if (v.0 as usize) < self.types.len() {
            Some(&self.types[v.0 as usize])
        } else {
            None
        }
    }

    /// The operation that makes `v`, if it makes one value, and what it reads: earlier values, so a
    /// walk back ends.
    pub(crate) fn maker(&self, v: Val) -> (r: Option<(&'a Operation, &'a [Val])>)
        ensures
            self.right() ==> (r matches Some((op, from)) ==> {
                &&& v.0 < self.kept_types().len()
                &&& is_made_by(self.it(), v, *op, from@, self.kept_types()[v.0 as int].spec())
                &&& forall|j: int| 0 <= j < from@.len() ==> (#[trigger] from@[j]).0 < v.0
            }),
    {
        let first = self.module.inputs.len();
        if (v.0 as usize) < first || v.0 as usize - first >= self.made.len() {
            return None;
        }
        let (s, _) = self.made[v.0 as usize - first];
        if s >= self.module.steps.len() {
            return None;
        }
        let step = &self.module.steps[s];
        if step.results.len() != 1 {
            return None;
        }
        let mut j: usize = 0;
        while j < step.operands.len()
            invariant
                j <= step.operands@.len(),
                forall|i: int| 0 <= i < j ==> (#[trigger] step.operands@[i]).0 < v.0,
            decreases step.operands@.len() - j,
        {
            if step.operands[j].0 >= v.0 {
                return None;
            }
            j += 1;
        }
        proof {
            if self.right() {
                lemma_made_by(*self.module, s as int, v);
                self.lemma_type_made(v, s as int);
            }
        }
        Some((&step.op, step.operands.as_slice()))
    }

    /// The module, for running code.
    pub(crate) fn whole(&self) -> (r: &'a Module)
        ensures
            *r == self.it(),
    {
        self.module
    }

    /// Whether `v` is an input of the text.
    pub(crate) fn is_input(&self, v: Val) -> (r: bool)
        ensures
            r == (v.0 < self.it().inputs@.len()),
    {
        (v.0 as usize) < self.module.inputs.len()
    }

    /// A value has in each run the type that is kept for it.
    pub(crate) proof fn lemma_type(self, v: Val)
        requires
            self.right() && v.0 < self.kept_types().len(),
        ensures
            forall|w: RunStart|
                (#[trigger] self.it().m(v)(w)).ty == self.kept_types()[v.0 as int].spec(),
    {
        reveal(typed);
        assert forall|w: RunStart|
            (#[trigger] self.it().m(v)(w)).ty == self.kept_types()[v.0 as int].spec() by {
            assert(self.it().all_values(w).len() == self.kept_types().len());
        }
    }

    /// The type that is kept for the one result of a step is the step's.
    proof fn lemma_type_made(self, v: Val, s: int)
        requires
            self.right(),
            0 <= s < self.it().steps@.len() && self.it().steps@[s].results@.len() == 1,
            v.0 == specs(self.it().inputs@).len() + made_before(self.it().steps@, s),
            is_made_by(
                self.it(),
                v,
                self.it().steps@[s].op,
                self.it().steps@[s].operands@,
                self.it().steps@[s].results@[0].spec(),
            ),
        ensures
            v.0 < self.kept_types().len(),
            self.kept_types()[v.0 as int].spec() == self.it().steps@[s].results@[0].spec(),
    {
        let (module, w, to) = (
            self.it(),
            arbitrary::<RunStart>(),
            self.it().steps@[s].results@[0].spec(),
        );
        lemma_values_before(module, w, s + 1);
        lemma_count_before(module, w, s + 1);
        reveal(typed);
        assert(module.all_values(w).len() == self.kept_types().len());
        assert(module.all_values(w)[v.0 as int].ty == self.kept_types()[v.0 as int].spec());
        let xs = module.steps@[s].operands@.map_values(|x: Val| module.m(x));
        lemma_result_typed(
            w,
            module.steps@[s].op,
            module.calls@,
            means::all_in(xs, w),
            (v.0 as int, 0),
            to,
        );
        assert(module.m(v)(w).ty == to);
    }

    /// Which of the program's arguments input `v` is on chip `chip`, if it lies whole there.
    pub(crate) fn argument(&self, v: Val, chip: u64) -> (r: Option<usize>)
        ensures
            self.right() ==> (r matches Some(t) ==> {
                let (p, ty) = (self.it().program(), self.it().program().takes[t as int].array.ty);
                &&& chip < p.chips && v.0 < self.it().inputs@.len()
                &&& is_argument(p, (t as int, v.0 as int), ty, chip as int)
                &&& self.it().m(v) == input(v.0 as int, ty)
            }),
    {
        if chip >= self.module.chips {
            return None;
        }
        let takes = &self.module.takes;
        let ghost arrays = taken_arrays(self.module.program());
        let mut before: u32 = 0;
        let mut t: usize = 0;
        proof {
            assert(arrays.take(0) =~= Seq::empty());
        }
        while t < takes.len()
            invariant
                t <= takes@.len() && takes@ == self.module.takes@,
                arrays == taken_arrays(self.module.program()) && arrays.len() == takes@.len(),
                before == those_on(arrays.take(t as int), chip as int).len(),
                before <= v.0 && chip < self.module.chips,
            decreases takes@.len() - t,
        {
            let own = match takes[t].array.place {
                ProgramPlaceWire::OnChip(c) => c as u64 == chip,
                ProgramPlaceWire::Whole | ProgramPlaceWire::Cut { .. } => true,
            };
            proof {
                let (now, next) = (arrays.take(t as int), arrays.take(t + 1));
                assert(next.drop_last() =~= now && next.last() == arrays[t as int]);
                assert(arrays[t as int] == array_of(takes@[t as int].array));
                assert(own == lies_on(arrays[t as int], chip as int));
                lemma_first_on(arrays, t + 1, chip as int);
            }
            if own {
                if before == v.0 {
                    if let ProgramPlaceWire::Cut { .. } = takes[t].array.place {
                        return None;
                    }
                    proof {
                        assert(those_on(arrays.take(t + 1), chip as int)[v.0 as int] == t);
                        assert(those_on(arrays, chip as int)[v.0 as int] == t);
                        if self.right() {
                            lemma_argument(*self.module, v, chip as int, t as int);
                        }
                    }
                    return Some(t);
                }
                before += 1;
            }
            t += 1;
        }
        None
    }
}

} // verus!
