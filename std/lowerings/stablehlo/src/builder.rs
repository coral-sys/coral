//! Writing a module down, one operation at a time. Each method adds one operation, works out the
//! type of its result and refuses operands that do not fit: so a module that was built is well
//! typed, and an operator's lowering is a short composition of these calls.
//!
//! **Each call says what it adds**: the new value as a function of what the values before it are
//! (`ModuleBuilder::m`, by the functions of [`crate::meaning::means`]), and that those keep their
//! meaning (`grows`).
#![allow(
    non_shorthand_field_patterns,
    reason = "the verus! macro writes a field pattern `x` out as `x: x`"
)]
pub(crate) mod chips;
mod copies;
pub mod finished;
mod elementwise;
pub(crate) mod fits;
mod folds;
mod moves;
pub(crate) mod kernels;
pub(crate) mod front;
pub(crate) mod luck;
pub(crate) mod nonfinite;
pub(crate) mod numbers;
pub(crate) mod pressed;
pub(crate) mod rank;

#[cfg(verus_keep_ghost)]
pub(crate) use chips::{one_i32, part_of};
pub use fits::count;
pub(crate) use fits::{
    all_copied, copied, copied_call, same_element, same_shape, same_type, same_types,
};
#[cfg(verus_keep_ghost)]
pub(crate) use fits::{alike, lengths_left, sliced_from, together};
use copies::{Copies, Given};
use fits::*;

use crate::calls::PinnedCall;
use crate::checked::note::LoweringNote;
#[cfg(verus_keep_ghost)]
use finished::{typed, values_of};
use finished::NotedModule;
#[cfg(verus_keep_ghost)]
use crate::checked::note::{all_hold, lemma_notes_kept, ModuleValues};
use crate::ir::{is_float, Element, Module, Number, Operation, Order, Instruction, Type, Val};
#[cfg(verus_keep_ghost)]
use crate::ir::Ty;
#[cfg(verus_keep_ghost)]
use crate::layout::places_on_all;
#[cfg(verus_keep_ghost)]
use crate::meaning::border::those_on;
use crate::layout::{any_donated, border, shared, taken, MeshShape};
#[cfg(verus_keep_ghost)]
use crate::meaning::ops::{self, HloValue};
#[cfg(verus_keep_ghost)]
use crate::meaning::{border::Program, means, result, values, HloMeaning, RunStart};
#[cfg(verus_keep_ghost)]
use crate::ir::float_format;
#[cfg(verus_keep_ghost)]
use crate::proofs::{
    elements::same_numbers,
    feed::{given_to_all, lemma_given_to_all, lemma_one_chip_has_its_own},
    given_bits::*,
    module::*,
    rows::typed_as,
};
use crate::why::EmitError;
use coral_plan_schema::program::{ProgramGivesWire, ProgramTakesWire};
use coral_graph_ir::plugin::text::same_text;
use vstd::prelude::*;
use vstd::slice::slice_to_vec;

verus! {

/// A module under construction.
#[derive(Debug)]
pub struct ModuleBuilder {
    mesh: MeshShape,
    takes: Vec<ProgramTakesWire>,
    #[cfg_attr(
        not(verus_keep_ghost),
        allow(
            dead_code,
            reason = "how many inputs there are: read by what is said of the builder, which plain cargo erases"
        )
    )]
    inputs: usize,
    steps: Vec<Instruction>,
    types: Vec<Type>,
    /// Which values are never cast whole: an input given for good, one that
    /// [`ModuleBuilder::never_cast`] names, and those under another shape or with other rows put
    /// in.
    kept: Vec<bool>,
    /// Of each value, whether the chips have the same integers.
    copies: Vec<Copies>,
    calls: Vec<PinnedCall>,
    /// The type of a value that the module has not.
    nothing: Type,
    /// What the lowerings said of the values that they made (`ModuleBuilder::note`).
    notes: Vec<LoweringNote>,
}

/// What an operation makes of the types that it reads.
type Made = Result<Val, EmitError>;

pub(crate) fn refuse<T>(at: &'static str, why: &'static str) -> (r: Result<T, EmitError>)
    ensures
        r is Err,
{
    Err(EmitError::Shape { at, why })
}

// ---------------------------------------------------------------- What a call promises
/// The operations of the steps call kernels that the list has.
#[verifier::opaque]
spec fn calls_known(steps: Seq<Instruction>, calls: Seq<PinnedCall>) -> bool {
    forall|s: int|
        0 <= s < steps.len() ==> match (#[trigger] steps[s]).op {
            Operation::Call { call } => call < calls.len(),
            _ => true,
        }
}

/// The types of the values: the program's inputs have those of `inputs`, and each value has the
/// type that the builder keeps for it.
#[verifier::opaque]
spec fn books_hold(
    inputs: Seq<Ty>,
    calls: Seq<PinnedCall>,
    steps: Seq<Instruction>,
    types: Seq<Ty>,
) -> bool {
    forall|w: RunStart|
        {
            let vs = #[trigger] values(w, inputs, calls, steps);
            vs.len() == types.len() && forall|v: int|
                0 <= v < vs.len() ==> (#[trigger] vs[v]).ty == types[v]
        }
}

/// The value `k` numbers after `first`.
// verus-lint: allow(no-new-open-spec): what every call of the builder promises, which each operator's proof unfolds
pub open spec fn nth(first: Val, k: int) -> Val {
    Val((first.0 + k) as u32)
}

/// What an operation makes of values that are not yet given a run.
/// `at`: the number of its first result, and which of them it is.
spec fn stepped(
    op: Operation,
    calls: Seq<PinnedCall>,
    xs: Seq<HloMeaning>,
    at: (int, int),
    to: Ty,
) -> HloMeaning {
    |w: RunStart| result(w, op, calls, means::all_in(xs, w), at, to)
}

/// More kernels in the list change no value.
proof fn lemma_more_calls(
    w: RunStart,
    inputs: Seq<Ty>,
    calls: Seq<PinnedCall>,
    more: Seq<PinnedCall>,
    steps: Seq<Instruction>,
)
    requires
        calls_known(steps, calls),
        calls.len() <= more.len(),
        forall|i: int| 0 <= i < calls.len() ==> calls[i] == more[i],
    ensures
        values(w, inputs, calls, steps) == values(w, inputs, more, steps),
        calls_known(steps, more),
    decreases steps.len(),
{
    reveal(values);
    reveal(result);
    reveal(calls_known);
    if steps.len() > 0 {
        let front = steps.drop_last();
        assert forall|s: int| 0 <= s < front.len() implies match (#[trigger] front[s]).op {
            Operation::Call { call } => call < calls.len(),
            _ => true,
        } by {
            assert(front[s] == steps[s]);
        }
        lemma_more_calls(w, inputs, calls, more, front);
        let s = steps.last();
        assert(s == steps[steps.len() - 1]);
        assert(values(w, inputs, calls, steps) =~= values(w, inputs, more, steps));
    }
}

/// One step more adds its results behind the values, and changes none before.
pub(crate) proof fn lemma_pushed(
    w: RunStart,
    inputs: Seq<Ty>,
    calls: Seq<PinnedCall>,
    steps: Seq<Instruction>,
    s: Instruction,
)
    ensures
        ({
            let before = values(w, inputs, calls, steps);
            let after = values(w, inputs, calls, steps.push(s));
            &&& after.len() == before.len() + s.results@.len()
            &&& forall|v: int| 0 <= v < before.len() ==> #[trigger] after[v] == before[v]
            &&& forall|k: int|
                0 <= k < s.results@.len() ==> #[trigger] after[before.len() + k] == result(
                    w,
                    s.op,
                    calls,
                    Seq::new(s.operands@.len(), |j: int| before[s.operands@[j].0 as int]),
                    (before.len() as int, k),
                    s.results@[k].spec(),
                )
        }),
{
    reveal(values);
    assert(steps.push(s).drop_last() =~= steps);
    assert(steps.push(s).last() == s);
}

/// A result has the type that its step names.
pub(crate) proof fn lemma_result_typed(
    w: RunStart,
    op: Operation,
    calls: Seq<PinnedCall>,
    xs: Seq<HloValue>,
    at: (int, int),
    to: Ty,
)
    ensures
        result(w, op, calls, xs, at, to).ty == to,
{
    reveal(result);
    reveal(ops::select);
    reveal(ops::take_along);
    reveal(ops::put_rows);
    reveal(ops::put_rows_all_differ);
    reveal(ops::dot);
    reveal(ops::reduce);
    reveal(ops::sorted);
    reveal(ops::all_reduce);
    reveal(ops::all_gather);
    reveal(ops::all_to_all);
}

impl ModuleBuilder {
    /// The types of the program's inputs.
    pub closed spec fn input_types(self) -> Seq<Ty> {
        Seq::new(self.inputs as nat, |i: int| self.types@[i].spec())
    }

    /// The type of each value so far.
    pub closed spec fn types_kept(self) -> Seq<Ty> {
        self.types@.map_values(|t: Type| t.spec())
    }

    /// The module has value `v`.
    // verus-lint: allow(no-new-open-spec): what every call of the builder promises, which each operator's proof unfolds
    pub open spec fn has(self, v: Val) -> bool {
        v.0 < self.types_kept().len()
    }

    /// The type of value `v`.
    // verus-lint: allow(no-new-open-spec): what every call of the builder promises, which each operator's proof unfolds
    pub open spec fn type_of(self, v: Val) -> Ty {
        self.types_kept()[v.0 as int]
    }

    /// The arrays that the program takes, on all chips.
    pub closed spec fn taken(self) -> Seq<ProgramTakesWire> {
        self.takes@
    }

    /// The number of chips.
    pub closed spec fn on(self) -> u64 {
        self.mesh.chips
    }

    /// **What value `v` is**, as a function of what the program starts from.
    pub closed spec fn m(self, v: Val) -> HloMeaning {
        |w: RunStart| values(w, self.input_types(), self.calls@, self.steps@)[v.0 as int]
    }

    /// The values so far.
    pub(crate) open spec fn values(self) -> ModuleValues {
        ModuleValues { m: |v: Val| self.m(v), types: self.types_kept(), chips: self.on() as int }
    }

    /// The notes so far.
    pub closed spec fn noted(self) -> Seq<LoweringNote> {
        self.notes@
    }

    /// The builder's own books are right, **and every note is true** of the values so far. Every
    /// builder's are (`books_are_right`), whoever holds it.
    pub closed spec fn wf(self) -> bool {
        self.values_right() && all_hold(self.notes@, self.values())
    }

    /// What Verus checks wherever a builder is made or changed, and gives to who has one.
    #[verifier::type_invariant]
    closed spec fn books_are_right(self) -> bool {
        self.wf()
    }

    /// The books but for the notes.
    spec fn values_right(self) -> bool {
        &&& self.inputs <= self.types@.len()
        &&& types_on_all(arrays_taken(self.takes@), self.mesh.chips as int, self.input_types())
        &&& calls_known(self.steps@, self.calls@)
        &&& books_hold(self.input_types(), self.calls@, self.steps@, self.types_kept())
    }

    /// The module has no operation yet: its values are its inputs.
    #[verifier::opaque]
    pub open spec fn is_empty(self) -> bool {
        &&& self.types_kept() == self.input_types()
        &&& forall|v: Val| #[trigger]
            self.has(v) ==> self.m(v) == input(v.0 as int, self.input_types()[v.0 as int])
    }

    /// **The program that these outputs make**, each left as the array of `gives` that stands for
    /// it.
    // verus-lint: allow(no-new-open-spec): what a finished module promises, which a reader has to see
    pub open spec fn program(self, outputs: Seq<Val>, gives: Seq<ProgramGivesWire>) -> Program {
        Program {
            chips: self.on() as nat,
            takes: self.taken().map_values(|t: ProgramTakesWire| taken_of(t)),
            outputs: outputs.map_values(|v: Val| self.m(v)),
            gives: gives.map_values(|g: ProgramGivesWire| given_of(g)),
        }
    }

    /// Each value of `old` is one of `self`, of the same type and the same meaning (`lemma_keeps`).
    #[verifier::opaque]
    pub open spec fn keeps(self, old: ModuleBuilder) -> bool {
        forall|v: Val| #[trigger]
            old.has(v) ==> self.has(v) && self.m(v) == old.m(v) && self.type_of(v) == old.type_of(v)
    }

    /// **All that `old` had is in `self` as it was.**
    // verus-lint: allow(no-new-open-spec): what every call of the builder promises, which each operator's proof unfolds
    pub open spec fn grows(self, old: ModuleBuilder) -> bool {
        &&& self.wf() && self.keeps(old)
        &&& self.on() == old.on() && self.input_types() == old.input_types()
        &&& self.taken() == old.taken()
    }

    /// A value that `old` had, after more calls.
    pub broadcast proof fn lemma_keeps(self, old: ModuleBuilder, v: Val)
        requires
            #[trigger] self.keeps(old),
            #[trigger] old.has(v),
        ensures
            self.has(v),
            self.m(v) == old.m(v),
            self.type_of(v) == old.type_of(v),
    {
        reveal(ModuleBuilder::keeps);
    }

    /// No call changes nothing.
    pub broadcast proof fn lemma_keeps_itself(self)
        ensures
            #[trigger] self.keeps(self),
    {
        reveal(ModuleBuilder::keeps);
    }

    /// Some calls and then more.
    pub broadcast proof fn lemma_keeps_through(self, mid: ModuleBuilder, old: ModuleBuilder)
        requires
            #[trigger] self.keeps(mid),
            #[trigger] mid.keeps(old),
        ensures
            self.keeps(old),
    {
        reveal(ModuleBuilder::keeps);
        assert forall|v: Val| #[trigger] old.has(v) implies self.has(v) && self.m(v) == old.m(v)
            && self.type_of(v) == old.type_of(v) by {
            assert(mid.has(v));
        }
    }

    /// Value `v` is new or was there, of type `to`, and it is `m`.
    // verus-lint: allow(no-new-open-spec): what every call of the builder promises, which each operator's proof unfolds
    pub open spec fn has_as(self, v: Val, to: Ty, m: HloMeaning) -> bool {
        self.has(v) && self.type_of(v) == to && self.m(v) == m
    }

    /// In every run a value has the type that is kept for it.
    pub broadcast proof fn lemma_typed(self, v: Val, w: RunStart)
        requires
            self.wf(),
            self.has(v),
        ensures
            (#[trigger] self.m(v)(w)).ty == self.type_of(v),
    {
        reveal(books_hold);
        let vs = values(w, self.input_types(), self.calls@, self.steps@);
        assert(vs[v.0 as int].ty == self.types_kept()[v.0 as int]);
    }

    /// `lemma_typed` for every run at once.
    pub proof fn lemma_typed_as(self, v: Val)
        requires
            self.wf(),
            self.has(v),
        ensures
            crate::proofs::rows::typed_as(self.m(v), self.type_of(v)),
    {
        reveal(crate::proofs::rows::typed_as);
        assert forall|w: RunStart| (#[trigger] self.m(v)(w)).ty == self.type_of(v) by {
            self.lemma_typed(v, w);
        }
    }

    /// A builder of the same steps, whatever else is written of its values, has right books and all
    /// that the other had.
    proof fn lemma_same_steps(self, was: ModuleBuilder)
        requires
            was.wf(),
            self.mesh == was.mesh && self.takes == was.takes && self.inputs == was.inputs,
            self.steps == was.steps && self.types == was.types && self.calls == was.calls,
            self.notes == was.notes,
        ensures
            self.wf() && self.grows(was),
            forall|x: Val| #[trigger] was.has(x) ==> self.has(x) && self.m(x) == was.m(x),
    {
        reveal(ModuleBuilder::keeps);
        assert(self.input_types() =~= was.input_types());
        assert forall|x: Val| #[trigger] was.has(x) implies self.m(x) == was.m(x) by {
            assert(self.m(x) =~= was.m(x));
        }
        self.lemma_notes_after(was);
    }

    /// **Its values keep those of a builder that it grew from**, in the words of the notes.
    pub(crate) proof fn lemma_values_kept(self, was: ModuleBuilder)
        requires
            self.keeps(was) && self.on() == was.on(),
        ensures
            self.values().keep(was.values()),
    {
        reveal(ModuleBuilder::keeps);
        reveal(ModuleValues::keep);
        assert forall|v: Val| #[trigger] was.values().has(v) implies self.values().has(v) && (
        self.values().m)(v) == (was.values().m)(v) && self.values().ty(v) == was.values().ty(v) by {
            assert(was.has(v));
        }
    }

    /// The notes stay true over a builder that has all the values that they speak of.
    proof fn lemma_notes_after(self, was: ModuleBuilder)
        requires
            was.wf() && self.values_right(),
            self.keeps(was) && self.on() == was.on() && self.notes@ == was.notes@,
        ensures
            self.wf(),
    {
        self.lemma_values_kept(was);
        lemma_notes_kept(self.notes@, self.values(), was.values());
    }

    /// The builder, taken out of its place to be changed; an empty one is left there. What is put
    /// back has right books again, or Verus refuses the change.
    fn taken_out(&mut self) -> (r: ModuleBuilder)
        ensures
            r == *old(self),
            r.wf(),
    {
        proof {
            reveal(types_on_all);
        }
        let mut r = ModuleBuilder::begun(MeshShape { chips: 0 }, vec![], vec![], vec![], vec![]);
        core::mem::swap(self, &mut r);
        proof {
            use_type_invariant(&r);
        }
        r
    }

    /// How many notes there are.
    pub(crate) fn notes_made(&self) -> (r: usize)
        ensures
            r == self.noted().len(),
    {
        self.notes.len()
    }

    /// The note of this number, for whoever says where the nodes are: a hint, which the check holds
    /// against the module's own notes.
    pub(crate) fn note_at(&self, n: usize) -> (r: Option<&LoweringNote>)
        ensures
            r matches Some(note) ==> n < self.noted().len() && *note == self.noted()[n as int]
                && note.holds(self.values()),
    {
        if n < self.notes.len() {
            proof {
                use_type_invariant(self);
                reveal(all_hold);
                assert(self.notes@[n as int].holds(self.values()));
            }
            Some(&self.notes[n])
        } else {
            None
        }
    }

    /// Each note is true of the builder's values.
    pub(crate) proof fn lemma_noted(self, n: int)
        requires
            self.wf() && 0 <= n < self.noted().len(),
        ensures
            self.noted()[n].holds(self.values()),
    {
        reveal(all_hold);
    }

    /// The number of the newest note of `value`, if one was written after the first `before`.
    pub(crate) fn note_of(&self, value: Val, before: usize) -> (r: Option<usize>)
        ensures
            r matches Some(n) ==> before <= n < self.noted().len(),
    {
        let mut n = self.notes.len();
        while n > before
            invariant
                n <= self.notes@.len(),
            decreases n,
        {
            n -= 1;
            if self.notes[n].value().0 == value.0 {
                return Some(n);
            }
        }
        None
    }

    /// **The sum in f32 that `v` was rounded from**, by the note that whoever rounded it left;
    /// `None` where there is none. It has the number of `v` wherever that is known.
    pub(crate) fn sum_before_rounding(&self, v: Val) -> (r: Option<Val>)
        ensures
            r matches Some(sum) ==> {
                &&& self.has(v) && self.has(sum)
                &&& self.type_of(sum) == (Ty {
                    element: Element::F32,
                    shape: self.type_of(v).shape,
                })
                &&& same_numbers(self.m(sum), self.m(v))
            },
    {
        proof {
            use_type_invariant(self);
        }
        let mut n = self.notes.len();
        while n > 0
            invariant
                n <= self.notes@.len(),
                self.wf(),
            decreases n,
        {
            n -= 1;
            if let LoweringNote::RoundedSum { sum, value } = &self.notes[n] {
                if value.0 == v.0 {
                    proof {
                        reveal(all_hold);
                        reveal(LoweringNote::holds);
                        assert(self.notes@[n as int].holds(self.values()));
                    }
                    return Some(*sum);
                }
            }
        }
        None
    }

    /// Whoever has a builder has one whose books are right. It does nothing.
    pub(crate) fn has_right_books(&self)
        ensures
            self.wf(),
    {
        proof {
            use_type_invariant(self);
        }
    }

    /// **A note**: what a proved lowering says of a value that it made. It is written where that is
    /// proved, and nowhere else: the lowerings of several files call it, so it is not private, and
    /// the lint `no-plain-calls-requires` is what keeps code from it that Verus does not check.
    pub(crate) fn note(&mut self, n: LoweringNote)
        requires
            old(self).wf() ==> n.holds(old(self).values()),
        ensures
            final(self).grows(*old(self)),
            final(self).noted() == old(self).noted().push(n),
    {
        let ghost was = *self;
        let ModuleBuilder {
            mesh,
            takes,
            inputs,
            steps,
            types,
            kept,
            copies,
            calls,
            nothing,
            notes,
        } = self.taken_out();
        let mut notes = notes;
        notes.push(n);
        let ghost now = ModuleBuilder {
            mesh,
            takes,
            inputs,
            steps,
            types,
            kept,
            copies,
            calls,
            nothing,
            notes,
        };
        proof {
            reveal(ModuleBuilder::keeps);
            assert(now.input_types() =~= was.input_types());
            assert(now.types_kept() =~= was.types_kept());
            assert forall|v: Val| #[trigger] was.has(v) implies now.m(v) == was.m(v) by {
                assert(now.m(v) =~= was.m(v));
            }
            assert(now.values().m =~= was.values().m) by {
                assert forall|v: Val| #[trigger] (now.values().m)(v) == (was.values().m)(v) by {
                    assert(now.m(v) =~= was.m(v));
                }
            }
            reveal(all_hold);
        }
        *self =
        ModuleBuilder { mesh, takes, inputs, steps, types, kept, copies, calls, nothing, notes };
    }

    /// A module without an operation, which takes `takes`: on each chip values of these types, and
    /// which of them are kept arrays.
    fn begun(
        mesh: MeshShape,
        takes: Vec<ProgramTakesWire>,
        types: Vec<Type>,
        kept: Vec<bool>,
        copies: Vec<Copies>,
    ) -> (r: Self)
        requires
            types_on_all(arrays_taken(takes@), mesh.chips as int, specs(types@)),
        ensures
            r.wf(),
            r.on() == mesh.chips,
            r.taken() == takes@,
            r.input_types() == specs(types@),
            r.is_empty(),
    {
        let nothing = Type { element: Element::Bool, shape: vec![] };
        let inputs = types.len();
        proof {
            reveal(calls_known);
            reveal(books_hold);
            reveal(values);
            reveal(all_hold);
            assert(Seq::new(inputs as nat, |i: int| types@[i].spec()) =~= specs(types@));
            assert(types@.map_values(|t: Type| t.spec()) =~= specs(types@));
        }
        let r = ModuleBuilder {
            mesh,
            takes,
            inputs,
            steps: vec![],
            types,
            kept,
            copies,
            calls: vec![],
            nothing,
            notes: vec![],
        };
        proof {
            assert(r.input_types() =~= r.types_kept());
            assert(r.input_types() =~= specs(types@));
            reveal(ModuleBuilder::is_empty);
            assert forall|v: Val| #[trigger] r.has(v) implies r.m(v) == input(
                v.0 as int,
                r.input_types()[v.0 as int],
            ) by {
                assert(r.m(v) =~= input(v.0 as int, r.input_types()[v.0 as int]));
            }
        }
        r
    }

    /// How many chips run the module.
    #[must_use]
    pub fn chips(&self) -> (r: u64)
        ensures
            r == self.on(),
    {
        self.mesh.chips
    }

    /// The module has value `v`.
    #[must_use]
    pub fn knows(&self, v: Val) -> (r: bool)
        ensures
            r == self.has(v),
    {
        (v.0 as usize) < self.types.len()
    }

    /// Values that `old` had mean after more calls what they meant.
    proof fn lemma_mean_the_same(self, old: ModuleBuilder, vs: Seq<Val>)
        requires
            self.keeps(old),
            forall|j: int| 0 <= j < vs.len() ==> old.has(#[trigger] vs[j]),
        ensures
            vs.map_values(|v: Val| self.m(v)) == vs.map_values(|v: Val| old.m(v)),
    {
        reveal(ModuleBuilder::keeps);
        assert(vs.map_values(|v: Val| self.m(v)) =~= vs.map_values(|v: Val| old.m(v)));
    }

    /// The module has all of them.
    fn knows_all(&self, vs: &[Val]) -> (r: bool)
        ensures
            r == forall|j: int| 0 <= j < vs@.len() ==> self.has(#[trigger] vs@[j]),
    {
        let mut j: usize = 0;
        while j < vs.len()
            invariant
                j <= vs@.len(),
                forall|i: int| 0 <= i < j ==> self.has(#[trigger] vs@[i]),
            decreases vs@.len() - j,
        {
            if !self.knows(vs[j]) {
                return false;
            }
            j += 1;
        }
        true
    }

    /// A value's type. Of a value that the module has not, one truth value; each call refuses such
    /// a value by name.
    #[must_use]
    pub fn ty(&self, v: Val) -> (r: &Type)
        ensures
            self.has(v) ==> r.spec() == self.type_of(v),
    {
        if self.knows(v) {
            &self.types[v.0 as usize]
        } else {
            &self.nothing
        }
    }

    /// A value's shape, as [`ModuleBuilder::ty`] has it.
    #[must_use]
    pub fn shape(&self, v: Val) -> (r: &[u64])
        ensures
            self.has(v) ==> r@ == self.type_of(v).shape,
    {
        &self.ty(v).shape
    }

    /// A value's element, as [`ModuleBuilder::ty`] has it.
    #[must_use]
    pub fn element(&self, v: Val) -> (r: Element)
        ensures
            self.has(v) ==> r == self.type_of(v).element,
    {
        self.ty(v).element
    }

    /// What is known of the copies of value `v`; nothing of one that the module has not.
    fn copies_of(&self, v: Val) -> Copies {
        if (v.0 as usize) < self.copies.len() {
            self.copies[v.0 as usize]
        } else {
            Copies::unknown()
        }
    }

    /// The operands as [`copies::of_step`] asks for them.
    fn given(&self, operands: &[Val]) -> Vec<Given> {
        let mut r: Vec<Given> = Vec::new();
        let mut j: usize = 0;
        while j < operands.len()
            invariant
                j <= operands@.len(),
            decreases operands@.len() - j,
        {
            let v = operands[j];
            r.push(Given { element: self.element(v), copies: self.copies_of(v) });
            j += 1;
        }
        r
    }

    /// **Every chip has the same integers in `v`**, as it must where the copies of one value lie on
    /// several chips: the contract names them as one node, and the next program reads any of them.
    /// Floats have no bits that two chips are known to share: they are handed on as integers.
    ///
    /// # Errors
    /// The integers are a chip's own: they were made of a float, of the chip's number or by what
    /// such integers decided, and no chip gave its own to all.
    pub fn same_on_every_chip(&self, v: Val) -> Result<(), EmitError> {
        let mark = self.copies_of(v);
        if mark.by_chip || mark.by_judgement {
            refuse("copies", "numbers that stand where each chip put them for itself")
        } else if is_float(self.element(v)) || !mark.same {
            refuse(
                "copies",
                "numbers that each chip made for itself, where all have to have the same",
            )
        } else {
            Ok(())
        }
    }

    /// Says of value `v` what is known of its copies. The module stays as it is.
    fn mark(&mut self, v: Val, mark: Copies)
        ensures
            old(self).wf() ==> final(self).grows(*old(self)),
            old(self).wf() ==> forall|x: Val| #[trigger]
                old(self).has(x) ==> final(self).has(x) && final(self).m(x) == old(self).m(x),
    {
        if (v.0 as usize) < self.copies.len() {
            let ghost was = *self;
            let ModuleBuilder {
                mesh,
                takes,
                inputs,
                steps,
                types,
                kept,
                copies,
                calls,
                nothing,
                notes,
            } = self.taken_out();
            let mut copies = copies;
            copies.set(v.0 as usize, mark);
            let ghost now = ModuleBuilder {
                mesh,
                takes,
                inputs,
                steps,
                types,
                kept,
                copies,
                calls,
                nothing,
                notes,
            };
            proof {
                now.lemma_same_steps(was);
            }
            *self =
            ModuleBuilder {
                mesh,
                takes,
                inputs,
                steps,
                types,
                kept,
                copies,
                calls,
                nothing,
                notes,
            };
        } else {
            proof {
                reveal(ModuleBuilder::keeps);
            }
        }
    }

    /// **The first chip's integers, given to all**: the sum over all chips of the first one's `x`
    /// and zeros from the others. It alone makes integers that each chip has for itself the same on
    /// every chip.
    ///
    /// # Errors
    /// `x` holds floats or truth values.
    pub fn given_by_the_first_chip(&mut self, x: Val) -> (r: Made)
        ensures
            old(self).wf() ==> final(self).grows(*old(self)),
            old(self).wf() && old(self).has(x) ==> (r matches Ok(v) ==> {
                &&& final(self).has(v) && final(self).type_of(v) == old(self).type_of(x)
                &&& given_to_all(final(self).m(v), old(self).m(x), old(self).on() as int)
                &&& bits_given(final(self).m(v), old(self).m(x), old(self).on() as int)
                &&& !float_format(old(self).type_of(x).element)
            }),
    {
        broadcast use {
            ModuleBuilder::lemma_keeps,
            ModuleBuilder::lemma_keeps_itself,
            ModuleBuilder::lemma_keeps_through,
        };

        let ghost was = *self;
        let element = self.element(x);
        if is_float(element) || same_element(element, Element::Bool) {
            return refuse("choice", "a choice that is no integer");
        }
        let chips = self.mesh.chips;
        if chips == 1 {
            proof {
                lemma_one_chip_has_its_own(self.m(x));
                lemma_one_chip_has_its_bits(self.m(x));
            }
            return Ok(x);
        }
        if chips > i32::MAX as u64 {
            return refuse("choice", "more chips than an i32 counts");
        }
        let shape = slice_to_vec(self.shape(x));
        let own = self.part_index(chips)?;
        let nowhere: [usize; 0] = [];
        let own = self.broadcast(own, &shape, &nowhere)?;
        let zero = self.constant(Number::Int(0), Element::I32, &shape)?;
        let first = self.compare(Order::Eq, own, zero)?;
        let nothing = self.constant(Number::Int(0), element, &shape)?;
        let given = self.select(first, x, nothing)?;
        let all = self.all_reduce(given, chips)?;
        let mut mark = Copies::shared();
        mark.of_floats = self.copies_of(x).of_floats;
        self.mark(all, mark);
        proof {
            if was.wf() && was.has(x) {
                was.lemma_typed_as(x);
                assert(chips / chips == 1) by {
                    vstd::arithmetic::div_mod::lemma_div_by_self(chips as int);
                }
                assert(nowhere@ =~= Seq::<usize>::empty());
                lemma_given_to_all(was.m(x), was.type_of(x), chips as int);
                lemma_bits_given(was.m(x), was.type_of(x), chips as int);
            }
        }
        Ok(all)
    }

    /// **Several integers of each row that the first chip has, given to all in one sum**:
    /// [`ModuleBuilder::given_by_the_first_chip`] of `parts` side by side, `[rows, n]` each in one
    /// element, and each cut out again. A sum costs a round over the chips whatever it carries, and
    /// what is said of the copies of one part is not said of the others: the numbers of experts are
    /// numbers still where the bits of their weights came with them.
    ///
    /// # Errors
    /// The parts are no rows, or hold floats or truth values.
    pub fn rows_given_by_the_first_chip(&mut self, parts: &[Val]) -> (r: Result<
        Vec<Val>,
        EmitError,
    >)
        ensures
            old(self).wf() ==> final(self).grows(*old(self)),
            old(self).wf() ==> (r matches Ok(vs) ==> {
                &&& vs@.len() == parts@.len()
                &&& forall|j: int|
                    0 <= j < vs@.len() ==> old(self).has(parts@[j]) && final(self).has(
                        #[trigger] vs@[j],
                    ) && final(self).type_of(vs@[j]) == old(self).type_of(parts@[j]) && all_given(
                        final(self).m(vs@[j]),
                        old(self).m(parts@[j]),
                        old(self).type_of(parts@[j]),
                        old(self).on() as int,
                    )
            }),
    {
        broadcast use {
            ModuleBuilder::lemma_keeps,
            ModuleBuilder::lemma_keeps_itself,
            ModuleBuilder::lemma_keeps_through,
        };

        let ghost was = *self;
        let ghost (xs, tys) = (
            parts@.map_values(|p: Val| was.m(p)),
            parts@.map_values(|p: Val| was.type_of(p)),
        );
        let side = self.concatenate(parts, 1)?;
        let ghost (x, to) = (self.m(side), self.type_of(side));
        let ghost laid = *self;
        let all = self.given_by_the_first_chip(side)?;
        let ghost y = self.m(all);
        proof {
            if was.wf() {
                laid.lemma_typed_as(side);
                lemma_all_given(y, x, to, was.on() as int);
                assert forall|k: int| 0 <= k < xs.len() implies typed_as(
                    #[trigger] xs[k],
                    tys[k],
                ) by {
                    was.lemma_typed_as(parts@[k]);
                }
                reveal(given_side_by_side);
            }
        }
        self.cut_apart(parts, all, Ghost(was))
    }

    /// The parts of `all`, the rows that the first chip gave, one part behind the other.
    fn cut_apart(&mut self, parts: &[Val], all: Val, was: Ghost<ModuleBuilder>) -> (r: Result<
        Vec<Val>,
        EmitError,
    >)
        ensures
            old(self).wf() ==> final(self).grows(*old(self)),
            old(self).wf() && old(self).grows(was@) && given_side_by_side(
                was@,
                *old(self),
                parts@,
                all,
            ) ==> (r matches Ok(vs) ==> {
                &&& vs@.len() == parts@.len()
                &&& forall|j: int|
                    0 <= j < vs@.len() ==> was@.has(parts@[j]) && final(self).has(#[trigger] vs@[j])
                        && final(self).type_of(vs@[j]) == was@.type_of(parts@[j]) && all_given(
                        final(self).m(vs@[j]),
                        was@.m(parts@[j]),
                        was@.type_of(parts@[j]),
                        was@.on() as int,
                    )
            }),
    {
        broadcast use {
            ModuleBuilder::lemma_keeps,
            ModuleBuilder::lemma_keeps_itself,
            ModuleBuilder::lemma_keeps_through,
        };

        let ghost given = *self;
        let ghost right = given.wf() && given.grows(was@) && given_side_by_side(
            was@,
            given,
            parts@,
            all,
        );
        let ghost lens = lens_of(parts@.map_values(|p: Val| was@.type_of(p)), 1);
        let mut made: Vec<Val> = Vec::new();
        let (mut j, mut from): (usize, u64) = (0, 0);
        proof {
            if right {
                lemma_parts_had(was@, given, parts@, all);
            }
        }
        while j < parts.len()
            invariant
                j <= parts@.len() && made@.len() == j,
                given == *old(self) && (given.wf() ==> self.grows(given)),
                right ==> given.wf() && given.grows(was@) && given_side_by_side(
                    was@,
                    given,
                    parts@,
                    all,
                ),
                right ==> given.has(all) && forall|k: int|
                    0 <= k < parts@.len() ==> was@.has(#[trigger] parts@[k]),
                lens == lens_of(parts@.map_values(|p: Val| was@.type_of(p)), 1),
                right ==> from == ahead_of(lens, j as int),
                right ==> forall|k: int|
                    0 <= k < made@.len() ==> self.has(#[trigger] made@[k]) && self.type_of(made@[k])
                        == was@.type_of(parts@[k]) && all_given(
                        self.m(made@[k]),
                        was@.m(parts@[k]),
                        was@.type_of(parts@[k]),
                        was@.on() as int,
                    ),
            decreases parts@.len() - j,
        {
            broadcast use {
                ModuleBuilder::lemma_keeps,
                ModuleBuilder::lemma_keeps_itself,
                ModuleBuilder::lemma_keeps_through,
            };

            let shape = self.shape(parts[j]);
            if shape.len() < 2 {
                return refuse("choice", "integers that are no rows");
            }
            let Some(to_here) = from.checked_add(shape[1]) else {
                return refuse("choice", "rows of too many integers");
            };
            let own = self.slice(all, 1, from, to_here)?;
            proof {
                if right {
                    let part = was@.type_of(parts@[j as int]);
                    lemma_part_given(was@, given, parts@, all, (j as int, from, to_here));
                    assert(self.m(own) == cut_of(given, all, (from, to_here)));
                    assert(self.type_of(own) == part);
                }
            }
            let mut mark = Copies::shared();
            mark.of_floats = self.copies_of(parts[j]).of_floats;
            self.mark(own, mark);
            made.push(own);
            from = to_here;
            j += 1;
        }
        Ok(made)
    }

    /// The value is a kept array.
    fn is_kept(&self, v: Val) -> bool {
        (v.0 as usize) < self.kept.len() && self.kept[v.0 as usize]
    }

    /// A result of type `to` is a kept array still: one under another shape or with other rows put
    /// in, or a store that a call hands on as a result of its type.
    fn stays_kept(&self, op: &Operation, operands: &[Val], to: &Type) -> bool {
        match op {
            Operation::Reshape
            | Operation::PutRows
            | Operation::PutRowsAllDiffer => !operands.is_empty() && self.is_kept(operands[0]),
            Operation::Call { .. } => {
                let mut j: usize = 0;
                while j < operands.len()
                    invariant
                        j <= operands@.len(),
                    decreases operands@.len() - j,
                {
                    if self.is_kept(operands[j]) && same_type(self.ty(operands[j]), to) {
                        return true;
                    }
                    j += 1;
                }
                false
            },
            _ => false,
        }
    }

    /// What the builder will know of the copies of the results.
    fn copies_after(&self, op: &Operation, operands: &[Val], results: &[Type]) -> Result<
        Vec<Copies>,
        EmitError,
    > {
        let given = self.given(operands);
        let mut held: Vec<Copies> = Vec::new();
        while held.len() < results.len()
            invariant
                held@.len() <= results@.len(),
            decreases results@.len() - held@.len(),
        {
            let k = held.len();
            match copies::of_step(op, self.mesh.chips, &given, k, results[k].element) {
                Ok(c) => held.push(c),
                Err(why) => return Err(why),
            }
        }
        Ok(held)
    }

    /// Which of the results are kept arrays.
    fn kept_after(&self, op: &Operation, operands: &[Val], results: &[Type]) -> Vec<bool> {
        let mut still: Vec<bool> = Vec::new();
        while still.len() < results.len()
            invariant
                still@.len() <= results@.len(),
            decreases results@.len() - still@.len(),
        {
            let yes = self.stays_kept(op, operands, &results[still.len()]);
            still.push(yes);
        }
        still
    }

    /// Step `s` was added to `was`, and its results' types behind the others.
    spec fn stepped_on(self, was: ModuleBuilder, s: Instruction) -> bool {
        &&& self.inputs == was.inputs && self.mesh == was.mesh && self.calls@ == was.calls@
        &&& self.steps@ == was.steps@.push(s) && self.input_types() == was.input_types()
        &&& self.types_kept() == was.types_kept() + s.results@.map_values(|t: Type| t.spec())
        &&& forall|j: int| 0 <= j < s.operands@.len() ==> was.has(#[trigger] s.operands@[j])
    }

    /// In a run, the values are those that were there, and then the step's results.
    proof fn lemma_values_after(self, was: ModuleBuilder, s: Instruction, w: RunStart)
        requires
            was.wf(),
            self.stepped_on(was, s),
        ensures
            ({
                let before = values(w, was.input_types(), was.calls@, was.steps@);
                let after = values(w, was.input_types(), was.calls@, self.steps@);
                let xs = s.operands@.map_values(|v: Val| was.m(v));
                &&& before.len() == was.types_kept().len()
                &&& after.len() == self.types_kept().len()
                &&& forall|v: int| 0 <= v < before.len() ==> #[trigger] after[v] == before[v]
                &&& forall|k: int|
                    0 <= k < s.results@.len() ==> #[trigger] after[before.len() + k] == stepped(
                        s.op,
                        was.calls@,
                        xs,
                        (before.len() as int, k),
                        s.results@[k].spec(),
                    )(w)
            }),
    {
        let (tys, calls) = (was.input_types(), was.calls@);
        let before = values(w, tys, calls, was.steps@);
        let xs = s.operands@.map_values(|v: Val| was.m(v));
        reveal(books_hold);
        assert(before.len() == was.types_kept().len());
        lemma_pushed(w, tys, calls, was.steps@, s);
        assert(Seq::new(s.operands@.len(), |j: int| before[s.operands@[j].0 as int])
            =~= means::all_in(xs, w)) by {
            assert forall|j: int| 0 <= j < s.operands@.len() implies before[(
            #[trigger] s.operands@[j]).0 as int] == xs[j](w) by {
                assert(was.has(s.operands@[j]));
            }
        }
    }

    /// The books hold after the step.
    proof fn lemma_books_after(self, was: ModuleBuilder, s: Instruction)
        requires
            was.wf(),
            self.stepped_on(was, s),
        ensures
            books_hold(self.input_types(), self.calls@, self.steps@, self.types_kept()),
    {
        let (tys, calls, xs) = (
            was.input_types(),
            was.calls@,
            s.operands@.map_values(|v: Val| was.m(v)),
        );
        assert forall|w: RunStart| true implies {
            let after = #[trigger] values(w, tys, calls, self.steps@);
            after.len() == self.types_kept().len() && forall|v: int|
                0 <= v < after.len() ==> (#[trigger] after[v]).ty == self.types_kept()[v]
        } by {
            self.lemma_values_after(was, s, w);
            let before = values(w, tys, calls, was.steps@);
            let after = values(w, tys, calls, self.steps@);
            assert forall|v: int| 0 <= v < after.len() implies (#[trigger] after[v]).ty
                == self.types_kept()[v] by {
                if v < before.len() {
                    reveal(books_hold);
                    assert(before[v].ty == was.types_kept()[v]);
                } else {
                    let k = v - before.len();
                    let to = s.results@[k].spec();
                    lemma_result_typed(
                        w,
                        s.op,
                        calls,
                        means::all_in(xs, w),
                        (before.len() as int, k),
                        to,
                    );
                    assert(after[before.len() + k] == stepped(
                        s.op,
                        calls,
                        xs,
                        (before.len() as int, k),
                        to,
                    )(w));
                }
            }
        }
        reveal(books_hold);
    }

    /// Every value is what it was, and the results are what the step makes.
    proof fn lemma_step_kept(self, was: ModuleBuilder, s: Instruction)
        requires
            was.wf(),
            self.stepped_on(was, s),
        ensures
            forall|v: Val| #[trigger] was.has(v) ==> self.m(v) == was.m(v),
            forall|v: Val|
                was.types_kept().len() <= v.0 < self.types_kept().len() ==> #[trigger] self.m(v)
                    == stepped(
                    s.op,
                    was.calls@,
                    s.operands@.map_values(|v: Val| was.m(v)),
                    (was.types_kept().len() as int, v.0 - was.types_kept().len()),
                    s.results@[v.0 - was.types_kept().len()].spec(),
                ),
    {
        let xs = s.operands@.map_values(|v: Val| was.m(v));
        let n = was.types_kept().len() as int;
        assert forall|v: Val| #[trigger] was.has(v) implies self.m(v) == was.m(v) by {
            assert forall|w: RunStart| #[trigger] self.m(v)(w) == was.m(v)(w) by {
                self.lemma_values_after(was, s, w);
            }
            assert(self.m(v) =~= was.m(v));
        }
        assert forall|v: Val| n <= v.0 < self.types_kept().len() implies #[trigger] self.m(v)
            == stepped(s.op, was.calls@, xs, (n, v.0 - n), s.results@[v.0 - n].spec()) by {
            let made = stepped(s.op, was.calls@, xs, (n, v.0 - n), s.results@[v.0 - n].spec());
            assert forall|w: RunStart| #[trigger] self.m(v)(w) == made(w) by {
                self.lemma_values_after(was, s, w);
                let after = values(w, was.input_types(), was.calls@, self.steps@);
                assert(after[n + (v.0 - n)] == made(w));
            }
            assert(self.m(v) =~= made);
        }
    }

    /// One kernel more in the list changes no value.
    proof fn lemma_one_more_call(self, was: ModuleBuilder)
        requires
            was.wf(),
            self.mesh == was.mesh && self.takes == was.takes && self.inputs == was.inputs,
            self.steps == was.steps && self.types == was.types && self.notes == was.notes,
            was.calls@.len() <= self.calls@.len(),
            forall|i: int| 0 <= i < was.calls@.len() ==> was.calls@[i] == self.calls@[i],
        ensures
            self.wf() && self.grows(was),
    {
        reveal(ModuleBuilder::keeps);
        let tys = was.input_types();
        assert(self.input_types() =~= tys);
        assert(self.types_kept() =~= was.types_kept());
        let w0 = arbitrary::<RunStart>();
        lemma_more_calls(w0, tys, was.calls@, self.calls@, self.steps@);
        assert(books_hold(tys, self.calls@, self.steps@, self.types_kept())) by {
            reveal(books_hold);
            assert forall|w: RunStart| true implies {
                let vs = #[trigger] values(w, tys, self.calls@, self.steps@);
                vs == values(w, tys, was.calls@, self.steps@)
            } by {
                lemma_more_calls(w, tys, was.calls@, self.calls@, self.steps@);
            }
        }
        assert forall|v: Val| #[trigger] was.has(v) implies self.m(v) == was.m(v) by {
            assert forall|w: RunStart| #[trigger] self.m(v)(w) == was.m(v)(w) by {
                lemma_more_calls(w, tys, was.calls@, self.calls@, self.steps@);
            }
            assert(self.m(v) =~= was.m(v));
        }
        self.lemma_notes_after(was);
    }

    /// The first of the results; the others follow it.
    fn push_all(&mut self, op: Operation, operands: Vec<Val>, results: Vec<Type>) -> (r: Made)
        requires
            forall|j: int| 0 <= j < operands@.len() ==> old(self).has(#[trigger] operands@[j]),
            op matches Operation::Call { call } ==> call < old(self).calls@.len(),
        ensures
            old(self).wf() ==> final(self).grows(*old(self)),
            r matches Ok(first) ==> first.0 + results@.len() <= u32::MAX,
            old(self).wf() ==> (r matches Ok(first) ==> forall|k: int|
                0 <= k < results@.len() ==> final(self).has_as(
                    #[trigger] nth(first, k),
                    results@[k].spec(),
                    stepped(
                        op,
                        old(self).calls@,
                        operands@.map_values(|v: Val| old(self).m(v)),
                        (first.0 as int, k),
                        results@[k].spec(),
                    ),
                )),
    {
        proof {
            reveal(ModuleBuilder::keeps);
        }
        let ghost was = *self;
        if self.types.len() > u32::MAX as usize || results.len() > u32::MAX as usize
            - self.types.len() {
            return refuse("module", "more values than have a number");
        }
        let mut held = self.copies_after(&op, &operands, &results)?;
        let first = Val(self.types.len() as u32);
        let mut still = self.kept_after(&op, &operands, &results);
        let mut own = all_copied(&results);
        let ModuleBuilder {
            mesh,
            takes,
            inputs,
            steps,
            types,
            kept,
            copies,
            calls,
            nothing,
            notes,
        } = self.taken_out();
        let (mut kept, mut copies, mut types, mut steps) = (kept, copies, types, steps);
        kept.append(&mut still);
        copies.append(&mut held);
        types.append(&mut own);
        let ghost s = Instruction { op, operands, results };
        steps.push(Instruction { op, operands, results });
        let ghost now = ModuleBuilder {
            mesh,
            takes,
            inputs,
            steps,
            types,
            kept,
            copies,
            calls,
            nothing,
            notes,
        };
        proof {
            assert(now.input_types() =~= was.input_types());
            assert(now.types_kept() =~= was.types_kept() + results@.map_values(|t: Type| t.spec()));
            assert(calls_known(now.steps@, now.calls@)) by {
                reveal(calls_known);
            }
            now.lemma_books_after(was, s);
            now.lemma_step_kept(was, s);
            now.lemma_notes_after(was);
        }
        *self =
        ModuleBuilder { mesh, takes, inputs, steps, types, kept, copies, calls, nothing, notes };
        Ok(first)
    }

    /// The one result of an operation that is no call.
    fn push(&mut self, op: Operation, operands: Vec<Val>, element: Element, shape: Vec<u64>) -> (r:
        Made)
        requires
            forall|j: int| 0 <= j < operands@.len() ==> old(self).has(#[trigger] operands@[j]),
            !(op is Call),
        ensures
            old(self).wf() ==> final(self).grows(*old(self)),
            old(self).wf() ==> (r matches Ok(v) ==> final(self).has_as(
                v,
                Ty { element, shape: shape@ },
                stepped(
                    op,
                    old(self).calls@,
                    operands@.map_values(|v: Val| old(self).m(v)),
                    (v.0 as int, 0),
                    Ty { element, shape: shape@ },
                ),
            )),
    {
        proof {
            reveal(result);
            reveal(ModuleBuilder::keeps);
        }
        let to = vec![Type { element, shape }];
        let r = self.push_all(op, operands, to);
        proof {
            if r is Ok && old(self).wf() {
                let v = r->Ok_0;
                assert(v == nth(v, 0));
                assert(to@[0].spec() == Ty { element, shape: shape@ });
            }
        }
        r
    }

    /// `x` is a kept array that the program only borrows, a pool or a store. From here on
    /// [`ModuleBuilder::bits_as`] refuses it whole; rows that are taken from it are cast.
    pub fn never_cast(&mut self, x: Val)
        ensures
            old(self).wf() ==> final(self).grows(*old(self)),
    {
        let ghost was = *self;
        if (x.0 as usize) < self.kept.len() {
            let ModuleBuilder {
                mesh,
                takes,
                inputs,
                steps,
                types,
                kept,
                copies,
                calls,
                nothing,
                notes,
            } = self.taken_out();
            let mut kept = kept;
            kept.set(x.0 as usize, true);
            let ghost now = ModuleBuilder {
                mesh,
                takes,
                inputs,
                steps,
                types,
                kept,
                copies,
                calls,
                nothing,
                notes,
            };
            proof {
                now.lemma_same_steps(was);
            }
            *self =
            ModuleBuilder {
                mesh,
                takes,
                inputs,
                steps,
                types,
                kept,
                copies,
                calls,
                nothing,
                notes,
            };
        } else {
            proof {
                self.lemma_keeps_itself();
            }
        }
    }

    /// The values from `first` on, `n` of them.
    fn from(first: Val, n: usize) -> (r: Vec<Val>)
        requires
            first.0 + n <= u32::MAX,
        ensures
            r@.len() == n,
            forall|k: int| 0 <= k < n ==> #[trigger] r@[k] == nth(first, k),
    {
        let mut r: Vec<Val> = Vec::new();
        while r.len() < n
            invariant
                r@.len() <= n,
                first.0 + n <= u32::MAX,
                forall|k: int| 0 <= k < r@.len() ==> #[trigger] r@[k] == nth(first, k),
            decreases n - r@.len(),
        {
            r.push(Val(first.0 + r.len() as u32));
        }
        r
    }

    /// Whether these are values of the module, of the types that the call takes.
    fn takes_as_asked(&self, call: &PinnedCall, operands: &[Val]) -> (r: Result<(), EmitError>)
        ensures
            r is Ok ==> operands@.len() == call.inputs@.len() && forall|j: int|
                0 <= j < operands@.len() ==> self.has(#[trigger] operands@[j]) && self.type_of(
                    operands@[j],
                ) == call.inputs@[j].spec(),
    {
        if !self.knows_all(operands) {
            return refuse("value", "the module has no such value");
        }
        if operands.len() != call.inputs.len() {
            return refuse("call", "the operands are not of the call's types");
        }
        let mut j: usize = 0;
        while j < operands.len()
            invariant
                j <= operands@.len() == call.inputs@.len(),
                forall|j: int| 0 <= j < operands@.len() ==> self.has(#[trigger] operands@[j]),
                forall|i: int|
                    0 <= i < j ==> self.type_of(#[trigger] operands@[i]) == call.inputs@[i].spec(),
            decreases operands@.len() - j,
        {
            if !same_type(self.ty(operands[j]), &call.inputs[j]) {
                return refuse("call", "the operands are not of the call's types");
            }
            j += 1;
        }
        Ok(())
    }

    /// The number of the call's kernel among the module's, which has it afterwards. One name is one
    /// kernel, and not the module's own function.
    fn with_kernel(&mut self, call: &PinnedCall) -> (r: Result<usize, EmitError>)
        ensures
            old(self).wf() ==> final(self).grows(*old(self)),
            r matches Ok(at) ==> at < final(self).calls@.len()
                && final(self).calls@[at as int].kernel() == call.kernel(),
            forall|v: Val| old(self).has(v) ==> #[trigger] final(self).has(v),
    {
        proof {
            reveal(ModuleBuilder::keeps);
        }
        if call.outputs.is_empty() || same_text(call.name.as_str(), "main") {
            return refuse("call", "no result, or a name that another function has");
        }
        let mut at: usize = 0;
        while at < self.calls.len() && !same_text(self.calls[at].name.as_str(), call.name.as_str())
            invariant
                *self == *old(self),
                old(self).keeps(*old(self)),
                at <= self.calls@.len(),
            decreases self.calls@.len() - at,
        {
            at += 1;
        }
        if at < self.calls.len() && !same_call(&self.calls[at], call) {
            return refuse("call", "no result, or a name that another function has");
        }
        if at == self.calls.len() {
            let same = copied_call(call);
            let ghost was = *old(self);
            let ModuleBuilder {
                mesh,
                takes,
                inputs,
                steps,
                types,
                kept,
                copies,
                calls,
                nothing,
                notes,
            } = self.taken_out();
            let mut calls = calls;
            calls.push(same);
            let ghost now = ModuleBuilder {
                mesh,
                takes,
                inputs,
                steps,
                types,
                kept,
                copies,
                calls,
                nothing,
                notes,
            };
            proof {
                now.lemma_one_more_call(was);
            }
            *self =
            ModuleBuilder {
                mesh,
                takes,
                inputs,
                steps,
                types,
                kept,
                copies,
                calls,
                nothing,
                notes,
            };
        }
        Ok(at)
    }

    /// What `call` gives of `operands`, whose types have to be the call's. One name is one kernel,
    /// and not the module's own function.
    pub fn pinned_call(&mut self, call: &PinnedCall, operands: &[Val]) -> (r: Result<
        Vec<Val>,
        EmitError,
    >)
        ensures
            old(self).wf() ==> final(self).grows(*old(self)),
            old(self).wf() && r is Ok ==> (forall|j: int|
                0 <= j < operands@.len() ==> old(self).has(#[trigger] operands@[j])),
            old(self).wf() ==> (r matches Ok(vs) ==> {
                let xs = operands@.map_values(|v: Val| old(self).m(v));
                &&& operands@.len() == call.inputs@.len() && vs@.len() == call.outputs@.len()
                &&& forall|j: int|
                    0 <= j < operands@.len() ==> old(self).type_of(#[trigger] operands@[j])
                        == call.inputs@[j].spec()
                &&& forall|k: int|
                    0 <= k < vs@.len() ==> final(self).has_as(
                        #[trigger] vs@[k],
                        call.outputs@[k].spec(),
                        means::called(call.kernel(), xs, k, call.outputs@[k].spec()),
                    )
            }),
    {
        proof {
            reveal(ModuleBuilder::keeps);
        }
        self.takes_as_asked(call, operands)?;
        let at = self.with_kernel(call)?;
        let ghost mid = *self;
        proof {
            assert(old(self).wf() ==> mid.grows(*old(self)));
            assert(mid.calls@[at as int].kernel() == call.kernel());
        }
        let results = all_copied(&call.outputs);
        let n = results.len();
        let op = Operation::Call { call: at };
        let first = match self.push_all(op, slice_to_vec(operands), results) {
            Ok(first) => first,
            Err(why) => return Err(why),
        };
        let vs = Self::from(first, n);
        proof {
            if old(self).wf() {
                let xs = operands@.map_values(|v: Val| old(self).m(v));
                mid.lemma_mean_the_same(*old(self), operands@);
                assert forall|k: int| 0 <= k < vs@.len() implies self.has_as(
                    #[trigger] vs@[k],
                    call.outputs@[k].spec(),
                    means::called(call.kernel(), xs, k, call.outputs@[k].spec()),
                ) by {
                    let to = call.outputs@[k].spec();
                    reveal(result);
                    assert(results@[k].spec() == to);
                    assert(vs@[k] == nth(first, k));
                    assert(self.m(vs@[k]) == stepped(op, mid.calls@, xs, (first.0 as int, k), to));
                    assert(self.m(vs@[k]) =~= means::called(call.kernel(), xs, k, to));
                }
            }
        }
        Ok(vs)
    }
}

impl ModuleBuilder {
    /// An empty module for `mesh`, which takes these arrays. Value `i` is on each chip the `i`-th
    /// of those that lie on it.
    ///
    /// # Errors
    /// The chips do not all have arrays of the same types.
    pub fn new(mesh: MeshShape, takes: Vec<ProgramTakesWire>) -> (r: Result<Self, EmitError>)
        ensures
            r matches Ok(b) ==> {
                &&& b.wf() && b.is_empty()
                &&& b.on() == mesh.chips && b.taken() == takes@
                &&& all_fit(arrays_taken(takes@), mesh.chips as int)
                &&& types_on_all(arrays_taken(takes@), mesh.chips as int, b.input_types())
            },
    {
        let (places, types) = shared(mesh, &taken(&takes))?;
        let mut kept: Vec<bool> = Vec::new();
        while kept.len() < types.len()
            invariant
                types_on_all(arrays_taken(takes@), mesh.chips as int, specs(types@)),
                places_on_all(arrays_taken(takes@), mesh.chips as int, places@),
            decreases types@.len() - kept@.len(),
        {
            proof {
                reveal(types_on_all);
                reveal(own_types_are);
                assert forall|c: int| 0 <= c < mesh.chips implies kept@.len() < #[trigger] those_on(
                    arrays_taken(takes@),
                    c,
                ).len() by {
                    assert(own_types_are(arrays_taken(takes@), c, specs(types@)));
                }
            }
            kept.push(any_donated(&takes, mesh, &places, kept.len()));
        }
        let copies = copies::of_inputs(&takes, &types, &places);
        Ok(ModuleBuilder::begun(mesh, takes, types, kept, copies))
    }

    /// Each output that lies whole on several chips is the same integers on all of them. Of floats
    /// and their bits nothing is claimed but where they stand: a plan that is not cut hands on rows
    /// that every chip computed.
    fn whole_are_one(&self, outputs: &[Val], gives: &[ProgramGivesWire]) -> Result<(), EmitError> {
        if self.mesh.chips <= 1 {
            return Ok(());
        }
        let (places, _) = shared(self.mesh, &crate::layout::given(gives))?;
        if places.is_empty() {
            return refuse("array", "a mesh without a chip");
        }
        let first = &places[0].at;
        let mut o: usize = 0;
        while o < outputs.len()
            invariant
                o <= outputs@.len(),
            decreases outputs@.len() - o,
        {
            if o >= first.len() || first[o] >= gives.len() {
                return refuse("outputs", "a value that no array takes");
            }
            let mark = self.copies_of(outputs[o]);
            let free = (mark.of_floats || is_float(self.element(outputs[o]))) && !(mark.by_chip
                || mark.by_judgement);
            if copies::is_whole(&gives[first[o]].array) && !free {
                self.same_on_every_chip(outputs[o])?;
            }
            o += 1;
        }
        Ok(())
    }

    /// The module, which leaves the arrays `gives`: `outputs[i]` is on each chip the `i`-th of
    /// those that lie on it.
    ///
    /// **The text is the program that the statement speaks of** (`Module::right`), and that is the
    /// one of these outputs' values: nothing is exchanged, left out or written over another
    /// argument.
    ///
    /// # Errors
    /// An output is not of its array's type; two go to one place; one that goes into an input's
    /// memory has float elements, whose bits a chip may change where nobody wrote (a denormal
    /// becomes 0), so it has to be integers, read by [`ModuleBuilder::bits_as`]; the input that one
    /// goes into is another array, was not given for good, or is another one on another chip; or an
    /// input that was given for good is not given back.
    pub fn finish(self, outputs: Vec<Val>, gives: Vec<ProgramGivesWire>) -> (r: Result<
        Module,
        EmitError,
    >)
        ensures
            self.wf() ==> (r matches Ok(module) ==> {
                &&& module.program() == self.program(outputs@, gives@)
                &&& module.takes@ == self.taken() && module.gives@ == gives@
                &&& module.right()
            }),
            r matches Ok(module) ==> kernels::one_name_one_kernel(module.calls@),
    {
        match self.finished(outputs, gives) {
            Ok(done) => Ok(done.into_module()),
            Err(why) => Err(why),
        }
    }

    /// [`ModuleBuilder::finish`], with what the lowerings said of the values.
    ///
    /// # Errors
    /// Those of [`ModuleBuilder::finish`].
    pub fn finished(self, outputs: Vec<Val>, gives: Vec<ProgramGivesWire>) -> (r: Result<
        NotedModule,
        EmitError,
    >)
        ensures
            r matches Ok(done) ==> {
                let module = done.it();
                &&& module.program() == self.program(outputs@, gives@)
                &&& module.takes@ == self.taken() && module.gives@ == gives@
                &&& module.right() && done.noted() == self.noted()
                &&& kernels::one_name_one_kernel(module.calls@)
            },
    {
        proof {
            use_type_invariant(&self);
        }
        let border = border(self.mesh, &self.takes, &gives)?;
        if outputs.len() != border.outputs.len() {
            return refuse("outputs", "a value is not of its array's type");
        }
        let mut o: usize = 0;
        while o < outputs.len()
            invariant
                o <= outputs@.len() == border.outputs@.len(),
                forall|k: int|
                    0 <= k < o ==> self.has(#[trigger] outputs@[k]) && self.type_of(outputs@[k])
                        == border.outputs@[k].spec(),
            decreases outputs@.len() - o,
        {
            let v = outputs[o];
            if !self.knows(v) || !same_type(self.ty(v), &border.outputs[o]) {
                return refuse("outputs", "a value is not of its array's type");
            }
            o += 1;
        }
        self.whole_are_one(&outputs, &gives)?;
        if !kernels::names_apart(self.calls.as_slice()) {
            return refuse("kernels", "two kernels have one name, and a text calls them by it");
        }
        let ghost was = self;
        let ModuleBuilder { mesh, takes, steps, types, calls, notes, .. } = self;
        let module = Module {
            chips: mesh.chips,
            takes,
            inputs: border.inputs,
            steps,
            gives,
            outputs,
            in_place: border.in_place,
            calls,
        };
        proof {
            lemma_finished(was, module, specs(border.outputs@));
            lemma_finished_values(was, module, types@);
        }
        Ok(NotedModule::of(module, types, notes))
    }
}

/// A module made of the builder's own lists is the builder's program.
proof fn lemma_finished(b: ModuleBuilder, module: Module, to: Seq<Ty>)
    requires
        b.wf(),
        module.chips == b.mesh.chips && module.takes@ == b.takes@,
        module.steps@ == b.steps@ && module.calls@ == b.calls@,
        border_is(
            module.chips as int,
            module.takes@,
            module.gives@,
            specs(module.inputs@),
            to,
            module.in_place@,
        ),
        module.outputs@.len() == to.len(),
        forall|o: int|
            0 <= o < to.len() ==> b.has(#[trigger] module.outputs@[o]) && b.type_of(
                module.outputs@[o],
            ) == to[o],
    ensures
        module.program() == b.program(module.outputs@, module.gives@),
        module.right(),
        specs(module.inputs@) == b.input_types(),
{
    assert(specs(module.inputs@) == b.input_types()) by {
        reveal(border_is);
        lemma_types_once(
            arrays_taken(b.takes@),
            b.mesh.chips as int,
            specs(module.inputs@),
            b.input_types(),
        );
    }
    assert forall|v: Val| #[trigger] module.m(v) == b.m(v) by {
        assert(module.m(v) =~= b.m(v));
    }
    assert(module.program().outputs =~= b.program(module.outputs@, module.gives@).outputs);
    assert forall|w: RunStart| #[trigger] module.right_in(w) by {
        reveal(books_hold);
        reveal(Module::right_in);
        let made = module.outputs@.map_values(|v: Val| module.m(v)(w).ty);
        assert forall|o: int| 0 <= o < to.len() implies #[trigger] made[o] == to[o] by {
            b.lemma_typed(module.outputs@[o], w);
            assert(module.m(module.outputs@[o]) == b.m(module.outputs@[o]));
        }
        assert(made =~= to);
        assert forall|o: int| 0 <= o < module.outputs@.len() implies (
        #[trigger] module.outputs@[o]).0 < module.all_values(w).len() by {
            assert(b.has(module.outputs@[o]));
            assert(module.all_values(w) == values(w, b.input_types(), b.calls@, b.steps@));
        }
    }
    reveal(Module::right);
}

/// Such a module has the builder's values, so its notes are true of it.
proof fn lemma_finished_values(b: ModuleBuilder, module: Module, types: Seq<Type>)
    requires
        b.wf() && types == b.types@,
        module.chips == b.mesh.chips && specs(module.inputs@) == b.input_types(),
        module.steps@ == b.steps@ && module.calls@ == b.calls@,
    ensures
        typed(module, types),
        all_hold(b.notes@, values_of(module, types)),
{
    reveal(typed);
    assert forall|w: RunStart| true implies {
        let vs = #[trigger] module.all_values(w);
        vs.len() == types.len() && forall|v: int|
            0 <= v < vs.len() ==> (#[trigger] vs[v]).ty == types[v].spec()
    } by {
        reveal(books_hold);
        assert(module.all_values(w) == values(w, b.input_types(), b.calls@, b.steps@));
        assert forall|v: int| 0 <= v < types.len() implies (#[trigger] module.all_values(w)[v]).ty
            == types[v].spec() by {
            assert(b.types_kept()[v] == types[v].spec());
        }
    }
    let now = values_of(module, types);
    assert(now.types =~= b.types_kept());
    assert(now.m =~= b.values().m) by {
        assert forall|v: Val| #[trigger] (now.m)(v) == (b.values().m)(v) by {
            assert(module.m(v) =~= b.m(v));
        }
    }
    assert(now == b.values());
}

/// **`all` is the rows `parts` of `was` side by side, as the first chip has them, on every chip.**
#[verifier::opaque]
spec fn given_side_by_side(
    was: ModuleBuilder,
    given: ModuleBuilder,
    parts: Seq<Val>,
    all: Val,
) -> bool {
    let (xs, tys) = (
        parts.map_values(|p: Val| was.m(p)),
        parts.map_values(|p: Val| was.type_of(p)),
    );
    let to = given.type_of(all);
    &&& given.has(all) && !float_format(to.element)
    &&& all_given(given.m(all), means::concatenate(1, xs, to), to, was.on() as int)
    &&& forall|k: int| 0 <= k < parts.len() ==> was.has(#[trigger] parts[k])
    &&& forall|k: int| 0 <= k < xs.len() ==> typed_as(#[trigger] xs[k], tys[k])
    &&& forall|k: int| 0 <= k < tys.len() ==> #[trigger] alike(tys[0], tys[k], 1)
    &&& to == (Ty {
        element: tys[0].element,
        shape: tys[0].shape.update(1, together(tys, 1) as u64),
    })
}

/// The module had the parts, and has what was made of them.
proof fn lemma_parts_had(was: ModuleBuilder, given: ModuleBuilder, parts: Seq<Val>, all: Val)
    requires
        given_side_by_side(was, given, parts, all),
    ensures
        given.has(all),
        forall|k: int| 0 <= k < parts.len() ==> was.has(#[trigger] parts[k]),
{
    reveal(given_side_by_side);
}

/// The integers `from .. to` of each row of `all`.
spec fn cut_of(given: ModuleBuilder, all: Val, (from, to): (u64, u64)) -> HloMeaning {
    let of = given.type_of(all);
    means::slice(
        sliced_from(of.shape.len(), 1, from),
        given.m(all),
        Ty { element: of.element, shape: of.shape.update(1, (to - from) as u64) },
    )
}

/// **Part `j` is cut out again**: from behind the parts before it, as long as it is.
proof fn lemma_part_given(
    was: ModuleBuilder,
    given: ModuleBuilder,
    parts: Seq<Val>,
    all: Val,
    (j, from, to_here): (int, u64, u64),
)
    requires
        given_side_by_side(was, given, parts, all) && 0 <= j < parts.len(),
        from == ahead_of(lens_of(parts.map_values(|p: Val| was.type_of(p)), 1), j),
        2 <= was.type_of(parts[j]).shape.len(),
        to_here == from + was.type_of(parts[j]).shape[1],
        1 < given.type_of(all).shape.len() && to_here <= given.type_of(all).shape[1],
    ensures
        was.type_of(parts[j]) == (Ty {
            element: given.type_of(all).element,
            shape: given.type_of(all).shape.update(1, (to_here - from) as u64),
        }),
        all_given(
            cut_of(given, all, (from, to_here)),
            was.m(parts[j]),
            was.type_of(parts[j]),
            was.on() as int,
        ),
        to_here == ahead_of(lens_of(parts.map_values(|p: Val| was.type_of(p)), 1), j + 1),
{
    let (xs, tys) = (
        parts.map_values(|p: Val| was.m(p)),
        parts.map_values(|p: Val| was.type_of(p)),
    );
    let (to, y) = (given.type_of(all), given.m(all));
    reveal(given_side_by_side);
    assert(alike(tys[0], tys[j], 1));
    reveal(alike);
    assert(to.shape.update(1, (to_here - from) as u64) =~= tys[j].shape);
    let v = cut_of(given, all, (from, to_here));
    let x = means::concatenate(1, xs, to);
    lemma_cut_given(xs, tys, j, (x, y, v), to, from, was.on() as int);
}

} // verus!
