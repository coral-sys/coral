//! **What a step does to what is held**: the arrays that it takes for good leave their values, and
//! after a refusal they come back; the results of one that the device took go to their places.
//!
//! No function here calls the driver. An error of any of them ends the owner, so nothing is said
//! then of what the values hold.
use std::collections::VecDeque;

use coral_backend_compiled_driver::arrays::{ArrayType, ChipArrays};
use coral_backend_compiled_driver::driver::ProgramDriver;
use vstd::prelude::*;

use super::super::ids::{DeviceValue, LoadedProgram};
use super::super::words::{OwnerEnd, ResultGoes, StepRequest};
use super::{Arrival, Contents, OwnerHeld, LeftArray, OwnedValue, What};
#[cfg(verus_keep_ghost)]
use super::{copy_by, copy_in, with_copy};

#[cfg(verus_keep_ghost)]
use super::super::calls::given::*;
#[cfg(verus_keep_ghost)]
use super::super::decide::may::*;
#[cfg(verus_keep_ghost)]
use super::super::view::{held_by, step_done};
use super::super::view::OwnerView;
#[cfg(verus_keep_ghost)]
use super::super::arrived::{way_right, Brought};
#[cfg(verus_keep_ghost)]
use super::state::{begun_too, HeldView};
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_driver::arrays::{gave, of_kinds};
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::calls::{size_of, HoldsBytes};
#[cfg(verus_keep_ghost)]
use emptied::*;
#[cfg(verus_keep_ghost)]
use placed::{
    before, lemma_all_placed, lemma_into_waits, lemma_none_placed, lemma_placed_chip,
    lemma_placed_into, lemma_placed_new, lemma_placed_nowhere, placed_to, result_at,
};
use placed::Placing;

pub(in crate::own) mod emptied;
mod placed;

verus! {

/// What a value was before a step took its array, for the case that the step is refused.
pub(in crate::own) struct WasDonated {
    value: DeviceValue,
    arrival: Arrival,
}

/// The arrays that a step takes for good, out of their values, in the order of the request.
pub(in crate::own) struct Taken<A> {
    pub arrays: VecDeque<A>,
    /// For each of them what its value was.
    pub was: VecDeque<WasDonated>,
}

/// What the results of a step leave behind as they go to their places.
struct Placed<A> {
    /// What is freed when the step is over.
    after: Vec<A>,
    /// The new values.
    made: Vec<DeviceValue>,
}

/// **What is needed to undo it**: `was` are the values `names`, in that order, each with the way on
/// which its array came. One that was sent still names its very own copy: the one that the value
/// named in `had`, by the list `b` of those that were begun.
#[verifier::opaque]
pub(in crate::own) closed spec fn came_from(
    v: OwnerView,
    names: Seq<DeviceValue>,
    was: Seq<WasDonated>,
    b: Brought,
    had: IMap<DeviceValue, int>,
) -> bool {
    &&& was.len() == names.len()
    &&& forall|k: int|
        0 <= k < names.len() ==> (#[trigger] was[k]).value == names[k] && way_right(
            was[k].arrival,
            held_by(v, names[k]),
            b,
        ) && copy_by(was[k].arrival) == copy_in(had, names[k]) && held_by(v, names[k]).bytes.len()
            == size_of(held_by(v, names[k]).kind)
}

/// Which copy brought each value's array, by `had`, without the values `names`.
#[verifier::opaque]
pub(in crate::own) closed spec fn copies_without(
    had: IMap<DeviceValue, int>,
    names: Seq<DeviceValue>,
) -> IMap<DeviceValue, int> {
    IMap::new(|x: DeviceValue| had.contains_key(x) && !names.contains(x), |x: DeviceValue| had[x])
}

/// One more value names no copy.
proof fn lemma_copy_left(had: IMap<DeviceValue, int>, names: Seq<DeviceValue>, x: DeviceValue)
    requires
        names.push(x).no_duplicates(),
    ensures
        copies_without(had, names).remove(x) == copies_without(had, names.push(x)),
        copy_in(copies_without(had, names), x) == copy_in(had, x),
{
    reveal(copies_without);
    let more = names.push(x);
    assert(more[names.len() as int] == x);
    assert forall|y: DeviceValue| #[trigger] more.contains(y) == (names.contains(y) || y == x) by {
        if names.contains(y) {
            assert(more[names.index_of(y)] == y);
        }
        if more.contains(y) && y != x {
            assert(names[more.index_of(y)] == y);
        }
    }
    if names.contains(x) {
        assert(more[names.index_of(x)] == x);
    }
    assert(copies_without(had, names).remove(x) =~= copies_without(had, more));
}

/// The first of them names its copy again.
proof fn lemma_copy_back(had: IMap<DeviceValue, int>, names: Seq<DeviceValue>)
    requires
        names.no_duplicates(),
        names.len() > 0,
    ensures
        with_copy(copies_without(had, names), names[0], copy_in(had, names[0])) == copies_without(
            had,
            names.skip(1),
        ),
{
    reveal(copies_without);
    let (x, left) = (names[0], names.skip(1));
    assert(names.contains(x));
    assert forall|y: DeviceValue| #[trigger] left.contains(y) == (names.contains(y) && y != x) by {
        if left.contains(y) {
            assert(names[left.index_of(y) + 1] == y);
        }
        if names.contains(y) && y != x {
            assert(left[names.index_of(y) - 1] == y);
        }
    }
    assert(with_copy(copies_without(had, names), x, copy_in(had, x)) =~= copies_without(had, left));
}

/// The arrays `arrays` hold what the values `names` had.
#[verifier::opaque]
pub(crate) open spec fn hold_theirs<A: HoldsBytes>(
    v: OwnerView,
    names: Seq<DeviceValue>,
    arrays: Seq<A>,
) -> bool {
    &&& arrays.len() == names.len()
    &&& forall|k: int|
        0 <= k < names.len() ==> (#[trigger] arrays[k]).holds() == held_by(v, names[k])
}

/// The values that the step takes for good, in the order of the request.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub(crate) open spec fn leaving(v: OwnerView, r: StepRequest) -> Seq<DeviceValue> {
    all_for_good(r, asked_of(v, r).donated)
}

/// All but the values, and which of them hold an array of the device, is as it was.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub(crate) open spec fn but_values(a: HeldView, b: HeldView) -> bool {
    b == (HeldView { values: b.values, on_chip: b.on_chip, ..a })
}

/// What is held is what the owner's view says of programs and chips.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub(crate) open spec fn is_owners(h: HeldView, v: OwnerView) -> bool {
    h.programs == v.programs && h.chips == v.chips
}

/// The step `p` is the one that request `r` asks of the owner `v`, whose arrays have left, and its
/// results are of the kinds that the program gives.
#[verifier::opaque]
spec fn is_step(v: OwnerView, r: StepRequest, p: Placing) -> bool {
    &&& may_send(v, r)
    &&& p.r == r
    &&& p.kinds == asked_of(v, r).gives
    &&& emptied(v.values, p.mid, leaving(v, r))
    &&& of_kinds(p.gave, v.chips, p.kinds)
}

fn other_results() -> OwnerEnd {
    OwnerEnd::WrongAnswer("another number of results than the program's")
}

fn other_arrays() -> OwnerEnd {
    OwnerEnd::WrongAnswer("another number of arrays than a refused step had taken")
}

/// The same type once more.
fn same_type(of: &ArrayType) -> (r: ArrayType)
    ensures
        r.kind() == of.kind(),
{
    let dims = of.dims.clone();
    assert(dims@ =~= of.dims@);
    ArrayType { element: of.element, dims }
}

/// One array more left its value: the arrays that are taken still hold what the values did.
proof fn lemma_one_more_held<A: HoldsBytes>(
    v: OwnerView,
    names: Seq<DeviceValue>,
    arrays: Seq<A>,
    value: DeviceValue,
    a: A,
)
    requires
        hold_theirs(v, names, arrays),
        a.holds() == held_by(v, value),
    ensures
        hold_theirs(v, names.push(value), arrays.push(a)),
{
    reveal(hold_theirs);
}

/// One array more left its value, by the way that `w` says: what is needed to undo it is noted for
/// it too.
proof fn lemma_one_more_noted(
    v: OwnerView,
    names: Seq<DeviceValue>,
    was: Seq<WasDonated>,
    w: WasDonated,
    b: Brought,
    had: IMap<DeviceValue, int>,
)
    requires
        came_from(v, names, was, b, had),
        way_right(w.arrival, held_by(v, w.value), b) && copy_by(w.arrival) == copy_in(had, w.value),
        held_by(v, w.value).bytes.len() == size_of(held_by(v, w.value).kind),
    ensures
        came_from(v, names.push(w.value), was.push(w), b, had),
{
    reveal(came_from);
}

/// The first of those that wait to go back.
proof fn lemma_first_waits(
    v: OwnerView,
    names: Seq<DeviceValue>,
    was: Seq<WasDonated>,
    b: Brought,
    had: IMap<DeviceValue, int>,
)
    requires
        came_from(v, names, was, b, had),
        was.len() > 0,
    ensures
        names.len() > 0,
        was[0].value == names[0],
        way_right(was[0].arrival, held_by(v, names[0]), b),
        copy_by(was[0].arrival) == copy_in(had, names[0]),
        held_by(v, names[0]).bytes.len() == size_of(held_by(v, names[0]).kind),
        came_from(v, names.skip(1), was[1..], b, had),
{
    reveal(came_from);
}

/// The arrays of one more chip stand behind those before.
proof fn lemma_joined_more<A>(all: Seq<ChipArrays<A>>, n: int)
    requires
        0 <= n < all.len(),
    ensures
        joined(all.take(n + 1)) == joined(all.take(n)) + all[n].arrays@,
{
    assert(all.take(n + 1).drop_last() =~= all.take(n));
}

impl<D: ProgramDriver> OwnerHeld<D> {
    /// Whether `program` takes its argument `at` for good.
    fn donates(&self, program: LoadedProgram, at: usize) -> (r: bool)
        requires
            self.wf(),
            0 <= program.place() < self@.programs.len(),
            at < self@.programs[program.place()].donated.len(),
        ensures
            r == self@.programs[program.place()].donated[at as int],
    {
        match self.program(program) {
            Ok(program) => {
                at < program.signature.inputs.len() && program.signature.inputs[at].donated
            },
            Err(_) => false,
        }
    }

    /// **Takes the arrays that the step takes for good out of their values**, in the order of the
    /// request. Each leaves once, and `was` has what is needed to undo it.
    pub(in crate::own) fn take_donated(
        &mut self,
        request: &StepRequest,
        Ghost(v): Ghost<OwnerView>,
    ) -> (r: Result<Taken<D::Array>, OwnerEnd>)
        requires
            old(self).wf(),
            may_send(v, *request),
            is_owners(old(self)@, v),
            old(self)@.values == v.values,
        ensures
            final(self).wf(),
            r matches Ok(t) ==> {
                &&& but_values(old(self)@, final(self)@)
                &&& emptied(v.values, final(self)@.values, leaving(v, *request))
                &&& hold_theirs(v, leaving(v, *request), t.arrays@)
                &&& final(self).own_copy() == copies_without(
                    old(self).own_copy(),
                    leaving(v, *request),
                )
                &&& came_from(
                    v,
                    leaving(v, *request),
                    t.was@,
                    old(self)@.line.brought,
                    old(self).own_copy(),
                )
            },
    {
        let mut out = Taken { arrays: VecDeque::new(), was: VecDeque::new() };
        let ghost d = asked_of(v, *request).donated;
        proof {
            lemma_as_many(v, *request);
            lemma_none_emptied(v.values);
            reveal(hold_theirs);
            reveal(came_from);
            reveal(copies_without);
            assert(self.own_copy() =~= copies_without(self.own_copy(), Seq::empty()));
        }
        let mut chip = 0;
        while chip < request.chips.len()
            invariant
                chip <= request.chips@.len(),
                self.wf(),
                may_send(v, *request),
                is_owners(old(self)@, v),
                but_values(old(self)@, self@),
                d == asked_of(v, *request).donated,
                emptied(v.values, self@.values, for_good(*request, d, chip as int, 0)),
                hold_theirs(v, for_good(*request, d, chip as int, 0), out.arrays@),
                self.own_copy() == copies_without(
                    old(self).own_copy(),
                    for_good(*request, d, chip as int, 0),
                ),
                came_from(
                    v,
                    for_good(*request, d, chip as int, 0),
                    out.was@,
                    old(self)@.line.brought,
                    old(self).own_copy(),
                ),
            decreases request.chips@.len() - chip,
        {
            let takes = &request.chips[chip].takes;
            proof {
                lemma_as_many(v, *request);
            }
            let mut at = 0;
            while at < takes.len()
                invariant
                    chip < request.chips@.len(),
                    takes == request.chips@[chip as int].takes,
                    at <= takes@.len(),
                    takes@.len() == d.len(),
                    0 <= request.program.place() < v.programs.len(),
                    self.wf(),
                    may_send(v, *request),
                    is_owners(old(self)@, v),
                    but_values(old(self)@, self@),
                    d == asked_of(v, *request).donated,
                    emptied(v.values, self@.values, for_good(*request, d, chip as int, at as int)),
                    hold_theirs(v, for_good(*request, d, chip as int, at as int), out.arrays@),
                    self.own_copy() == copies_without(
                        old(self).own_copy(),
                        for_good(*request, d, chip as int, at as int),
                    ),
                    came_from(
                        v,
                        for_good(*request, d, chip as int, at as int),
                        out.was@,
                        old(self)@.line.brought,
                        old(self).own_copy(),
                    ),
                decreases takes@.len() - at,
            {
                let ghost names = for_good(*request, d, chip as int, at as int);
                if self.donates(request.program, at) {
                    let value = takes[at];
                    let ghost now = self@.values;
                    match self.swap(value, Contents::Nothing)? {
                        Contents::Device { array, arrival } => {
                            let ghost arrays = out.arrays@;
                            let ghost was = out.was@;
                            let ghost a = array;
                            out.arrays.push_back(array);
                            out.was.push_back(WasDonated { value, arrival });
                            proof {
                                lemma_one_emptied(v.values, now, names, value);
                                assert(names.push(value).no_duplicates()) by {
                                    reveal(emptied);
                                }
                                lemma_copy_left(old(self).own_copy(), names, value);
                                let w = WasDonated { value, arrival };
                                assert(a.holds() == held_by(v, value));
                                let (b, had) = (self@.line.brought, old(self).own_copy());
                                lemma_one_more_held(v, names, arrays, value, a);
                                lemma_one_more_noted(v, names, was, w, b, had);
                            }
                        },
                        Contents::Nothing | Contents::Host(_) => {
                            return Err(OwnerEnd::StateWrong("an argument has no array"));
                        },
                    }
                }
                at += 1;
            }
            chip += 1;
        }
        Ok(out)
    }

    /// **The step was refused: every donated array goes back into its value**, and all is as it was
    /// before [`take_donated`](Self::take_donated): each comes back with the number of its own
    /// copy. What the library may have taken is no refusal, but an end of the owner.
    pub(in crate::own) fn give_back(
        &mut self,
        mut was: VecDeque<WasDonated>,
        donated: Vec<ChipArrays<D::Array>>,
        Ghost(v): Ghost<OwnerView>,
        Ghost(names): Ghost<Seq<DeviceValue>>,
        Ghost(had): Ghost<IMap<DeviceValue, int>>,
    ) -> (r: Result<(), OwnerEnd>)
        requires
            old(self).wf(),
            emptied(v.values, old(self)@.values, names),
            came_from(v, names, was@, old(self)@.line.brought, had),
            hold_theirs(v, names, joined(donated@)),
            old(self).own_copy() == copies_without(had, names),
        ensures
            final(self).wf(),
            r is Ok ==> but_values(old(self)@, final(self)@) && final(self)@.values == v.values
                && final(self).own_copy() == had,
    {
        let mut arrays = Vec::new();
        let ghost all = donated@;
        assert(joined(all.take(0)) =~= Seq::empty());
        for chip in it: donated
            invariant
                it.seq() == all,
                arrays@ == joined(all.take(it.index@)),
        {
            let ghost own = chip.arrays@;
            let ghost n = it.index@;
            let ghost before = arrays@;
            for array in jt: chip.arrays
                invariant
                    jt.seq() == own,
                    arrays@ == before + own.take(jt.index@),
            {
                arrays.push(array);
                assert(own.take(jt.index@ + 1) =~= own.take(jt.index@).push(own[jt.index@]));
            }
            proof {
                assert(own.take(own.len() as int) =~= own);
                lemma_joined_more(all, n);
            }
        }
        assert(all.take(all.len() as int) =~= all);
        if arrays.len() != was.len() {
            return Err(other_arrays());
        }
        let ghost back = arrays@;
        assert(names.skip(0) =~= names);
        assert(back.len() == names.len()) by {
            reveal(hold_theirs);
        }
        for array in it: arrays
            invariant
                it.seq() == back,
                back.len() == names.len(),
                self.wf(),
                but_values(old(self)@, self@),
                hold_theirs(v, names, back),
                emptied(v.values, self@.values, names.skip(it.index@)),
                self.own_copy() == copies_without(had, names.skip(it.index@)),
                came_from(v, names.skip(it.index@), was@, old(self)@.line.brought, had),
        {
            let ghost left = names.skip(it.index@);
            let ghost waits = was@;
            let Some(WasDonated { value, arrival }) = was.pop_front() else {
                return Err(other_arrays());
            };
            let ghost now = self@.values;
            proof {
                lemma_first_waits(v, left, waits, self@.line.brought, had);
                lemma_one_back(v.values, now, left);
                assert(left.no_duplicates()) by {
                    reveal(emptied);
                }
                lemma_copy_back(had, left);
                assert(array.holds() == held_by(v, value)) by {
                    reveal(hold_theirs);
                    assert(back[it.index@].holds() == held_by(v, names[it.index@]));
                }
                assert(left.skip(1) =~= names.skip(it.index@ + 1));
            }
            self.swap(value, Contents::Device { array, arrival })?;
            assert(self@.values =~= now.insert(value, v.values[value]));
        }
        proof {
            assert(names.skip(back.len() as int) =~= Seq::empty());
            lemma_all_back(v.values, self@.values);
            assert(self.own_copy() =~= had) by {
                reveal(copies_without);
            }
        }
        Ok(())
    }

    /// **The device took the step: its results go where the request says.** Gives the step's number
    /// and the new values.
    #[allow(
        clippy::explicit_counter_loop,
        reason = "a proof speaks of a loop by its counter"
    )]
    pub(in crate::own) fn sent(
        &mut self,
        request: &StepRequest,
        outputs: Vec<ChipArrays<D::Array>>,
        event: D::Event,
        Ghost(v): Ghost<OwnerView>,
        Ghost(calls): Ghost<int>,
    ) -> (r: Result<(u64, Vec<DeviceValue>), OwnerEnd>)
        requires
            old(self).wf(),
            may_send(v, *request),
            is_owners(old(self)@, v),
            emptied(v.values, old(self)@.values, leaving(v, *request)),
            of_kinds(gave(outputs@), v.chips, asked_of(v, *request).gives),
            D::made_by(&event) == old(self)@.device,
        ensures
            final(self).wf(),
            r matches Ok((number, made)) ==> {
                &&& number == old(self)@.line.last + 1
                &&& final(self)@ == (HeldView {
                    values: final(self)@.values,
                    on_chip: final(self)@.on_chip,
                    line: begun_too(old(self)@.line, calls, D::call_of(&event)),
                    ..old(self)@
                })
                &&& forall|v2: OwnerView| #[trigger]
                    v2.values == final(self)@.values ==> step_done(
                        v,
                        v2,
                        *request,
                        made@,
                        gave(outputs@),
                    )
            },
    {
        if outputs.len() != request.chips.len() {
            return Err(other_results());
        }
        let mut placed = Placed { after: Vec::new(), made: Vec::new() };
        let ghost all = outputs@;
        let ghost p = Placing {
            mid: self@.values,
            r: *request,
            kinds: asked_of(v, *request).gives,
            gave: gave(all),
        };
        proof {
            lemma_none_placed(p);
            assert(is_step(v, *request, p)) by {
                reveal(is_step);
            }
        }
        let mut chip = 0;
        for results in it: outputs
            invariant
                it.seq() == all,
                chip == it.index@,
                all.len() == request.chips@.len(),
                self.wf(),
                is_owners(old(self)@, v),
                but_values(old(self)@, self@),
                is_step(v, *request, p),
                p.gave == gave(all),
                placed_to(p, self@.values, placed.made@, chip as int, 0),
        {
            assert(results.arrays@ == all[chip as int].arrays@);
            self.place_chip(request, chip, results.arrays, &mut placed, Ghost(v), Ghost(p))?;
            chip += 1;
        }
        let Placed { after, made } = placed;
        let number = self.begin(event, What::Step { after }, Ghost(calls))?;
        proof {
            assert forall|v2: OwnerView| #[trigger] v2.values == self@.values implies step_done(
                v,
                v2,
                *request,
                made@,
                gave(all),
            ) by {
                reveal(is_step);
                lemma_all_placed(v, v2, p, made@);
            }
        }
        Ok((number, made))
    }

    /// The results of one chip, in its order, go where the request says.
    #[allow(
        clippy::explicit_counter_loop,
        reason = "a proof speaks of a loop by its counter"
    )]
    fn place_chip(
        &mut self,
        request: &StepRequest,
        chip: usize,
        arrays: Vec<D::Array>,
        placed: &mut Placed<D::Array>,
        Ghost(v): Ghost<OwnerView>,
        Ghost(p): Ghost<Placing>,
    ) -> (r: Result<(), OwnerEnd>)
        requires
            old(self).wf(),
            is_owners(old(self)@, v),
            is_step(v, *request, p),
            chip < request.chips@.len(),
            p.gave[chip as int].arrays == arrays@.map_values(|a: D::Array| a.holds()),
            placed_to(p, old(self)@.values, old(placed).made@, chip as int, 0),
        ensures
            final(self).wf(),
            r is Ok ==> {
                &&& but_values(old(self)@, final(self)@)
                &&& placed_to(p, final(self)@.values, final(placed).made@, chip + 1, 0)
            },
    {
        let gives = &request.chips[chip].gives;
        if arrays.len() != gives.len() {
            return Err(other_results());
        }
        let ghost own = arrays@;
        let mut at = 0;
        for array in it: arrays
            invariant
                it.seq() == own,
                at == it.index@,
                chip < request.chips@.len(),
                own.len() == request.chips@[chip as int].gives@.len(),
                p.gave[chip as int].arrays == own.map_values(|a: D::Array| a.holds()),
                self.wf(),
                is_owners(old(self)@, v),
                but_values(old(self)@, self@),
                is_step(v, *request, p),
                placed_to(p, self@.values, placed.made@, chip as int, at as int),
        {
            self.place(request, (chip, at), array, placed, Ghost(v), Ghost(p))?;
            at += 1;
        }
        proof {
            assert(p.r == *request) by {
                reveal(is_step);
            }
            lemma_placed_chip(p, self@.values, placed.made@, chip as int);
        }
        Ok(())
    }

    /// One result of the step, by its chip and its place there, goes where the request says.
    fn place(
        &mut self,
        request: &StepRequest,
        on: (usize, usize),
        array: D::Array,
        placed: &mut Placed<D::Array>,
        Ghost(v): Ghost<OwnerView>,
        Ghost(p): Ghost<Placing>,
    ) -> (r: Result<(), OwnerEnd>)
        requires
            old(self).wf(),
            is_owners(old(self)@, v),
            is_step(v, *request, p),
            has_result(*request, on.0 as int, on.1 as int),
            array.holds() == p.gave[on.0 as int].arrays[on.1 as int],
            placed_to(p, old(self)@.values, old(placed).made@, on.0 as int, on.1 as int),
        ensures
            final(self).wf(),
            r is Ok ==> {
                &&& but_values(old(self)@, final(self)@)
                &&& placed_to(p, final(self)@.values, final(placed).made@, on.0 as int, on.1 + 1)
            },
    {
        let (chip, at) = on;
        let goes = request.chips[chip].gives[at];
        let ghost c = chip as int;
        let ghost i = at as int;
        let ghost now = self@.values;
        let ghost made = placed.made@;
        proof {
            reveal(is_step);
            lemma_as_many(v, *request);
            assert(array.holds().chip == c && array.holds().kind == p.kinds[i]
                && array.holds().bytes.len() == size_of(p.kinds[i])) by {
                reveal(of_kinds);
                assert(p.gave[c].arrays.len() == p.kinds.len());
            }
            assert(before(*request, c, i, c, i + 1));
        }
        let ghost holds = array.holds();
        let arrival = Arrival::Made;
        match goes {
            ResultGoes::Nowhere => {
                proof {
                    lemma_placed_nowhere(p, now, made, c, i);
                }
                placed.after.push(array);
            },
            ResultGoes::Into(value) => {
                proof {
                    lemma_into_waits(v, p, now, made, c, i);
                    lemma_placed_into(v, p, now, made, c, i);
                }
                match self.swap(value, Contents::Device { array, arrival })? {
                    Contents::Device { array, arrival } => {
                        match self.not_come(&arrival) {
                            Some(nth) => self.left.push(LeftArray { nth, array }),
                            None => placed.after.push(array),
                        }
                    },
                    Contents::Nothing | Contents::Host(_) => {},
                }
                assert(self@.values =~= now.insert(value, result_at(p.kinds, p.gave, c, i)));
            },
            ResultGoes::New => {
                let Some((of, bytes)) = self.result_type(request.program, at) else {
                    return Err(OwnerEnd::StateWrong("a result has no type"));
                };
                let contents = Contents::Device { array, arrival };
                let value = OwnedValue { chip, of, bytes, contents };
                match self.add(value) {
                    Ok(value) => {
                        placed.made.push(value);
                        proof {
                            lemma_placed_new(p, now, made, c, i, value);
                            assert(self@.values =~= now.insert(
                                value,
                                result_at(p.kinds, p.gave, c, i),
                            ));
                        }
                    },
                    Err(_) => return Err(OwnerEnd::StateWrong("a new value has no place")),
                }
            },
        }
        Ok(())
    }

    /// What result `at` of `program` is, and its bytes.
    fn result_type(&self, program: LoadedProgram, at: usize) -> (r: Option<(ArrayType, u64)>)
        requires
            self.wf(),
            0 <= program.place() < self@.programs.len(),
            at < self@.programs[program.place()].gives.len(),
        ensures
            r matches Some((of, bytes)) ==> of.kind()
                == self@.programs[program.place()].gives[at as int] && bytes == size_of(of.kind()),
    {
        let Ok(program) = self.program(program) else {
            return None;
        };
        if at >= program.signature.outputs.len() {
            return None;
        }
        let of = &program.signature.outputs[at];
        let bytes = of.bytes()?;
        Some((same_type(of), bytes))
    }
}

} // verus!
