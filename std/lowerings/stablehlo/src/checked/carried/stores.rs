//! **The two stores that a recurrent layer's step leaves** (`find_store`): which note says of a
//! result that it is one, by which call of the kernel, where it lies, and that the launch says it
//! writes there the unit of each live request. The memories come back from the call itself
//! ([`LoweringNote::Stepped`]). The kept inputs are what our own store makes of the call's first
//! result ([`LoweringNote::Put`]), perhaps in the shape that a unit has in the store.
//!
//! `check_states_rest` makes of it that all of such a result comes back that the event does not
//! name.
use super::super::asked::{Asked, No};
#[cfg(verus_keep_ghost)]
use super::super::asked::array_at;
use super::super::blocks::reshaped_from;
#[cfg(verus_keep_ghost)]
use super::super::bytes::{lemma_writes, result_rests};
use super::super::bytes::named::Lies;
use super::super::note::LoweringNote;
use super::super::note::ModuleValues;
#[cfg(verus_keep_ghost)]
use super::super::note::all_hold;
use super::super::origin::Steps;
use super::super::outputs::Left;
#[cfg(verus_keep_ghost)]
use super::super::outputs::is_left;
#[cfg(verus_keep_ghost)]
use super::super::pool::{lemma_result_on, step::is_taken};
use super::super::stepped::{seen_call, CallSeen};
#[cfg(verus_keep_ghost)]
use super::super::stepped::step_arrays;
#[cfg(verus_keep_ghost)]
use super::super::unit::kernels_keep;
use super::find::{find_states_of_all, StatesFound};
#[cfg(verus_keep_ghost)]
use super::port::{states_there, takes_tables};
#[cfg(verus_keep_ghost)]
use super::rest::*;
use super::view::StoreSeen;
use super::written::check_written;
#[cfg(verus_keep_ghost)]
use super::written::{is_store_of, tables_stand, writes_units};
use crate::builder::{count, same_element};
#[cfg(verus_keep_ghost)]
use crate::calls::PinnedCall;
#[cfg(verus_keep_ghost)]
use crate::emit::recurrent::sizes_said;
use crate::ir::{Element, Module, Val};
#[cfg(verus_keep_ghost)]
use crate::ir::Ty;
#[cfg(verus_keep_ghost)]
use crate::meaning::{border::*, num::width, ops::*, unit::*, wire::*, RunStart};
#[cfg(verus_keep_ghost)]
use crate::proofs::{
    attended::decoded_by, bytes::UnitBytes, module::*, recurrent_call::*, recurrent_left::*,
    recurrent_step::*, states::*, states_left::*, stored::*,
};
use coral_plan_schema::data::ViewWire;
use coral_plan_schema::program::ProgramPlaceWire;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
use vstd::prelude::*;
use vstd::slice::slice_subrange;

verus! {

// ---------------------------------------------------------------- What is found
/// A result that is one of the two stores.
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "read by proofs, too"))]
#[derive(Clone, Copy)]
pub(crate) struct StoreLeft {
    /// The note of the call.
    pub step: usize,
    /// The note of our own store of the kept inputs; none, and it is the memories.
    pub put: Option<usize>,
    /// The call.
    pub call: CallSeen,
    /// The argument that the store is.
    pub take: usize,
    /// The module's value for it.
    pub store: Val,
    /// The tables of the step.
    pub found: StatesFound,
    /// Where the store lies.
    pub seen: StoreSeen,
    /// The write view that has the units.
    pub view: usize,
}

/// `new` is the value `kept`, perhaps in another shape.
pub(crate) open spec fn comes_from(f: ModuleValues, new: Val, kept: Val) -> bool {
    &&& f.has(new) && f.has(kept)
    &&& (f.m)(new) == in_shape((f.m)(kept), f.ty(kept), f.ty(new))
}

impl StoreLeft {
    /// The store, for what is said of the unit's memory.
    pub(crate) open spec fn store(self, left: Left<'_>, g: int) -> StoreOfStates {
        StoreOfStates {
            at: StatesIn {
                store: array_at(left.buffer, left.first, left.array.element),
                t: Ty { element: left.array.element, shape: left.array.shape@ },
                table: self.found.to.at.array(),
                requests: self.call.requests,
            },
            chip: left.chip as int,
            result: g,
            store: (self.take as int, self.store.0 as int),
            to: (self.found.to.take as int, self.found.to.value.0 as int),
        }
    }

    /// The note of the call says these operands and sizes, and calls `kept` and `memories` its
    /// first two results.
    pub(crate) open spec fn is_step(self, note: LoweringNote, kept: Val, memories: Val) -> bool {
        note matches LoweringNote::Stepped { conv, delta, call, operands, kept: k, memories: m, .. }
            && {
            &&& k == kept && m == memories && operands == self.call.operands
            &&& self.call.sizes() == sizes_said(call, conv@, delta@)
        }
    }

    /// **The notes say that `value` is such a store.**
    #[verifier::opaque]
    pub(crate) open spec fn is_of_notes(
        self,
        notes: Seq<LoweringNote>,
        f: ModuleValues,
        value: Val,
    ) -> bool {
        &&& self.step < notes.len()
        &&& notes[self.step as int] matches LoweringNote::Stepped { kept, memories, .. } && {
            &&& self.is_step(notes[self.step as int], kept, memories)
            &&& match self.put {
                None => memories == value && self.store == self.call.operands.memories,
                Some(n) => {
                    &&& n < notes.len()
                    &&& notes[n as int] matches LoweringNote::Put {
                        requests,
                        store,
                        to,
                        new,
                        value: v,
                    } && {
                        &&& v == value && store == self.store && to == self.call.operands.to
                        &&& requests == self.call.requests && comes_from(f, new, kept)
                    }
                },
            }
        }
    }
}

// ---------------------------------------------------------------- The notes
/// The call of a note, with its first two results.
fn call_of(note: &LoweringNote) -> (r: Option<(CallSeen, Val, Val)>)
    ensures
        r matches Some((c, k, m)) ==> (*note matches LoweringNote::Stepped {
            conv,
            delta,
            call,
            operands,
            kept,
            memories,
            ..
        } && kept == k && memories == m && operands == c.operands && c.sizes() == sizes_said(
            call,
            conv@,
            delta@,
        )),
{
    let own = seen_call(note)?;
    match note {
        LoweringNote::Stepped { kept, memories, .. } => Some((own, *kept, *memories)),
        _ => None,
    }
}

/// Whether `new` is `kept`, perhaps in another shape.
fn is_from(steps: &Steps<'_>, new: Val, kept: Val) -> (r: bool)
    requires
        steps.right(),
    ensures
        r && steps.values().has(new) ==> comes_from(steps.values(), new, kept),
{
    if new.0 == kept.0 {
        return true;
    }
    let (Some(x), Some(to), Some(from)) = (
        reshaped_from(steps, new),
        steps.ty(new),
        steps.ty(kept),
    ) else {
        return false;
    };
    x.0 == kept.0 && !crate::builder::same_shape(from.shape.as_slice(), to.shape.as_slice())
}

/// What the notes say of a value that is one of the two stores: the note of the call, the call,
/// that of our own store, and the store before.
type SaidOfStore = (usize, CallSeen, Option<usize>, Val);

/// The spec of it.
#[verifier::opaque]
spec fn is_said(notes: Seq<LoweringNote>, f: ModuleValues, v: Val, s: SaidOfStore) -> bool {
    &&& s.0 < notes.len()
    &&& notes[s.0 as int] matches LoweringNote::Stepped {
        conv,
        delta,
        call,
        operands,
        kept,
        memories,
        ..
    } && {
        &&& operands == s.1.operands && s.1.sizes() == sizes_said(call, conv@, delta@)
        &&& match s.2 {
            None => memories == v && s.3 == operands.memories,
            Some(n) => {
                &&& n < notes.len()
                &&& notes[n as int] matches LoweringNote::Put { requests, store, to, new, value }
                    && {
                    &&& value == v && store == s.3 && to == operands.to && requests == s.1.requests
                    &&& comes_from(f, new, kept)
                }
            },
        }
    }
}

/// The call whose memories `v` is.
#[allow(clippy::ptr_arg, reason = "the plain data holds Vecs, and their views are what the statements read")]
fn memories_said(notes: &Vec<LoweringNote>, v: Val, f: Ghost<ModuleValues>) -> (r: Option<
    SaidOfStore,
>)
    ensures
        r matches Some(s) ==> is_said(notes@, f@, v, s),
{
    let mut n = 0;
    while n < notes.len()
        invariant
            n <= notes.len(),
        decreases notes.len() - n,
    {
        if let Some((call, _, memories)) = call_of(&notes[n]) {
            if memories.0 == v.0 {
                proof {
                    reveal(is_said);
                }
                return Some((n, call, None, call.operands.memories));
            }
        }
        n += 1;
    }
    None
}

/// The call whose kept inputs our own store `n` has.
#[allow(clippy::ptr_arg, reason = "the plain data holds Vecs, and their views are what the statements read")]
#[allow(non_shorthand_field_patterns, reason = "Verus writes the fields of a pattern out")]
fn kept_said(notes: &Vec<LoweringNote>, steps: &Steps<'_>, n: usize) -> (r: Option<SaidOfStore>)
    requires
        steps.right() && all_hold(notes@, steps.values()),
        n < notes@.len() && notes@[n as int] is Put,
    ensures
        r matches Some(s) ==> is_said(notes@, steps.values(), notes@[n as int]->Put_value, s),
{
    let LoweringNote::Put { requests, store, to, new, value: _ } = &notes[n] else {
        return None;
    };
    proof {
        assert(notes@[n as int].holds(steps.values())) by {
            reveal(all_hold);
        }
        reveal(LoweringNote::holds);
    }
    let mut k = 0;
    while k < notes.len()
        invariant
            k <= notes.len() && steps.right() && steps.values().has(*new),
            n < notes@.len(),
            notes@[n as int] matches LoweringNote::Put { requests: q, store: s, to: t, new: x, .. }
                && q == *requests && s == *store && t == *to && x == *new,
        decreases notes.len() - k,
    {
        if let Some((call, kept, _)) = call_of(&notes[k]) {
            if call.operands.to.0 == to.0 && call.requests == *requests && is_from(
                steps,
                *new,
                kept,
            ) {
                proof {
                    reveal(is_said);
                }
                return Some((k, call, Some(n), *store));
            }
        }
        k += 1;
    }
    None
}

/// What the notes say of `v`, if it is one of the two stores.
#[allow(clippy::ptr_arg, reason = "the plain data holds Vecs, and their views are what the statements read")]
fn said_of(notes: &Vec<LoweringNote>, steps: &Steps<'_>, v: Val) -> (r: Option<SaidOfStore>)
    requires
        steps.right() && all_hold(notes@, steps.values()),
    ensures
        r matches Some(s) ==> is_said(notes@, steps.values(), v, s),
{
    let mut n = 0;
    while n < notes.len()
        invariant
            n <= notes.len() && steps.right() && all_hold(notes@, steps.values()),
        decreases notes.len() - n,
    {
        if let LoweringNote::Put { value, .. } = &notes[n] {
            if value.0 == v.0 {
                return kept_said(notes, steps, n);
            }
        }
        n += 1;
    }
    memories_said(notes, v, Ghost(steps.values()))
}

// ---------------------------------------------------------------- The store is there
/// The four tables of the call are there, as the contract speaks of them, and that of the units
/// that the states go to is one i32 a request.
#[verifier::opaque]
pub(crate) open spec fn tables_seen(
    (p, k): (Program, KernelContract),
    f: ModuleValues,
    (call, found): (CallSeen, StatesFound),
    chip: int,
) -> bool {
    let x = found.tables(f, chip);
    &&& is_taken(p, launch_of(k), f, found.to, chip) && found.to.value == call.operands.to
    &&& found.to.at.element is I32 && found.t.requests == call.requests
    &&& states_there(p, k, x) && takes_tables(x, call.sizes(), step_arrays(f, call.operands))
}

/// What the running code has looked at, of a result `g`: it is a store by the notes, comes back
/// over its argument on its own chip, and its table is one i32 a request.
#[verifier::opaque]
pub(crate) open spec fn is_seen(
    module: Module,
    steps: &Steps<'_>,
    k: KernelContract,
    left: Left<'_>,
    notes: Seq<LoweringNote>,
    x: StoreLeft,
) -> bool {
    let (p, f) = (module.program(), steps.values());
    let own = Ty { element: left.array.element, shape: left.array.shape@ };
    &&& x.is_of_notes(notes, f, left.value)
    &&& left.array.place is OnChip || left.array.place is Whole && module.chips == 1
    &&& left.over == Some(x.take) && x.take < p.takes.len()
    &&& is_argument(
        p,
        (x.take as int, x.store.0 as int),
        p.takes[x.take as int].array.ty,
        left.chip as int,
    )
    &&& (f.m)(x.store) == input(x.store.0 as int, p.takes[x.take as int].array.ty)
    &&& tables_seen((p, k), f, (x.call, x.found), left.chip as int)
    &&& (own.element is U16 || own.element is U32) && own.shape.len() > 0
    &&& x.seen.at == (Lies { buffer: left.buffer, first: left.first, element: left.array.element })
    &&& width(x.seen.format) == width(own.element) && x.seen.numbers == volume(own.shape.skip(1))
}

/// **So the program has the store there, with its table, as the bytes ask.**
pub(crate) proof fn lemma_store_there(
    module: Module,
    steps: &Steps<'_>,
    k: KernelContract,
    (left, g): (Left<'_>, int),
    notes: Seq<LoweringNote>,
    x: StoreLeft,
)
    requires
        steps.right() && steps.it() == module && all_hold(notes, steps.values()),
        is_left(module, steps.kept_types(), launch_of(k), g, left),
        is_seen(module, steps, k, left, notes, x),
    ensures
        states_lie(module.program(), x.store(left, g)),
        states_point(module.program(), k, x.store(left, g)),
        is_store_of(x.store(left, g).at, x.found.t, x.seen) && tables_stand(k, x.found.t),
        x.store(left, g).before() == (steps.values().m)(x.store),
        x.store(left, g).goals() == (steps.values().m)(x.call.operands.to),
        steps.values().ty(left.value) == x.store(left, g).at.t,
        forall|v: int| #[trigger]
            x.store(left, g).is_output(module.program(), v) ==> module.program().outputs[v] == (
            steps.values().m)(left.value),
{
    let (p, f, s) = (module.program(), steps.values(), x.store(left, g));
    reveal(is_seen);
    reveal(tables_seen);
    reveal(is_taken);
    reveal(is_left);
    steps.lemma_right();
    lemma_right_gives_back(module);
    assert(goes_back(module.takes@, module.gives@, g));
    assert(p.gives[g] == given_of(module.gives@[g]));
    assert(p.takes[x.take as int] == taken_of(module.takes@[x.take as int]));
    assert(p.takes[x.take as int].array.ty == s.at.t);
    lemma_result_on(module, steps.kept_types(), launch_of(k), g, left);
    assert(lies_on(p.gives[g].array, s.chip));
    let one = f.ty(x.found.to.value);
    assert(one.shape == seq![x.call.requests] && tables_stand(k, x.found.t) && x.found.to.at.array()
        == x.found.t.to.array()) by {
        reveal(states_there);
        reveal(tables_stand);
    }
    assert(one == a_word_each(x.call.requests));
    assert(s.at.typed()) by {
        reveal(StatesIn::typed);
    }
    assert forall|v: int| #[trigger] s.is_output(p, v) implies p.outputs[v] == (f.m)(
        left.value,
    ) by {
        assert(module.outputs@[v] == left.value);
        assert(p.outputs[v] == module.m(module.outputs@[v]));
    }
    reveal(states_lie);
    reveal(states_point);
}

/// The results of a note's call.
pub(crate) open spec fn results_of(f: ModuleValues, note: LoweringNote) -> StepResults {
    StepResults {
        kept: (f.m)(note->Stepped_kept),
        memories: (f.m)(note->Stepped_memories),
        read: (f.m)(note->Stepped_read),
    }
}

/// What a note of such a call says.
proof fn lemma_stepped_holds(note: LoweringNote, f: ModuleValues, z: StepKernelSizes)
    requires
        note.holds(f),
        note matches LoweringNote::Stepped { conv, delta, call, .. } && z == sizes_said(
            call,
            conv@,
            delta@,
        ),
    ensures
        steps_by(
            note->Stepped_call,
            z,
            step_arrays(f, note->Stepped_operands),
            results_of(f, note),
        ),
        f.ty(note->Stepped_kept) == step_result(z, 0),
        f.ty(note->Stepped_memories) == step_result(z, 1),
{
    reveal(LoweringNote::holds);
}

/// What a note of our own store says.
proof fn lemma_put_holds(note: LoweringNote, f: ModuleValues)
    requires
        note.holds(f) && note is Put,
    ensures
        ({
            let t = f.ty(note->Put_value);
            let arrays = StateArrays {
                store: (f.m)(note->Put_store),
                to: (f.m)(note->Put_to),
                new: (f.m)(note->Put_new),
            };
            &&& f.ty(note->Put_new) == states_for(t, note->Put_requests)
            &&& puts_states(t, note->Put_requests, arrays, (f.m)(note->Put_value))
        }),
{
    reveal(LoweringNote::holds);
}

/// What the note of the call says.
pub(crate) proof fn lemma_step_noted(
    notes: Seq<LoweringNote>,
    f: ModuleValues,
    x: StoreLeft,
    value: Val,
)
    requires
        all_hold(notes, f) && x.is_of_notes(notes, f, value),
    ensures
        x.step < notes.len() && notes[x.step as int] is Stepped,
        ({
            let (note, z) = (notes[x.step as int], x.call.sizes());
            &&& steps_by(
                note->Stepped_call,
                z,
                step_arrays(f, x.call.operands),
                results_of(f, note),
            )
            &&& f.ty(note->Stepped_kept) == step_result(z, 0)
            &&& f.ty(note->Stepped_memories) == step_result(z, 1)
            &&& x.put is None ==> note->Stepped_memories == value
        }),
{
    reveal(StoreLeft::is_of_notes);
    let note = notes[x.step as int];
    assert(note.holds(f)) by {
        reveal(all_hold);
    }
    lemma_stepped_holds(note, f, x.call.sizes());
}

/// What the note of our own store says.
pub(crate) proof fn lemma_put_noted(
    notes: Seq<LoweringNote>,
    f: ModuleValues,
    x: StoreLeft,
    value: Val,
)
    requires
        all_hold(notes, f) && x.is_of_notes(notes, f, value) && x.put is Some,
    ensures
        x.put->0 < notes.len(),
        ({
            let (new, t) = (notes[x.put->0 as int]->Put_new, f.ty(value));
            let arrays = StateArrays {
                store: (f.m)(x.store),
                to: (f.m)(x.call.operands.to),
                new: (f.m)(new),
            };
            &&& f.ty(new) == states_for(t, x.call.requests) && comes_from(
                f,
                new,
                notes[x.step as int]->Stepped_kept,
            )
            &&& puts_states(t, x.call.requests, arrays, (f.m)(value))
        }),
{
    reveal(StoreLeft::is_of_notes);
    let note = notes[x.put->0 as int];
    assert(note.holds(f)) by {
        reveal(all_hold);
    }
    lemma_put_holds(note, f);
}

/// The memories have the type of the store that the kernel is given.
proof fn lemma_memories_type(call: PinnedCall, z: StepKernelSizes, a: StepArrays, out: StepResults)
    requires
        steps_by(call, z, a, out),
    ensures
        call.inputs@[4].spec() == step_result(z, 1),
{
    assert(is_recurrent(call, z)) by {
        reveal(steps_by);
    }
    lemma_step_shapes(call, z);
    assert(call.inputs@[4].spec().shape =~= step_result(z, 1).shape);
}

/// **Then all of it comes back that the event does not name**, of the kept inputs: whatever is put
/// there.
proof fn lemma_kept_rests(
    module: Module,
    steps: &Steps<'_>,
    k: KernelContract,
    (left, g): (Left<'_>, int),
    notes: Seq<LoweringNote>,
    x: StoreLeft,
    u: UnitBytes,
)
    requires
        steps.right() && steps.it() == module && all_hold(notes, steps.values()),
        is_left(module, steps.kept_types(), launch_of(k), g, left),
        is_seen(module, steps, k, left, notes, x) && x.put is Some,
        u.p == module.program() && u.k == k,
        store_found(u.p, u.k, x.store(left, g), (x.found.t, x.seen, x.view as int)),
    ensures
        result_rests(u, g),
{
    let (f, s) = (steps.values(), x.store(left, g));
    let new = (f.m)(notes[x.put->0 as int]->Put_new);
    assert(outputs_put(u.p, s, new)) by {
        lemma_store_there(module, steps, k, (left, g), notes, x);
        assert(x.is_of_notes(notes, f, left.value)) by {
            reveal(is_seen);
        }
        lemma_put_noted(notes, f, x, left.value);
        reveal(outputs_put);
    }
    lemma_put_rests(u, s, (x.found.t, x.seen, x.view as int), new);
}

/// And of the memories: for each reading in which the kernel of the note keeps to its statement.
proof fn lemma_kernel_rests(
    module: Module,
    steps: &Steps<'_>,
    k: KernelContract,
    (left, g): (Left<'_>, int),
    notes: Seq<LoweringNote>,
    x: StoreLeft,
    u: UnitBytes,
)
    requires
        steps.right() && steps.it() == module && all_hold(notes, steps.values()),
        is_left(module, steps.kept_types(), launch_of(k), g, left),
        is_seen(module, steps, k, left, notes, x) && x.put is None,
        u.p == module.program() && u.k == k && kernels_keep(notes, u.rd),
        store_found(u.p, u.k, x.store(left, g), (x.found.t, x.seen, x.view as int)),
        launches_say_tables(
            (u.p, u.rd, u.k),
            x.call.sizes(),
            step_arrays(steps.values(), x.call.operands),
            left.chip as int,
        ),
    ensures
        result_rests(u, g),
{
    let (f, s) = (steps.values(), x.store(left, g));
    let (z, a) = (x.call.sizes(), step_arrays(f, x.call.operands));
    lemma_store_there(module, steps, k, (left, g), notes, x);
    assert(x.is_of_notes(notes, f, left.value) && s.chip < u.p.chips) by {
        reveal(is_seen);
        reveal(is_argument);
    }
    assert(x.store == x.call.operands.memories) by {
        reveal(StoreLeft::is_of_notes);
    }
    lemma_step_noted(notes, f, x, left.value);
    let note = notes[x.step as int];
    let call = note->Stepped_call;
    lemma_memories_type(call, z, a, results_of(f, note));
    assert(note.asks(u.rd)) by {
        reveal(kernels_keep);
    }
    lemma_memories_rest(u, s, (x.found.t, x.seen, x.view as int), call, z, a, results_of(f, note));
}

/// **Then all of it comes back that the event does not name**, for each reading in which the kernel
/// of the note keeps to its statement.
proof fn lemma_store_rests(
    module: Module,
    steps: &Steps<'_>,
    k: KernelContract,
    (left, g): (Left<'_>, int),
    notes: Seq<LoweringNote>,
    x: StoreLeft,
    u: UnitBytes,
)
    requires
        steps.right() && steps.it() == module && all_hold(notes, steps.values()),
        is_left(module, steps.kept_types(), launch_of(k), g, left),
        is_seen(module, steps, k, left, notes, x),
        u.p == module.program() && u.k == k && kernels_keep(notes, u.rd),
        x.view < k.events[0].writes.len() && writes_units(
            k.events[0].writes[x.view as int],
            x.found.t,
            x.seen,
        ),
        x.seen.unit() <= i64::MAX,
        launches_say_tables(
            (u.p, u.rd, u.k),
            x.call.sizes(),
            step_arrays(steps.values(), x.call.operands),
            left.chip as int,
        ),
    ensures
        result_rests(u, g),
{
    let s = x.store(left, g);
    assert(store_found(u.p, u.k, s, (x.found.t, x.seen, x.view as int))) by {
        lemma_store_there(module, steps, k, (left, g), notes, x);
        reveal(store_found);
    }
    if x.put is Some {
        lemma_kept_rests(module, steps, k, (left, g), notes, x, u);
    } else {
        lemma_kernel_rests(module, steps, k, (left, g), notes, x, u);
    }
}

// ---------------------------------------------------------------- The check
/// Whether a note calls the value a store of states. Nothing rests on the answer: each kind of
/// result has its own check.
#[allow(clippy::ptr_arg, reason = "the plain data holds Vecs, and their views are what the statements read")]
pub(crate) fn is_state_store(notes: &Vec<LoweringNote>, v: Val) -> bool {
    let mut n = 0;
    while n < notes.len()
        invariant
            n <= notes.len(),
        decreases notes.len() - n,
    {
        let is = match &notes[n] {
            LoweringNote::Put { value, .. } => value.0 == v.0,
            LoweringNote::Stepped { memories, .. } => memories.0 == v.0,
            _ => false,
        };
        if is {
            return true;
        }
        n += 1;
    }
    false
}

/// The format whose bits a store of states has, by the size of its integers.
fn format_of_bits(e: Element) -> (r: Option<Element>)
    ensures
        r matches Some(f) ==> width(f) == width(e) && (e is U16 && f is Bf16 || e is U32
            && f is F32),
{
    match e {
        Element::U16 => Some(Element::Bf16),
        Element::U32 => Some(Element::F32),
        _ => None,
    }
}

/// The write view that has the units of the store.
#[allow(clippy::ptr_arg, reason = "the plain data holds Vecs, and their views are what the statements read")]
fn written_by(writes: &Vec<ViewWire>, found: &StatesFound, seen: &StoreSeen) -> (r: Option<usize>)
    ensures
        r matches Some(n) ==> n < writes@.len() && writes_units(
            read_view(writes@[n as int]),
            found.t,
            *seen,
        ) && seen.unit() <= i64::MAX,
{
    let mut n = 0;
    while n < writes.len()
        invariant
            n <= writes.len(),
        decreases writes.len() - n,
    {
        if check_written(&writes[n], &found.t, seen) {
            return Some(n);
        }
        n += 1;
    }
    None
}

/// The argument that the result goes over: the store before, whole on the result's own chip.
fn argument_over(module: &Module, steps: &Steps<'_>, left: &Left<'_>, store: Val) -> (r: Result<
    usize,
    No,
>)
    requires
        steps.right() && steps.it() == *module,
    ensures
        r matches Ok(take) ==> {
            let p = module.program();
            &&& left.array.place is OnChip || left.array.place is Whole && module.chips == 1
            &&& left.over == Some(take) && take < p.takes.len()
            &&& is_argument(
                p,
                (take as int, store.0 as int),
                p.takes[take as int].array.ty,
                left.chip as int,
            )
            &&& (steps.values().m)(store) == input(store.0 as int, p.takes[take as int].array.ty)
        },
{
    let alone = match &left.array.place {
        ProgramPlaceWire::OnChip(_) => true,
        ProgramPlaceWire::Whole => module.chips == 1,
        ProgramPlaceWire::Cut { .. } => false,
    };
    if !alone {
        return Err("a store of states that several chips have");
    }
    let Some(take) = steps.argument(store, left.chip) else {
        return Err("a store of states that is no argument of the program");
    };
    let same = match left.over {
        Some(t) => t == take,
        None => false,
    };
    if !same || take >= module.takes.len() {
        return Err("a store of states that does not come back where it was");
    }
    Ok(take)
}

/// Where the result lies, as a store of units: its format and the numbers of a unit.
fn units_of(left: &Left<'_>) -> (r: Result<StoreSeen, No>)
    ensures
        r matches Ok(seen) ==> {
            let own = Ty { element: left.array.element, shape: left.array.shape@ };
            &&& (own.element is U16 || own.element is U32) && own.shape.len() > 0
            &&& seen.at == (Lies {
                buffer: left.buffer,
                first: left.first,
                element: left.array.element,
            })
            &&& width(seen.format) == width(own.element) && seen.numbers == volume(
                own.shape.skip(1),
            )
        },
{
    let array = left.array;
    if array.shape.is_empty() {
        return Err("a store of states without units");
    }
    let Some(format) = format_of_bits(array.element) else {
        return Err("a store of states of no float's bits");
    };
    let unit = slice_subrange(array.shape.as_slice(), 1, array.shape.len());
    let Some(numbers) = count(unit) else {
        return Err("a store of states of more than 64 bits");
    };
    assert(unit@ =~= array.shape@.skip(1));
    let at = Lies { buffer: left.buffer, first: left.first, element: array.element };
    Ok(StoreSeen { at, format, numbers })
}

/// What was said by the notes, for what is found.
proof fn lemma_said_is(
    notes: Seq<LoweringNote>,
    f: ModuleValues,
    v: Val,
    (step, call, put, store): SaidOfStore,
    x: StoreLeft,
)
    requires
        is_said(notes, f, v, (step, call, put, store)),
        x.step == step && x.call == call && x.put == put && x.store == store,
    ensures
        x.is_of_notes(notes, f, v),
{
    reveal(is_said);
    reveal(StoreLeft::is_of_notes);
}

/// The tables of the call, and the view by which the launch says that it writes the units.
#[allow(clippy::ptr_arg, reason = "the plain data holds Vecs, and their views are what the statements read")]
fn tables_of(
    asked: Asked<'_>,
    (module, steps): (&Module, &Steps<'_>),
    writes: &Vec<ViewWire>,
    call: &CallSeen,
    (seen, chip): (&StoreSeen, u64),
) -> (r: Result<(StatesFound, usize), No>)
    requires
        steps.right() && steps.it() == *module,
        asked.right() && *writes == asked.contract.events@[0].writes,
    ensures
        r matches Ok((found, view)) ==> {
            let (p, k, f) = (module.program(), read_contract(*asked.contract), steps.values());
            &&& tables_seen((p, k), f, (*call, found), chip as int)
            &&& view < k.events[0].writes.len() && writes_units(
                k.events[0].writes[view as int],
                found.t,
                *seen,
            )
            &&& seen.unit() <= i64::MAX
            &&& forall|rd: ByteReading| #[trigger]
                launches_say_tables(
                    (p, rd, k),
                    call.sizes(),
                    step_arrays(f, call.operands),
                    chip as int,
                )
        },
{
    let found = find_states_of_all(asked, (module, steps), call, chip)?;
    if !same_element(found.to.at.element, Element::I32) {
        return Err("a table of units that is not i32");
    }
    let Some(view) = written_by(writes, &found, seen) else {
        return Err("a launch that does not say that it writes the units of its requests");
    };
    proof {
        lemma_writes(*asked.contract);
        let k = read_contract(*asked.contract);
        assert(k.events[0].writes[view as int] == read_view(writes@[view as int]));
        reveal(tables_seen);
    }
    Ok((found, view))
}

/// **The store of states that result `left` is.**
#[allow(clippy::ptr_arg, reason = "the plain data holds Vecs, and their views are what the statements read")]
pub(crate) fn find_store(
    asked: Asked<'_>,
    (module, steps, notes): (&Module, &Steps<'_>, &Vec<LoweringNote>),
    writes: &Vec<ViewWire>,
    left: &Left<'_>,
) -> (r: Result<StoreLeft, No>)
    requires
        steps.right() && steps.it() == *module && all_hold(notes@, steps.values()),
        asked.right() && *writes == asked.contract.events@[0].writes,
    ensures
        r matches Ok(x) ==> {
            let (p, k, f) = (module.program(), read_contract(*asked.contract), steps.values());
            &&& is_seen(*module, steps, k, *left, notes@, x)
            &&& x.view < k.events[0].writes.len() && writes_units(
                k.events[0].writes[x.view as int],
                x.found.t,
                x.seen,
            )
            &&& x.seen.unit() <= i64::MAX
            &&& forall|rd: ByteReading| #[trigger]
                launches_say_tables(
                    (p, rd, k),
                    x.call.sizes(),
                    step_arrays(f, x.call.operands),
                    left.chip as int,
                )
        },
{
    let Some((step, call, put, store)) = said_of(notes, steps, left.value) else {
        return Err("a result that no note calls a store of states");
    };
    let take = argument_over(module, steps, left, store)?;
    let seen = units_of(left)?;
    let of = (module, steps);
    let (found, view) = tables_of(asked, of, writes, &call, (&seen, left.chip))?;
    let x = StoreLeft { step, put, call, take, store, found, seen, view };
    proof {
        lemma_said_is(notes@, steps.values(), left.value, (step, call, put, store), x);
        reveal(is_seen);
    }
    Ok(x)
}

/// **Whether everything of a store of states comes back that the event does not name.**
#[allow(clippy::ptr_arg, reason = "the plain data holds Vecs, and their views are what the statements read")]
pub(crate) fn check_states_rest(
    asked: Asked<'_>,
    of: (&Module, &Steps<'_>, &Vec<LoweringNote>),
    writes: &Vec<ViewWire>,
    left: &Left<'_>,
) -> (r: Result<(), No>)
    requires
        of.1.right() && of.1.it() == *of.0 && all_hold(of.2@, of.1.values()),
        asked.right() && *writes == asked.contract.events@[0].writes,
    ensures
        r is Ok ==> forall|u: UnitBytes, g: int|
            u.p == of.0.program() && u.k == read_contract(*asked.contract) && kernels_keep(
                of.2@,
                u.rd,
            ) && #[trigger] is_left(*of.0, of.1.kept_types(), launch_of(u.k), g, *left)
                ==> #[trigger] result_rests(u, g),
{
    let x = find_store(asked, of, writes, left)?;
    proof {
        let k = read_contract(*asked.contract);
        assert forall|u: UnitBytes, g: int|
            u.p == of.0.program() && u.k == k && kernels_keep(of.2@, u.rd) && #[trigger] is_left(
                *of.0,
                of.1.kept_types(),
                launch_of(u.k),
                g,
                *left,
            ) implies #[trigger] result_rests(u, g) by {
            assert(launches_say_tables(
                (u.p, u.rd, u.k),
                x.call.sizes(),
                step_arrays(of.1.values(), x.call.operands),
                left.chip as int,
            ));
            lemma_store_rests(*of.0, of.1, k, (*left, g), of.2@, x, u);
        }
    }
    Ok(())
}

} // verus!
