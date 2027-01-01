//! **Every launch that the backend makes is one that the emitter's statement speaks of**
//! (`theorem_launched`): what `meets_unit` asks of a launch (`launched`) follows from what the
//! backend proves of each of its calls (`lies_right`), where the event's own facts hold. So the two
//! statements cannot part: if one of them changes, this proof is red.
use coral_backend_compiled_model::calls::{LaunchAt, LaunchNote, RanLists};
use coral_backend_compiled_model::laid::Laid;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_driver::arrays::format_of;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::calls::*;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::declared::receives;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::laid::*;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::{program::program_ok, story::*};
#[cfg(verus_keep_ghost)]
use coral_lowering_stablehlo::ir::Ty;
#[cfg(verus_keep_ghost)]
use coral_lowering_stablehlo::meaning::{border::*, num::*, ops::volume, unit::*};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
use coral_spec::execution::memory::Args;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::*;
use vstd::prelude::*;

verus! {

/// A port has the bytes of an array of type `ty`.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn as_long(port: ProgramPort, ty: Ty) -> bool {
    port.len == volume(ty.shape) * width(ty.element)
}

/// **The two speak of the same memory**: each argument and each result has the same pointer and the
/// same length, and a result comes back in place of the same argument. A launch needs no more of
/// the two to be one (`theorem_launched`).
#[verifier::opaque]
pub open spec fn one_memory(d: ProgramData, p: Program) -> bool {
    &&& d.takes.len() == p.takes.len() && d.gives.len() == p.gives.len() && d.in_place.len()
        == p.gives.len()
    &&& forall|t: int|
        0 <= t < p.takes.len() ==> as_long(#[trigger] d.takes[t], p.takes[t].array.ty)
            && d.takes[t].slot == p.takes[t].slot
    &&& forall|g: int|
        0 <= g < p.gives.len() ==> as_long(#[trigger] d.gives[g], p.gives[g].array.ty) && (
        match p.gives[g].into {
            ResultPlace::InPlace(t) => 0 <= t < p.takes.len() && d.in_place[g] == Some(t),
            ResultPlace::Fresh(slot) => d.in_place[g] is None && d.gives[g].slot == slot,
        })
}

/// What an array of type `ty` is, in the backend's words: its format and its lengths.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn kind_in(ty: Ty) -> ArrayKind {
    ArrayKind {
        element: format_of(ty.element).0,
        width: format_of(ty.element).1,
        dims: ty.shape.map_values(|n: u64| n as nat),
    }
}

/// The port is this array: of the same format and shape, and on the same chips of the mesh.
#[verifier::opaque]
pub open spec fn is_array(port: ProgramPort, a: Array, chips: int) -> bool {
    &&& port.kind == kind_in(a.ty)
    &&& forall|c: int| 0 <= c < chips ==> (#[trigger] port.chips.contains(c) <==> lies_on(a, c))
}

/// Each argument and each result is the same array on both sides.
#[verifier::opaque]
pub open spec fn same_arrays(d: ProgramData, p: Program) -> bool {
    &&& d.takes.len() == p.takes.len() && d.gives.len() == p.gives.len()
    &&& forall|t: int|
        0 <= t < p.takes.len() ==> is_array(#[trigger] d.takes[t], p.takes[t].array, d.chips)
    &&& forall|g: int|
        0 <= g < p.gives.len() ==> is_array(#[trigger] d.gives[g], p.gives[g].array, d.chips)
}

/// **The program that the backend runs, `d`, is the one whose meaning is `p`**: it lies in the same
/// memory, runs on as many chips, and takes and gives the same arrays on the same chips.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn one_program(d: ProgramData, p: Program) -> bool {
    one_memory(d, p) && d.chips == p.chips && same_arrays(d, p)
}

/// Where a launch received a pointer, the statement has it too.
proof fn lemma_pointed(e: AtomicEvent, args: Args, on: LaunchAt, slot: int, a: Addr)
    requires
        receives(e, args, on),
        0 <= slot < on.sent.words.len(),
        on.sent.words[slot] == SlotWord::Ptr(Some(a)),
    ensures
        pointed(e.launches[0], args, on.m, slot) == Some(a),
{
    reveal(pointed);
    reveal(received);
    let c = e.launches[0];
    let got = received(c, args, on.m);
    assert(got.len() == c.slots.len() && on.sent.words[slot] == got[slot]);
    assert(c.slots[slot] is Ptr);
    assert(eval_affine(on.m, args, Seq::empty(), c.slots[slot]->offset) is Some);
}

/// **A launch that the backend made**: with which arguments, where, what the backend noted of it
/// and what each chip took and gave.
pub ghost struct MadeLaunch {
    /// The arguments.
    pub args: Args,
    /// The device, its memory before, and what the launch received.
    pub on: LaunchAt,
    /// What it took and gave, as values over the ranges that it points to.
    pub note: LaunchNote,
    /// The same, chip by chip.
    pub ran: RanLists,
    /// The arrays that were laid before it.
    pub laid: Seq<Laid>,
}

/// Argument `t` begins where its value lies, over just its bytes.
pub(crate) proof fn lemma_taken(
    d: ProgramData,
    p: Program,
    k: KernelContract,
    made: MadeLaunch,
    t: int,
)
    requires
        one_memory(d, p),
        receives(k.events[0], made.args, made.on),
        lies_right(d, made.on, made.note, made.ran),
        0 <= t < p.takes.len(),
    ensures
        taken_at(p, launch_of(k), made.args, made.on.m, t) == Some(made.note.takes[t].at.addr()),
        array_bytes(made.note.takes[t].at.addr(), p.takes[t].array.ty)
            == made.note.takes[t].at.addrs(),
{
    let (args, on, l) = (made.args, made.on, made.note);
    reveal(one_memory);
    reveal(lies_right);
    assert(as_long(d.takes[t], p.takes[t].array.ty));
    assert(at_pointer(on.sent, on.dev, d.takes[t], l.takes[t]));
    lemma_pointed(k.events[0], args, on, p.takes[t].slot, l.takes[t].at.addr());
}

/// Result `g` begins where its value is laid, over just its bytes.
pub(crate) proof fn lemma_given(
    d: ProgramData,
    p: Program,
    k: KernelContract,
    made: MadeLaunch,
    g: int,
)
    requires
        one_memory(d, p),
        receives(k.events[0], made.args, made.on),
        lies_right(d, made.on, made.note, made.ran),
        0 <= g < p.gives.len(),
    ensures
        given_at(p, launch_of(k), made.args, made.on.m, g) == Some(made.note.gives[g].at.addr()),
        array_bytes(made.note.gives[g].at.addr(), p.gives[g].array.ty)
            == made.note.gives[g].at.addrs(),
{
    let (args, on, l) = (made.args, made.on, made.note);
    reveal(one_memory);
    reveal(lies_right);
    assert(as_long(d.gives[g], p.gives[g].array.ty));
    assert(at_pointer(on.sent, on.dev, d.gives[g], l.gives[g]));
    match p.gives[g].into {
        ResultPlace::InPlace(t) => {
            assert(d.in_place[g] == Some(t));
            lemma_taken(d, p, k, made, t);
        },
        ResultPlace::Fresh(slot) => {
            lemma_pointed(k.events[0], args, on, slot, l.gives[g].at.addr());
        },
    }
}

/// **What the statement asks of a launch, the backend gives**, of each launch that it makes: every
/// array has its place, a result lies over nothing but the argument that it comes back in, and each
/// byte of an argument has a value. That the event's facts about whole numbers hold at the launch
/// is not the backend's to give: what is believed of a program begins with them (`program_ok`), and
/// the core shows them of every call of a run.
pub proof fn theorem_launched(d: ProgramData, p: Program, k: KernelContract, made: MadeLaunch)
    requires
        one_memory(d, p),
        one_launch(k),
        receives(k.events[0], made.args, made.on),
        lies_right(d, made.on, made.note, made.ran),
        ints_hold(k.events[0].int_pre, made.on.m, made.args),
    ensures
        launched(p, k, made.args, made.on.m),
{
    let (args, on, l) = (made.args, made.on, made.note);
    let c = launch_of(k);
    assert forall|t: int| 0 <= t < p.takes.len() implies {
        let at = #[trigger] taken_at(p, c, args, on.m, t);
        at == Some(l.takes[t].at.addr()) && array_bytes(at->0, p.takes[t].array.ty)
            == l.takes[t].at.addrs()
    } by {
        lemma_taken(d, p, k, made, t);
    }
    assert forall|g: int| 0 <= g < p.gives.len() implies {
        let at = #[trigger] given_at(p, c, args, on.m, g);
        at == Some(l.gives[g].at.addr()) && array_bytes(at->0, p.gives[g].array.ty)
            == l.gives[g].at.addrs()
    } by {
        lemma_given(d, p, k, made, g);
    }
    assert(placed(p, k, args, on.m)) by {
        reveal(placed);
        reveal(one_memory);
        reveal(lies_right);
        assert forall|g: int, t: int|
            0 <= g < p.gives.len() && 0 <= t < p.takes.len() && p.gives[g].into
                != ResultPlace::InPlace(t) implies l.gives[g].at.addrs().disjoint(
            l.takes[t].at.addrs(),
        ) by {
            assert(as_long(d.gives[g], p.gives[g].array.ty));
            assert(d.in_place[g] != Some(t));
            assert(apart(l.gives[g], l.takes[t]));
        }
        assert forall|g: int, h: int|
            0 <= g < h < p.gives.len() implies l.gives[g].at.addrs().disjoint(
            l.gives[h].at.addrs(),
        ) by {
            assert(apart(l.gives[g], l.gives[h]));
        }
    }
    assert(filled(p, k, args, on.m)) by {
        reveal(filled);
        reveal(one_memory);
        reveal(lies_right);
        reveal(mem_has);
        assert forall|t: int, x: Addr|
            0 <= t < p.takes.len() && array_bytes(
                (#[trigger] taken_at(p, c, args, on.m, t))->0,
                p.takes[t].array.ty,
            ).contains(x) implies #[trigger] on.m.bytes.contains_key(x) by {
            assert(d.takes[t].slot == p.takes[t].slot);
            assert(mem_has(on.m, l.takes[t]));
            assert(covers(l.takes[t], x));
        }
    }
}

/// **Where a program's rightness is asked, the launch is one of the statement's**: of a launch that
/// the backend made over the arrays that were laid, `program_ok` asks something only under the
/// event's facts, and under them it is `launched`. So whoever shows `program_ok` from `meets_unit`
/// has the premise of [`theorem_launched`], and of a launch without them nothing is left to show.
pub proof fn theorem_asked_where_launched(
    d: ProgramData,
    p: Program,
    k: KernelContract,
    made: MadeLaunch,
)
    requires
        one_memory(d, p),
        one_launch(k),
        receives(k.events[0], made.args, made.on),
        lies_right(d, made.on, made.note, made.ran),
        made.on.m == mem_of(made.laid),
    ensures
        ({
            let run = run_of_launch(d, made.laid, made.note);
            &&& ints_hold(k.events[0].int_pre, mem_of(run.before), made.args) ==> launched(
                p,
                k,
                made.args,
                made.on.m,
            )
            &&& launched(p, k, made.args, made.on.m) || program_ok(k.events[0], made.args, run)
        }),
{
    assert(d.in_place.len() == d.gives.len()) by {
        reveal(one_memory);
    }
    lemma_launch_hands_over(d, made.laid, made.on, made.note, made.ran);
    if ints_hold(k.events[0].int_pre, made.on.m, made.args) {
        theorem_launched(d, p, k, made);
    } else {
        reveal(program_ok);
    }
}

} // verus!
