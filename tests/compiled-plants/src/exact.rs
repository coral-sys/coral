//! **A copy through 16-bit floats is told apart from one through whole numbers of the same width**
//! (`exact::hands_on_whole` of the model). One program copies 2 bytes of one buffer into another.
//! Of its twin, whose data call the same bytes floats, nothing is believed, and the check of the
//! data refuses it.
#[cfg(verus_keep_ghost)]
use crate::bytes::*;
#[cfg(verus_keep_ghost)]
use crate::example::plan::pointer;
#[cfg(verus_keep_ghost)]
use crate::small::*;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::calls::*;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::exact::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::View;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
use vstd::prelude::*;

verus! {

/// A view of one element of 2 bytes in buffer `b`: one item, one member, one element.
pub(crate) open spec fn one_number(b: nat) -> View {
    View {
        rank: 3,
        bounds: seq![linear(1), linear(1), linear(1)],
        cells: piece_cells(b, 0, 2),
        write_units: piece_cells(b, 0, 2),
        ..at_origin(Seq::empty(), Seq::empty())
    }
}

/// The contract of a copy of it from buffer 0 to buffer 1, by one launch that points to both.
pub(crate) open spec fn copies_one() -> KernelContract {
    let e = AtomicEvent {
        launches: seq![Launch { slots: seq![pointer(0), pointer(1)], ..launch(1, 0) }],
        preds: Seq::empty(),
        reads: seq![one_number(0)],
        writes: seq![one_number(1)],
        int_pre: Seq::empty(),
        int_post: Seq::empty(),
    };
    KernelContract {
        items: constant(1),
        inputs: seq![port(one_number(0), constant(1))],
        outputs: seq![
            Output {
                view: one_number(1),
                source: Operand::Input(0),
                live: Seq::empty(),
                pin: no_pin(),
            },
        ],
        ..contract(e)
    }
}

/// The program, whose data call the elements of what it takes `takes` and of what it gives `gives`.
pub(crate) open spec fn copier(takes: nat, gives: nat) -> ProgramData {
    let of = |slot: int, element: nat|
        ProgramPort {
            slot,
            kind: ArrayKind { element, width: 2, dims: seq![1nat] },
            len: 2,
            chips: ISet::empty().insert(0int),
        };
    ProgramData {
        text: seq![1u8],
        file: seq![7u8],
        chips: 1,
        takes: seq![of(0, takes)],
        gives: seq![of(1, gives)],
        in_place: seq![None],
    }
}

/// **Sixteen bits as whole numbers (format 5) are a copy that is believed exact; the same bits as
/// `bf16` (format 8) are none**, neither where they come in nor where they go out.
pub(crate) proof fn a_copy_of_floats_is_refused()
    ensures
        copy_source(copies_one(), 0) == 0,
        hands_on_whole(copier(5, 5), copies_one(), 0),
        !hands_on_whole(copier(8, 8), copies_one(), 0),
        !hands_on_whole(copier(8, 5), copies_one(), 0),
        !hands_on_whole(copier(5, 8), copies_one(), 0),
{
    let k = copies_one();
    let l = k.events[0].launches[0];
    reveal(hands_on_whole);
    reveal(whole_in);
    assert(l.slots[0] == pointer(0) && l.slots[1] == pointer(1));
    assert(points_into(l, 0, BufferId(0)) && points_into(l, 1, BufferId(1)));
    assert(!points_into(l, 0, BufferId(1)) && !points_into(l, 1, BufferId(0)));
    assert(k.inputs[0].view.cells[0].buffer == BufferId(0));
    assert(k.outputs[0].view.write_units[0].buffer == BufferId(1));
    assert(copier(8, 8).takes[0].kind.element == 8 && copier(8, 5).takes[0].kind.element == 8);
    assert(copier(5, 8).gives[0].kind.element == 8);
    assert(!whole_in(copier(8, 8).takes, l, BufferId(0)));
    assert(!whole_in(copier(8, 5).takes, l, BufferId(0)));
    assert(!whole_in(copier(5, 8).gives, l, BufferId(1)));
}

} // verus!
