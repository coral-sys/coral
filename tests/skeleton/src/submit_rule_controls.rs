//! More launch rules than those of `submit_controls`: a kernel's second event that reads the
//! scratch its first event wrote needs a pointer to it; a copy with a host peer is the only launch
//! of its event; and a GPU launch's scalar reads no memory word.
#[cfg(verus_keep_ghost)]
use crate::control_fixture::{ex_const, ex_contract, ex_launch, ex_table, ex_view};
#[cfg(verus_keep_ghost)]
use crate::submit_controls::slot_frame;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::View;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::*;
use vstd::prelude::*;

verus! {

/// A GPU launch handed pointers to these buffers.
spec fn rx_launch(buffers: Seq<nat>) -> Launch {
    Launch {
        slots: buffers.map_values(
            |b: nat| ArgSlot::Ptr { buffer: BufferId(b), offset: ex_const(0) },
        ),
        ..ex_launch(1, None)
    }
}

/// An event with these launches and views.
spec fn rx_event(launches: Seq<Launch>, reads: Seq<View>, writes: Seq<View>) -> AtomicEvent {
    AtomicEvent {
        launches,
        preds: Seq::empty(),
        reads,
        writes,
        int_pre: Seq::empty(),
        int_post: Seq::empty(),
    }
}

/// A two-event kernel: event 0 reads buffer 0 and writes scratch buffer 2; event 1 reads the
/// scratch and writes buffer 1, and its launch is handed buffers 0 and 1 but not the scratch.
spec fn rx_scratch_kernel() -> KernelContract {
    let first = rx_event(
        seq![rx_launch(seq![0, 2])],
        seq![ex_view(0, false)],
        seq![ex_view(2, true)],
    );
    let second = rx_event(
        seq![rx_launch(seq![0, 1])],
        seq![ex_view(2, false)],
        seq![ex_view(1, true)],
    );
    KernelContract {
        events: seq![first, second],
        ..ex_contract(Seq::empty(), Seq::empty(), Seq::empty())
    }
}

/// The second event reads the scratch with no pointer to it, so the call never says where the
/// scratch is: refused, although the contract cites no buffer and the event does not write the
/// scratch.
proof fn control_scratch_read_without_slot()
    ensures
        !event_launches_ok(ex_table(), slot_frame(), rx_scratch_kernel().events[1]),
{
    reveal(event_launches_ok);
    reveal(slot_names);
    reveal(launches_on_host);
    let e = rx_scratch_kernel().events[1];
    assert(e == rx_event(
        seq![rx_launch(seq![0, 1])],
        seq![ex_view(2, false)],
        seq![ex_view(1, true)],
    ));
    assert(e.reads[0].cells[0].buffer == BufferId(2) && cells_touch(e.reads[0].cells, BufferId(2)));
    assert(view_touches(e.reads[0], BufferId(2)) && event_touches(e, BufferId(2)));
    assert(!is_host(ex_table(), e.launches[0].device));
    assert forall|l: int, s: int|
        0 <= l < e.launches.len() && 0 <= s < e.launches[l].slots.len() implies !(
    match #[trigger] e.launches[l].slots[s] {
        ArgSlot::Ptr { buffer, .. } => buffer == BufferId(2),
        ArgSlot::Scalar { .. } | ArgSlot::Null => false,
    }) by {
        assert(l == 0 && (s == 0 || s == 1));
    }
    assert(!slot_names(e, slot_frame(), BufferId(2)));
}

/// A copy from the host beside a second launch in one event is refused: only a single-launch copy
/// is staged.
proof fn control_copy_beside_launch()
    ensures
        ({
            let k = ex_contract(
                seq![ex_launch(1, Some(DeviceId(0))), ex_launch(1, None)],
                Seq::empty(),
                Seq::empty(),
            );
            !event_launches_ok(ex_table(), slot_frame(), k.events[0])
        }),
{
    reveal(event_launches_ok);
    let k = ex_contract(
        seq![ex_launch(1, Some(DeviceId(0))), ex_launch(1, None)],
        Seq::empty(),
        Seq::empty(),
    );
    assert(k.events[0].launches[0].peer == Some(DeviceId(0)));
    assert(is_host(ex_table(), DeviceId(0)));
}

/// A GPU launch with one scalar of value `value`.
spec fn rx_scalar_launch(value: Affine) -> Launch {
    Launch { slots: seq![ArgSlot::Scalar { value, width: 4 }], ..ex_launch(1, None) }
}

/// A scalar's value read from word 0 of buffer 0.
spec fn rx_word_value() -> Affine {
    Affine {
        linear: Linear { constant: 0, terms: Seq::empty(), stride_terms: Seq::empty() },
        words: seq![
            (
                1int,
                Word {
                    buffer: BufferId(0),
                    index: Linear { constant: 0, terms: Seq::empty(), stride_terms: Seq::empty() },
                    kind: WordKind::U32,
                },
            ),
        ],
    }
}

/// The same value as parameter 0.
spec fn rx_param_value() -> Affine {
    Affine {
        linear: Linear {
            constant: 0,
            terms: seq![(1int, Var::Param(ParamId(0)))],
            stride_terms: Seq::empty(),
        },
        words: Seq::empty(),
    }
}

/// A scalar that loads a memory word is refused (our host would read the word at submission, maybe
/// before its writer ran); the same value from a parameter is a static term.
proof fn control_scalar_loads_word()
    ensures
        launch_terms_static(rx_scalar_launch(rx_param_value())),
        !launch_terms_static(rx_scalar_launch(rx_word_value())),
        ({
            let k = ex_contract(
                seq![rx_scalar_launch(rx_word_value())],
                Seq::empty(),
                Seq::empty(),
            );
            !event_launches_ok(ex_table(), slot_frame(), k.events[0])
        }),
{
    reveal(launch_terms_static);
    reveal(event_launches_ok);
    let bad = rx_scalar_launch(rx_word_value());
    assert(bad.slots[0] == ArgSlot::Scalar { value: rx_word_value(), width: 4 });
    assert(rx_scalar_launch(rx_param_value()).slots.len() == 1);
    let k = ex_contract(seq![bad], Seq::empty(), Seq::empty());
    assert(!is_host(ex_table(), k.events[0].launches[0].device));
    assert(k.events[0].launches[0] == bad);
}

} // verus!
