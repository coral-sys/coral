//! **Each host buffer of the miniature has one use** (`host_buffers_have_one_use`), a static fact
//! of the plans that the row about host work's memory asks (`host_memory_truthful`). The miniature
//! has one host buffer, the host token buffer, and it is an outbox: the readback, a driver copy,
//! writes it and the host read, our own code, reads it.
#[cfg(verus_keep_ghost)]
use crate::contracts_table_copy_head::*;
#[cfg(verus_keep_ghost)]
use crate::deployment::*;
#[cfg(verus_keep_ghost)]
use crate::joint::lemma_b1_launch_rows;
#[cfg(verus_keep_ghost)]
use crate::layout::*;
#[cfg(verus_keep_ghost)]
use crate::log_calls::{b1_call_ok, b1_contract_calls, lemma_b1_contract_calls, lemma_b1_readback_only};
#[cfg(verus_keep_ghost)]
use crate::slots::{lemma_b1_launches_on_device, lemma_unit_runs};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::View;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::host_static::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::*;
use vstd::prelude::*;

verus! {

/// The event is the readback: one copy from GPU 0 to the reading host thread, which writes the host
/// token buffer.
spec fn is_readback(e: AtomicEvent) -> bool {
    e.launches.len() == 1 && e.launches[0] == b1_readback_launch() && e.writes == seq![
        b1_v_next_host(),
    ]
}

/// The event is the host read: one launch of our own code, which reads the host token buffer and
/// writes nothing.
spec fn is_host_read(e: AtomicEvent) -> bool {
    e.launches == seq![b1_host_read_launch()] && e.reads == seq![b1_v_next_host()] && e.writes
        == Seq::<View>::empty()
}

/// The host token buffer is the one buffer of the frame on a host row.
proof fn lemma_one_host_buffer(b: BufferId)
    requires
        b1_frame().buffers.contains_key(b),
        is_host(b1_devices(), buffer_device(b1_frame(), b)),
    ensures
        b == b1_b_next_host(),
        buffer_device(b1_frame(), b) == b1_host_dev(),
{
    assert(buffer_device(b1_frame(), b) == b1_buffer(b).device);
    assert(b1_rank(b) < 2);
    assert(b1_kind(b) == kind_next_host());
}

/// An event of contract `n` that may touch the reading host thread is the readback or the host
/// read.
proof fn lemma_host_event(n: nat, j: int)
    requires
        n < b1_n_contracts(),
        0 <= j < b1_contract_of(n).events.len(),
        may_touch(b1_contract_of(n).events[j], b1_host_dev()),
    ensures
        is_readback(b1_contract_of(n).events[j]) || is_host_read(b1_contract_of(n).events[j]),
{
    let e = b1_contract_of(n).events[j];
    if launched_on(e, b1_host_dev()) {
        let l = choose|l: int|
            0 <= l < e.launches.len() && (#[trigger] e.launches[l]).device == b1_host_dev();
        lemma_b1_launch_rows(n, j, l);
        assert(is_host(b1_devices(), b1_host_dev()));
        assert(b1_contract_of(16) == b1_k_host_read()) by {
            reveal(b1_contract_of);
        }
        lemma_b1_k_host_read();
    } else {
        lemma_b1_contract_calls(n);
        reveal(b1_contract_calls);
        assert(b1_call_ok(e.launches[0]));
        lemma_b1_readback_only(n, j);
    }
}

/// An event that names a host buffer names the host token buffer, and is the readback or the host
/// read.
proof fn lemma_named(q: nat, u: int, j: int, b: BufferId)
    requires
        names_host_buffer(b1_deployment(), q, u, j, b),
    ensures
        b == b1_b_next_host(),
        is_readback(contract_of(b1_deployment(), q, u).events[j]) || is_host_read(
            contract_of(b1_deployment(), q, u).events[j],
        ),
{
    reveal(names_host_buffer);
    let d = b1_deployment();
    let n = lemma_unit_runs(q as int, u);
    lemma_b1_launches_on_device();
    assert(event_on_devices(d.plans[q as int].frame, contract_of(d, q, u).events[j]));
    lemma_one_host_buffer(b);
    lemma_host_event(n, j);
}

/// Who runs the two events, and what each does with the host token buffer.
proof fn lemma_uses(e: AtomicEvent)
    requires
        is_readback(e) || is_host_read(e),
    ensures
        event_touches(e, b1_b_next_host()),
        is_readback(e) ==> driver_copy(b1_deployment(), e) && !host_run(b1_deployment(), e)
            && event_writes_buffer(e, b1_b_next_host()),
        is_host_read(e) ==> host_run(b1_deployment(), e) && !driver_copy(b1_deployment(), e)
            && !event_writes_buffer(e, b1_b_next_host()) && e.launches[0].device == b1_host_dev(),
{
    reveal(b1_readback_launch);
    reveal(b1_host_read_launch);
    reveal(event_writes_buffer);
    lemma_b1_deployment();
    let (v, b) = (b1_v_next_host(), b1_b_next_host());
    lemma_b1_v_vec(b, 1);
    assert(v.cells[0].buffer == b && v.write_units[0].buffer == b);
    assert(cells_in(v.cells, b) && cells_in(v.write_units, b));
    assert(view_touches(v, b));
    if is_readback(e) {
        assert(view_touches(e.writes[0], b) && cells_in(e.writes[0].write_units, b));
    } else {
        assert(view_touches(e.reads[0], b));
    }
}

/// **Each host buffer of the miniature has one use**: the host token buffer is an outbox.
pub proof fn lemma_b1_host_buffers_have_one_use()
    ensures
        host_buffers_have_one_use(b1_deployment()),
{
    let d = b1_deployment();
    assert forall|q: nat, b: BufferId| q < d.plans.len() implies #[trigger] host_buffer_users(
        d,
        q,
        b,
    ) && host_buffer_one_use(d, q, b) by {
        assert forall|u: int, j: int| #[trigger] names_host_buffer(d, q, u, j, b) implies {
            let e = contract_of(d, q, u).events[j];
            &&& host_run(d, e) || driver_copy(d, e)
            &&& event_touches(e, b)
            &&& driver_copy(d, e) && !event_writes_buffer(e, b) ==> host_buffer_written(
                d,
                q,
                b,
                true,
            )
        } by {
            lemma_named(q, u, j, b);
            lemma_uses(contract_of(d, q, u).events[j]);
        }
        reveal(host_buffer_users);
        assert forall|u: int, j: int, u2: int, j2: int|
            #![trigger names_host_buffer(d, q, u, j, b), names_host_buffer(d, q, u2, j2, b)]
            names_host_buffer(d, q, u, j, b) && names_host_buffer(d, q, u2, j2, b) implies {
            let (e, e2) = (contract_of(d, q, u).events[j], contract_of(d, q, u2).events[j2]);
            &&& (host_run(d, e) <==> host_run(d, e2)) <==> (event_writes_buffer(e, b)
                <==> event_writes_buffer(e2, b))
            &&& host_run(d, e) && host_run(d, e2) ==> e.launches[0].device == e2.launches[0].device
        } by {
            lemma_named(q, u, j, b);
            lemma_named(q, u2, j2, b);
            lemma_uses(contract_of(d, q, u).events[j]);
            lemma_uses(contract_of(d, q, u2).events[j2]);
        }
        reveal(host_buffer_one_use);
    }
    reveal(host_buffers_have_one_use);
}

} // verus!
