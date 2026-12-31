//! **Half of a collective beside a fill of the slot that it names is refused by the submission
//! rules** (`early_parts_apart`): the run `host_race_controls::control_collective_on_a_slot` speaks
//! of. The fill has stored nothing yet: the rule goes by what its contract names.
#[cfg(verus_keep_ghost)]
use {
    crate::control_fixture::*,
    crate::early_record_controls::lemma_unjoined,
    crate::host_race_run::*,
    crate::run_prefix_controls::*,
    crate::submit_controls::*,
    crate::submit_order_controls::lemma_part_logged,
    coral_spec::execution::plan_verifier::*,
    coral_spec::execution::kernel_contract::*,
    coral_spec::execution::memory::{*, View},
    coral_spec::execution::run::*,
};
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::early_part_conflict::lemma_unordered_early_write_refused;
use vstd::prelude::*;

verus! {

/// An event that writes the slot's view writes the slot's first byte, at any memory.
proof fn lemma_slot_written(m: Mem, vs: Seq<View>, k: int)
    requires
        0 <= k < vs.len() && vs[k] == ex_view(1, true),
    ensures
        views_write_bytes(m, cut_args(), vs).contains(cut_base(1)),
{
    assert(args_ok(cut_deployment(), 0, cut_args())) by {
        lemma_cut_units();
        lemma_args_fit(cut_deployment(), 0, cut_args());
    }
    lemma_cut_buffer(cut_args(), 1);
    lemma_cut_view(cut_args(), m, 1, true);
    assert(view_write_bytes(m, cut_args(), vs[k]).contains(cut_base(1)));
}

/// The half will write the slot, and the fill's contract names it.
proof fn lemma_half_bytes()
    ensures
        ({
            let (d, r) = (
                pair_of(Call::Fill, Call::Joint),
                run_with(Call::Joint, cut_args(), ISet::empty(), false),
            );
            event_write_bytes(d, r, at(1, 0)).contains(cut_base(1)) && contract_consults(
                d,
                r,
                0,
            ).contains(cut_base(1))
        }),
{
    let (a, b, none) = (Call::Fill, Call::Joint, ISet::<Wait>::empty());
    let (d, r) = (pair_of(a, b), run_with(b, cut_args(), none, false));
    lemma_pair(a, b);
    lemma_run(b, cut_args(), none, false);
    lemma_events(a, b, cut_args(), none, false);
    let (e0, e1) = (contract_for(a).events[0], contract_for(b).events[0]);
    assert(event_of(d, r, at(1, 0)) == e1 && contract_of(d, 0, 0).events[0] == e0);
    assert(e0.writes == seq![ex_view(1, true)] && e1.writes == seq![
        ex_view(0, true),
        ex_view(1, true),
    ]);
    let m = r.invocations[1].units[0].events[0].m0;
    lemma_slot_written(m, e1.writes, 1);
    assert(event_write_bytes(d, r, at(1, 0)).contains(cut_base(1))) by {
        reveal(event_write_bytes);
        assert(r.invocations[1].args == cut_args());
        let k = choose|k: int|
            0 <= k < e1.writes.len() && #[trigger] view_write_bytes(
                m,
                cut_args(),
                e1.writes[k],
            ).contains(cut_base(1));
        assert(view_write_bytes(m, cut_args(), event_of(d, r, at(1, 0)).writes[k]).contains(
            cut_base(1),
        ));
    }
    assert(r.trace.ops[0] == running_fill() && r.invocations[0].args == cut_args());
    lemma_slot_written(running_fill().event.m0, e0.writes, 0);
}

/// Buffer 1 of either plan is the slot.
proof fn lemma_slot_there(q: nat)
    requires
        q < 2,
    ensures
        ({
            let d = pair_of(Call::Fill, Call::Joint);
            is_host(d.devices, cut_base(1).device) && buffer_bytes(
                cut_args(),
                d.plans[q as int].frame,
                BufferId(1),
            ).contains(cut_base(1))
        }),
{
    lemma_pair(Call::Fill, Call::Joint);
    lemma_args_fit(pair_of(Call::Fill, Call::Joint), q, cut_args());
    assert(slot().contains(cut_base(1)));
}

/// The fill may write the slot, and the collective names it: both are host bytes of their events.
proof fn lemma_half_on_host()
    ensures
        ({
            let (d, r) = (
                pair_of(Call::Fill, Call::Joint),
                run_with(Call::Joint, cut_args(), ISet::empty(), false),
            );
            host_write_bytes(d, r, at(0, 0)).contains(cut_base(1)) && host_access_bytes(
                d,
                r,
                at(1, 0),
            ).contains(cut_base(1))
        }),
{
    let (a, b, none) = (Call::Fill, Call::Joint, ISet::<Wait>::empty());
    let (d, r) = (pair_of(a, b), run_with(b, cut_args(), none, false));
    lemma_run(b, cut_args(), none, false);
    lemma_events(a, b, cut_args(), none, false);
    lemma_slot_there(0);
    lemma_slot_there(1);
    lemma_view_touch(1, true, BufferId(1));
    let (e0, e1) = (event_of(d, r, at(0, 0)), event_of(d, r, at(1, 0)));
    assert(event_writes_buffer(e0, BufferId(1))) by {
        reveal(event_writes_buffer);
        assert(e0.writes[0] == ex_view(1, true));
    }
    assert(event_accesses(e1, BufferId(1))) by {
        reveal(event_accesses);
        assert(e1.writes[1] == ex_view(1, true));
    }
    assert(host_write_bytes(d, r, at(0, 0)).contains(cut_base(1))) by {
        reveal(host_write_bytes);
    }
    assert(host_access_bytes(d, r, at(1, 0)).contains(cut_base(1))) by {
        reveal(host_access_bytes);
    }
}

/// So the two parts need an order.
proof fn lemma_half_meets()
    ensures
        order_meet(
            pair_of(Call::Fill, Call::Joint),
            run_with(Call::Joint, cut_args(), ISet::empty(), false),
            (at(0, 0), dev(2)),
            (at(1, 0), dev(1)),
        ),
{
    lemma_half_on_host();
    reveal(order_meet);
}

/// Both parts are in the logs, the half is in no op, and nothing joins the two.
proof fn lemma_half_there()
    ensures
        ({
            let (d, r) = (
                pair_of(Call::Fill, Call::Joint),
                run_with(Call::Joint, cut_args(), ISet::empty(), false),
            );
            let (p, e): (Part, Part) = ((at(0, 0), dev(2)), (at(1, 0), dev(1)));
            &&& r.trace.ops.len() == 1 && op_ref(r.trace.ops[0]) == at(0, 0) && r.trace.ops[0].step
                == 0
            &&& part_logged(r.logs, p) && part_logged(r.logs, e) && !op_present(r, e.0)
            &&& !part_path(r.logs, p, e) && !part_path(r.logs, e, p)
        }),
{
    let (b, none) = (Call::Joint, ISet::<Wait>::empty());
    let r = run_with(b, cut_args(), none, false);
    let (p, e): (Part, Part) = ((at(0, 0), dev(2)), (at(1, 0), dev(1)));
    lemma_run(b, cut_args(), none, false);
    lemma_logged(b, cut_args(), none, false);
    lemma_unjoined(r.logs, p, e);
    lemma_unjoined(r.logs, e, p);
    assert(logged(r.logs, dev(2), 0, p.0) && logged(r.logs, dev(1), 0, e.0));
    lemma_part_logged(r.logs, p, 0);
    lemma_part_logged(r.logs, e, 0);
    assert(op_ref(r.trace.ops[0]) == p.0 && r.trace.ops.len() == 1);
    assert(!op_present(r, e.0)) by {
        reveal(op_present);
    }
}

/// The collective has two launches, so one part of it can run without the other (`runs_early`), and
/// the fill has a part on device 2.
proof fn lemma_half_early()
    ensures
        ({
            let (d, r) = (
                pair_of(Call::Fill, Call::Joint),
                run_with(Call::Joint, cut_args(), ISet::empty(), false),
            );
            is_event(d, r, at(1, 0)) && runs_early(d, event_of(d, r, at(1, 0))) && parts(
                d,
                r,
                at(0, 0),
            ).contains(dev(2))
        }),
{
    let (a, b, none) = (Call::Fill, Call::Joint, ISet::<Wait>::empty());
    lemma_events(a, b, cut_args(), none, false);
    lemma_parts(a, b, cut_args(), none, false);
    assert(event_of(pair_of(a, b), run_with(b, cut_args(), none, false), at(1, 0)).launches
        == launches_of(b) && launches_of(b).len() == 2);
}

/// Nothing joins the two parts, so the run breaks the rule.
pub(crate) proof fn lemma_half_refused()
    ensures
        !submission_prefix_rules(
            pair_of(Call::Fill, Call::Joint),
            run_with(Call::Joint, cut_args(), ISet::empty(), false),
        ),
{
    let (d, r) = (
        pair_of(Call::Fill, Call::Joint),
        run_with(Call::Joint, cut_args(), ISet::empty(), false),
    );
    lemma_half_bytes();
    lemma_half_meets();
    lemma_half_there();
    lemma_half_early();
    lemma_unordered_early_write_refused(
        d,
        r,
        (at(0, 0), dev(2)),
        (at(1, 0), dev(1)),
        0,
        cut_base(1),
    );
    reveal(submission_prefix_rules);
}

} // verus!
