//! **Where the outbox of the last submitted record is** (`lemma_outbox_held`): it is exactly one
//! home in the list, and apart from every free outbox. The example that shows a state of a real
//! session (`tests/witness/one-gpu`) uses this: it looks at the free outboxes right after a
//! submission and has to say which one the record has. The lemma only reads `path_state`, and no
//! call of the path uses it.
#![cfg_attr(
    not(verus_keep_ghost),
    allow(
        unused_imports,
        dead_code,
        reason = "proofs: plain cargo strips what reads them"
    )
)]
use crate::session::path::PathParts;
use coral_runtime_table_checks::session_library::SessionLibrary;
use coral_runtime_plugin::plugin::backend::{Backend, HostKernel};
use coral_runtime_plugin::plugin::checkpoint::CheckpointFormat;
use coral_runtime_plugin::plugin::StepRule;
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use {
    crate::session::homes::opened::{
        allocation_ranges_since_open, host_row, is_renamed_allocation_range,
    },
    crate::session::homes::is_source,
    crate::session::opened_ok::opened_ok,
    crate::session::path::groups::*,
    crate::session::path::slots::ranges::{lemma_busy_has, lemma_flying_has, lemma_listed_ranges},
    crate::session::path::view::PathView,
    crate::session::path::{busy_ranges, ticket_slot_ranges},
    coral_runtime_runner::runner::record::between::{
        lemma_record_tickets, lemma_is_readback_ticket, lemma_reads_listed, listed_events,
        FinishedReadback,
    },
    coral_runtime_runner::runner::record::listed::{listed, subs_fit},
    coral_runtime_runner::runner::record::{occurrence, Doing},
    coral_plan_ir::data::DeploymentData,
    coral_runtime_plugin::plugin::arena::{all_apart, offsets_apart},
    coral_runtime_plugin::plugin::backend::DevRange,
    coral_spec::execution::plan_verifier::{is_host, Deployment},
    coral_spec::execution::memory::DeviceId,
};

verus! {

/// The outboxes that wait to be read, without their record and event.
// verus-lint: allow(no-new-open-spec): one map
pub open spec fn waiting_boxes<B: Backend>(l: Seq<((nat, int), FinishedReadback<B>)>) -> Seq<
    FinishedReadback<B>,
> {
    l.map_values(|y: ((nat, int), FinishedReadback<B>)| y.1)
}

/// `r` is exactly home `e` in the path's list of homes. That home is a slot's or an outbox's, on a
/// host.
// verus-lint: allow(no-new-open-spec): one home and its range, read as stated
pub open spec fn whole_allocation_range<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    r: DevRange,
    e: int,
) -> bool {
    let now = p.homes.homes();
    &&& 0 <= e < now.len() && !is_source(now[e]) && is_host(
        d.devices,
        DeviceId(now[e].device as nat),
    )
    &&& r.device() == DeviceId(now[e].device as nat) && r.base() == now[e].first && r.len()
        == now[e].size && r.len() > 0
}

/// `r` is apart from every free outbox.
// verus-lint: allow(no-new-open-spec): one line about each free outbox, which its two readers use at one outbox
#[verifier::opaque]
pub open spec fn apart_from_free<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    r: DevRange,
) -> bool {
    forall|x: int, j: int|
        0 <= x < p.free.len() && 0 <= j < p.free[x].reads@.len() ==> {
            let f = B::slot(&(#[trigger] p.free[x].reads@[j]).slot).range;
            f.len() > 0 && offsets_apart(f, r)
        }
}

impl<
    'a,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
> PathParts<'a, L, R, F, B, K> {
    /// The ranges in use are those of the records in flight and of the outboxes that wait to be
    /// read.
    pub proof fn lemma_busy_view(&self)
        ensures
            self.view().busy == busy_ranges(
                self.view().in_flight,
                waiting_boxes(self.view().landed),
            ),
    {
        reveal(PathParts::view);
        assert(waiting_boxes(self.view().landed) =~= self.landed@);
    }
}

/// A range in use is exactly one home, and is apart from the free outboxes.
proof fn lemma_busy_is_home<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    r: DevRange,
) -> (e: int)
    requires
        path_state(p, d),
        p.sides.live(),
        p.busy.contains(r),
        p.opened.1.raw.plans@.len() > 0,
    ensures
        whole_allocation_range(p, d, r, e) && apart_from_free(p, r),
{
    let (raw, made, now) = (p.opened.1.raw, p.homes.at_open(), p.homes.homes());
    reveal(apart_from_free);
    let (fr, given) = (free_ranges(p.free), p.sides.arena().given());
    let all = fr + p.busy;
    lemma_state(p, d);
    assert(slots_owned(raw, p.free, p.busy, given, made)) by {
        reveal(path_state);
        reveal(slots_right);
    }
    reveal(slots_owned);
    let b = choose|b: int| 0 <= b < p.busy.len() && p.busy[b] == r;
    assert(all[fr.len() + b] == r);
    let e = choose|l: int| #[trigger]
        host_entry(raw, made, l) && is_entry(made, all[fr.len() + b], l);
    p.homes.lemma_fits(raw, 0);
    assert(now.len() == made.len() && now[e] == made[e]) by {
        reveal(allocation_ranges_since_open);
        assert(now[e] == made[e] || is_renamed_allocation_range(
            raw,
            made[e],
            now[e],
            p.homes.first_name(),
        ));
    }
    assert(is_host(d.devices, DeviceId(made[e].device as nat))) by {
        assert(raw.den() == d) by {
            reveal(opened_ok);
        }
        reveal(DeploymentData::den);
        assert(d.devices[made[e].device as int] == raw.devices@[made[e].device as int].den());
    }
    lemma_listed_ranges(p.free);
    assert forall|x: int, j: int| 0 <= x < p.free.len() && 0 <= j < p.free[x].reads@.len() implies (
    {
        let f = B::slot(&(#[trigger] p.free[x].reads@[j]).slot).range;
        f.len() > 0 && offsets_apart(f, r)
    }) by {
        let f = B::slot(&p.free[x].reads@[j].slot).range;
        assert(fr.contains(f));
        let a = choose|a: int| 0 <= a < fr.len() && fr[a] == f;
        let c = fr.len() + b;
        assert(all[a] == f && all[c] == r && 0 <= a < c < all.len());
        assert(offsets_apart(all[a], all[c])) by {
            reveal(all_apart);
        }
        assert(given.contains(all[a]) && all[a].len() > 0);
    }
    e
}

/// A path that submitted a record has a plan.
proof fn lemma_has_plan<B: Backend, K: HostKernel<B>>(p: PathView<B, K>, d: Deployment)
    requires
        path_state(p, d),
        0 < p.next,
    ensures
        p.opened.1.raw.plans@.len() > 0,
{
    lemma_state(p, d);
    assert(p.lists.2.len() == p.lists.0.len()) by {
        reveal(listed);
        reveal(subs_fit);
    }
    assert(p.lists.2[0].plan < d.plans.len()) by {
        reveal(coral_spec::execution::run::written::plans_run);
    }
    assert(p.opened.1.raw.den() == d) by {
        reveal(opened_ok);
    }
    assert(p.opened.1.raw.den().plans.len() == p.opened.1.raw.plans@.len());
}

/// **The outbox of the last submitted record**, which its event `i` writes, is exactly one home and
/// apart from every free outbox.
pub proof fn lemma_outbox_held<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    i: int,
) -> (e: int)
    requires
        path_state(p, d),
        p.busy == busy_ranges(p.in_flight, waiting_boxes(p.landed)),
        p.sides.live() && p.in_flight.len() > 0,
        0 < p.next && 0 <= i < p.lists.0[p.next - 1].ws.len() && p.lists.0[p.next
            - 1].ws[i].work is Read,
    ensures
        whole_allocation_range(p, d, p.lists.0[p.next - 1].ws[i].work->Read_dst, e),
        apart_from_free(p, p.lists.0[p.next - 1].ws[i].work->Read_dst),
{
    let (recs, k, n) = (p.lists.0, p.next - 1, p.in_flight.len() - 1);
    let ws = recs[k].ws;
    let fs = p.in_flight[n].tickets_by_record@;
    let f = fs[fs.len() - 1];
    lemma_state(p, d);
    assert(out_in_order(p.in_flight, p.next) && submission_tickets_current(
        p.sides,
        recs,
        p.in_flight,
    )) by {
        reveal(path_state);
        reveal(slots_right);
    }
    assert(0 <= first_of(p.in_flight[n]) <= p.in_flight[n].last && p.in_flight[n].last == k) by {
        reveal(out_in_order);
    }
    assert(record_tickets_current(p.sides, recs, k, f)) by {
        reveal(submission_tickets_current);
        assert(first_of(p.in_flight[n]) + (fs.len() - 1) == k);
    }
    let rs = listed_events(ws, true, ws.len() as int);
    reveal(record_tickets_current);
    lemma_record_tickets(p.sides, k as nat, ws, f);
    lemma_reads_listed(ws, ws.len() as int);
    assert(rs.contains(i as nat));
    let j = choose|j: int| 0 <= j < rs.len() && rs[j] == i;
    let r = ws[i].work->Read_dst;
    lemma_has_plan(p, d);
    lemma_is_readback_ticket(p.sides, f.reads@[j], occurrence(k as nat, ws[i]), r);
    lemma_flying_has(f);
    assert(ticket_slot_ranges(p.in_flight[n].tickets_by_record@[fs.len() - 1]).contains(r));
    lemma_busy_has(p.in_flight, waiting_boxes(p.landed));
    lemma_busy_is_home(p, d, r)
}

} // verus!
