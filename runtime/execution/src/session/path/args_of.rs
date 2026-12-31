//! **Where the buffers of a listed record are**: its arguments, in terms of the homes that the path
//! has and the names that it gave. The example that shows a state of a real session
//! (`tests/witness/one-gpu`) uses this: it knows the homes and the range of the names, and has to
//! state every argument of its records. The lemmas only read `path_state`, and no call of the path
//! uses them.
//!
//! | Buffer | Where it is | Lemma |
//! |---|---|---|
//! | on a device | its home, which no record moves | `lemma_buffer_at` |
//! | an inbox or a weight | the record's own name: at a multiple of `NAME_ALIGN`, in the order of the records | `lemma_buffer_at`, `lemma_names_in_order` |
//! | a staging slot | the whole home that its upload read, as long as the copy | `lemma_upload_slot` |
#![cfg_attr(
    not(verus_keep_ghost),
    allow(
        unused_imports,
        dead_code,
        reason = "proofs: plain cargo strips what reads them"
    )
)]
use crate::session::homes::AllocationRange;
use crate::session::path::view::PathView;
use coral_plan_ir::data::{DeploymentData, FrameData};
use coral_runtime_plugin::plugin::backend::{Backend, DevRange, HostKernel};
use coral_spec::execution::plan_verifier::{AllocId, Deployment};
use coral_spec::execution::kernel_contract::AtomicEvent;
use coral_spec::execution::memory::{Addr, BufferId, DeviceId, Mem, ParamId};
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use {
    crate::session::args_given::{range_from_open, ranges_from_open},
    crate::session::homes::opened::{
        allocation_ranges_since_open, host_row, is_renamed_allocation_range,
    },
    crate::session::homes::{
        buffer_placed, allocation_bytes, allocation_fits_range, allocation_ranges_ok, is_source,
        params_fit, placed,
    },
    crate::session::opened_ok::opened_ok,
    coral_plan_devices::devices::lemma_plan_den,
    coral_plan_ir::place::buffer_wf,
    crate::session::control::built::{built, built_item, has_item},
    crate::session::control::planned::{lemma_planned_at, runs_subs},
    crate::session::host_writes::placed::{marked_ranges, record_marked},
    crate::session::host_writes::records_placed,
    crate::session::inbox_log::{names_kept, NameLog},
    crate::session::inbox_names::{
        allocation_ranges_below, ranges_logged, name_gap, named_between, names_aligned,
        names_in_order, names_log_ok, own_entry,
    },
    crate::session::kept_args::memory_of,
    crate::session::path::calls::given::lemma_slot_home,
    crate::session::path::groups::*,
    crate::session::path::homes::lemma_steps,
    crate::session::session_run::lemma_records_are,
    coral_runtime_runner::runner::record::listed::owners::lemma_listed_number,
    coral_runtime_runner::runner::record::last_use::{lemma_item_uses, uses},
    coral_runtime_plugin::plugin::host_sources::NAME_ALIGN,
    coral_runtime_runner::runner::record::{
        lemma_device_owner, lemma_item_parts, occurrence, Doing, LogOwner,
    },
    coral_runtime_plugin::plugin::backend::{copy_sent, packs},
    coral_spec::execution::plan_verifier::{
        buffer_device, buffer_span, cells_in, contract_of, is_host, launched_on, tile_offset,
    },
    coral_spec::execution::memory::addr_plus,
    coral_spec::execution::run::{event_of, is_upload, peer_is_host},
};

verus! {

/// Home `h` of a record, which stands for the home `now`. On a GPU, `h` is that home. An inbox or a
/// weight has a name within `names`, at a multiple of `NAME_ALIGN`.
// verus-lint: allow(no-new-open-spec): the two cases of one home, read as stated
pub open spec fn range_of_record(
    raw: DeploymentData,
    now: AllocationRange,
    h: AllocationRange,
    names: (int, int),
) -> bool {
    &&& h.device == now.device && (!host_row(raw, now.device) ==> h == now)
    &&& is_source(now) ==> h == (AllocationRange { first: h.first, ..now }) && names.0 <= h.first
        && h.first + h.size <= names.1 && h.first as int % NAME_ALIGN as int == 0
}

/// The homes on which record `k` ran.
// verus-lint: allow(no-new-open-spec): one field of the path
pub open spec fn homes_of<B: Backend, K: HostKernel<B>>(p: PathView<B, K>, k: int) -> Seq<
    AllocationRange,
> {
    (p.placed.invocation_homes)(k)
}

/// The homes of the allocations of record `k`'s plan.
// verus-lint: allow(no-new-open-spec): one entry of the plans' homes
pub open spec fn allocation_homes_of<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    k: int,
) -> Seq<usize> {
    p.homes.allocation_ranges_of_plans()@[p.lists.2[k].plan as int]
}

/// **The arguments of record `k` lie at its homes** (`placed`: every buffer of its plan at its
/// place in its home, and no other). Each home is the one that the path has there, or a name of the
/// record's own (`range_of_record`).
pub proof fn lemma_args_of<B: Backend, K: HostKernel<B>>(p: PathView<B, K>, d: Deployment, k: int)
    requires
        path_state(p, d),
        0 <= k < p.lists.2.len(),
    ensures
        ({
            let (raw, s, hs, at) = (
                p.opened.1.raw,
                p.lists.2[k],
                homes_of(p, k),
                allocation_homes_of(p, k),
            );
            &&& raw.den() == d && s.plan < raw.plans@.len() && hs.len() == p.homes.homes().len()
            &&& placed(raw.plans@[s.plan as int].frame, hs, at, s.args) && allocation_ranges_ok(
                raw.plans@[s.plan as int].frame,
                hs,
                at,
            )
            &&& forall|a: int|
                0 <= a < at.len() ==> (#[trigger] at[a]) < hs.len() && range_of_record(
                    raw,
                    p.homes.homes()[at[a] as int],
                    hs[at[a] as int],
                    (p.names.start(), p.names.next()),
                )
        }),
{
    let (raw, l, q, made, now) = (
        p.opened.1.raw,
        p.lists.2,
        p.placed,
        p.homes.at_open(),
        p.homes.homes(),
    );
    let r = run_with_records(d, l);
    let n = l[k].plan as int;
    let (hs, at, start) = (homes_of(p, k), allocation_homes_of(p, k), q.start);
    lemma_state(p, d);
    lemma_steps(d, l);
    assert(ranges_from_open(raw, r, q, made) && records_placed(d, r, q) && marked_ranges(r, q, made)
        && names_unique_to_records(r, q, p.homes.log())) by {
        reveal(path_state);
        reveal(record_ranges_right);
    }
    assert(p.homes.follows(p.names)) by {
        reveal(path_state);
        reveal(names_right);
    }
    p.homes.lemma_follows(p.names);
    assert(r.invocations[k].plan == l[k].plan && r.invocations[k].args == l[k].args);
    assert(n < q.frames.len() && placed(q.frames[n], hs, (q.allocation_homes)(n), l[k].args)
        && allocation_ranges_ok(q.frames[n], hs, (q.allocation_homes)(n))) by {
        reveal(records_placed);
    }
    assert(n < raw.plans@.len() && q.frames[n] == raw.plans@[n].frame && (q.allocation_homes)(n)
        == at) by {
        reveal(memory_of);
    }
    p.homes.lemma_fits(raw, n);
    p.homes.lemma_log(raw);
    assert(raw.den() == d) by {
        reveal(opened_ok);
    }
    assert(hs.len() == made.len() && now.len() == made.len()) by {
        reveal(ranges_from_open);
        reveal(allocation_ranges_since_open);
    }
    assert(record_marked(made, start, hs, at)) by {
        reveal(marked_ranges);
    }
    assert(ranges_logged(hs, p.homes.log(), start)) by {
        reveal(names_unique_to_records);
        reveal(names_kept);
    }
    assert forall|a: int| 0 <= a < at.len() implies (#[trigger] at[a]) < hs.len()
        && range_of_record(
        raw,
        now[at[a] as int],
        hs[at[a] as int],
        (p.names.start(), p.names.next()),
    ) by {
        let i = at[a] as int;
        assert(allocation_fits_range(raw.plans@[n].frame, hs, at, a)) by {
            reveal(allocation_ranges_ok);
        }
        assert(range_from_open(raw, made, made[i], hs[i], start)) by {
            reveal(ranges_from_open);
        }
        assert(now[i] == made[i] || is_renamed_allocation_range(raw, made[i], now[i], start)) by {
            reveal(allocation_ranges_since_open);
        }
        assert(is_source(made[i]) ==> start <= hs[i].first) by {
            reveal(record_marked);
            assert(at[a] < made.len());
        }
        assert(hs[i].device == made[i].device) by {
            assert(allocation_fits_range(raw.plans@[n].frame, now, at, a)) by {
                reveal(allocation_ranges_ok);
            }
        }
        assert(start <= hs[i].first ==> exists|c: int|
            0 <= c < p.homes.log().len() && hs[i] == #[trigger] p.homes.log()[c]) by {
            reveal(ranges_logged);
        }
        lemma_range_of_record(
            raw,
            made,
            i,
            now[i],
            hs[i],
            p.homes.log(),
            (start, p.homes.next_name()),
        );
    }
}

/// The frame of plan `q` in the plan data and in the deployment has the same buffers, allocations
/// and parameters.
proof fn lemma_frame_den(raw: DeploymentData, d: Deployment, q: int)
    requires
        raw.den() == d && 0 <= q < raw.plans@.len(),
    ensures
        ({
            let (g, f) = (raw.plans@[q].frame, d.plans[q].frame);
            &&& q < d.plans.len() && f == g.den()
            &&& forall|b: BufferId| #[trigger] f.buffers.contains_key(b) <==> b.0 < g.buffers@.len()
            &&& forall|b: BufferId|
                b.0 < g.buffers@.len() ==> #[trigger] f.buffers[b] == g.buffers@[b.0 as int].den()
            &&& forall|a: AllocId|
                a.0 < g.allocs@.len() ==> #[trigger] f.allocs[a] == g.allocs@[a.0 as int].den()
            &&& forall|x: ParamId| #[trigger] f.params.contains_key(x) <==> x.0 < g.params@.len()
            &&& forall|x: ParamId|
                x.0 < g.params@.len() ==> (#[trigger] f.params[x]).lo == g.params@[x.0 as int].0
                    && f.params[x].hi == g.params@[x.0 as int].1
        }),
{
    reveal(DeploymentData::den);
    lemma_plan_den(raw.plans@[q]);
    reveal(FrameData::den);
}

/// A device is a host in the plan data exactly if it is one in the deployment.
proof fn lemma_host_row_den(raw: DeploymentData, d: Deployment, x: u64)
    requires
        raw.den() == d,
    ensures
        host_row(raw, x) <==> is_host(d.devices, DeviceId(x as nat)),
{
    reveal(DeploymentData::den);
}

/// **Record `k` has an address for exactly the buffers of its plan, and a value for exactly the
/// parameters, each in its range.**
pub proof fn lemma_args_keys<B: Backend, K: HostKernel<B>>(p: PathView<B, K>, d: Deployment, k: int)
    requires
        path_state(p, d),
        0 <= k < p.lists.2.len(),
    ensures
        ({
            let f = d.plans[p.lists.2[k].plan as int].frame;
            let args = p.lists.2[k].args;
            &&& forall|b: BufferId| #[trigger]
                args.base.contains_key(b) <==> f.buffers.contains_key(b)
            &&& forall|x: ParamId| #[trigger]
                args.ints.contains_key(x) <==> f.params.contains_key(x)
            &&& forall|x: ParamId| #[trigger]
                f.params.contains_key(x) ==> f.params[x].lo <= args.ints[x] <= f.params[x].hi
        }),
{
    let (raw, s) = (p.opened.1.raw, p.lists.2[k]);
    let q = s.plan as int;
    lemma_args_of(p, d, k);
    lemma_frame_den(raw, d, q);
    let (g, f, hs, at) = (
        raw.plans@[q].frame,
        d.plans[q].frame,
        homes_of(p, k),
        allocation_homes_of(p, k),
    );
    reveal(placed);
    assert forall|b: BufferId| #[trigger]
        s.args.base.contains_key(b) <==> f.buffers.contains_key(b) by {
        if b.0 < g.buffers@.len() {
            assert(buffer_placed(g, hs, at, s.args, b.0 as int));
            reveal(buffer_placed);
            assert(BufferId(b.0 as int as nat) == b);
        }
    }
    assert forall|x: ParamId| #[trigger]
        s.args.ints.contains_key(x) <==> f.params.contains_key(x) by {
        reveal(params_fit);
        if x.0 < g.params@.len() {
            let r = g.params@[x.0 as int];
            assert(ParamId(x.0 as int as nat) == x);
        }
    }
    assert forall|x: ParamId| #[trigger] f.params.contains_key(x) implies f.params[x].lo
        <= s.args.ints[x] <= f.params[x].hi by {
        reveal(params_fit);
        let r = g.params@[x.0 as int];
        assert(ParamId(x.0 as int as nat) == x);
    }
}

/// **Where buffer `b` of record `k` is**: on the device that the plan gives, inside its home, and
/// as far after the home's first byte as its first tile is after the start of the allocation. A
/// home on a GPU is the one that the path has there. The home of an inbox or a weight is a name of
/// the record's own.
pub proof fn lemma_buffer_at<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    k: int,
    b: BufferId,
)
    requires
        path_state(p, d),
        0 <= k < p.lists.2.len(),
        d.plans[p.lists.2[k].plan as int].frame.buffers.contains_key(b),
    ensures
        ({
            let (f, args) = (d.plans[p.lists.2[k].plan as int].frame, p.lists.2[k].args);
            let x = f.buffers[b];
            let i = allocation_homes_of(p, k)[x.alloc.0 as int] as int;
            let (h, now) = (homes_of(p, k)[i], p.homes.homes()[i]);
            &&& x.alloc.0 < allocation_homes_of(p, k).len() && i < p.homes.homes().len()
            &&& buffer_span(args, f, x) matches Some((lo, hi)) && 0 <= lo <= hi <= h.size && (
            x.first == 0 ==> lo == 0) && args.base[b] == (Addr {
                device: f.allocs[x.alloc].device,
                offset: h.first + lo,
            })
            &&& h.size == now.size && h.device == now.device || !is_source(now) && is_host(
                d.devices,
                f.allocs[x.alloc].device,
            )
            &&& !is_host(d.devices, f.allocs[x.alloc].device) ==> h == now
            &&& is_source(now) ==> p.names.start() <= h.first && h.first + h.size <= p.names.next()
                && h.first as int % NAME_ALIGN as int == 0
        }),
{
    let (raw, s) = (p.opened.1.raw, p.lists.2[k]);
    let q = s.plan as int;
    lemma_args_of(p, d, k);
    lemma_frame_den(raw, d, q);
    let (g, f, hs, at) = (
        raw.plans@[q].frame,
        d.plans[q].frame,
        homes_of(p, k),
        allocation_homes_of(p, k),
    );
    let c = b.0 as int;
    assert(BufferId(c as nat) == b);
    assert(buffer_placed(g, hs, at, s.args, c)) by {
        reveal(placed);
    }
    let a = g.buffers@[c].alloc as int;
    assert(f.buffers[b] == g.buffers@[c].den());
    assert(0 <= a < g.allocs@.len()) by {
        reveal(buffer_placed);
        reveal(buffer_wf);
    }
    assert(allocation_fits_range(g, hs, at, a) && at.len() == g.allocs@.len()) by {
        reveal(allocation_ranges_ok);
    }
    assert(f.allocs[AllocId(a as nat)] == g.allocs@[a].den());
    reveal(buffer_placed);
    reveal_with_fuel(tile_offset, 1);
    let i = at[a] as int;
    assert(range_of_record(raw, p.homes.homes()[i], hs[i], (p.names.start(), p.names.next())));
    lemma_host_row_den(raw, d, hs[i].device);
}

/// One home: it is a device's and has not changed, or it is an inbox's or a weight's and has a
/// name.
proof fn lemma_range_of_record(
    raw: DeploymentData,
    made: Seq<AllocationRange>,
    i: int,
    now: AllocationRange,
    h: AllocationRange,
    log: Seq<AllocationRange>,
    names: (int, int),
)
    requires
        0 <= i < made.len(),
        range_from_open(raw, made, made[i], h, names.0),
        now == made[i] || is_renamed_allocation_range(raw, made[i], now, names.0),
        is_source(made[i]) ==> names.0 <= h.first,
        allocation_ranges_below(made, names.0 - 1),
        names_in_order(log) && names_aligned(log) && allocation_ranges_below(
            log,
            names.1 - name_gap(),
        ),
        names.0 <= h.first ==> exists|c: int| 0 <= c < log.len() && h == #[trigger] log[c],
        h.device == made[i].device,
    ensures
        range_of_record(raw, now, h, names),
{
    reveal(range_from_open);
    reveal(allocation_ranges_below);
    if is_source(now) {
        assert(is_source(made[i]));
        let c = choose|c: int| 0 <= c < log.len() && h == #[trigger] log[c];
        assert(log[c].first + log[c].size <= names.1);
        assert(h.first as int % NAME_ALIGN as int == 0) by {
            reveal(names_aligned);
        }
        assert(made[i].first < names.0);
        assert(is_renamed_allocation_range(raw, made[i], h, names.0)) by {
            if host_row(raw, h.device) && exists|l: int|
                0 <= l < made.len() && h == #[trigger] made[l] {
                let l = choose|l: int| 0 <= l < made.len() && h == #[trigger] made[l];
                assert(made[l].first + made[l].size <= names.0 - 1);
            }
        }
    }
}

/// **The names of two records are in the order of the records**: an inbox or a weight of record
/// `k.0` ends below the start of every one of the later record `k.1`.
pub proof fn lemma_names_in_order<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    k: (int, int),
    a: (int, int),
)
    requires
        path_state(p, d),
        0 <= k.0 < k.1 < p.lists.2.len(),
        0 <= a.0 < allocation_homes_of(p, k.0).len() && 0 <= a.1 < allocation_homes_of(
            p,
            k.1,
        ).len(),
        is_source(p.homes.homes()[allocation_homes_of(p, k.0)[a.0] as int]) && is_source(
            p.homes.homes()[allocation_homes_of(p, k.1)[a.1] as int],
        ),
    ensures
        ({
            let (x, y) = (
                homes_of(p, k.0)[allocation_homes_of(p, k.0)[a.0] as int],
                homes_of(p, k.1)[allocation_homes_of(p, k.1)[a.1] as int],
            );
            x.first + x.size < y.first
        }),
{
    let (l, q, log) = (p.lists.2, p.placed, p.homes.log());
    let r = run_with_records(d, l);
    lemma_state(p, d);
    lemma_steps(d, l);
    lemma_args_of(p, d, k.0);
    lemma_args_of(p, d, k.1);
    assert(names_unique_to_records(r, q, log)) by {
        reveal(path_state);
        reveal(record_ranges_right);
    }
    assert(p.homes.follows(p.names)) by {
        reveal(path_state);
        reveal(names_right);
    }
    p.homes.lemma_follows(p.names);
    reveal(names_unique_to_records);
    let marks = choose|marks: Seq<int>| #[trigger] names_kept(r, q, NameLog { names: log, marks });
    let (at, at2) = (allocation_homes_of(p, k.0), allocation_homes_of(p, k.1));
    assert(r.invocations[k.0].plan == l[k.0].plan && r.invocations[k.1].plan == l[k.1].plan);
    assert((q.allocation_homes)(l[k.0].plan as int) == at && (q.allocation_homes)(
        l[k.1].plan as int,
    ) == at2) by {
        reveal(memory_of);
        let raw = p.opened.1.raw;
        assert(q.frames[l[k.0].plan as int] == raw.plans@[l[k.0].plan as int].frame
            && q.frames[l[k.1].plan as int] == raw.plans@[l[k.1].plan as int].frame);
    }
    reveal(names_kept);
    assert(named_between(
        log,
        marks[k.0],
        marks[k.0 + 1],
        (q.invocation_homes)(k.0),
        (q.allocation_homes)(r.invocations[k.0].plan as int),
        q.start,
    ));
    assert(named_between(
        log,
        marks[k.1],
        marks[k.1 + 1],
        (q.invocation_homes)(k.1),
        (q.allocation_homes)(r.invocations[k.1].plan as int),
        q.start,
    ));
    assert(marks[k.0 + 1] <= marks[k.1]);
    reveal(named_between);
    let (x, y) = (homes_of(p, k.0)[at[a.0] as int], homes_of(p, k.1)[at2[a.1] as int]);
    let c = choose|c: int|
        own_entry(marks[k.0], c) && c < marks[k.0 + 1] && 0 <= c < log.len() && x
            == #[trigger] log[c];
    let c2 = choose|c: int|
        own_entry(marks[k.1], c) && c < marks[k.1 + 1] && 0 <= c < log.len() && y
            == #[trigger] log[c];
    assert(c < c2);
    reveal(names_in_order);
    assert(log[c].first + log[c].size < log[c2].first);
}

/// Event `ev` of plan `q` is one copy from a host to a GPU: what the core calls an upload
/// (`is_upload`), stated for the plan alone.
// verus-lint: allow(no-new-open-spec): what is_upload says of one event, for a proof in another crate that has the event in hand
#[verifier::opaque]
pub open spec fn copies_up(d: Deployment, q: nat, ev: AtomicEvent) -> bool {
    &&& ev.launches.len() == 1 && peer_is_host(d, ev.launches[0]) && !is_host(
        d.devices,
        ev.launches[0].device,
    )
    &&& exists|w: int, b: BufferId|
        0 <= w < ev.writes.len() && #[trigger] cells_in(ev.writes[w].write_units, b) && !is_host(
            d.devices,
            buffer_device(d.plans[q as int].frame, b),
        )
}

/// **What an upload of record `k` read is one whole home**, home `e.2`: a staging slot on a host,
/// neither an inbox nor a weight. `at` is the event, a copy from the host to GPU `x`. Its
/// one call copies `e.0` to `e.1`, as the event's launch says for the record's arguments. The
/// launch determines which buffer the slot stands for, and the slot's length determines the home.
pub proof fn lemma_upload_slot<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    k: int,
    at: (int, int),
    x: int,
    m: Mem,
) -> (e: (DevRange, DevRange, int))
    requires
        path_state(p, d),
        0 <= k < p.next,
        0 <= at.0 < d.plans[p.lists.2[k].plan as int].units.len() && 0 <= at.1 < contract_of(
            d,
            p.lists.2[k].plan,
            at.0,
        ).events.len(),
        0 <= x < p.sides.devices().len(),
        launched_on(
            contract_of(d, p.lists.2[k].plan, at.0).events[at.1],
            p.sides.devices()[x].view().device,
        ),
        copies_up(d, p.lists.2[k].plan, contract_of(d, p.lists.2[k].plan, at.0).events[at.1]),
    ensures
        ({
            let (ev, now) = (contract_of(d, p.lists.2[k].plan, at.0).events[at.1], p.homes.homes());
            &&& packs(
                ev.launches,
                p.sides.devices()[x].view().device,
                p.lists.2[k].args,
                m,
                seq![copy_sent(B::copy_code(), seq![(e.0, e.1)])],
            )
            &&& e.0.len() > 0 ==> {
                &&& 0 <= e.2 < now.len() && host_row(p.opened.1.raw, now[e.2].device) && !is_source(
                    now[e.2],
                )
                &&& e.0.device() == DeviceId(now[e.2].device as nat) && e.0.base() == now[e.2].first
                    && e.0.len() == now[e.2].size
            }
        }),
{
    reveal(copies_up);
    let (raw, l, made, now, s) = (
        p.opened.1.raw,
        p.lists,
        p.homes.at_open(),
        p.homes.homes(),
        p.sides,
    );
    let q = l.2[k].plan;
    let ev = contract_of(d, q, at.0).events[at.1];
    let r = run_of(d, s, l.2);
    lemma_state(p, d);
    lemma_run_of(p, d);
    assert(runs_subs(r, l.2)) by {
        reveal(is_run_of_path);
        lemma_records_are(l.2, r);
        reveal(runs_subs);
    }
    assert(sent_whole(l.0, k));
    lemma_listed_number(p.host, s, l, d);
    lemma_planned_at(d, r, s, p.host, p.opened.0, l, k);
    let ws = l.0[k].ws;
    lemma_device_owner(s, x as usize);
    assert(s.devices().len() <= usize::MAX) by {
        s.lemma_owners_fit();
    }
    assert(has_item(ws, at.0, at.1, LogOwner::Device(x as usize))) by {
        reveal(built);
        assert(launched_on(ev, s.devices()[x].view().device));
    }
    let i = choose|i: int|
        0 <= i < ws.len() && (#[trigger] ws[i]).unit == at.0 && ws[i].local == at.1 && ws[i].owner
            == LogOwner::Device(x as usize);
    assert(built_item::<B, K>(d, r, s, p.host, k as nat, ws, i)) by {
        reveal(built);
    }
    lemma_item_parts(s, k as nat, ws[i]);
    let o = occurrence(k as nat, ws[i]);
    assert(event_of(d, r, o) == ev && r.invocations[o.step as int].plan == q);
    assert(is_upload(d, r, o)) by {
        reveal(is_upload);
        let (w, b) = choose|w: int, b: BufferId|
            0 <= w < ev.writes.len() && #[trigger] cells_in(ev.writes[w].write_units, b)
                && !is_host(d.devices, buffer_device(d.plans[q as int].frame, b));
        assert(cells_in(event_of(d, r, o).writes[w].write_units, b));
    }
    reveal(built_item);
    // The slot that a host unit of the record filled, or the host cache slot that an earlier record
    // filled, with the item that uses it.
    let (slot, dst, u) = match ws[i].work {
        Doing::RestoreCopy { src, dst } => (src, dst, i),
        _ => (
            ws[ws[i].work->Upload_fill as int].work->Host_dst,
            ws[i].work->Upload_dst,
            ws[i].work->Upload_fill as int,
        ),
    };
    assert(packs(
        ev.launches,
        s.devices()[x].view().device,
        l.2[k].args,
        m,
        seq![copy_sent(B::copy_code(), seq![(slot, dst)])],
    ));
    if slot.len() > 0 {
        lemma_item_uses(l.0, (k, u));
        let e = lemma_slot_home(raw, l.0, made, slot.addrs(), (k, u));
        lemma_whole_range(slot, made[e]);
        lemma_args_of(p, d, k);
        p.homes.lemma_fits(raw, q as int);
        assert(now.len() == made.len() && now[e] == made[e]) by {
            reveal(allocation_ranges_since_open);
            assert(now[e] == made[e] || is_renamed_allocation_range(
                raw,
                made[e],
                now[e],
                p.homes.first_name(),
            ));
        }
        (slot, dst, e)
    } else {
        (slot, dst, 0)
    }
}

/// A range with the same bytes as a home is the home's range.
proof fn lemma_whole_range(src: DevRange, h: AllocationRange)
    requires
        src.len() > 0,
        src.addrs() == allocation_bytes(h),
    ensures
        src.device() == DeviceId(h.device as nat) && src.base() == h.first && src.len() == h.size,
{
    let at = Addr { device: DeviceId(h.device as nat), offset: h.first as int };
    let first = src.addr();
    let last = addr_plus(first, src.len() - 1);
    assert(src.addrs().contains(first) && src.addrs().contains(last));
    assert(allocation_bytes(h).contains(first) && allocation_bytes(h).contains(last));
    let end = addr_plus(at, h.size - 1);
    assert(allocation_bytes(h).contains(at) && allocation_bytes(h).contains(end));
    assert(src.addrs().contains(at) && src.addrs().contains(end));
}

} // verus!
