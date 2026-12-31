//! **What the host rows of a session's state did fits the example** (`lemma_ran_fits`): at the
//! entry of each of their events, the work that the example says, from what the path's state says
//! of its own rows.
//!
//! A fill's work is the item's own: the ranges are those that its call was made with, the bytes are
//! the record's source. A read's bytes are what the device left in the outbox, which only the world
//! knows: `words_like` says that they are the two words that the session read.
#[cfg(verus_keep_ghost)]
use {
    coral_runtime_execution::session::control::PageReusePolicy,
    coral_runtime_execution::session::path::for_reader::{
        lemma_read_back_for_reader, lemma_unit_ran_for_reader,
    },
    coral_runtime_execution::session::path::groups::{hosts_ran, path_state, read_back},
    coral_runtime_execution::session::path::view::PathView,
    coral_runtime_execution::session::producer::lemma_captures_of,
    coral_runtime_runner::runner::record::{
        entry_matches_event,
        kept::{entries_placed, lemma_logged_entry},
        lemma_device_owner, lemma_host_owner, lemma_item_parts,
        listed::{lemma_listed_item, listed},
        log_of, owner_id, owner_in, Doing, LogOwner,
    },
    coral_runtime_runner::runner::sides::Sides,
    coral_kernel_host::fill::{fill_binds, fill_words, no_mem, FillKernel},
    coral_plan_ir::data::ContractData,
    coral_runtime_plugin::plugin::backend::{frame_args, Backend, DevRange},
    coral_runtime_plugin::plugin::host::read_sent,
    coral_spec::execution::plan_verifier::contract_of,
    coral_spec::execution::kernel_contract::*,
    coral_spec::execution::memory::*,
    coral_spec::execution::run::*,
    super::deploy::*,
    super::fit::*,
    super::fits::lemma_runs_on,
    super::host::*,
    super::is_run::{session_run, OneParts},
    super::like::*,
    super::plans::*,
    super::run::*,
    super::world::*,
    vstd::view::View as _,
};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::host::HostWorkEntry;
use vstd::prelude::*;

verus! {

/// **The words that came back**: read `q` was of its record's outbox, and returned the example's
/// bytes.
pub open spec fn words_like<B: Backend>(p: PathView<B, FillKernel>) -> bool {
    forall|q: int|
        0 <= q < n_reads() ==> read_back(
            p.sides,
            #[trigger] p.lists.1[q],
            bytes_in(read_event(read_record(q)), outbox_of(read_record(q))),
        ) && p.lists.1[q].src == range_of(outbox_of(read_record(q)))
}

/// A range that a call names as slot `k`, as long as the slot, is the slot.
pub proof fn lemma_is_slot(x: DevRange, k: nat)
    requires
        is_slot(k),
        x.addr() == slot_addr(k) && x.len() == slot_size(k),
    ensures
        x == range_of(k),
{
    lemma_range(k);
    x.lemma_ext(range_of(k));
}

/// The ranges that record `k`'s fill binds at the record's arguments, for a unit whose contract is
/// the plan's.
proof fn lemma_bound_ranges(k: nat, c: ContractData, src: DevRange, dst: DevRange)
    requires
        k < n_records() && is_fill_at(first_event(k)),
        c.den() == contract_of(one_d(), plan_of(k), 0),
        fill_binds(c, run_args(k), src, dst),
    ensures
        src == range_of(name_slot(k)) && dst == range_of(writes_slot(first_event(k))->0),
{
    hide(one_d);
    lemma_runs_on();
    let j = first_event(k);
    lemma_unit_at(k, 0);
    assert(event_right(one_d(), j));
    let (a, b) = (sent_of(j).words, fill_words(src, dst));
    assert(a == b) by {
        reveal(event_right);
        reveal(fill_binds);
        assert(received(event_in(one_d(), j).launches[0], run_args(k), no_mem()) == a);
    }
    assert(a[0] == b[0] && a[1] == b[1] && a[2] == b[2]);
    let (from, to) = (name_slot(k), writes_slot(j)->0);
    lemma_fill_slots(j);
    assert(a[0] == at_slot(from) && a[1] == at_slot(to) && a[2] == SlotWord::Scalar(
        Some(slot_size(to) as int),
        8,
    ));
    assert(src.len() == dst.len()) by {
        reveal(fill_binds);
    }
    lemma_is_slot(src, from);
    lemma_is_slot(dst, to);
}

/// The ranges of a fill that binds at record `k`'s arguments: the record's source, and its staging
/// slot.
proof fn lemma_fill_ranges<B: Backend>(
    p: PathView<B, FillKernel>,
    r: Run,
    k: nat,
    i: int,
    s: Submission,
    held: (Seq<ISet<Know>>, Seq<ISet<Know>>),
)
    requires
        path_facts(p, r),
        k < n_records() && 0 <= i < p.lists.0[k as int].ws.len()
            && p.lists.0[k as int].ws[i].work is Host,
        s is Op,
        ({
            let x = p.lists.0[k as int];
            entry_matches_event::<B, FillKernel>(
                p.host,
                (x.k, x.frame, x.ws),
                i,
                (p.sides.sid(), owner_id(p.sides, x.ws[i].owner), p.sides.uses_copy_stream()),
                s,
                held,
                x.left,
            )
        }),
    ensures
        p.lists.0[k as int].ws[i].work->Host_from.range() == range_of(name_slot(k)),
        p.lists.0[k as int].ws[i].work->Host_dst == range_of(writes_slot(first_event(k))->0),
{
    hide(one_d);
    let x = p.lists.0[k as int];
    let w = x.ws[i];
    lemma_fill_not_read(p, r, k, i);
    lemma_work_like(p, r, k, i);
    let (src, dst) = (w.work->Host_from.range(), w.work->Host_dst);
    let c = p.host.1[w.work->Host_unit as int].contract();
    assert(fill_binds(c, frame_args(x.frame), src, dst)) by {
        reveal(entry_matches_event);
    }
    assert(c.den() == contract_of(one_d(), plan_of(k), 0)) by {
        reveal(work_like);
    }
    lemma_bound_ranges(k, c, src, dst);
}

/// What a fill left is its slot's bytes in the example.
proof fn lemma_fill_bytes(k: nat)
    requires
        k < n_records() && is_fill_at(first_event(k)),
    ensures
        bytes_in(first_event(k), name_slot(k)) == bytes_in(
            first_event(k) + 1,
            writes_slot(first_event(k))->0,
        ),
{
    lemma_unit_at(k, 0);
    let (a, b) = (
        bytes_in(first_event(k), name_slot(k)),
        bytes_in(first_event(k) + 1, writes_slot(first_event(k))->0),
    );
    assert(a =~= b);
}

/// **The work at entry `n` of host row `row`**, which holds an event.
proof fn lemma_work_at<B: Backend>(
    p: PathView<B, FillKernel>,
    r: Run,
    row: usize,
    n: int,
    e: EventRef,
)
    requires
        path_facts(p, r) && words_like(p),
        row < 2 && 0 <= n < p.sides.hosts()[row as int].log().len(),
        entry_has(p.sides.hosts()[row as int].log()[n], e),
    ensures
        p.sides.hosts()[row as int].ran()[n] == work_of(index_of(e)),
{
    hide(one_d);
    let (recs, reads, subs) = p.lists;
    let (s, lr) = (p.sides, LogOwner::Host(row));
    assert(state_like(p) && s.inv() && listed(p.host, s, p.lists, one_d()) && hosts_ran(
        s,
        recs,
        reads,
    )) by {
        reveal(path_facts);
    }
    assert(entries_placed(p.host, s, recs, reads)) by {
        reveal(listed);
    }
    lemma_host_owner(s, row);
    let x = log_of(s, lr)[n];
    lemma_no_replay(p, r, lr, n);
    lemma_logged_entry(p.host, s, recs, reads, lr, n);
    reveal(entry_has);
    if exists|q: int, h: int|
        #![trigger recs[q].placed[h]]
        0 <= q < recs.len() && 0 <= h < recs[q].placed.len() && h < recs[q].held.len() && h
            < recs[q].ws.len() && recs[q].placed[h] == (lr, n as nat) && recs[q].ws[h].owner == lr
            && entry_matches_event::<B, FillKernel>(
            p.host,
            (recs[q].k, recs[q].frame, recs[q].ws),
            h,
            (s.sid(), owner_id(s, lr), s.uses_copy_stream()),
            x,
            recs[q].held[h],
            recs[q].left,
        ) {
        let (q, h) = choose|q: int, h: int|
            #![trigger recs[q].placed[h]]
            0 <= q < recs.len() && 0 <= h < recs[q].placed.len() && h < recs[q].held.len() && h
                < recs[q].ws.len() && recs[q].placed[h] == (lr, n as nat) && recs[q].ws[h].owner
                == lr && entry_matches_event::<B, FillKernel>(
                p.host,
                (recs[q].k, recs[q].frame, recs[q].ws),
                h,
                (s.sid(), owner_id(s, lr), s.uses_copy_stream()),
                x,
                recs[q].held[h],
                recs[q].left,
            );
        let k = q as nat;
        let w = recs[q].ws[h];
        assert(w.work is Host) by {
            lemma_listed_item(p.host, s, p.lists, one_d(), q, h);
        }
        lemma_item(p, r, k, h);
        lemma_fill_not_read(p, r, k, h);
        lemma_item_sent(p, r, k, h, x, recs[q].held[h]);
        lemma_unit_at(k, 0);
        assert(e == ref_of(first_event(k)) && index_of(e) == first_event(k));
        lemma_fill_ranges(p, r, k, h, x, recs[q].held[h]);
        lemma_fill_left(p, r, k, h);
        lemma_fill_bytes(k);
        assert(record_like(recs[k as int], k));
        lemma_unit_ran_for_reader(s, recs, reads, q, h);
        assert(recs[q].ws[h].work->Host_from@ == bytes_in(first_event(k), name_slot(k)));
    } else {
        let q = choose|q: int|
            #![trigger reads[q]]
            0 <= q < reads.len() && lr == LogOwner::Host(reads[q].j) && n == reads[q].n && x is Op
                && x->Op_at == reads[q].at && x->Op_sent == read_sent(reads[q].code);
        let k = read_record(q);
        assert(read_like(reads[q], k));
        lemma_read_event(q);
        lemma_read_back_for_reader(s, p.lists.1[q], bytes_in(read_event(k), outbox_of(k)));
    }
}

/// **The work of the host rows fits the example.** `r` is any run with the state's logs.
pub proof fn lemma_ran_fits<B: Backend>(p: PathView<B, FillKernel>, r: Run)
    requires
        path_state(p, one_d()),
        state_like(p) && words_like(p),
        steps_like(r),
        p.sides.logs_are(r.logs),
    ensures
        ran_fits(r, p.sides.ran()),
{
    hide(one_d);
    lemma_path_facts(p, r);
    let s = p.sides;
    assert(s.inv() && rows_like(s)) by {
        reveal(path_facts);
    }
    reveal(ran_fits);
    assert forall|x: DeviceId, n: int, e: EventRef| #[trigger]
        logged(r.logs, x, n, e) && (x.0 == 0 || x.0 == 2) implies s.ran().contains_key((x, n))
        && s.ran()[(x, n)] == work_of(index_of(e)) by {
        let row: usize = if x.0 == 0 {
            0
        } else {
            1
        };
        assert(s.hosts()[row as int].host() == x);
        assert(r.logs[x] == s.hosts()[row as int].log()) by {
            reveal(Sides::logs_are);
        }
        s.lemma_ran_at(row as int, n);
        lemma_work_at(p, r, row, n, e);
    }
}

/// **The values that the state's logs and host rows are read with**: what running code can compare,
/// or a call of the path promises.
pub open spec fn logs_values<P: PageReusePolicy, B: Backend, W>(x: OneParts<P, B, W>) -> bool {
    state_like(x.path) && words_like(x.path)
}

/// **The session's own run has logs that fit, and its host rows did the example's work.**
pub proof fn lemma_session_fits<P: PageReusePolicy, B: Backend, W>(x: OneParts<P, B, W>)
    requires
        path_state(x.path, one_d()),
        logs_values(x),
    ensures
        logs_fit(session_run(x)),
        ran_fits(session_run(x), x.path.sides.ran()),
{
    hide(one_d);
    let (p, r) = (x.path, session_run(x));
    lemma_path_facts(p, r);
    assert(p.sides.inv()) by {
        reveal(path_facts);
    }
    p.sides.lemma_owners_apart();
    p.sides.lemma_logs_self();
    lemma_captures_of(&p.sides, r);
    lemma_logs_fit(p, r);
    lemma_ran_fits(p, r);
}

} // verus!
