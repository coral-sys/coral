//! **The host reads of the real session are the run's** (`lemma_reads_here`): the host read the
//! outbox of each record that has one once, the earlier record's first, with the code that the plan
//! has there, and out of the slot that the example's record hands its value over in. It follows
//! from the session's own clauses (`ExecutionParts::holds`), of every state of a session of this
//! deployment that submitted the example's records and has nothing on its way.
//!
//! | What is shown | From what |
//! |---|---|
//! | a read is the example's of its record, on the second host row | the plan's reads are planned (`read_planned`), and only the last unit runs on that host |
//! | each record that has one has it | its readback is an item of the record, and every outbox was read |
//! | the earlier record's is first | the reads of a row are listed in the order of its log, and a log is in the order of the events |
//! | its source is the record's outbox | the readback's call is the one that the plan's event sends |
//!
//! Which bytes came back is not said here (`ran::words_like`).
#[cfg(verus_keep_ghost)]
use super::deploy::*;
#[cfg(verus_keep_ghost)]
use super::fit::{lemma_packed, read_like, rows_like};
#[cfg(verus_keep_ghost)]
use super::fits::lemma_runs_on;
#[cfg(verus_keep_ghost)]
use super::host::range_of;
#[cfg(verus_keep_ghost)]
use super::is_run::OneParts;
#[cfg(verus_keep_ghost)]
use super::path_run::run_subs;
#[cfg(verus_keep_ghost)]
use super::plans::*;
#[cfg(verus_keep_ghost)]
use super::ran::lemma_is_slot;
#[cfg(verus_keep_ghost)]
use super::run::*;
#[cfg(verus_keep_ghost)]
use super::world::*;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::control::{
    item_lines::{lemma_event_item, lemma_item_copies, lemma_item_lines},
    planned::works_planned,
    PageReusePolicy,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::{
    for_reader::{lemma_host_code_no_copy, lemma_reads_for_reader, lemma_state_for_reader},
    groups::path_state,
    view::PathView,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::{
    kept::{submissions_numbered, LoggedHostRead},
    last_use::lemma_reads_in_order,
    lemma_device_owner, lemma_item_parts,
    listed::{lemma_read_listed_terms, listed, read_listed, host_reads_logged, reads_named},
    occurrence,
    reads_planned::{lemma_read_planned_terms, lemma_reads_planned_at},
    owner_id, Doing, LogOwner,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::sides::Sides;
#[cfg(verus_keep_ghost)]
use coral_kernel_host::fill::FillKernel;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::backend::{copy_sent, Backend};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::request::Served;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::{contract_of, is_host, launched_on, Deployment};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::*;
use vstd::prelude::*;

verus! {

/// What the lemmas below read of a path and of a run that has its records.
#[verifier::opaque]
pub open spec fn reads_path_facts<B: Backend>(p: PathView<B, FillKernel>, r: Run) -> bool {
    let (recs, reads, subs) = p.lists;
    &&& rows_like(p.sides) && subs == run_subs() && recs.len() == n_records()
    &&& r.invocations.len() == n_records() && forall|k: int|
        0 <= k < n_records() ==> (#[trigger] r.invocations[k]).plan == plan_of(k as nat)
            && r.invocations[k].args == run_args(k as nat)
    &&& listed(p.host, p.sides, p.lists, one_d()) && works_planned(
        one_d(),
        p.sides,
        p.host,
        p.opened.0,
        (recs, subs),
    )
    &&& forall|k: nat| #[trigger]
        has_read(k) ==> !(p.opened.0.spec_plans()[plan_of(
            k,
        ) as int].spec_plan_invocation_kind() is Copies)
}

/// The plan of a record whose value the host reads is no plan that only copies: that read is code
/// on a host.
pub proof fn lemma_read_no_copy<B: Backend>(p: PathView<B, FillKernel>, k: nat)
    requires
        path_state(p, one_d()) && has_read(k),
    ensures
        !(p.opened.0.spec_plans()[plan_of(k) as int].spec_plan_invocation_kind() is Copies),
{
    hide(one_d);
    lemma_runs_on();
    let (d, j) = (one_d(), read_event(k));
    lemma_read_unit(k);
    assert(event_right(d, j));
    reveal(event_right);
    assert(event_in(d, j).launches[0].device == DeviceId(2) && is_host(d.devices, DeviceId(2)));
    lemma_host_code_no_copy(p, d, plan_of(k) as int, (unit_of(j) as int, 0, 0));
}

/// The read of record `k` is a unit of it, on the reading host.
proof fn lemma_read_unit(k: nat)
    requires
        has_read(k),
    ensures
        k < n_records() && read_event(k) < n_events() && record_of(read_event(k)) == k && unit_of(
            read_event(k),
        ) < n_units(k),
        row_of(read_event(k)) == DeviceId(2),
{
}

/// Read `q` is the example's of a record that has one, on the second host row, with the plan's
/// code.
proof fn lemma_which_read<B: Backend>(p: PathView<B, FillKernel>, r: Run, q: int) -> (k: nat)
    requires
        reads_path_facts(p, r),
        0 <= q < p.lists.1.len(),
    ensures
        has_read(k),
        read_like(p.lists.1[q], k),
{
    hide(one_d);
    lemma_runs_on();
    reveal(reads_path_facts);
    let (d, s, x) = (one_d(), p.sides, p.lists.1[q]);
    let subs = p.lists.2;
    assert(reads_planned_here(p)) by {
        reveal(listed);
    }
    lemma_reads_planned_at(d, s, subs, p.lists.1, q);
    lemma_read_planned_terms(d, s, subs, x);
    let (k, u) = (x.at.step, x.at.unit);
    assert(subs[k as int].plan == plan_of(k));
    assert(u < n_units(k));
    let j = event_at(k, u);
    lemma_unit_at(k, u);
    assert(event_right(d, j));
    reveal(event_right);
    let h = s.hosts()[x.j as int].host();
    assert(event_in(d, j).launches[0].device == h);
    assert(is_read_at(j) && j == read_event(k));
    assert(h == DeviceId(2) && x.j == 1);
    k
}

/// The path's reads are planned, for this deployment.
spec fn reads_planned_here<B: Backend>(p: PathView<B, FillKernel>) -> bool {
    coral_runtime_runner::runner::record::reads_planned::reads_planned(
        one_d(),
        p.sides,
        p.lists.2,
        p.lists.1,
    )
}

/// Record `k`, if it has a read, has a readback: item `i`, of the unit that copies out.
proof fn lemma_readback<B: Backend>(p: PathView<B, FillKernel>, r: Run, k: nat) -> (i: int)
    requires
        reads_path_facts(p, r),
        has_read(k),
    ensures
        0 <= i < p.lists.0[k as int].ws.len() && p.lists.0[k as int].ws[i].work is Read,
        occurrence(k, p.lists.0[k as int].ws[i]) == ref_of(event_at(k, back_unit())),
{
    hide(one_d);
    lemma_runs_on();
    reveal(reads_path_facts);
    let (d, s) = (one_d(), p.sides);
    let (recs, reads, subs) = p.lists;
    let j = event_at(k, back_unit());
    lemma_unit_at(k, back_unit());
    assert(event_right(d, j));
    reveal(event_right);
    assert(submissions_numbered(recs)) by {
        reveal(listed);
    }
    assert(recs[k as int].k == k) by {
        reveal(submissions_numbered);
    }
    assert(subs[k as int].plan == plan_of(k) && subs[k as int].args == run_args(k));
    assert(r.invocations[k as int].plan == plan_of(k) && r.invocations[k as int].args == run_args(
        k,
    ));
    lemma_device_owner(s, 0);
    assert(launched_on(event_in(d, j), DeviceId(1))) by {
        assert(event_in(d, j).launches[0].device == DeviceId(1));
    }
    let i = lemma_event_item(
        d,
        s,
        (p.host, p.opened.0),
        (recs, subs),
        r,
        k as int,
        (back_unit() as int, 0, LogOwner::Device(0)),
    );
    let w = recs[k as int].ws[i];
    lemma_item_parts(s, k, w);
    lemma_item_copies(d, s, (p.host, p.opened.0), (recs, subs), (k as int, i));
    lemma_item_lines(d, s, (p.host, p.opened.0), (recs, subs), r, (k as int, i), run_mem(0));
    lemma_upload_unit(d, r, k, back_unit());
    i
}

/// Whether an event is an upload is said by its record's plan alone.
proof fn lemma_upload_unit(d: Deployment, r: Run, k: nat, u: nat)
    requires
        runs_on(d),
        k < n_records() && u < n_units(k),
        r.invocations.len() == n_records() && r.invocations[k as int].plan == plan_of(k),
    ensures
        is_upload(d, r, ref_of(event_at(k, u))) <==> is_upload_at(event_at(k, u)),
{
    let j = event_at(k, u);
    let r0 = Run { invocations: run_records(), ..r };
    lemma_unit_at(k, u);
    lemma_run_record(k);
    lemma_uploads(d, r0, j);
    assert(r0.invocations[k as int].plan == r.invocations[k as int].plan);
    assert(is_upload(d, r, ref_of(j)) == is_upload(d, r0, ref_of(j))) by {
        reveal(is_upload);
        assert(event_of(d, r, ref_of(j)) == event_of(d, r0, ref_of(j)));
    }
}

/// A readback of record `k` is the unit that copies out, on the GPU, and its call is the one that
/// the plan's event sends.
proof fn lemma_readback_sent<B: Backend>(p: PathView<B, FillKernel>, r: Run, k: nat, i: int)
    requires
        reads_path_facts(p, r),
        has_read(k),
        0 <= i < p.lists.0[k as int].ws.len() && p.lists.0[k as int].ws[i].work is Read,
    ensures
        ({
            let w = p.lists.0[k as int].ws[i].work;
            &&& w->Read_src.len() == w->Read_dst.len()
            &&& seq![copy_sent(B::copy_code(), seq![(w->Read_src, w->Read_dst)])] == part_sent(
                event_at(k, back_unit()),
            )
        }),
{
    hide(one_d);
    lemma_runs_on();
    reveal(reads_path_facts);
    let (d, s) = (one_d(), p.sides);
    let (recs, reads, subs) = p.lists;
    assert(submissions_numbered(recs)) by {
        reveal(listed);
    }
    assert(recs[k as int].k == k) by {
        reveal(submissions_numbered);
    }
    assert(subs[k as int].plan == plan_of(k) && subs[k as int].args == run_args(k));
    assert(r.invocations[k as int].plan == plan_of(k) && r.invocations[k as int].args == run_args(
        k,
    ));
    let w = recs[k as int].ws[i];
    let m = run_mem(0);
    lemma_item_copies(d, s, (p.host, p.opened.0), (recs, subs), (k as int, i));
    lemma_item_lines(d, s, (p.host, p.opened.0), (recs, subs), r, (k as int, i), m);
    lemma_item_parts(s, k, w);
    let u = w.unit as nat;
    let j = event_at(k, u);
    lemma_unit_at(k, u);
    assert(event_right(d, j));
    let e = event_in(d, j);
    assert(w.local == 0 && e.launches.len() == 1 && calls_as(e.launches[0], j)) by {
        reveal(event_right);
    }
    assert(occurrence(k, w) == ref_of(j) && event_of(d, r, ref_of(j)) == e);
    // One copy with a host at the other end is an upload or the copy out.
    assert(e.launches[0].peer is Some);
    lemma_upload_unit(d, r, k, u);
    assert(u == back_unit());
    assert(owner_id(s, w.owner) == row_of(j)) by {
        assert(parts(d, r, ref_of(j)).contains(owner_id(s, w.owner)));
    }
    lemma_packed(j, m, seq![copy_sent(B::copy_code(), seq![(w.work->Read_src, w.work->Read_dst)])]);
}

/// The source of read `q`, of record `k`, is the outbox that the example's record `k` hands its
/// value over in.
proof fn lemma_read_source<B: Backend>(p: PathView<B, FillKernel>, r: Run, q: int, k: nat)
    requires
        reads_path_facts(p, r),
        0 <= q < p.lists.1.len(),
        has_read(k),
        p.lists.1[q].at.step == k,
    ensures
        p.lists.1[q].src == range_of(outbox_of(k)),
{
    // Hidden: 222,891 with it, 297,507 without (dearest of four seeds).
    hide(one_d);
    let (s, x) = (p.sides, p.lists.1[q]);
    let (recs, reads, subs) = p.lists;
    assert(read_listed(s, recs, x) && submissions_numbered(recs)) by {
        reveal(reads_path_facts);
        reveal(listed);
        reveal(reads_named);
        assert(read_listed(s, recs, reads[q]));
    }
    let (k1, i) = lemma_read_listed_terms(s, recs, x);
    assert(recs[k1].k == k1) by {
        reveal(submissions_numbered);
    }
    assert(k1 == k);
    let w = recs[k as int].ws[i];
    lemma_readback_sent(p, r, k, i);
    let j = event_at(k, back_unit());
    lemma_unit_at(k, back_unit());
    let (src, dst) = (w.work->Read_src, w.work->Read_dst);
    let one = copy_sent(B::copy_code(), seq![(src, dst)]);
    let to = outbox_of(k);
    assert(seq![one][0] == part_sent(j)[0]);
    let (a, b) = (one.words, sent_of(j).words);
    assert(a == b);
    assert(a[1] == SlotWord::Ptr(Some(dst.addr())) && a[2] == SlotWord::Scalar(
        Some(src.len() as int),
        8,
    )) by {
        reveal(copy_sent);
        assert(seq![(src, dst)][0] == (src, dst));
    }
    assert(writes_slot(j) == Some(to));
    assert(b[1] == at_slot(to) && b[2] == SlotWord::Scalar(Some(slot_size(to) as int), 8));
    assert(dst.addr() == slot_addr(to) && src.len() == slot_size(to));
    lemma_is_slot(dst, outbox_of(k));
}

/// Of two reads, the one that is listed first is of the earlier record.
proof fn lemma_reads_apart<B: Backend>(p: PathView<B, FillKernel>, r: Run, q: int, q2: int)
    requires
        reads_path_facts(p, r),
        logs_ordered(r) && p.sides.logs_are(r.logs),
        0 <= q < q2 < p.lists.1.len(),
        p.lists.1[q].j == 1 && p.lists.1[q2].j == 1 && p.lists.1[q].n < p.lists.1[q2].n,
        p.lists.1[q].at.unit == p.lists.1[q2].at.unit && p.lists.1[q].at.local
            == p.lists.1[q2].at.local,
    ensures
        p.lists.1[q].at.step < p.lists.1[q2].at.step,
{
    let (s, x, y) = (p.sides, p.lists.1[q], p.lists.1[q2]);
    assert(host_reads_logged(s, p.lists.1)) by {
        reveal(reads_path_facts);
        reveal(listed);
    }
    reveal(host_reads_logged);
    assert(s.hosts().len() == 2) by {
        reveal(reads_path_facts);
    }
    let dev = s.hosts()[1].host();
    assert(r.logs.contains_key(dev) && r.logs[dev] == s.hosts()[1].log()) by {
        reveal(Sides::logs_are);
    }
    assert(logged(r.logs, dev, x.n as int, x.at) && logged(r.logs, dev, y.n as int, y.at)) by {
        reveal(entry_has);
    }
    assert(ref_lt(x.at, y.at)) by {
        reveal(logs_ordered);
    }
}

/// What the proof below has of the reads: each is of a record that has one, each such record has
/// one, and they are in the order of the records.
#[verifier::opaque]
spec fn reads_sorted(reads: Seq<LoggedHostRead>) -> bool {
    &&& forall|q: int| 0 <= q < reads.len() ==> has_read((#[trigger] reads[q]).at.step)
    &&& forall|k: nat| #[trigger]
        has_read(k) ==> exists|q: int| 0 <= q < reads.len() && (#[trigger] reads[q]).at.step == k
    &&& forall|a: int, b: int|
        0 <= a < b < reads.len() ==> (#[trigger] reads[a]).at.step < (#[trigger] reads[b]).at.step
}

/// Then read `q` is of the run's record: the records that have a read follow each other.
proof fn lemma_read_place(reads: Seq<LoggedHostRead>, q: int)
    requires
        reads_sorted(reads),
        0 <= q < n_reads(),
    ensures
        q < reads.len() && reads[q].at.step == read_record(q),
    decreases q,
{
    reveal(reads_sorted);
    let k = read_record(q);
    assert(has_read(k));
    let at = choose|a: int| 0 <= a < reads.len() && (#[trigger] reads[a]).at.step == k;
    assert forall|j: int| 0 <= j < q implies (#[trigger] reads[j]).at.step == read_record(j) && j
        < reads.len() by {
        lemma_read_place(reads, j);
    }
    if at < q {
        lemma_read_place(reads, at);
    }
    assert(q <= at);
    if q < at {
        assert(reads[q].at.step < reads[at].at.step);
        assert(has_read(reads[q].at.step));
        let j = reads[q].at.step - read_record(0);
        lemma_read_place(reads, j);
        assert(reads[j].at.step == reads[q].at.step);
        assert(reads[j].at.step < reads[q].at.step);
    }
}

/// And there is none after the last one.
proof fn lemma_reads_many(reads: Seq<LoggedHostRead>)
    requires
        reads_sorted(reads),
    ensures
        reads.len() == n_reads(),
{
    let n = n_reads() as int;
    lemma_read_place(reads, n - 1);
    if reads.len() > n {
        reveal(reads_sorted);
        assert(reads[n - 1].at.step < reads[n].at.step);
        assert(has_read(reads[n].at.step));
    }
}

/// **The session's reads are the run's**, each out of its record's outbox.
pub proof fn lemma_reads_here<P: PageReusePolicy, B: Backend, W>(x: OneParts<P, B, W>)
    requires
        x.holds() && !x.stopped,
        x.own.ghost_readouts().flights.len() == 0 && x.own.ghost_readouts().collected
            == n_records(),
        x.startup.d == one_d(),
        rows_like(x.path.sides) && x.path.lists.2 == run_subs(),
    ensures
        x.path.lists.1.len() == n_reads(),
        forall|q: int|
            0 <= q < n_reads() ==> read_like(#[trigger] x.path.lists.1[q], read_record(q))
                && x.path.lists.1[q].src == range_of(outbox_of(read_record(q))),
{
    hide(one_d);
    let p = x.path;
    let d = one_d();
    let (recs, reads, subs) = p.lists;
    x.lemma_holds();
    let w = choose|w: Served| #[trigger] x.is_run(w);
    x.lemma_run_says(w);
    x.lemma_at_rest();
    let r = w.r;
    lemma_state_for_reader(p, d);
    lemma_reads_for_reader(p, d);
    lemma_reads_in_order(p.sides, (recs, reads));
    assert(reads_path_facts(p, r)) by {
        assert forall|k: int| 0 <= k < n_records() implies (#[trigger] r.invocations[k]).plan
            == plan_of(k as nat) && r.invocations[k].args == run_args(k as nat) by {
            assert(run_subs()[k].plan == plan_of(k as nat) && run_subs()[k].args == run_args(
                k as nat,
            ));
        }
        assert forall|k: nat| #[trigger] has_read(k) implies !(p.opened.0.spec_plans()[plan_of(
            k,
        ) as int].spec_plan_invocation_kind() is Copies) by {
            lemma_read_no_copy(p, k);
        }
        reveal(reads_path_facts);
    }
    assert(rows_like(p.sides));
    assert(reads_sorted(reads)) by {
        assert forall|q: int| 0 <= q < reads.len() implies has_read(
            (#[trigger] reads[q]).at.step,
        ) by {
            let k = lemma_which_read(p, r, q);
        }
        assert forall|k: nat| #[trigger] has_read(k) implies exists|q: int|
            0 <= q < reads.len() && (#[trigger] reads[q]).at.step == k by {
            let i = lemma_readback(p, r, k);
            let q = choose|q: int|
                0 <= q < reads.len() && (#[trigger] reads[q]).rb.0 == occurrence(
                    k,
                    recs[k as int].ws[i],
                );
            lemma_read_step(p, r, q);
        }
        assert forall|a: int, b: int| 0 <= a < b < reads.len() implies (#[trigger] reads[a]).at.step
            < (#[trigger] reads[b]).at.step by {
            let ka = lemma_which_read(p, r, a);
            let kb = lemma_which_read(p, r, b);
            assert(p.lists.1[a].j == p.lists.1[b].j);
            assert(p.lists.1[a].n < p.lists.1[b].n) by {
                let l = (recs, reads);
                assert(l.1[a].j == l.1[b].j);
            }
            lemma_reads_apart(p, r, a, b);
        }
        reveal(reads_sorted);
    }
    lemma_reads_many(reads);
    assert forall|q: int| 0 <= q < n_reads() implies read_like(#[trigger] reads[q], read_record(q))
        && reads[q].src == range_of(outbox_of(read_record(q))) by {
        lemma_read_place(reads, q);
        let k = lemma_which_read(p, r, q);
        lemma_read_source(p, r, q, read_record(q));
    }
}

/// A read is of the record whose readback it reads.
proof fn lemma_read_step<B: Backend>(p: PathView<B, FillKernel>, r: Run, q: int)
    requires
        reads_path_facts(p, r),
        0 <= q < p.lists.1.len(),
    ensures
        p.lists.1[q].at.step == p.lists.1[q].rb.0.step,
{
    hide(one_d);
    let (s, recs, x) = (p.sides, p.lists.0, p.lists.1[q]);
    assert(read_listed(s, recs, x)) by {
        reveal(reads_path_facts);
        reveal(listed);
        reveal(reads_named);
        assert(read_listed(s, recs, p.lists.1[q]));
    }
    let (k, i) = lemma_read_listed_terms(s, recs, x);
    lemma_item_parts(s, recs[k].k, recs[k].ws[i]);
}

} // verus!
