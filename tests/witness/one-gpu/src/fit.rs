//! **The logs of a session's state fit the example** (`lemma_logs_fit`): what `like::logs_fit` asks
//! of a run's logs, from what the path's state says of its own, whatever notes they have and
//! however their entries are numbered.
//!
//! The path's state says that every entry is an item of a listed record, a listed host read or a
//! note, that every item has its entry, that an item is its plan's event at its record's arguments,
//! and that an entry knows and waits for earlier events alone. `state_like` adds the values: the
//! three records, what each fill read, the two reads and the session's rows. What a replay holds is
//! `replays`'.
#[cfg(verus_keep_ghost)]
use {
    coral_runtime_execution::session::path::view::PathView,
    coral_runtime_execution::session::producer::captures_are,
    coral_runtime_execution::session::{
        control::{
            item_lines::{
                lemma_event_item, lemma_item_copies, lemma_item_lines, lemma_launch_sent,
            },
            planned::works_planned,
        },
        path::for_reader::{lemma_host_code_no_copy, lemma_state_for_reader},
        path::groups::{hosts_ran, path_state},
    },
    coral_runtime_runner::runner::sides::Sides,
    coral_runtime_runner::runner::{
        held::{lemma_log_run, tokens_inv, waits_backed, waits_name_earlier},
        order::logs::{lemma_logged_order, lemma_sides_in_order, logs_in_order, saws_list_nothing},
        record::{
            captures_of, entry_matches_event,
            built_of::{lemma_events_in_order_lines, lemma_owner_in_lines},
            events_in_order,
            kept::{
                entries_placed, lemma_logged_entry, lemma_logged_replay, lemma_submission_logged,
                submissions_logged, submissions_numbered, LoggedHostRead, InvocationSubmission,
            },
            lemma_device_owner, lemma_host_owner, lemma_item_parts,
            listed::{
                lemma_listed_entries, lemma_listed_item, listed, host_reads_logged, subs_fit,
            },
            log_of, occurrence, replay_of, replay_covers_event, owner_id, owner_in, Doing,
            LogOwner,
        },
    },
    coral_kernel_host::fill::FillKernel,
    coral_kernel_host::fill::{fill_binds, fill_runs, fill_words, no_mem, FillUnit},
    coral_plan_ir::data::LaunchData,
    coral_runtime_plugin::plugin::backend::Backend,
    coral_runtime_plugin::plugin::{
        backend::{copy_sent, frame_args, packs, staged_mem, DevRange, SlotView},
        host::read_sent,
    },
    coral_spec::execution::plan_verifier::{contract_of, is_host, launched_on},
    coral_spec::execution::kernel_contract::*,
    coral_spec::execution::memory::*,
    coral_spec::execution::run::*,
    super::deploy::*,
    super::fits::lemma_runs_on,
    super::host::*,
    super::like::*,
    super::plans::*,
    super::replays::*,
    super::run::*,
    super::world::*,
    vstd::view::View as _,
};
use vstd::prelude::*;

verus! {

/// The session's rows: the GPU, the host that fills and the host that reads.
pub open spec fn rows_like<B: Backend>(s: Sides<B>) -> bool {
    &&& s.devices().len() == 1 && s.devices()[0].view().device == DeviceId(1)
        && s.devices()[0].view().host == DeviceId(0)
    &&& s.hosts().len() == 2 && s.hosts()[0].host() == DeviceId(0) && s.hosts()[1].host()
        == DeviceId(2)
    &&& B::copy_code() == code(0xc0)
}

/// Record `k` went out whole, and its fill read the record's source.
pub open spec fn record_like(x: InvocationSubmission<'static>, k: nat) -> bool {
    &&& x.k == k && x.placed.len() == x.ws.len()
    &&& forall|i: int|
        0 <= i < x.ws.len() ==> ((#[trigger] x.ws[i]).work matches Doing::Host { from, .. }
            ==> from@ == bytes_in(first_event(k), name_slot(k)))
}

/// Read `x` is the host's read of record `k`.
pub open spec fn read_like(x: LoggedHostRead, k: nat) -> bool {
    x.j == 1 && x.at == ref_of(read_event(k)) && x.code == code(0xc2)
}

/// **The values of the state that its logs are read with.**
pub open spec fn state_like<B: Backend>(p: PathView<B, FillKernel>) -> bool {
    let (recs, reads, subs) = p.lists;
    &&& rows_like(p.sides)
    &&& recs.len() == n_records() && forall|k: int|
        0 <= k < n_records() ==> record_like(#[trigger] recs[k], k as nat)
    &&& subs.len() == n_records() && forall|k: int|
        0 <= k < n_records() ==> (#[trigger] subs[k]).plan == plan_of(k as nat) && subs[k].args
            == run_args(k as nat)
    &&& reads.len() == n_reads() && forall|q: int|
        0 <= q < n_reads() ==> read_like(#[trigger] reads[q], read_record(q))
}

/// The one launch of event `j`, packed on its row: the call that was made, at any memory.
pub proof fn lemma_packed(j: nat, m: Mem, ss: Seq<Sent>)
    requires
        j < n_events(),
        packs(event_in(one_d(), j).launches, row_of(j), run_args(record_of(j)), m, ss),
    ensures
        ss == part_sent(j),
{
    hide(one_d);
    lemma_runs_on();
    lemma_event_at(j);
    assert(event_right(one_d(), j));
    reveal(event_right);
    reveal(packs);
    let (ls, x, a, s) = (
        event_in(one_d(), j).launches,
        row_of(j),
        run_args(record_of(j)),
        sent_of(j),
    );
    let f = |i: int| ls[i].device == x;
    let all = Seq::new(ls.len(), |i: int| i);
    assert(launches_on(ls, x) =~= seq![0int]) by {
        reveal_with_fuel(Seq::filter, 2);
        assert(all.drop_last() =~= Seq::<int>::empty());
        assert(all.last() == 0 && f(0));
    }
    assert(received(ls[0], a, m) == s.words);
    assert(ss.len() == 1 && ss[0].code == ls[0].digest && ss[0].words == s.words);
    assert(ss[0].comm == comm_at(ls, 0));
    assert(ss[0].grid =~= s.grid) by {
        assert forall|g: int| 0 <= g < s.grid.len() implies ss[0].grid[g] == s.grid[g] by {
            assert(eval_affine(m, a, Seq::empty(), ls[0].grid[g]) == Some(s.grid[g]));
        }
    }
    assert(ss[0].block =~= s.block) by {
        assert forall|g: int| 0 <= g < s.block.len() implies ss[0].block[g] == s.block[g] by {
            assert(eval_affine(m, a, Seq::empty(), ls[0].block[g]) == Some(s.block[g]));
        }
    }
    assert(ss =~= seq![s]);
}

/// The state's own facts that the lemmas below read, out of the path's.
#[verifier::opaque]
pub open spec fn path_facts<B: Backend>(p: PathView<B, FillKernel>, r: Run) -> bool {
    let (recs, reads, subs) = p.lists;
    &&& runs_on(one_d()) && steps_like(r) && state_like(p)
    &&& p.sides.inv() && listed(p.host, p.sides, p.lists, one_d()) && works_planned(
        one_d(),
        p.sides,
        p.host,
        p.opened.0,
        (recs, subs),
    )
    &&& hosts_ran(p.sides, recs, reads)
    &&& forall|k: nat|
        k < n_records() ==> !(p.opened.0.spec_plans()[#[trigger] plan_of(
            k,
        ) as int].spec_plan_invocation_kind() is Copies)
}

/// **No record of the example is of a plan that only copies**: each has a fill or a host's read,
/// which is code on a host.
pub proof fn lemma_no_copy_plan<B: Backend>(p: PathView<B, FillKernel>, k: nat)
    requires
        path_state(p, one_d()) && k < n_records(),
    ensures
        !(p.opened.0.spec_plans()[plan_of(k) as int].spec_plan_invocation_kind() is Copies),
{
    hide(one_d);
    lemma_runs_on();
    let d = one_d();
    let u: nat = if is_fill_at(event_at(k, 0)) {
        0
    } else {
        (n_units(k) - 1) as nat
    };
    lemma_unit_at(k, u);
    let j = event_at(k, u);
    assert(event_right(d, j));
    reveal(event_right);
    assert(on_host(j) && is_host(d.devices, row_of(j)));
    assert(event_in(d, j).launches[0].device == row_of(j));
    lemma_host_code_no_copy(p, d, plan_of(k) as int, (u as int, 0, 0));
}

/// A state like the example's, under the path's own invariant, has those facts for a run with its
/// steps.
pub proof fn lemma_path_facts<B: Backend>(p: PathView<B, FillKernel>, r: Run)
    requires
        path_state(p, one_d()) && state_like(p) && steps_like(r),
    ensures
        path_facts(p, r),
{
    hide(one_d);
    lemma_runs_on();
    reveal(path_facts);
    lemma_state_for_reader(p, one_d());
    assert forall|k: nat| k < n_records() implies !(p.opened.0.spec_plans()[#[trigger] plan_of(
        k,
    ) as int].spec_plan_invocation_kind() is Copies) by {
        lemma_no_copy_plan(p, k);
    }
}

/// Item `i` of record `k`: the event that it is, and its row.
pub proof fn lemma_item<B: Backend>(p: PathView<B, FillKernel>, r: Run, k: nat, i: int)
    requires
        path_facts(p, r),
        k < n_records() && 0 <= i < p.lists.0[k as int].ws.len(),
    ensures
        ({
            let w = p.lists.0[k as int].ws[i];
            let j = event_at(k, w.unit as nat);
            &&& w.unit < n_units(k) && w.local == 0 && j < n_events() && record_of(j) == k
                && unit_of(j) == w.unit
            &&& occurrence(k, w) == ref_of(j) && owner_id(p.sides, w.owner) == row_of(j) && (
            w.work is Upload) == is_upload_at(j)
            &&& !(w.work is Keep) && !(w.work is RestoreCopy)
        }),
{
    hide(one_d);
    reveal(path_facts);
    let d = one_d();
    let (recs, reads, subs) = p.lists;
    let w = recs[k as int].ws[i];
    let u = w.unit as nat;
    lemma_run_record(k);
    assert(record_like(recs[k as int], k) && subs[k as int].plan == plan_of(k));
    lemma_item_lines(d, p.sides, (p.host, p.opened.0), (recs, subs), r, (k as int, i), run_mem(0));
    lemma_item_copies(d, p.sides, (p.host, p.opened.0), (recs, subs), (k as int, i));
    lemma_unit_at(k, u);
    let j = event_at(k, u);
    lemma_event_in(d, r, j);
    lemma_uploads(d, r, j);
    assert(event_right(d, j));
    reveal(event_right);
    lemma_item_parts(p.sides, k, w);
}

/// What the work of item `w` of record `k` is, at the example's event and arguments: its launches,
/// or the copy that they are packed to.
#[verifier::opaque]
pub open spec fn work_like<B: Backend>(p: PathView<B, FillKernel>, k: nat, i: int) -> bool {
    let ws = p.lists.0[k as int].ws;
    let j = event_at(k, ws[i].unit as nat);
    let (e, a, m) = (event_in(one_d(), j), run_args(k), run_mem(0));
    match ws[i].work {
        Doing::Launch(l) => l@.map_values(|x: LaunchData| x.den()) == e.launches,
        Doing::Upload { dst, fill } => {
            &&& fill < ws.len() && ws[fill as int].work is Host
                && ws[fill as int].work->Host_dst.len() == dst.len()
            &&& packs(
                e.launches,
                row_of(j),
                a,
                m,
                seq![copy_sent(B::copy_code(), seq![(ws[fill as int].work->Host_dst, dst)])],
            )
            &&& views_write_bytes(m, a, e.writes) == dst.addrs()
        },
        Doing::Read { src, dst } => packs(
            e.launches,
            row_of(j),
            a,
            m,
            seq![copy_sent(B::copy_code(), seq![(src, dst)])],
        ),
        Doing::Host { unit, .. } => p.host.1[unit as int].contract().den() == contract_of(
            one_d(),
            plan_of(k),
            ws[i].unit as int,
        ),
        // No plan of the example copies a chat.
        Doing::Keep { .. } | Doing::RestoreCopy { .. } => false,
    }
}

/// The path's state says that of each listed item.
pub proof fn lemma_work_like<B: Backend>(p: PathView<B, FillKernel>, r: Run, k: nat, i: int)
    requires
        path_facts(p, r),
        k < n_records() && 0 <= i < p.lists.0[k as int].ws.len(),
    ensures
        work_like(p, k, i),
        frame_args(p.lists.0[k as int].frame) == run_args(k) && p.lists.0[k as int].k == k,
{
    hide(one_d);
    lemma_item(p, r, k, i);
    reveal(path_facts);
    let d = one_d();
    let (recs, reads, subs) = p.lists;
    let x = recs[k as int];
    let w = x.ws[i];
    let j = event_at(k, w.unit as nat);
    lemma_run_record(k);
    assert(record_like(x, k) && subs[k as int].plan == plan_of(k) && subs[k as int].args
        == run_args(k));
    assert(frame_args(x.frame) == run_args(k)) by {
        reveal(listed);
        reveal(subs_fit);
        assert(subs[k as int].args == frame_args(recs[k as int].frame));
    }
    lemma_event_in(d, r, j);
    lemma_item_lines(d, p.sides, (p.host, p.opened.0), (recs, subs), r, (k as int, i), run_mem(0));
    let (e, m) = (event_in(d, j), run_mem(0));
    assert(r.invocations[k as int].args == run_args(k) && event_of(d, r, occurrence(x.k, w)) == e);
    if let Doing::Upload { dst, fill } = w.work {
        let ss = seq![copy_sent(B::copy_code(), seq![(x.ws[fill as int].work->Host_dst, dst)])];
        assert(packs(
            event_of(d, r, occurrence(x.k, w)).launches,
            owner_id(p.sides, w.owner),
            r.invocations[k as int].args,
            m,
            ss,
        ));
        assert(views_write_bytes(
            m,
            r.invocations[k as int].args,
            event_of(d, r, occurrence(x.k, w)).writes,
        ) == dst.addrs());
    }
    if let Doing::Read { src, dst } = w.work {
        let ss = seq![copy_sent(B::copy_code(), seq![(src, dst)])];
        assert(packs(
            event_of(d, r, occurrence(x.k, w)).launches,
            owner_id(p.sides, w.owner),
            r.invocations[k as int].args,
            m,
            ss,
        ));
    }
    reveal(work_like);
}

/// **What the call of item `i` of record `k` sent**: what the example says of its event.
pub proof fn lemma_item_sent<B: Backend>(
    p: PathView<B, FillKernel>,
    r: Run,
    k: nat,
    i: int,
    s: Submission,
    held: (Seq<ISet<Know>>, Seq<ISet<Know>>),
)
    requires
        path_facts(p, r),
        k < n_records() && 0 <= i < p.lists.0[k as int].ws.len(),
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
        ({
            let j = event_at(k, p.lists.0[k as int].ws[i].unit as nat);
            &&& s->Op_at == ref_of(j) && s->Op_sent == part_sent(j)
            &&& !is_upload_at(j) && !(p.lists.0[k as int].ws[i].work is Host)
                ==> s->Op_staged is None
        }),
{
    hide(one_d);
    lemma_item(p, r, k, i);
    lemma_work_like(p, r, k, i);
    reveal(work_like);
    let d = one_d();
    let x = p.lists.0[k as int];
    let w = x.ws[i];
    let j = event_at(k, w.unit as nat);
    let m = run_mem(0);
    let (ls, a) = (event_in(d, j).launches, run_args(k));
    match w.work {
        Doing::Launch(l) => {
            lemma_launch_sent::<B, FillKernel>(
                p.host,
                (x.k, x.frame, x.ws),
                i,
                (p.sides.sid(), owner_id(p.sides, w.owner), p.sides.uses_copy_stream()),
                (s, held, x.left),
                m,
            );
            lemma_packed(j, m, s->Op_sent);
        },
        Doing::Host { unit, from, dst, .. } => {
            assert(fill_binds(
                p.host.1[unit as int].contract(),
                frame_args(x.frame),
                from.range(),
                dst,
            )) by {
                reveal(entry_matches_event);
            }
            lemma_fill_not_read(p, r, k, i);
            lemma_fill_sent(p.host.1[unit as int], k, w.unit as nat, from.range(), dst);
        },
        _ => {},
    }
    assert(s->Op_at == ref_of(j)) by {
        reveal(entry_matches_event);
        reveal(entry_has);
    }
    reveal(entry_matches_event);
    if w.work is Upload || w.work is Read {
        lemma_packed(j, m, s->Op_sent);
    }
}

/// The call of a fill whose unit is the plan's and binds at the record's arguments.
proof fn lemma_fill_sent(u: FillUnit, k: nat, v: nat, src: DevRange, dst: DevRange)
    requires
        k < n_records() && v < n_units(k),
        u.contract().den() == contract_of(one_d(), plan_of(k), v as int),
        fill_binds(u.contract(), run_args(k), src, dst),
        unit_of(event_at(k, v)) == v && record_of(event_at(k, v)) == k,
    ensures
        seq![
            Sent {
                code: u.contract().den().events[0].launches[0].digest,
                words: fill_words(src, dst),
                grid: seq![],
                block: seq![],
                comm: None,
            },
        ] == part_sent(event_at(k, v)) || !on_host(event_at(k, v)),
{
    hide(one_d);
    lemma_runs_on();
    let j = event_at(k, v);
    lemma_unit_at(k, v);
    assert(event_right(one_d(), j));
    reveal(event_right);
    reveal(fill_binds);
    let l = event_in(one_d(), j).launches[0];
    assert(received(l, run_args(k), no_mem()) == sent_of(j).words);
    assert(sent_of(j).grid =~= seq![] && sent_of(j).block =~= seq![] || !on_host(event_at(k, v)));
}

/// **What fill `i` of record `k` left in its slot**: the bytes that it read.
pub proof fn lemma_fill_left<B: Backend>(p: PathView<B, FillKernel>, r: Run, k: nat, i: int)
    requires
        path_facts(p, r),
        k < n_records() && 0 <= i < p.lists.0[k as int].ws.len()
            && p.lists.0[k as int].ws[i].work is Host,
    ensures
        p.lists.0[k as int].left.get(i) == bytes_in(first_event(k), name_slot(k)),
{
    hide(one_d);
    lemma_item(p, r, k, i);
    reveal(path_facts);
    reveal(listed);
    reveal(submissions_numbered);
    let (recs, reads, subs) = p.lists;
    let x = recs[k as int];
    let (s, w) = (p.sides, x.ws[i]);
    assert(record_like(x, k));
    lemma_submission_logged(s, recs, k as int, i);
    lemma_fill_on_host(p, r, k, i);
    let (owner, n) = (w.owner, x.placed[i].1 as int);
    let e = log_of(s, owner)[n];
    lemma_logged_entry(p.host, s, recs, reads, owner, n);
    reveal(entry_has);
    // No read is this occurrence: a read is of unit 5, and no item is.
    if exists|q: int|
        #![trigger reads[q]]
        0 <= q < reads.len() && owner == LogOwner::Host(reads[q].j) && n == reads[q].n && e is Op
            && e->Op_at == reads[q].at && e->Op_sent == read_sent(reads[q].code) {
        let q = choose|q: int|
            #![trigger reads[q]]
            0 <= q < reads.len() && owner == LogOwner::Host(reads[q].j) && n == reads[q].n
                && e is Op && e->Op_at == reads[q].at && e->Op_sent == read_sent(reads[q].code);
        assert(read_like(reads[q], read_record(q)));
        lemma_read_event(q);
        lemma_host_owner(s, 1);
        assert(row_of(event_at(k, w.unit as nat)) == DeviceId(2));
        lemma_fill_not_read(p, r, k, i);
        assert(false);
    }
    let (q, h) = choose|q: int, h: int|
        #![trigger recs[q].placed[h]]
        0 <= q < recs.len() && 0 <= h < recs[q].placed.len() && h < recs[q].held.len() && h
            < recs[q].ws.len() && recs[q].placed[h] == (owner, n as nat) && recs[q].ws[h].owner
            == owner && entry_matches_event::<B, FillKernel>(
            p.host,
            (recs[q].k, recs[q].frame, recs[q].ws),
            h,
            (s.sid(), owner_id(s, owner), s.uses_copy_stream()),
            e,
            recs[q].held[h],
            recs[q].left,
        );
    reveal(entry_matches_event);
    assert(record_like(recs[q], q as nat));
    assert(occurrence(recs[q].k, recs[q].ws[h]) == occurrence(k, w)) by {
        if e is Replay {
            lemma_no_replay(p, r, owner, n);
        }
    }
    lemma_item(p, r, q as nat, h);
    lemma_item_parts(s, k, w);
    lemma_item_parts(s, q as nat, recs[q].ws[h]);
    assert(q == k);
    lemma_listed_entries(p.host, s, p.lists, one_d());
    assert(events_in_order(x.k, x.ws));
    lemma_events_in_order_lines(x.k, x.ws);
    if h < i {
        assert(ref_lt(occurrence(k, x.ws[h]), occurrence(k, x.ws[i])) || x.ws[h].owner
            != x.ws[i].owner);
    } else if i < h {
        assert(ref_lt(occurrence(k, x.ws[i]), occurrence(k, x.ws[h])) || x.ws[h].owner
            != x.ws[i].owner);
    }
    assert(h == i);
    if e is Replay {
        lemma_no_replay(p, r, owner, n);
    }
    let unit = w.work->Host_unit;
    let sv = choose|sv: SlotView|
        sv.range == w.work->Host_dst && sv.bytes == x.left.get(i) && #[trigger] fill_runs(
            w.work->Host_from@,
            sv,
        );
    assert(sv.bytes == w.work->Host_from@);
}

/// A fill's row is a host's.
proof fn lemma_fill_on_host<B: Backend>(p: PathView<B, FillKernel>, r: Run, k: nat, i: int)
    requires
        path_facts(p, r),
        k < n_records() && 0 <= i < p.lists.0[k as int].ws.len()
            && p.lists.0[k as int].ws[i].work is Host,
    ensures
        p.lists.0[k as int].ws[i].owner is Host,
{
    hide(one_d);
    lemma_item(p, r, k, i);
    lemma_fill_not_read(p, r, k, i);
    reveal(path_facts);
    reveal(listed);
    lemma_listed_item(p.host, p.sides, p.lists, one_d(), k as int, i);
    lemma_item_parts(p.sides, k, p.lists.0[k as int].ws[i]);
    lemma_device_owner(p.sides, 0);
}

/// No entry of a host row is a replay: a host captures nothing.
pub proof fn lemma_no_replay<B: Backend>(
    p: PathView<B, FillKernel>,
    r: Run,
    owner: LogOwner,
    n: int,
)
    requires
        path_facts(p, r),
        owner_in(p.sides, owner) && owner is Host,
        0 <= n < log_of(p.sides, owner).len(),
    ensures
        !(log_of(p.sides, owner)[n] is Replay),
{
    hide(one_d);
    reveal(path_facts);
    reveal(listed);
    if log_of(p.sides, owner)[n] is Replay {
        let q = lemma_logged_replay(p.host, p.sides, p.lists.0, p.lists.1, owner, n);
        reveal(replay_covers_event);
        reveal(replay_of);
        lemma_owner_in_lines(p.sides, owner);
        match owner {
            LogOwner::Device(x) => lemma_device_owner(p.sides, x),
            LogOwner::Host(x) => lemma_host_owner(p.sides, x),
        }
        assert(captures_of(p.sides, owner) == IMap::<nat, RecordedGraph>::empty());
    }
}

/// A fill is no unit of the reading row.
pub proof fn lemma_fill_not_read<B: Backend>(p: PathView<B, FillKernel>, r: Run, k: nat, i: int)
    requires
        path_facts(p, r),
        k < n_records() && 0 <= i < p.lists.0[k as int].ws.len()
            && p.lists.0[k as int].ws[i].work is Host,
    ensures
        p.lists.0[k as int].ws[i].unit == 0 && is_fill_at(event_at(k, 0)),
{
    hide(one_d);
    lemma_item(p, r, k, i);
    reveal(path_facts);
    reveal(listed);
    let x = p.lists.0[k as int];
    let w = x.ws[i];
    let u = w.unit as nat;
    let j = event_at(k, u);
    lemma_unit_at(k, u);
    // The fill's row is the host's that fills, whose units are unit 0.
    lemma_listed_item(p.host, p.sides, p.lists, one_d(), k as int, i);
    match w.owner {
        LogOwner::Device(x) => lemma_device_owner(p.sides, x),
        LogOwner::Host(x) => lemma_host_owner(p.sides, x),
    }
    assert(owner_id(p.sides, w.owner) == row_of(j));
}

/// **What the logs' own order and tokens give**: with each entry's call right and each event's
/// entry there, the logs fit.
proof fn lemma_fit_from(r: Run)
    requires
        forall|x: DeviceId, n: int|
            #![trigger r.logs[x][n]]
            r.logs.contains_key(x) && 0 <= n < r.logs[x].len() ==> entry_fits(r, r.logs[x][n], x),
        forall|e: EventRef, x: DeviceId| #[trigger]
            run_part(e, x) ==> exists|n: int| #[trigger] logged(r.logs, x, n, e),
        logs_in_order(r) && tokens_ok(r) && waits_name_earlier(r) && waits_backed(r),
    ensures
        logs_fit(r),
{
    reveal(logs_fit);
    reveal(tokens_ok);
    reveal(waits_name_earlier);
    reveal(waits_backed);
    reveal(knew_done);
    assert forall|y: DeviceId, n0: int, e: EventRef| #[trigger]
        logged(r.logs, y, n0, e) implies run_part(e, y) by {
        reveal(entry_has);
        assert(entry_fits(r, r.logs[y][n0], y));
    }
    assert forall|x: DeviceId, n: int, n2: int, e: EventRef, e2: EventRef|
        n < n2 && #[trigger] logged(r.logs, x, n, e) && #[trigger] logged(
            r.logs,
            x,
            n2,
            e2,
        ) implies ref_lt(e, e2) by {
        lemma_logged_order(r, x, n, n2, e, e2);
    }
    assert forall|x: DeviceId, n: int, e: EventRef, y: DeviceId| #[trigger]
        knew_done(r, x, n, e, y) implies run_part(e, y) by {
        let num = choose|num: nat| #[trigger] knew(r, x, n, Know::Done(r.sid, num, e, y));
        assert(knew(r, x, n, Know::Done(r.sid, num, e, y)));
        let n0 = choose|n0: int| #[trigger]
            logged(r.logs, y, n0, e) && entry_num(r.logs[y][n0]) == num;
        assert(logged(r.logs, y, n0, e));
    }
    assert forall|x: DeviceId, n: int, n2: int, e: EventRef, y: DeviceId, e2: EventRef|
        n <= n2 && #[trigger] knew_done(r, x, n, e, y) && #[trigger] logged(
            r.logs,
            x,
            n2,
            e2,
        ) implies ref_lt(e, e2) by {
        let num = choose|num: nat| #[trigger] knew(r, x, n, Know::Done(r.sid, num, e, y));
        assert(knew(r, x, n, Know::Done(r.sid, num, e, y)));
    }
    assert forall|x: DeviceId, n: int, e: EventRef, y: DeviceId, e2: EventRef| #[trigger]
        logged(r.logs, x, n, e2) && #[trigger] entry_waits(r.logs[x][n]).contains(
            Wait::Device(e, y),
        ) implies run_part(e, y) && ref_lt(e, e2) by {
        assert(ref_lt(wait_ref(Wait::Device(e, y)), e2));
        let num = choose|num: nat| #[trigger] knew(r, x, n, Know::Submitted(r.sid, num, e, y));
        assert(knew(r, x, n, Know::Submitted(r.sid, num, e, y)));
        let n0 = choose|n0: int| #[trigger]
            logged(r.logs, y, n0, e) && entry_num(r.logs[y][n0]) == num;
        assert(logged(r.logs, y, n0, e));
    }
}

/// The bytes that upload `j` staged: what its record's source held.
proof fn lemma_staged(k: nat, dst: DevRange)
    requires
        k < n_records() && is_upload_at(event_at(k, 1)),
        ({
            let e = event_in(one_d(), event_at(k, 1));
            views_write_bytes(run_mem(0), run_args(k), e.writes) == dst.addrs()
        }),
        dst.len() == slot_size(writes_slot(event_at(k, 1))->0),
    ensures
        Some(staged_mem(dst, bytes_in(first_event(k), name_slot(k)))) == staged_of(event_at(k, 1)),
{
    hide(one_d);
    lemma_runs_on();
    let j = event_at(k, 1);
    lemma_unit_at(k, 1);
    assert(event_right(one_d(), j));
    reveal(event_right);
    let to = writes_slot(j)->0;
    let b = bytes_in(first_event(k), name_slot(k));
    assert(dst.addrs() == stores_of(j));
    lemma_range(to);
    assert(dst.addrs() =~= slot_bytes(to)) by {
        assert(stores_of(j) =~= slot_bytes(to));
    }
    assert(dst.device() == slot_row(to) && dst.base() == slot_first(to)) by {
        assert(dst.addrs().contains(dst.addr()));
        assert(slot_bytes(to).contains(slot_addr(to)));
        assert(in_slot(dst.addr(), to));
        assert(dst.addrs().contains(slot_addr(to)));
    }
    let (x, y) = (staged_mem(dst, b), staged_of(j)->Some_0);
    assert(x.bytes =~= y.bytes) by {
        assert forall|q: Addr| #[trigger] x.bytes.contains_key(q) implies x.bytes[q]
            == y.bytes[q] by {
            assert(in_slot(q, to));
            let o = (q.offset - slot_first(to)) as nat;
            lemma_slot_of(q, to);
            assert(b[o as int] == held_byte(first_event(k), name_slot(k), o));
        }
    }
}

/// An entry of a listed item is the example's call of its event.
proof fn lemma_item_fits<B: Backend>(
    p: PathView<B, FillKernel>,
    r: Run,
    k: nat,
    i: int,
    s: Submission,
    held: (Seq<ISet<Know>>, Seq<ISet<Know>>),
)
    requires
        path_facts(p, r),
        k < n_records() && 0 <= i < p.lists.0[k as int].ws.len(),
        s is Op,
        p.lists.0[k as int].ws[i].work is Host ==> s->Op_staged is None,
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
        entry_fits(r, s, owner_id(p.sides, p.lists.0[k as int].ws[i].owner)),
{
    hide(one_d);
    lemma_item(p, r, k, i);
    lemma_item_sent(p, r, k, i, s, held);
    let x = p.lists.0[k as int];
    let w = x.ws[i];
    let j = event_at(k, w.unit as nat);
    lemma_unit_at(k, w.unit as nat);
    assert(run_part(ref_of(j), row_of(j)) && index_of(ref_of(j)) == j);
    if w.work is Upload {
        let (d, dst, fill) = (one_d(), w.work->Upload_dst, w.work->Upload_fill as int);
        lemma_work_like(p, r, k, i);
        reveal(work_like);
        lemma_fill_left(p, r, k, fill);
        assert(entry_matches_event::<B, FillKernel>(
            p.host,
            (x.k, x.frame, x.ws),
            i,
            (p.sides.sid(), owner_id(p.sides, w.owner), p.sides.uses_copy_stream()),
            s,
            held,
            x.left,
        ));
        reveal(entry_matches_event);
        let b = bytes_in(first_event(k), name_slot(k));
        assert(s->Op_staged == Some(staged_mem(dst, b)) && b.len() == dst.len());
        assert(views_write_bytes(run_mem(0), run_args(k), event_in(d, j).writes) == dst.addrs());
        lemma_staged(k, dst);
    }
}

/// An entry of row `owner` that is a call: one of an item, or the host's read of a record.
proof fn lemma_op_fits<B: Backend>(p: PathView<B, FillKernel>, r: Run, owner: LogOwner, n: int)
    requires
        path_facts(p, r) && p.sides.logs_are(r.logs) && captures_are(&p.sides, r),
        owner_in(p.sides, owner),
        0 <= n < log_of(p.sides, owner).len() && log_of(p.sides, owner)[n] is Op,
    ensures
        entry_fits(r, log_of(p.sides, owner)[n], owner_id(p.sides, owner)),
{
    hide(one_d);
    let (recs, reads, subs) = p.lists;
    let (s, e) = (p.sides, log_of(p.sides, owner)[n]);
    assert(p.sides.inv() && listed(p.host, p.sides, p.lists, one_d()) && state_like(p)) by {
        reveal(path_facts);
    }
    assert(entries_placed(p.host, s, recs, reads)) by {
        reveal(listed);
    }
    lemma_logged_entry(p.host, s, recs, reads, owner, n);
    lemma_owner_in_lines(s, owner);
    match owner {
        LogOwner::Device(x) => lemma_device_owner(s, x),
        LogOwner::Host(x) => lemma_host_owner(s, x),
    }
    s.lemma_logs_kept();
    if exists|q: int, h: int|
        #![trigger recs[q].placed[h]]
        0 <= q < recs.len() && 0 <= h < recs[q].placed.len() && h < recs[q].held.len() && h
            < recs[q].ws.len() && recs[q].placed[h] == (owner, n as nat) && recs[q].ws[h].owner
            == owner && entry_matches_event::<B, FillKernel>(
            p.host,
            (recs[q].k, recs[q].frame, recs[q].ws),
            h,
            (s.sid(), owner_id(s, owner), s.uses_copy_stream()),
            e,
            recs[q].held[h],
            recs[q].left,
        ) {
        let (q, h) = choose|q: int, h: int|
            #![trigger recs[q].placed[h]]
            0 <= q < recs.len() && 0 <= h < recs[q].placed.len() && h < recs[q].held.len() && h
                < recs[q].ws.len() && recs[q].placed[h] == (owner, n as nat) && recs[q].ws[h].owner
                == owner && entry_matches_event::<B, FillKernel>(
                p.host,
                (recs[q].k, recs[q].frame, recs[q].ws),
                h,
                (s.sid(), owner_id(s, owner), s.uses_copy_stream()),
                e,
                recs[q].held[h],
                recs[q].left,
            );
        if recs[q].ws[h].work is Host {
            lemma_fill_not_read(p, r, q as nat, h);
            lemma_item(p, r, q as nat, h);
            lemma_item_parts(s, q as nat, recs[q].ws[h]);
            assert(owner_id(s, owner) == DeviceId(0));
            assert(owner is Host);
        }
        lemma_item_fits(p, r, q as nat, h, e, recs[q].held[h]);
    } else {
        let q = choose|q: int|
            #![trigger reads[q]]
            0 <= q < reads.len() && owner == LogOwner::Host(reads[q].j) && n == reads[q].n
                && e is Op && e->Op_at == reads[q].at && e->Op_sent == read_sent(reads[q].code);
        assert(read_like(reads[q], read_record(q)));
        lemma_read_event(q);
        assert(e->Op_sent =~= part_sent(read_event(read_record(q))));
    }
}

/// **Each entry of row `owner`** is the example's call, or a note.
proof fn lemma_entry_fits<B: Backend>(p: PathView<B, FillKernel>, r: Run, owner: LogOwner, n: int)
    requires
        path_facts(p, r) && p.sides.logs_are(r.logs) && captures_are(&p.sides, r),
        owner_in(p.sides, owner),
        0 <= n < log_of(p.sides, owner).len(),
    ensures
        entry_fits(r, log_of(p.sides, owner)[n], owner_id(p.sides, owner)),
{
    hide(one_d);
    let (recs, reads, subs) = p.lists;
    let (s, e) = (p.sides, log_of(p.sides, owner)[n]);
    assert(p.sides.inv() && listed(p.host, p.sides, p.lists, one_d()) && state_like(p)) by {
        reveal(path_facts);
    }
    assert(entries_placed(p.host, s, recs, reads)) by {
        reveal(listed);
    }
    lemma_logged_entry(p.host, s, recs, reads, owner, n);
    lemma_owner_in_lines(s, owner);
    match owner {
        LogOwner::Device(x) => lemma_device_owner(s, x),
        LogOwner::Host(x) => lemma_host_owner(s, x),
    }
    s.lemma_logs_kept();
    if e is Saw {
        s.lemma_logs_are_logs(r.logs);
        reveal(saws_list_nothing);
        reveal(Sides::logs_are);
        assert(r.logs.contains_key(owner_id(s, owner)) && r.logs[owner_id(s, owner)][n] == e);
    }
    if e is Replay {
        lemma_replay_fits(p, r, owner, n);
    }
    if e is Op {
        lemma_op_fits(p, r, owner, n);
    }
}

/// The item of unit `v`, which the GPU runs: the upload, the second unit, or any that is neither
/// the fill nor the host's read.
proof fn lemma_unit_item<B: Backend>(p: PathView<B, FillKernel>, r: Run, k: nat, v: nat) -> (i: int)
    requires
        path_facts(p, r),
        k < n_records() && v < n_units(k),
        v == 1 || !is_fill_at(event_at(k, v)) && !is_read_at(event_at(k, v)),
    ensures
        0 <= i < p.lists.0[k as int].ws.len() && p.lists.0[k as int].ws[i].unit == v,
{
    hide(one_d);
    reveal(path_facts);
    let d = one_d();
    let (recs, reads, subs) = p.lists;
    let j = event_at(k, v);
    lemma_unit_at(k, v);
    lemma_run_record(k);
    lemma_event_in(d, r, j);
    lemma_device_owner(p.sides, 0);
    assert(record_like(recs[k as int], k) && subs[k as int].plan == plan_of(k)
        && subs[k as int].args == run_args(k));
    assert(event_right(d, j));
    reveal(event_right);
    assert(d.plans[plan_of(k) as int].units.len() == n_units(k));
    assert(launched_on(event_in(d, j), DeviceId(1))) by {
        assert(event_in(d, j).launches[0].device == DeviceId(1));
    }
    lemma_event_item(
        d,
        p.sides,
        (p.host, p.opened.0),
        (recs, subs),
        r,
        k as int,
        (v as int, 0, LogOwner::Device(0)),
    )
}

/// The item of the fill that the upload `i` names.
proof fn lemma_upload_fill<B: Backend>(p: PathView<B, FillKernel>, r: Run, k: nat, i: int) -> (f:
    int)
    requires
        path_facts(p, r),
        k < n_records() && 0 <= i < p.lists.0[k as int].ws.len() && p.lists.0[k as int].ws[i].unit
            == 1 && is_upload_at(event_at(k, 1)),
    ensures
        0 <= f < p.lists.0[k as int].ws.len() && p.lists.0[k as int].ws[f].unit == 0,
{
    hide(one_d);
    reveal(path_facts);
    let d = one_d();
    let (recs, reads, subs) = p.lists;
    lemma_unit_at(k, 1);
    lemma_run_record(k);
    lemma_item(p, r, k, i);
    assert(record_like(recs[k as int], k) && subs[k as int].plan == plan_of(k)
        && subs[k as int].args == run_args(k));
    lemma_item_lines(d, p.sides, (p.host, p.opened.0), (recs, subs), r, (k as int, i), run_mem(0));
    let f = recs[k as int].ws[i].work->Upload_fill as int;
    lemma_fill_not_read(p, r, k, f);
    f
}

/// **Each event of the example has its entry**, on its row.
pub proof fn lemma_event_logged<B: Backend>(
    p: PathView<B, FillKernel>,
    r: Run,
    k: nat,
    u: nat,
) -> (at: (LogOwner, int))
    requires
        path_facts(p, r),
        k < n_records() && u < n_units(k),
    ensures
        owner_in(p.sides, at.0) && owner_id(p.sides, at.0) == row_of(event_at(k, u)),
        0 <= at.1 < log_of(p.sides, at.0).len() && entry_has(
            log_of(p.sides, at.0)[at.1],
            ref_of(event_at(k, u)),
        ),
{
    // Hidden: 156,112 with it, 161,308 without (dearest of four seeds).
    hide(one_d);
    let (recs, reads, subs) = p.lists;
    let s = p.sides;
    let j = event_at(k, u);
    lemma_unit_at(k, u);
    reveal(entry_has);
    assert(state_like(p)) by {
        reveal(path_facts);
    }
    assert(submissions_logged(s, recs) && host_reads_logged(s, reads)) by {
        reveal(path_facts);
        reveal(listed);
    }
    if is_read_at(j) {
        let q = lemma_read_at(j);
        let x = reads[q];
        assert(read_like(x, k));
        reveal(host_reads_logged);
        assert(reads[q] == x);
        lemma_host_owner(s, 1);
        return (LogOwner::Host(1), x.n as int);
    }
    // The item of the unit; a fill's is the one that its upload names.

    let f: int = if is_fill_at(j) {
        lemma_unit_at(k, 1);
        let i = lemma_unit_item(p, r, k, 1);
        lemma_upload_fill(p, r, k, i)
    } else {
        lemma_unit_item(p, r, k, u)
    };
    lemma_item(p, r, k, f);
    lemma_submission_logged(s, recs, k as int, f);
    (recs[k as int].ws[f].owner, recs[k as int].placed[f].1 as int)
}

/// **The logs of a state like the example's fit it**, whatever notes and numbers they have. `r` is
/// any run with the state's logs and its session.
pub proof fn lemma_logs_fit<B: Backend>(p: PathView<B, FillKernel>, r: Run)
    requires
        path_state(p, one_d()),
        state_like(p),
        steps_like(r),
        r.sid == p.sides.sid() && p.sides.logs_are(r.logs) && captures_are(&p.sides, r),
    ensures
        logs_fit(r),
{
    hide(one_d);
    let d = one_d();
    let s = p.sides;
    lemma_runs_on();
    lemma_path_facts(p, r);
    assert(s.inv()) by {
        reveal(path_facts);
    }
    s.lemma_logs_are_logs(r.logs);
    lemma_sides_in_order(&s, r);
    s.lemma_logs_kept();
    reveal(tokens_inv);
    lemma_log_run(r);
    let row = |x: DeviceId|
        if x == DeviceId(1) {
            LogOwner::Device(0)
        } else if x == DeviceId(0) {
            LogOwner::Host(0)
        } else {
            LogOwner::Host(1)
        };
    lemma_device_owner(s, 0);
    lemma_host_owner(s, 0);
    lemma_host_owner(s, 1);
    assert forall|x: DeviceId| #[trigger] r.logs.contains_key(x) implies owner_in(s, row(x))
        && owner_id(s, row(x)) == x && log_of(s, row(x)) == r.logs[x] by {
        reveal(Sides::logs_are);
    }
    assert forall|x: DeviceId, n: int|
        #![trigger r.logs[x][n]]
        r.logs.contains_key(x) && 0 <= n < r.logs[x].len() implies entry_fits(
        r,
        r.logs[x][n],
        x,
    ) by {
        lemma_entry_fits(p, r, row(x), n);
    }
    assert forall|e: EventRef, x: DeviceId| #[trigger] run_part(e, x) implies exists|n: int|
     #[trigger]
        logged(r.logs, x, n, e) by {
        lemma_unit_at(e.step, e.unit);
        let at = lemma_event_logged(p, r, e.step, e.unit);
        assert(e == ref_of(index_of(e)));
        assert(r.logs.contains_key(x) && r.logs[x] == log_of(s, at.0)) by {
            reveal(Sides::logs_are);
            lemma_owner_in_lines(s, at.0);
            match at.0 {
                LogOwner::Device(q) => lemma_device_owner(s, q),
                LogOwner::Host(q) => lemma_host_owner(s, q),
            }
        }
        assert(logged(r.logs, x, at.1, e));
    }
    lemma_fit_from(r);
}

} // verus!
