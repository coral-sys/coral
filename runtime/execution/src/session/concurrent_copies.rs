//! **Copies that run concurrently with a step**: what the session must show so that neither
//! accesses a byte that the other writes (`cross_stream_conflict_free` of the core).
//!
//! The rule is about pages and waits, not about bytes (`copies_waited`). If a record on the copy
//! stream and a record on the steps' stream name one page and one of them writes it, a chain of
//! waits joins their parts on that GPU, in one direction or the other. Two readers of a page need
//! no wait: a request may start on a page of the prefix cache while a copy offloads that page. A
//! step that reads a restored page waits for the end of that copy: it names that end, which the
//! host saw, or a chain of such waits leads to it. A step that writes into a place which a copy
//! still reads waits in the same way. The rule is asked of each record that names the page, not of
//! the last record of a transfer: a place is free once every copy that uses it was seen to end.
//!
//! It has two halves, each with an owner. The path knows which record waits for which
//! (`waits_for_seen_records`), and the session knows which record names which page
//! (`seen_before_shared`). `lemma_copies_waited` joins them.
//!
//! Two facts about plans and tables say where a page's bytes are (`copy_in_pages`,
//! `steps_in_pages`). From all three it follows that no two calls race
//! (`lemma_cross_stream_conflict_free`).
//!
//! The rule refuses a step that was submitted once the copy was merely submitted, and a step that
//! was given a place while a later record of the same transfer still reads it
//! (`lemma_no_wait_is_refused`).
#![cfg_attr(
    not(verus_keep_ghost),
    allow(
        unused_imports,
        dead_code,
        reason = "statements and proofs: plain cargo strips what reads them"
    )
)]
#[cfg(verus_keep_ghost)]
use {
    crate::session::rules::early_parts::lemma_logged_event,
    coral_runtime_staged_copies::log::entry_stores,
    coral_runtime_runner::runner::order::{
        host_live::lemma_path_hb, parts::lemma_gpu_part_logged, two_queues::off_step_stream,
    },
    coral_theorems::execution::run::past_run::*,
    coral_theorems::execution::run::plan_edges::walk_ctx,
    coral_theorems::execution::run::*,
    coral_spec::execution::plan_verifier::*,
    coral_spec::execution::kernel_contract::*,
    coral_spec::execution::memory::*,
    coral_spec::execution::run::past_run::{ev_of, past_run},
    coral_spec::execution::run::*,
};
use coral_spec::execution::memory::{Addr, DeviceId};
use vstd::prelude::*;

verus! {

/// A place for a page: its store, and its unit there.
pub type PageAt = (int, int);

/// The pages that the records of a run name, and where they lie.
pub ghost struct PagesNamed {
    /// For each record, by its number: the pages that a copy moves, or that a step's rows list.
    pub pages: Seq<ISet<PageAt>>,
    /// For each record, those of its pages that it writes. A restore writes its pages, a step the
    /// pages that its new rows go to, and an offload none.
    pub written: Seq<ISet<PageAt>>,
    /// The records that are copies on the copy stream.
    pub copies: ISet<int>,
    /// The bytes of a page on a GPU.
    pub bytes: spec_fn(DeviceId, PageAt) -> ISet<Addr>,
}

impl PagesNamed {
    /// Records `k` and `k2` name one page, and one of them writes it.
    // verus-lint: allow(no-new-open-spec): one quantifier over the pages; whoever shows a pair names the page
    #[verifier::opaque]
    pub open spec fn share_written_page(self, k: int, k2: int) -> bool {
        exists|u: PageAt| #[trigger]
            self.pages[k].contains(u) && self.pages[k2].contains(u) && (self.written[k].contains(u)
                || self.written[k2].contains(u))
    }
}

/// A chain of waits joins the two parts, in one direction or the other.
// verus-lint: allow(no-new-open-spec): two chains of the core, one or the other
pub open spec fn joined(logs: IMap<DeviceId, SubmitLog>, a: Part, b: Part) -> bool {
    part_path(logs, a, b) || part_path(logs, b, a)
}

/// **If a copy and a step name one page that one of them writes, a chain of waits joins them**:
/// stated of any two entries of a GPU's log on different streams, by the pages of their records.
#[verifier::opaque]
pub open spec fn copies_waited(d: Deployment, r: Run, w: PagesNamed) -> bool {
    forall|dev: DeviceId, n1: int, n2: int, e1: EventRef, e2: EventRef|
        !is_host(d.devices, dev) && #[trigger] logged(r.logs, dev, n1, e1) && #[trigger] logged(
            r.logs,
            dev,
            n2,
            e2,
        ) && entry_stream(r.logs[dev][n1]) != entry_stream(r.logs[dev][n2]) && w.share_written_page(
            e1.step as int,
            e2.step as int,
        ) ==> joined(r.logs, (e1, dev), (e2, dev))
}

/// **Of two entries on different streams of a GPU, one belongs to a record that copies and the
/// other does not.** So no record is on both streams.
#[verifier::opaque]
pub open spec fn cross_stream_one_is_copy(d: Deployment, r: Run, w: PagesNamed) -> bool {
    forall|dev: DeviceId, n1: int, n2: int, e1: EventRef, e2: EventRef|
        !is_host(d.devices, dev) && #[trigger] logged(r.logs, dev, n1, e1) && #[trigger] logged(
            r.logs,
            dev,
            n2,
            e2,
        ) && entry_stream(r.logs[dev][n1]) != entry_stream(r.logs[dev][n2]) ==> w.copies.contains(
            e1.step as int,
        ) != w.copies.contains(e2.step as int)
}

/// **Every byte of a GPU that a copy accesses lies in a page that its record names, and every byte
/// that it writes in a page that its record writes.** The places of a copy come from the record's
/// numbers, so this has no condition.
#[verifier::opaque]
pub open spec fn copy_in_pages(d: Deployment, r: Run, w: PagesNamed) -> bool {
    let p = past_run(d, r);
    forall|i: int, x: Addr|
        0 <= i < r.trace.ops.len() && w.copies.contains(r.trace.ops[i].step as int) && !is_host(
            d.devices,
            x.device,
        ) && #[trigger] contract_consults(d, p, i).contains(x) ==> exists|u: PageAt|
            w.pages[r.trace.ops[i].step as int].contains(u) && #[trigger] (w.bytes)(
                x.device,
                u,
            ).contains(x) && (contract_writes(d, p, i).contains(x)
                ==> w.written[r.trace.ops[i].step as int].contains(u))
}

/// **A step accesses no page except those that its rows list, and writes none except those that its
/// new rows go to.** Its table's words say which pages its calls access. So this is asked of op `i`
/// only if every op up to `n` met its facts and no two before `n` race. Of a collective it is asked
/// in any order, since a collective accesses no page at all. Of copies it says nothing: that is
/// `copy_in_pages`.
#[verifier::opaque]
pub open spec fn steps_in_pages(d: Deployment, r: Run, w: PagesNamed) -> bool {
    let p = past_run(d, r);
    forall|i: int, n: int, x: Addr, u: PageAt|
        0 <= i < r.trace.ops.len() && 0 <= n < r.trace.ops.len() && !w.copies.contains(
            r.trace.ops[i].step as int,
        ) && !is_host(d.devices, x.device) && parts(d, r, op_ref(r.trace.ops[i])).contains(x.device)
            && (i <= n || ev_of(d, r, i).launches.len() > 1) && #[trigger] pre_and_apart(d, r, n)
            && #[trigger] contract_consults(d, p, i).contains(x) && #[trigger] (w.bytes)(
            x.device,
            u,
        ).contains(x) ==> w.pages[r.trace.ops[i].step as int].contains(u) && (contract_writes(
            d,
            p,
            i,
        ).contains(x) ==> w.written[r.trace.ops[i].step as int].contains(u))
}

/// Every op up to `n` met its facts on its own past, and no two calls that may have started before
/// `n` race.
// verus-lint: allow(no-new-open-spec): two opaque words of the core, up to one op
pub open spec fn pre_and_apart(d: Deployment, r: Run, n: int) -> bool {
    coral_spec::execution::run::physical_safety::entry_facts_hold_below(d, past_run(d, r), n + 1)
        && unordered_ops_apart_before(d, past_run(d, r), n)
}

/// No two pages have a byte in common. `steps_in_pages` speaks of every page that has the byte, so
/// its proof needs this first.
#[verifier::opaque]
pub open spec fn pages_apart(w: PagesNamed) -> bool {
    forall|dev: DeviceId, u: PageAt, v: PageAt, x: Addr| #[trigger]
        (w.bytes)(dev, u).contains(x) && #[trigger] (w.bytes)(dev, v).contains(x) ==> u == v
}

/// If the contracts of a copy's op and a step's op have a byte of a GPU in common that one of them
/// writes, their records share a page.
proof fn lemma_shared_page(d: Deployment, r: Run, w: PagesNamed, at: (int, int), n: int, x: Addr)
    requires
        copy_in_pages(d, r, w) && steps_in_pages(d, r, w),
        0 <= at.0 < r.trace.ops.len() && 0 <= at.1 < r.trace.ops.len() && 0 <= n
            < r.trace.ops.len(),
        w.copies.contains(r.trace.ops[at.0].step as int) && !w.copies.contains(
            r.trace.ops[at.1].step as int,
        ),
        parts(d, r, op_ref(r.trace.ops[at.1])).contains(x.device) && (at.1 <= n || ev_of(
            d,
            r,
            at.1,
        ).launches.len() > 1),
        pre_and_apart(d, r, n) && !is_host(d.devices, x.device),
        contract_consults(d, past_run(d, r), at.0).contains(x) && contract_consults(
            d,
            past_run(d, r),
            at.1,
        ).contains(x),
        contract_writes(d, past_run(d, r), at.0).contains(x) || contract_writes(
            d,
            past_run(d, r),
            at.1,
        ).contains(x),
    ensures
        w.share_written_page(r.trace.ops[at.0].step as int, r.trace.ops[at.1].step as int),
{
    reveal(PagesNamed::share_written_page);
    let (k, k2) = (r.trace.ops[at.0].step as int, r.trace.ops[at.1].step as int);
    reveal(copy_in_pages);
    let p = past_run(d, r);
    let u = choose|u: PageAt|
        w.pages[k].contains(u) && #[trigger] (w.bytes)(x.device, u).contains(x) && (contract_writes(
            d,
            p,
            at.0,
        ).contains(x) ==> w.written[k].contains(u));
    assert(w.pages[k2].contains(u) && (contract_writes(d, p, at.1).contains(x)
        ==> w.written[k2].contains(u))) by {
        reveal(steps_in_pages);
    }
}

/// **So a copy and a step on different streams never race** (`cross_stream_conflict_free`). A byte
/// that both access and one writes lies in a page that both records name and one writes. A chain of
/// waits joins them there, and a chain of waits is an order.
pub proof fn lemma_cross_stream_conflict_free(d: Deployment, r: Run, w: PagesNamed)
    requires
        walk_ctx(d, r),
        copies_waited(d, r, w) && cross_stream_one_is_copy(d, r, w),
        copy_in_pages(d, r, w) && steps_in_pages(d, r, w),
    ensures
        cross_stream_conflict_free(d, r),
{
    reveal(cross_stream_conflict_free);
    let p = past_run(d, r);
    assert forall|i: int, n: int, x: Addr|
        0 <= i < r.trace.ops.len() && 0 <= n < r.trace.ops.len() && i != n && started_by(d, p, i, n)
            && ops_unordered(d, p, i, n) && two_lines(d, r, i, n, x.device) && pre_and_apart(
            d,
            r,
            n,
        ) && #[trigger] contract_consults(d, p, i).contains(x) && #[trigger] contract_consults(
            d,
            p,
            n,
        ).contains(x) implies !contract_writes(d, p, i).contains(x) && !contract_writes(
        d,
        p,
        n,
    ).contains(x) by {
        assert(ev_of(d, p, i) == ev_of(d, r, i));
        assert(i <= n || ev_of(d, r, i).launches.len() > 1);
        if contract_writes(d, p, i).contains(x) || contract_writes(d, p, n).contains(x) {
            lemma_none_shared(d, r, w, (i, n), x);
        }
    }
}

/// The same at one byte: if nothing orders two ops on different streams, they have no byte in
/// common that one of them writes.
proof fn lemma_none_shared(d: Deployment, r: Run, w: PagesNamed, at: (int, int), x: Addr)
    requires
        walk_ctx(d, r),
        copies_waited(d, r, w) && cross_stream_one_is_copy(d, r, w),
        copy_in_pages(d, r, w) && steps_in_pages(d, r, w),
        0 <= at.0 < r.trace.ops.len() && 0 <= at.1 < r.trace.ops.len(),
        at.0 <= at.1 || ev_of(d, r, at.0).launches.len() > 1,
        ops_unordered(d, past_run(d, r), at.0, at.1) && two_lines(d, r, at.0, at.1, x.device),
        pre_and_apart(d, r, at.1),
        contract_consults(d, past_run(d, r), at.0).contains(x) && contract_consults(
            d,
            past_run(d, r),
            at.1,
        ).contains(x),
        contract_writes(d, past_run(d, r), at.0).contains(x) || contract_writes(
            d,
            past_run(d, r),
            at.1,
        ).contains(x),
    ensures
        false,
{
    let (i, n, dev) = (at.0, at.1, x.device);
    let (e1, e2) = (op_ref(r.trace.ops[i]), op_ref(r.trace.ops[n]));
    let (n1, n2) = (lemma_op_logged(d, r, i, dev), lemma_op_logged(d, r, n, dev));
    assert(entry_stream(r.logs[dev][n1]) != entry_stream(r.logs[dev][n2])) by {
        reveal(one_line);
    }
    assert(w.copies.contains(e1.step as int) != w.copies.contains(e2.step as int)) by {
        reveal(cross_stream_one_is_copy);
    }
    if w.copies.contains(e1.step as int) {
        lemma_shared_page(d, r, w, (i, n), n, x);
    } else {
        lemma_shared_page(d, r, w, (n, i), n, x);
        lemma_share_both_ways(w, e2.step as int, e1.step as int);
    }
    assert(joined(r.logs, (e1, dev), (e2, dev))) by {
        reveal(copies_waited);
    }
    lemma_past_hb(d, r, i, n);
    lemma_past_hb(d, r, n, i);
    if part_path(r.logs, (e1, dev), (e2, dev)) {
        lemma_path_orders(d, r, (i, n), dev);
    } else {
        lemma_path_orders(d, r, (n, i), dev);
    }
}

/// `share` is symmetric.
proof fn lemma_share_both_ways(w: PagesNamed, k: int, k2: int)
    requires
        w.share_written_page(k, k2),
    ensures
        w.share_written_page(k2, k),
{
    reveal(PagesNamed::share_written_page);
    let u = choose|u: PageAt| #[trigger]
        w.pages[k].contains(u) && w.pages[k2].contains(u) && (w.written[k].contains(u)
            || w.written[k2].contains(u));
    assert(w.pages[k2].contains(u) && w.pages[k].contains(u));
}

// ---------------------------------------------------------------- The two halves
/// **Record `k2` waits for every record below `upto`** on the other stream of its GPU: a chain of
/// waits leads from their parts to its own.
#[verifier::opaque]
pub open spec fn waits_for_records_before(d: Deployment, r: Run, k2: int, upto: nat) -> bool {
    forall|dev: DeviceId, n1: int, n2: int, e1: EventRef, e2: EventRef|
        !is_host(d.devices, dev) && #[trigger] logged(r.logs, dev, n1, e1) && #[trigger] logged(
            r.logs,
            dev,
            n2,
            e2,
        ) && entry_stream(r.logs[dev][n1]) != entry_stream(r.logs[dev][n2]) && e2.step == k2
            && e1.step < upto ==> part_path(r.logs, (e1, dev), (e2, dev))
}

/// **A record that was submitted after another was seen to end waits for it** (the path's half).
/// `s[k]`: the number of records that the path had seen finished when record `k` was submitted. It
/// is stated record by record, so a proof takes one record at a time and not all pairs of entries.
#[verifier::opaque]
pub open spec fn waits_for_seen_records(d: Deployment, r: Run, s: Seq<nat>) -> bool {
    s.len() == r.invocations.len() && forall|k2: int|
        0 <= k2 < s.len() ==> #[trigger] waits_for_records_before(d, r, k2, s[k2])
}

/// **If one of two records copies and the other does not, and they share a page that one of them
/// writes, the older was seen to end before the later was submitted** (the session's half). Two
/// readers of one page are no such pair.
#[verifier::opaque]
pub open spec fn seen_before_shared(w: PagesNamed, s: Seq<nat>) -> bool {
    forall|k: int, k2: int|
        0 <= k < k2 < s.len() && w.copies.contains(k) != w.copies.contains(k2)
            && #[trigger] w.share_written_page(k, k2) ==> k < s[k2]
}

/// **The two halves give `copies_waited`.** Of two entries on different streams one belongs to a
/// copy and the other does not, so they are of two records. The older record was seen to end first,
/// and the later one waits for it.
pub proof fn lemma_copies_waited(d: Deployment, r: Run, w: PagesNamed, s: Seq<nat>)
    requires
        waits_for_seen_records(d, r, s) && seen_before_shared(w, s) && cross_stream_one_is_copy(
            d,
            r,
            w,
        ),
        submitted_launches_ok(d, r),
    ensures
        copies_waited(d, r, w),
{
    reveal(copies_waited);
    reveal(waits_for_seen_records);
    assert forall|dev: DeviceId, n1: int, n2: int, e1: EventRef, e2: EventRef|
        !is_host(d.devices, dev) && #[trigger] logged(r.logs, dev, n1, e1) && #[trigger] logged(
            r.logs,
            dev,
            n2,
            e2,
        ) && entry_stream(r.logs[dev][n1]) != entry_stream(r.logs[dev][n2]) && w.share_written_page(
            e1.step as int,
            e2.step as int,
        ) implies joined(r.logs, (e1, dev), (e2, dev)) by {
        let (k, k2) = (e1.step as int, e2.step as int);
        assert(w.copies.contains(k) != w.copies.contains(k2)) by {
            reveal(cross_stream_one_is_copy);
        }
        lemma_logged_event(d, r, dev, n1, e1);
        lemma_logged_event(d, r, dev, n2, e2);
        lemma_share_both_ways(w, k, k2);
        reveal(seen_before_shared);
        reveal(waits_for_records_before);
        if k < k2 {
            assert(k < s[k2] && waits_for_records_before(d, r, k2, s[k2]));
        } else {
            assert(k2 < s[k] && waits_for_records_before(d, r, k, s[k]));
        }
    }
}

// ---------------------------------------------------------------- What the session shows the
// producer
/// **The four statements hold for some list of pages.** This is one line of the open rules: the
/// pages that a record names are in the session's own types (`execution_state::pages_named`), and
/// the producer needs only that such a list exists.
#[verifier::opaque]
pub open spec fn pages_waited(d: Deployment, r: Run) -> bool {
    exists|w: PagesNamed| #[trigger]
        copies_waited(d, r, w) && cross_stream_one_is_copy(d, r, w) && copy_in_pages(d, r, w)
            && steps_in_pages(d, r, w)
}

/// So nothing that runs concurrently with a step races with it. The producer uses this instead of
/// assuming that a GPU has one stream.
pub proof fn lemma_pages_waited(d: Deployment, r: Run)
    requires
        walk_ctx(d, r),
        pages_waited(d, r),
    ensures
        cross_stream_conflict_free(d, r),
{
    reveal(pages_waited);
    let w = choose|w: PagesNamed| #[trigger]
        copies_waited(d, r, w) && cross_stream_one_is_copy(d, r, w) && copy_in_pages(d, r, w)
            && steps_in_pages(d, r, w);
    lemma_cross_stream_conflict_free(d, r, w);
}

/// **If nothing is on the copy stream, `pages_waited` holds**, by the list that names no page. That
/// is so in a session whose copies stay on the steps' queue, on any number of GPUs, and in a run
/// without copies.
pub proof fn lemma_pages_waited_on_one_stream(d: Deployment, r: Run)
    requires
        forall|dev: DeviceId, n: int|
            r.logs.contains_key(dev) && !is_host(d.devices, dev) && 0 <= n < r.logs[dev].len()
                ==> !off_step_stream(#[trigger] r.logs[dev][n]),
    ensures
        pages_waited(d, r),
{
    let w = PagesNamed {
        pages: Seq::empty(),
        written: Seq::empty(),
        copies: ISet::empty(),
        bytes: |dev: DeviceId, u: PageAt| ISet::empty(),
    };
    assert forall|dev: DeviceId, n1: int, n2: int, e1: EventRef, e2: EventRef|
        !is_host(d.devices, dev) && #[trigger] logged(r.logs, dev, n1, e1) && #[trigger] logged(
            r.logs,
            dev,
            n2,
            e2,
        ) implies entry_stream(r.logs[dev][n1]) == entry_stream(r.logs[dev][n2]) by {
        reveal(entry_has);
        assert(!off_step_stream(r.logs[dev][n1]) && !off_step_stream(r.logs[dev][n2]));
    }
    assert(copies_waited(d, r, w) && cross_stream_one_is_copy(d, r, w)) by {
        reveal(copies_waited);
        reveal(cross_stream_one_is_copy);
    }
    assert(copy_in_pages(d, r, w)) by {
        reveal(copy_in_pages);
    }
    assert(steps_in_pages(d, r, w)) by {
        reveal(steps_in_pages);
    }
    reveal(pages_waited);
}

/// **No copy stores into bytes that a step was sent**: a copy moves pages and states, and a step's
/// uploads are its table, its block and its words. So what the log says of a GPU's tables
/// (`coral_runtime_staged_copies::log::log_left`) can be read from the steps' queue alone, and it
/// does not matter when a copy runs.
#[verifier::opaque]
pub open spec fn copies_off_staged(d: Deployment, r: Run) -> bool {
    forall|dev: DeviceId, n: int, n2: int, x: Addr|
        r.logs.contains_key(dev) && !is_host(d.devices, dev) && 0 <= n < r.logs[dev].len() && 0
            <= n2 < r.logs[dev].len() && off_step_stream(#[trigger] r.logs[dev][n]) && (
        #[trigger] r.logs[dev][n2]) is Op && !off_step_stream(r.logs[dev][n2])
            && r.logs[dev][n2]->Op_staged is Some
            && r.logs[dev][n2]->Op_staged->Some_0.bytes.contains_key(x)
            ==> !#[trigger] entry_stores(d, r, r.logs[dev][n]).contains(x) && (
        r.logs[dev][n]->Op_staged is Some ==> !r.logs[dev][n]->Op_staged->Some_0.bytes.contains_key(
            x,
        ))
}

// ---------------------------------------------------------------- One GPU
/// If a GPU takes part in an op, the op is in that GPU's log.
proof fn lemma_op_logged(d: Deployment, r: Run, i: int, dev: DeviceId) -> (n: int)
    requires
        walk_ctx(d, r),
        0 <= i < r.trace.ops.len() && !is_host(d.devices, dev) && parts(
            d,
            r,
            op_ref(r.trace.ops[i]),
        ).contains(dev),
    ensures
        logged(r.logs, dev, n, op_ref(r.trace.ops[i])),
{
    reveal(walk_ctx);
    lemma_gpu_part_logged(d, r, i, dev)
}

/// A chain of waits between the parts of two ops orders the ops.
proof fn lemma_path_orders(d: Deployment, r: Run, at: (int, int), dev: DeviceId)
    requires
        walk_ctx(d, r),
        0 <= at.0 < r.trace.ops.len() && 0 <= at.1 < r.trace.ops.len(),
        part_path(r.logs, (op_ref(r.trace.ops[at.0]), dev), (op_ref(r.trace.ops[at.1]), dev)),
    ensures
        hb(d, run_fences(r), r.trace, at.0, at.1),
{
    let (a, b) = ((op_ref(r.trace.ops[at.0]), dev), (op_ref(r.trace.ops[at.1]), dev));
    let p = choose|p: Seq<Part>|
        #![trigger p.len(), p[0]]
        p.len() >= 2 && p[0] == a && p.last() == b && forall|k: int|
            0 <= k < p.len() - 1 ==> #[trigger] part_link(r.logs, p, k);
    lemma_path_hb(d, r, at.0, at.1, p);
}

// ---------------------------------------------------------------- What it lets in
/// **A request may start on a page while a copy offloads it**: copy `k` and step `k2` read one page
/// and neither writes it, and the copy still runs when the step is submitted. A rule that asked for
/// a wait at every page that both name would refuse this run.
proof fn lemma_two_readers_let_in(u: PageAt, bytes: spec_fn(DeviceId, PageAt) -> ISet<Addr>)
    ensures
        seen_before_shared(
            PagesNamed {
                pages: seq![ISet::empty().insert(u), ISet::empty().insert(u)],
                written: seq![ISet::empty(), ISet::empty()],
                copies: ISet::empty().insert(0int),
                bytes,
            },
            seq![0nat, 0nat],
        ),
{
    reveal(seen_before_shared);
    reveal(PagesNamed::share_written_page);
}

// ---------------------------------------------------------------- What it refuses
/// **A step that writes into a page that a running copy reads is refused**: record 0 offloads the
/// page, and record 1 is submitted before the end of that copy was seen and writes there.
proof fn lemma_early_writer_refused(u: PageAt, bytes: spec_fn(DeviceId, PageAt) -> ISet<Addr>)
    ensures
        !seen_before_shared(
            PagesNamed {
                pages: seq![ISet::empty().insert(u), ISet::empty().insert(u)],
                written: seq![ISet::empty(), ISet::empty().insert(u)],
                copies: ISet::empty().insert(0int),
                bytes,
            },
            seq![0nat, 0nat],
        ),
{
    let w = PagesNamed {
        pages: seq![ISet::empty().insert(u), ISet::empty().insert(u)],
        written: seq![ISet::empty(), ISet::empty().insert(u)],
        copies: ISet::empty().insert(0int),
        bytes,
    };
    let s = seq![0nat, 0nat];
    assert(w.pages[0].contains(u) && w.pages[1].contains(u) && w.written[1].contains(u));
    assert(w.share_written_page(0, 1)) by {
        reveal(PagesNamed::share_written_page);
    }
    assert(w.copies.contains(0) != w.copies.contains(1));
    if seen_before_shared(w, s) {
        reveal(seen_before_shared);
        assert(0 < s[1]);
    }
}

/// A chain of waits ends in a wait of its last part.
proof fn lemma_path_ends(logs: IMap<DeviceId, SubmitLog>, a: Part, b: Part)
    requires
        part_path(logs, a, b),
    ensures
        exists|c: Part| #[trigger] waits_for(logs, c, b),
{
    let p = choose|p: Seq<Part>|
        #![trigger p.len(), p[0]]
        p.len() >= 2 && p[0] == a && p.last() == b && forall|k: int|
            0 <= k < p.len() - 1 ==> #[trigger] part_link(logs, p, k);
    let k = p.len() - 2;
    assert(part_link(logs, p, k));
    assert(waits_for(logs, p[k], b));
}

/// **A step that waits for no end of the copy is refused.** Copy `e1` and step `e2` are on
/// different streams of a GPU, their records share a page that one of them writes, and neither
/// waits for anything. That is the case of a step submitted once the copy was merely submitted, and
/// of a step that was given a place after the first record of a transfer had ended while a later
/// one still reads it. `copies_waited` is false of such logs, whatever the copy's record is.
proof fn lemma_no_wait_is_refused(
    d: Deployment,
    r: Run,
    w: PagesNamed,
    dev: DeviceId,
    at: ((int, EventRef), (int, EventRef)),
)
    requires
        !is_host(d.devices, dev),
        logged(r.logs, dev, at.0.0, at.0.1) && logged(r.logs, dev, at.1.0, at.1.1),
        entry_stream(r.logs[dev][at.0.0]) != entry_stream(r.logs[dev][at.1.0]),
        w.share_written_page(at.0.1.step as int, at.1.1.step as int),
        forall|c: Part| !#[trigger] waits_for(r.logs, c, (at.0.1, dev)),
        forall|c: Part| !#[trigger] waits_for(r.logs, c, (at.1.1, dev)),
    ensures
        !copies_waited(d, r, w),
{
    let (a, b) = ((at.0.1, dev), (at.1.1, dev));
    if copies_waited(d, r, w) {
        assert(joined(r.logs, a, b)) by {
            reveal(copies_waited);
        }
        if part_path(r.logs, a, b) {
            lemma_path_ends(r.logs, a, b);
        } else {
            lemma_path_ends(r.logs, b, a);
        }
    }
}

} // verus!
