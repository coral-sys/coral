//! **The load, and the submission of a checked step** ([`PathParts::load_weights`],
//! [`PathParts::submit`]): the runs of each block table in order, one record each, then the token
//! record. This is the only place that takes a step's bytes out of `TableState` and reports how
//! their submission went (lint `table-send-callsite`).
use crate::session::control::inbox_given::give_block;
use crate::session::control::record_works::check_given;
use crate::session::homes::opened::AllocationSourceBytes;
use crate::session::opened::load_ints::top_ints;
use crate::session::path::calls::{TokenInvocationTarget, InvocationSteps};
use crate::session::path::send::InvocationRequest;
use crate::session::path::view::PathView;
use crate::session::path::{PathFault, PathParts};
use coral_collections::ragged::Ragged;
use coral_runtime_table_checks::staged_facts::device_table::TableRun;
use coral_runtime_table_checks::staged_facts::record_check::InboxPart;
use coral_runtime_table_checks::staged_facts::record_group::{
    CheckedStepInvocations, StepInvocationBytes, TableState,
};
use coral_runtime_table_checks::staged_facts::table_open::{plan_for, UpdatePlan};
use coral_plan_ir::data::FrameData;
use coral_plan_analysis::frame_sizes::{frame_sizes, FrameSizes};
use coral_runtime_table_checks::session_library::SessionLibrary;
use coral_runtime_plugin::plugin::backend::{Backend, HostKernel};
use coral_runtime_plugin::plugin::checkpoint::CheckpointFormat;
use coral_runtime_plugin::plugin::StepRule;
use vstd::prelude::*;
use vstd::slice::slice_subrange;
#[cfg(verus_keep_ghost)]
use {
    crate::session::opened_ok::lemma_opened_plan,
    crate::session::path::calls::{
        fault_says, reached, load_asks, load_gives, no_step_record_keys, path_later, submit_asks,
        submit_gives,
    },
    crate::session::path::each_table::{ahead, lemma_ahead_ends, lemma_run_placed, noted_all},
    crate::session::path::groups::*,
    crate::session::path::outs::{is_copy, steps_in_flight},
    crate::session::path::prepare::lemma_plan_ready,
    crate::session::path::send::*,
    crate::session::path::table_slots::sizes_are,
    crate::session::path::PathNotes,
    coral_runtime_table_checks::staged_facts::record_check::{
        block_checked, parts_apart, parts_inside,
    },
    coral_runtime_table_checks::staged_facts::record_group::{
        lemma_tables_of, runs_of_tables_below, step_checked,
    },
    coral_runtime_table_checks::staged_facts::table_open::{
        run_ints, table_opened, update_opened, updates_opened,
    },
    coral_plan_ir::bounds::lemma_bounds_unit,
    coral_plan_analysis::args::ints_den,
    coral_spec::execution::plan_verifier::Deployment,
    crate::session::control::record_works::given_fits,
    counts::*,
    listed::*,
    loads::*,
    noted::*,
};

pub mod copy;
pub mod counts;
pub mod listed;
pub mod loads;
pub mod noted;
pub mod pass;
pub mod takes;

verus! {

// ---------------------------------------------------------------- One record
/// **The record that one call of `send_record` sent**, or none: names the record whose existence
/// the call guarantees.
proof fn lemma_some_sent<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    q: PathView<B, K>,
    d: Deployment,
    a: GhostInvocationRequest,
    r: Result<(), PathFault>,
) -> (w: Option<SubmittedInvocationStep<B, K>>)
    requires
        exists|w: Option<SubmittedInvocationStep<B, K>>| #[trigger]
            sent_one(p, q, d, w) && (w matches Some(y) ==> y.request == a) && (r is Ok
                ==> w is Some) && (r matches Err(e) ==> fault_says(e, w is Some, p.next as int)),
    ensures
        sent_one(p, q, d, w) && (w matches Some(y) ==> y.request == a) && (r is Ok ==> w is Some)
            && (r matches Err(e) ==> fault_says(e, w is Some, p.next as int)),
{
    choose|w: Option<SubmittedInvocationStep<B, K>>| #[trigger]
        sent_one(p, q, d, w) && (w matches Some(y) ==> y.request == a) && (r is Ok ==> w is Some)
            && (r matches Err(e) ==> fault_says(e, w is Some, p.next as int))
}

// ---------------------------------------------------------------- One submission
/// The invocations of one submission, for the proofs: the runs of the tables, then the token
/// invocation.
pub ghost struct StepSubmissionInvocations {
    /// The number of the first record.
    pub first_record: int,
    /// The runs of each block table.
    pub lists: Ragged<TableRun>,
    /// The runs of all tables, one table after the other.
    pub runs: Seq<TableRun>,
    /// The shape of each table: its rows, and the entries of one row.
    pub shapes: Seq<(int, int)>,
    /// The token record's plan.
    pub plan: int,
    /// The token record's integers.
    pub ints: Seq<i64>,
    /// The token record's steps and names.
    pub steps: InvocationSteps,
    /// The parts of the token record's block, and the block.
    pub block: (Seq<InboxPart>, Seq<u8>),
}

impl StepSubmissionInvocations {
    /// The table of run `i`.
    // verus-lint: allow(no-new-open-spec): one field
    pub open(super) spec fn table_at(self, i: int) -> int {
        self.runs[i].spec_table()
    }

    /// The number of entries in a row of that table.
    // verus-lint: allow(no-new-open-spec): one lookup
    pub open(super) spec fn width_at(self, i: int) -> int {
        self.shapes[self.runs[i].spec_table()].1
    }
}

/// The parts of a table record: for each GPU's copy, in the order of the copies, all bytes of the
/// run, in that copy's own inbox.
// verus-lint: allow(no-new-open-spec): one list
pub open(super) spec fn run_parts(u: UpdatePlan, run: TableRun) -> Seq<InboxPart> {
    Seq::new(
        u.copies@.len(),
        |c: int|
            InboxPart {
                buffer: u.copies@[c].inbox,
                start: 0,
                end: run.spec_bytes().len() as usize,
            },
    )
}

/// `given` has `bytes` for the inbox of each of the first `n` copies of `u`, and each buffer once,
/// since two copies may name one inbox.
// verus-lint: allow(bytes): a run's host bytes, as `run_given` takes them
#[verifier::opaque]
pub open(super) spec fn bytes_given(
    given: Seq<(u64, AllocationSourceBytes)>,
    u: UpdatePlan,
    bytes: Seq<u8>,
    n: int,
) -> bool {
    &&& forall|i: int| 0 <= i < given.len() ==> (#[trigger] given[i]).1@ == bytes
    &&& forall|i: int, j: int|
        0 <= i < j < given.len() ==> (#[trigger] given[i]).0 != (#[trigger] given[j]).0
    &&& forall|c: int| 0 <= c < n ==> has_buffer(given, (#[trigger] u.copies@[c]).inbox.0)
}

/// Some entry of `given` is for buffer `b`.
#[verifier::opaque]
pub open(super) spec fn has_buffer(given: Seq<(u64, AllocationSourceBytes)>, b: u64) -> bool {
    exists|n: int| 0 <= n < given.len() && (#[trigger] given[n]).0 == b
}

/// Decides `has_buffer`.
fn check_has_buffer(given: &[(u64, AllocationSourceBytes<'_>)], b: u64) -> (r: bool)
    ensures
        r == has_buffer(given@, b),
{
    let mut i: usize = 0;
    while i < given.len()
        invariant
            i <= given@.len(),
            forall|n: int| 0 <= n < i ==> (#[trigger] given@[n]).0 != b,
        decreases given@.len() - i,
    {
        if given[i].0 == b {
            proof {
                reveal(has_buffer);
                assert(given@[i as int].0 == b);
            }
            return true;
        }
        i += 1;
    }
    proof {
        reveal(has_buffer);
    }
    false
}

/// A longer list has every buffer that the shorter one has.
proof fn lemma_more_buffers(
    a: Seq<(u64, AllocationSourceBytes)>,
    b: Seq<(u64, AllocationSourceBytes)>,
)
    requires
        a.is_prefix_of(b),
    ensures
        forall|x: u64| #[trigger] has_buffer(a, x) ==> has_buffer(b, x),
{
    reveal(has_buffer);
    assert forall|x: u64| #[trigger] has_buffer(a, x) implies has_buffer(b, x) by {
        let n = choose|n: int| 0 <= n < a.len() && (#[trigger] a[n]).0 == x;
        assert(b[n] == a[n]);
    }
}

/// The run's bytes for the inbox of each copy, each inbox once.
fn run_inbox_bytes<'g>(u: &UpdatePlan, run: &'g TableRun) -> (given: Vec<
    (u64, AllocationSourceBytes<'g>),
>)
    ensures
        bytes_given(given@, *u, run.spec_bytes(), u.copies@.len() as int),
        run.spec_bytes().len() <= usize::MAX,
{
    let bytes = run.bytes();
    let _len = bytes.len();
    let mut given: Vec<(u64, AllocationSourceBytes<'g>)> = Vec::with_capacity(u.copies.len());
    let mut c: usize = 0;
    proof {
        reveal(bytes_given);
    }
    while c < u.copies.len()
        invariant
            c <= u.copies@.len(),
            bytes@ == run.spec_bytes(),
            bytes_given(given@, *u, run.spec_bytes(), c as int),
        decreases u.copies@.len() - c,
    {
        let b = u.copies[c].inbox.0;
        let ghost before = given@;
        let there = check_has_buffer(given.as_slice(), b);
        if !there {
            given.push((b, AllocationSourceBytes::Inbox(bytes)));
        }
        proof {
            reveal(bytes_given);
            reveal(has_buffer);
            if !there {
                assert(given@[before.len() as int].0 == b);
                lemma_more_buffers(before, given@);
            }
            assert(has_buffer(given@, u.copies@[c as int].inbox.0));
        }
        c += 1;
    }
    given
}

// ---------------------------------------------------------------- The load's bytes
/// The bytes are all zero.
// verus-lint: allow(bytes): the load's blank sources are host bytes, as `load_fills` has them
#[verifier::opaque]
pub open(super) spec fn all_zero(x: Seq<u8>) -> bool {
    forall|b: int| 0 <= b < x.len() ==> #[trigger] x[b] == 0
}

/// The number of bytes of buffer `b`. `None`: the plan has no such buffer, or no size for it.
fn size_of(s: &FrameSizes, b: u64) -> (r: Option<usize>) {
    if b >= s.spans.len() as u64 {
        return None;
    }
    let (lo, hi) = s.spans[b as usize];
    if lo < 0 || hi < lo {
        return None;
    }
    Some((hi - lo) as usize)
}

/// The length of each of `buffers` by the sizes `s`, and the length of the longest. `None`: one of
/// them has no size.
fn lengths_of(s: &FrameSizes, buffers: &[u64]) -> (r: Option<(Vec<(u64, usize)>, usize)>)
    ensures
        r matches Some(x) ==> forall|i: int| 0 <= i < x.0@.len() ==> (#[trigger] x.0@[i]).1 <= x.1,
{
    let mut out: Vec<(u64, usize)> = Vec::with_capacity(buffers.len());
    let mut most: usize = 0;
    let mut i: usize = 0;
    while i < buffers.len()
        invariant
            forall|j: int| 0 <= j < out@.len() ==> (#[trigger] out@[j]).1 <= most,
        decreases buffers@.len() - i,
    {
        let n = size_of(s, buffers[i])?;
        if n > most {
            most = n;
        }
        out.push((buffers[i], n));
        i += 1;
    }
    Some((out, most))
}

/// The buffers that the load fills with zeros, each with its length, and enough zeros for the
/// longest. All of them share these zeros.
struct Blank {
    lens: Vec<(u64, usize)>,
    zeros: Vec<u8>,
}

impl Blank {
    /// What `load_inbox_bytes` needs.
    spec fn wf(&self) -> bool {
        all_zero(self.zeros@) && forall|i: int|
            0 <= i < self.lens@.len() ==> (#[trigger] self.lens@[i]).1 <= self.zeros@.len()
    }
}

/// **What the load computes once, before its record is submitted**: that every weight fits its
/// buffer (`check_given`), and the zeros for `inputs`. `None`: a weight does not fit, or a buffer
/// has no size.
fn prepare_zeroed_buffers(
    f: &FrameData,
    ints: &[i64],
    weights: &[(u64, AllocationSourceBytes<'_>)],
    inputs: &[u64],
) -> (r: Option<Blank>)
    ensures
        r matches Some(x) ==> x.wf() && given_fits(*f, ints_den(ints@), weights@),
{
    if check_given(f, ints, weights).is_err() {
        return None;
    }
    let Ok(s) = frame_sizes(f, ints) else {
        return None;
    };
    let (lens, most) = lengths_of(&s, inputs)?;
    let zeros = vec![0u8; most];
    proof {
        reveal(all_zero);
    }
    Some(Blank { lens, zeros })
}

/// `load_given` still holds with one more buffer of zeros, if no earlier entry is for that buffer.
proof fn lemma_blank_given(
    weights: Seq<(u64, AllocationSourceBytes<'static>)>,
    given: Seq<(u64, AllocationSourceBytes<'static>)>,
    more: (u64, AllocationSourceBytes<'static>),
)
    requires
        load_given(weights, given) && !has_buffer(given, more.0) && all_zero(more.1@),
    ensures
        load_given(weights, given.push(more)),
{
    reveal(load_given);
    let (now, k) = (given.push(more), given.len() as int);
    assert forall|n: int, b: int|
        weights.len() <= n < now.len() && 0 <= b < now[n].1@.len() implies #[trigger] now[n].1@[b]
        == 0 by {
        reveal(all_zero);
        if n < k {
            assert(given[n].1@[b] == 0);
        }
    }
    assert forall|i: int, j: int| 0 <= i < j < now.len() implies (#[trigger] now[i]).0 != (
    #[trigger] now[j]).0 by {
        assert(now[i] == given[i]);
        if j < k {
            assert(given[i].0 != given[j].0);
        } else {
            reveal(has_buffer);
            assert(given[i].0 != more.0);
        }
    }
    assert forall|n: int| 0 <= n < weights.len() implies #[trigger] now[n] == weights[n] by {
        assert(given[n] == weights[n]);
    }
}

/// The weights, then the zeros for the buffers without a weight.
fn load_inbox_bytes<'g>(weights: &[(u64, AllocationSourceBytes<'g>)], blank: &'g Blank) -> (given:
    Vec<(u64, AllocationSourceBytes<'g>)>)
    requires
        blank.wf(),
        forall|i: int, j: int|
            0 <= i < j < weights@.len() ==> (#[trigger] weights@[i]).0 != (
            #[trigger] weights@[j]).0,
    ensures
        load_given(weights@, given@),
{
    let mut given: Vec<(u64, AllocationSourceBytes<'g>)> = Vec::with_capacity(weights.len());
    let mut i: usize = 0;
    while i < weights.len()
        invariant
            i <= weights@.len(),
            given@.len() == i,
            forall|n: int| 0 <= n < i ==> #[trigger] given@[n] == weights@[n],
        decreases weights@.len() - i,
    {
        given.push(weights[i]);
        i += 1;
    }
    proof {
        reveal(load_given);
    }
    let mut i: usize = 0;
    while i < blank.lens.len()
        invariant
            blank.wf(),
            i <= blank.lens@.len(),
            load_given(weights@, given@),
        decreases blank.lens@.len() - i,
    {
        let (b, n) = blank.lens[i];
        assert(n == blank.lens@[i as int].1);
        if !check_has_buffer(given.as_slice(), b) {
            let ghost was = given@;
            let zeros = slice_subrange(blank.zeros.as_slice(), 0, n);
            given.push((b, AllocationSourceBytes::Inbox(zeros)));
            proof {
                assert(all_zero(zeros@)) by {
                    reveal(all_zero);
                    assert forall|k: int| 0 <= k < zeros@.len() implies #[trigger] zeros@[k]
                        == 0 by {
                        assert(zeros@[k] == blank.zeros@[k]);
                    }
                }
                lemma_blank_given(weights@, was, given@.last());
                assert(given@ == was.push(given@.last()));
            }
        }
        i += 1;
    }
    given
}

// ---------------------------------------------------------------- The calls
impl<
    'a,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
> PathParts<'a, L, R, F, B, K> {
    /// The fields of the view that a submission reads in addition to those of `lemma_view`.
    proof fn lemma_view_table(&self)
        ensures
            self@.tables == self.notes@.tables && self@.update == self.update && self@.depth
                == self.depth && self@.opened.1.load_plan == self.startup.opened_from().load_plan,
            self@.opened.0 == self.startup.spec_opened_plans(),
    {
        reveal(PathParts::view);
    }

    /// The view after a change of the table state, the buffers lent to a step and the notes of the
    /// updates: only the notes are in the view.
    proof fn lemma_view_noted(&self, now: &Self)
        requires
            now.startup == self.startup && now.sides == self.sides && now.comms == self.comms
                && now.graphs == self.graphs && now.runs == self.runs,
            now.writers == self.writers && now.names == self.names && now.homes == self.homes
                && now.side_indices == self.side_indices && now.units == self.units,
            now.update == self.update && now.depth == self.depth && now.free == self.free && now.out
                == self.out && now.landed == self.landed,
            now.ends == self.ends && now.takes == self.takes && now.covered == self.covered
                && now.host_cache_slots == self.host_cache_slots && now.next == self.next
                && now.notes@ == (PathNotes { tables: now.notes@.tables, ..self.notes@ }),
        ensures
            now@ == (PathView { tables: now.notes@.tables, ..self@ }),
            now.notes@.tables == self.notes@.tables ==> now@ == self@,
            now.ready() == self.ready(),
    {
        reveal(PathParts::view);
        reveal(crate::session::path::host_cache_slot_changes::host_cache_table_right);
    }

    /// The block tables as submitted, against which a step's records are built. `None`: a call
    /// failed, and the path has ended.
    pub fn table_state(&self) -> (r: Option<&TableState>)
        ensures
            r == match self.table() {
                Some(t) => Some(&t),
                None => None,
            },
    {
        self.table.as_ref()
    }

    /// Ends the path before any record of a call was submitted, for the reason `why`.
    pub(super) fn stop(&mut self, why: PathFault) -> (r: PathFault)
        requires
            path_state(old(self)@, old(self).startup.served().d()) && old(self).ready(),
        ensures
            final(self).ready() && final(self).takes == old(self).takes && final(self).covered
                == old(self).covered,
            r == why && final(self).startup == old(self).startup && final(self).table is None
                && !final(self).sides.live(),
            sent_one(old(self)@, final(self)@, final(self).startup.served().d(), None),
            path_state(final(self)@, final(self).startup.served().d()),
    {
        let ghost q = *self;
        proof {
            q.lemma_view();
            lemma_state(q@, q.startup.served().d());
        }
        self.sides.end();
        self.table = None;
        proof {
            self.lemma_view();
            q.lemma_moved(self);
            reveal(crate::session::path::host_cache_slot_changes::host_cache_table_right);
            assert(sent_one(q@, self@, q.startup.served().d(), None)) by {
                reveal(sent_one);
                reveal(refused);
                reveal(names_moved);
            }
            lemma_state_sent(q@, self@, q.startup.served().d(), None);
        }
        why
    }

    /// **Submits record 0, the load**: the weights, each by its host buffer, and zeros for the load
    /// plan's other sources (the block tables' copies). It does not wait for the record. No weight
    /// gets a name after it.
    pub fn load_weights(
        &mut self,
        weights: &[(u64, AllocationSourceBytes<'_>)],
        steps: Ghost<InvocationSteps>,
    ) -> (r: Result<(), PathFault>)
        requires
            old(self).inv(),
            load_asks(old(self)@, weights@),
        ensures
            final(self).inv() && final(self).startup() == old(self).startup(),
            load_gives(
                (old(self)@, final(self)@),
                (old(self).table(), final(self).table()),
                steps@,
                r,
            ),
    {
        let ghost (q, p0, d, t0) = (*self, self@, self.startup.served().d(), self.table);
        proof {
            q.lemma_view();
            q.lemma_view_table();
            reveal(table_kept);
        }
        if self.table.is_none() {
            proof {
                lemma_load_none((p0, p0), d, steps@, (t0, t0), Err(PathFault::Ended));
            }
            return Err(PathFault::Ended);
        }
        let late = self.next != 0;
        if late {
            let e = self.stop(PathFault::OutOfTurn);
            proof {
                self.lemma_view();
                lemma_load_none((p0, self@), d, steps@, (t0, self.table), Err(e));
            }
            return Err(e);
        }
        let plan = self.load_plan();
        let f = &self.startup.deployment().data().plans[plan].frame;
        let ints = top_ints(f);
        proof {
            lemma_plan_ready(p0, self.takes@, plan as int);
        }
        let blank = match prepare_zeroed_buffers(
            f,
            ints.as_slice(),
            weights,
            self.takes[plan].read_sources.inputs.as_slice(),
        ) {
            Some(x) => x,
            None => {
                let e = self.stop(PathFault::WorkListRefused);
                proof {
                    self.lemma_view();
                    lemma_load_none((p0, self@), d, steps@, (t0, self.table), Err(e));
                }
                return Err(e);
            },
        };
        proof {
            reveal(load_asks);
            reveal(all_weights_given);
        }
        let given = load_inbox_bytes(weights, &blank);
        let ask = InvocationRequest {
            plan,
            named_slots: &[],
            ints: ints.as_slice(),
            given: given.as_slice(),
            is_load: true,
            starts_submission: true,
            steps,
            block: Ghost((Seq::empty(), Seq::empty())),
        };
        proof {
            assert(asks_load(load_plan_and_params(p0), weights@, steps@, ask.asked())) by {
                reveal(asks_load);
            }
            lemma_ask_load(p0, d, weights@, steps@, ask.asked());
        }
        let r = self.send_record(&ask);
        let ghost sent = *self;
        if r.is_err() {
            self.table = None;
        }
        proof {
            sent.lemma_view_noted(self);
            self.lemma_view();
            self.lemma_view_table();
            let w = lemma_some_sent(p0, sent@, d, ask.asked(), r);
            lemma_load_sent((p0, self@), d, w, weights@, steps@, (t0, self.table), r);
            assert(self@.tables == p0.tables) by {
                reveal(load_gives);
                reveal(path_later);
            }
        }
        r
    }

    /// The load plan.
    pub(super) fn load_plan(&self) -> (p: usize)
        ensures
            p == self@.opened.1.load_plan && p < self@.opened.1.raw.plans@.len()
                && self@.opened.1.raw == self.startup.served().raw(),
    {
        proof {
            self.lemma_view();
            self.lemma_view_table();
        }
        self.startup.facts();
        proof {
            reveal(crate::session::opened::CheckedLoadPlan::checked);
        }
        self.startup.plans().checked_checkpoint().load()
    }

    /// Proves for the caller that a record of an update plan takes one staging slot on a GPU (no
    /// runtime effect). This follows from the plan verifier's check of copies and from what startup
    /// read of the update plans.
    fn prove_updates_take_one_slot(&self)
        requires
            path_state(self@, self.startup.served().d()),
        ensures
            plans_light(self@.opened.1.raw, self@.update, self@.shapes()),
    {
        self.startup.deployment().rule_facts();
        proof {
            coral_plan_verifier::verify::lemma_plan_rule_facts::<L>(
                self.startup.served().raw(),
                self.startup.served().keys(),
            );
            let (p, raw) = (self@, self@.opened.1.raw);
            self.lemma_view();
            lemma_state(p, self.startup.served().d());
            assert forall|t: int, x: int|
                0 <= t < p.shapes().len() && 0 <= x
                    < p.update@[t].len() implies update_within_run_slots(
                raw,
                #[trigger] p.update@[t][x],
                p.shapes()[t].1,
            ) by {
                let (u, size) = (p.update@[t][x], p.tables[t].shape);
                lemma_state_table(p, self.startup.served().d(), t);
                assert(update_opened(raw, u, size.0, size.1)) by {
                    reveal(table_opened);
                    reveal(updates_opened);
                }
                assert(u.plan < raw.plans@.len()) by {
                    reveal(update_opened);
                }
                assert forall|i: int| 0 <= i < raw.plans@[u.plan as int].units@.len() implies (
                #[trigger] raw.plans@[u.plan as int].units@[i]).contract.0
                    < raw.contracts@.len() by {
                    lemma_bounds_unit(raw, u.plan as int, i);
                }
                takes::lemma_one_slot(raw, u, size);
            }
            reveal(plans_light);
        }
    }

    /// **Submits a checked step** and does not wait for it: each changed run of the block tables as
    /// a record of its own, then the token record. The step was checked against the tables as they
    /// are, and fewer than `depth` submissions are in flight. After any error there is no table
    /// state, and the path has ended.
    pub fn submit(&mut self, c: CheckedStepInvocations, at: TokenInvocationTarget) -> (r: Result<
        (),
        PathFault,
    >)
        requires
            old(self).inv(),
            submit_asks(old(self)@, old(self).table(), c),
        ensures
            final(self).inv() && final(self).startup() == old(self).startup(),
            submit_gives(
                (old(self)@, final(self)@),
                (old(self).table(), final(self).table()),
                c,
                at,
                r,
            ),
            // The plan has its block back, for the next record.
            r is Ok ==> (c.record().lent() matches Some(x) ==> final(self).has_block(x.0 as int)),
    {
        let ghost (q, p0, d, t0) = (*self, self@, self.startup.served().d(), self.table);
        let ghost g = group_of(p0, c, at);
        proof {
            lemma_group_is(p0, c, at);
        }
        proof {
            q.lemma_view();
            q.lemma_view_table();
            lemma_state(p0, d);
            assert(q.sides.live() <==> t0 is Some) by {
                reveal(table_kept);
            }
            lemma_listed_none(p0, d, g);
        }
        if self.table.is_none() {
            proof {
                lemma_submit_err((p0, p0), d, (t0, t0), c, at, Err(PathFault::Ended), 0);
            }
            return Err(PathFault::Ended);
        }
        let load = self.load_plan();
        proof {
            lemma_opened_plan::<B, K>(p0.opened.0, p0.opened.1, p0.host.0, load as int);
        }
        if self.next == 0 || at.plan >= self.startup.deployment().data().plans.len() || at.plan
            == load || self.plan_is_copy(at.plan) {
            let e = self.stop(PathFault::OutOfTurn);
            proof {
                self.lemma_view();
                self.lemma_view_table();
                lemma_listed_refused(p0, self@, d, g);
                lemma_submit_err((p0, self@), d, (t0, self.table), c, at, Err(e), 0);
                assert(self.inv()) by {
                    reveal(table_kept);
                }
            }
            return Err(e);
        }
        self.send_group(c, at)
    }

    /// **Makes the submission** on a live path: takes the table state, submits every record, and
    /// settles the state with the result. If all records were submitted whole, the updates are
    /// noted.
    fn send_group(&mut self, c: CheckedStepInvocations, at: TokenInvocationTarget) -> (r: Result<
        (),
        PathFault,
    >)
        requires
            old(self).inv() && old(self).table is Some,
            submit_asks(old(self)@, old(self).table, c),
            old(self)@.next >= 1 && at.plan < old(self)@.opened.1.raw.plans@.len() && at.plan
                != old(self)@.opened.1.load_plan && !is_copy(old(self)@, at.plan as int),
        ensures
            final(self).inv() && final(self).startup == old(self).startup,
            submit_gives(
                (old(self)@, final(self)@),
                (old(self).table, final(self).table),
                c,
                at,
                r,
            ),
            // This holds after a failure too.
            old(self).table is Some ==> (c.record().lent() matches Some(x)
                ==> final(self).has_block(x.0 as int)),
    {
        let ghost (q, p0, d, t0) = (*self, self@, self.startup.served().d(), self.table);
        let ghost g = group_of(p0, c, at);
        proof {
            lemma_group_is(p0, c, at);
        }
        self.prove_updates_take_one_slot();
        proof {
            q.lemma_view();
            q.lemma_view_table();
            lemma_state(p0, d);
            assert(q.sides.live()) by {
                reveal(table_kept);
            }
        }
        let table = match self.table.take() {
            Some(t) => t,
            None => return Err(PathFault::Ended),
        };
        proof {
            q.lemma_view_noted(self);
            lemma_table_open(p0, table);
        }
        let sizes = table.sizes();
        let (group, sent) = table.send_checked(c);
        proof {
            lemma_step_fits(p0, table, true, c, at);
            assert(sizes_are(sizes@, p0.shapes())) by {
                reveal(sizes_are);
                assert forall|t: int| 0 <= t < p0.shapes().len() implies #[trigger] p0.shapes()[t]
                    == (sizes@[t].0 as int, sizes@[t].1 as int) by {
                    assert(table.shapes()[t] == (sizes@[t].0 as int, sizes@[t].1 as int));
                }
            }
        }
        let r = self.send_all(&group, &at, sizes.as_slice(), Ghost(g), Ghost(c));
        let ghost now = *self;
        let table = sent.settle(&r);
        self.table = table;
        proof {
            if r is Ok {
                let n = self.notes@;
                self.notes = Ghost(
                    PathNotes {
                        tables: noted_all(n.tables, c.tables(), c.updates(), g.first_record),
                        ..n
                    },
                );
            }
            now.lemma_view_noted(self);
            now.lemma_view_table();
            self.lemma_view();
            self.lemma_view_table();
            if let Ok(u) = r {
                assert(u == ());
                assert(self.table->Some_0.tables_sent_for_step(t0->Some_0, c.record().made())) by {
                    reveal(TableState::tables_sent_for_step);
                    lemma_tables_of(t0->Some_0);
                    lemma_tables_of(self.table->Some_0);
                }
                lemma_submit_ok((p0, now@, self@), d, (t0->Some_0, self.table->Some_0), c, at, g);
            } else {
                lemma_submit_err(
                    (p0, self@),
                    d,
                    (t0, self.table),
                    c,
                    at,
                    r,
                    now@.lists.0.len() - g.first_record,
                );
                assert(self.inv()) by {
                    reveal(table_kept);
                }
            }
            assert(self@.fixed == p0.fixed) by {
                reveal(PathParts::view);
            }
        }
        // Every host fill has read the block, so its plan gets it back.
        let (bytes, lent) = group.into_block();
        self.return_block(bytes, lent);
        r
    }

    /// Submits every record of a step in order: the runs table after table, then the token record.
    /// `sizes`: for each block table its rows, and the entries of one row.
    fn send_all(
        &mut self,
        group: &StepInvocationBytes,
        at: &TokenInvocationTarget,
        sizes: &[(usize, usize)],
        g: Ghost<StepSubmissionInvocations>,
        c: Ghost<CheckedStepInvocations>,
    ) -> (r: Result<(), PathFault>)
        requires
            path_state(old(self)@, old(self).startup.served().d()) && old(self).ready(),
            old(self)@.sides.live() && old(self)@.next >= 1 && steps_in_flight(old(self)@.in_flight)
                < old(self)@.depth,
            sizes_are(sizes@, old(self)@.shapes()) && plans_light(
                old(self)@.opened.1.raw,
                old(self)@.update,
                g@.shapes,
            ),
            0 <= g@.plan < old(self)@.opened.1.raw.plans@.len() && g@.plan != old(
                self,
            )@.opened.1.load_plan && !is_copy(old(self)@, g@.plan),
            g@.first_record == old(self)@.lists.0.len() && submission_matches_step(
                g@,
                c@,
                *at,
                old(self)@.shapes(),
            ),
            group.spec_updates() == c@.updates() && group.spec_token_record() == c@.record()
                && step_checked(c@.record(), c@.updates(), c@.tables()),
        ensures
            final(self).startup == old(self).startup && final(self).table == old(self).table
                && final(self).ready() && final(self).takes == old(self).takes
                && final(self).covered == old(self).covered,
            path_state(final(self)@, final(self).startup.served().d()) && final(self)@.sides.live()
                == (r is Ok),
            submission_listed_below(
                old(self)@,
                final(self)@,
                g@,
                final(self)@.lists.0.len() - g@.first_record,
            ),
            final(self)@.next <= g@.first_record + g@.runs.len() + if r is Ok {
                1int
            } else {
                0int
            },
            r matches Err(e) ==> (final(self)@.lists.0.len() == g@.first_record + g@.runs.len() + 1
                <==> reached(e, g@.first_record + g@.runs.len())),
            r is Ok ==> final(self)@.lists.0.len() == g@.first_record + g@.runs.len() + 1
                && submission_in_flight_below(
                old(self)@,
                final(self)@,
                g@,
                g@.runs.len() as int + 1,
            ),
    {
        let ghost (p0, d) = (self@, self.startup.served().d());
        let lists = group.updates();
        let mut t: usize = 0;
        let mut first = true;
        proof {
            reveal(submission_matches_step);
            reveal(lists_fit);
            lemma_state(p0, d);
            lemma_listed_none(p0, d, g@);
            assert(submission_in_flight_below(p0, p0, g@, 0)) by {
                reveal(submission_in_flight_below);
            }
            assert(ahead(g@.lists, 0) == 0) by {
                reveal(runs_of_tables_below);
            }
        }
        while t < lists.rows()
            invariant
                t <= lists@.len() && *lists == g@.lists && lists_fit(g@) && first == (ahead(
                    g@.lists,
                    t as int,
                ) == 0),
                self.startup == old(self).startup && self.table == old(self).table && d
                    == self.startup.served().d(),
                p0 == old(self)@ && steps_in_flight(p0.in_flight) < p0.depth && self.ready()
                    && self.takes == old(self).takes && self.covered == old(self).covered
                    && path_state(self@, d),
                sizes_are(sizes@, p0.shapes()) && plans_light(
                    p0.opened.1.raw,
                    p0.update,
                    g@.shapes,
                ),
                0 <= g@.plan < p0.opened.1.raw.plans@.len() && g@.plan != p0.opened.1.load_plan
                    && !is_copy(p0, g@.plan),
                submission_matches_step(g@, c@, *at, p0.shapes()),
                submission_listed_below(p0, self@, g@, ahead(g@.lists, t as int) as int)
                    && submission_in_flight_below(p0, self@, g@, ahead(g@.lists, t as int) as int),
            decreases lists@.len() - t,
        {
            let runs = lists.row(t);
            let mut j: usize = 0;
            assert(runs@ == g@.lists@[t as int]);
            while j < runs.len()
                invariant
                    j <= runs@.len() && t < lists@.len() && t < g@.lists@.len() && runs@
                        == g@.lists@[t as int] && lists_fit(g@),
                    first == (ahead(g@.lists, t as int) + j == 0),
                    self.startup == old(self).startup && self.table == old(self).table && d
                        == self.startup.served().d(),
                    p0 == old(self)@ && steps_in_flight(p0.in_flight) < p0.depth && self.ready()
                        && self.takes == old(self).takes && self.covered == old(self).covered
                        && path_state(self@, d),
                    sizes_are(sizes@, p0.shapes()) && plans_light(
                        p0.opened.1.raw,
                        p0.update,
                        g@.shapes,
                    ),
                    0 <= g@.plan < p0.opened.1.raw.plans@.len() && g@.plan != p0.opened.1.load_plan
                        && !is_copy(p0, g@.plan),
                    submission_matches_step(g@, c@, *at, p0.shapes()),
                    submission_listed_below(p0, self@, g@, ahead(g@.lists, t as int) + j)
                        && submission_in_flight_below(p0, self@, g@, ahead(g@.lists, t as int) + j),
                decreases runs@.len() - j,
            {
                let ghost i = ahead(g@.lists, t as int) + j;
                proof {
                    lemma_run_placed(g@.lists, t as int, j as int);
                    lemma_run_table(g@, t as int, j as int);
                }
                self.send_run(&runs[j], first, sizes, (g, c), Ghost((p0, i, *at)))?;
                first = false;
                j += 1;
            }
            proof {
                lemma_ahead_ends(g@.lists, t as int);
            }
            t += 1;
        }
        let ghost i = g@.runs.len() as int;
        let rec = group.record();
        proof {
            assert(parts_apart(rec.made().parts) && parts_inside(
                rec.made().parts,
                rec.block().len() as int,
            )) by {
                reveal(step_checked);
                reveal(block_checked);
                lemma_cover_inside(rec.made().parts, rec.block().len() as int);
            }
        }
        let given = give_block(rec.parts(), rec.bytes());
        let ask = InvocationRequest {
            plan: at.plan,
            named_slots: &[],
            ints: rec.params(),
            given: given.as_slice(),
            is_load: false,
            starts_submission: first,
            steps: at.steps,
            block: Ghost((rec.made().parts, rec.block())),
        };
        proof {
            assert(asks(p0.update@[g@.table_at(i)], g@, i, ask.asked())) by {
                reveal(submission_matches_step);
                reveal(asks);
                reveal(requests_token_record);
            }
        }
        self.send_next(&ask, g, Ghost((p0, i)))
    }

    /// Submits one record of a submission: record `at.1`, after those before it.
    fn send_next(
        &mut self,
        ask: &InvocationRequest<'_>,
        g: Ghost<StepSubmissionInvocations>,
        at: Ghost<(PathView<B, K>, int)>,
    ) -> (r: Result<(), PathFault>)
        requires
            path_state(old(self)@, old(self).startup.served().d()) && old(self).ready(),
            submission_listed_below(at@.0, old(self)@, g@, at@.1) && submission_in_flight_below(
                at@.0,
                old(self)@,
                g@,
                at@.1,
            ),
            0 <= at@.1 <= g@.runs.len() && asks(
                at@.0.update@[g@.table_at(at@.1)],
                g@,
                at@.1,
                ask.asked(),
            ),
            steps_in_flight(at@.0.in_flight) < at@.0.depth,
            lists_fit(g@) && g@.shapes == at@.0.shapes() && plans_light(
                at@.0.opened.1.raw,
                at@.0.update,
                g@.shapes,
            ),
            0 <= g@.plan < at@.0.opened.1.raw.plans@.len() && g@.plan != at@.0.opened.1.load_plan
                && !is_copy(at@.0, g@.plan),
        ensures
            final(self).startup == old(self).startup && final(self).table == old(self).table
                && final(self).ready() && final(self).takes == old(self).takes
                && final(self).covered == old(self).covered,
            path_state(final(self)@, final(self).startup.served().d()) && final(self)@.sides.live()
                == (r is Ok),
            submission_listed_below(
                at@.0,
                final(self)@,
                g@,
                final(self)@.lists.0.len() - g@.first_record,
            ),
            final(self)@.next == g@.first_record + at@.1 + if r is Ok {
                1int
            } else {
                0int
            },
            r matches Err(e) ==> fault_says(
                e,
                final(self)@.lists.0.len() == g@.first_record + at@.1 + 1,
                g@.first_record + at@.1,
            ),
            final(self)@.lists.0.len() <= g@.first_record + at@.1 + 1,
            r is Ok ==> final(self)@.lists.0.len() == g@.first_record + at@.1 + 1
                && submission_in_flight_below(at@.0, final(self)@, g@, at@.1 + 1),
    {
        let ghost (p0, p, d, i) = (at@.0, self@, self.startup.served().d(), at@.1);
        proof {
            assert(path_later(p0, p) && p.lists.0.len() == g@.first_record + i) by {
                reveal(submission_listed_below);
            }
            assert(p.opened == p0.opened && p.shapes() == p0.shapes() && p.update == p0.update) by {
                reveal(path_later);
            }
            assert(p.next == g@.first_record + i) by {
                reveal(submission_in_flight_below);
            }
            lemma_ask_next(p0, p, d, g@, i, ask.asked());
        }
        let r = self.send_record(ask);
        proof {
            let w = lemma_some_sent(p, self@, d, ask.asked(), r);
            lemma_listed_more(p0, p, self@, d, g@, i, w);
            lemma_sent_later(p, self@, d, w);
            assert(self@.lists.0.len() == g@.first_record + i + if w is Some {
                1int
            } else {
                0int
            }) by {
                reveal(submission_listed_below);
            }
            if r is Ok {
                assert(submitted_record_applied(p, self@, d, w->Some_0)) by {
                    reveal(sent_one);
                }
                lemma_submission_in_flight_extended(p0, p, self@, d, g@, i, w->Some_0);
            }
        }
        r
    }

    /// Submits one run of a block table: a record of that table's update plan for the run's length,
    /// with the run's bytes in the inbox of each GPU's copy.
    fn send_run(
        &mut self,
        run: &TableRun,
        first: bool,
        sizes: &[(usize, usize)],
        g: (Ghost<StepSubmissionInvocations>, Ghost<CheckedStepInvocations>),
        at: Ghost<(PathView<B, K>, int, TokenInvocationTarget)>,
    ) -> (r: Result<(), PathFault>)
        requires
            path_state(old(self)@, old(self).startup.served().d()) && old(self).ready(),
            submission_listed_below(at@.0, old(self)@, g.0@, at@.1) && submission_in_flight_below(
                at@.0,
                old(self)@,
                g.0@,
                at@.1,
            ),
            0 <= at@.1 < g.0@.runs.len() && *run == g.0@.runs[at@.1] && first == (at@.1 == 0),
            submission_matches_step(g.0@, g.1@, at@.2, at@.0.shapes()) && sizes_are(
                sizes@,
                at@.0.shapes(),
            ),
            steps_in_flight(at@.0.in_flight) < at@.0.depth,
            plans_light(at@.0.opened.1.raw, at@.0.update, g.0@.shapes),
            0 <= g.0@.plan < at@.0.opened.1.raw.plans@.len() && g.0@.plan
                != at@.0.opened.1.load_plan && !is_copy(at@.0, g.0@.plan),
        ensures
            final(self).startup == old(self).startup && final(self).table == old(self).table
                && final(self).ready() && final(self).takes == old(self).takes
                && final(self).covered == old(self).covered,
            path_state(final(self)@, final(self).startup.served().d()) && final(self)@.sides.live()
                == (r is Ok),
            submission_listed_below(
                at@.0,
                final(self)@,
                g.0@,
                final(self)@.lists.0.len() - g.0@.first_record,
            ),
            final(self)@.next == g.0@.first_record + at@.1 + if r is Ok {
                1int
            } else {
                0int
            },
            r matches Err(e) ==> fault_says(
                e,
                final(self)@.lists.0.len() == g.0@.first_record + at@.1 + 1,
                g.0@.first_record + at@.1,
            ),
            final(self)@.lists.0.len() <= g.0@.first_record + at@.1 + 1,
            r is Ok ==> final(self)@.lists.0.len() == g.0@.first_record + at@.1 + 1
                && submission_in_flight_below(at@.0, final(self)@, g.0@, at@.1 + 1),
    {
        let ghost (p0, p, i) = (at@.0, self@, at@.1);
        let d = Ghost(self.startup.served().raw());
        proof {
            self.lemma_view();
            self.lemma_view_table();
            lemma_state(p, self.startup.served().d());
            reveal(submission_matches_step);
            assert(path_later(p0, p)) by {
                reveal(submission_listed_below);
            }
            assert(p.opened == p0.opened && p.shapes() == p0.shapes() && p.update == p0.update) by {
                reveal(path_later);
            }
            lemma_run_here(g.0@, i);
            assert(p.shapes().len() == p.tables.len());
            lemma_state_table(p, self.startup.served().d(), run.spec_table());
            reveal(sizes_are);
            assert(updates_opened(
                d@,
                p.update@[run.spec_table()],
                p.tables[run.spec_table()].shape.0,
                p.tables[run.spec_table()].shape.1,
            )) by {
                reveal(table_opened);
            }
        }
        let t = run.table();
        let size = sizes[t];
        let n = plan_for(self.update.row(t), run, d, Ghost((size.0 as int, size.1 as int)));
        let u = &self.update.row(t)[n];
        proof {
            reveal(updates_opened);
        }
        let (plan, ints) = (u.plan, u.ints_of(run, size, d));
        let given = run_inbox_bytes(u, run);
        let ghost v = *u;
        let ask = InvocationRequest {
            plan,
            named_slots: &[],
            ints: ints.as_slice(),
            given: given.as_slice(),
            is_load: false,
            starts_submission: first,
            steps: Ghost(no_step_record_keys()),
            block: Ghost((run_parts(v, *run), run.spec_bytes())),
        };
        proof {
            assert(p0.update@[t as int][n as int] == v);
            assert(asks_run(p0.update@[t as int][n as int], g.0@, i, ask.asked())) by {
                reveal(asks_run);
            }
            reveal(asks);
        }
        self.send_next(&ask, g.0, Ghost((p0, i)))
    }
}

} // verus!
