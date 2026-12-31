//! **Submits a pass** ([`PathParts::send_pass`]): one record of a plan that only proposes, with a
//! block that `build_plain` checked. It is a submission of its own without an update of a block
//! table, so it is sent like the last record of any other submission, and the same lemmas cover it.
//! It runs no step and has the names of a record that runs none.
use super::*;
#[cfg(verus_keep_ghost)]
use crate::session::path::calls::{
    ended_stays, lasts_of, no_step_record_keys, record_given, records_added, tables_stay,
};
#[cfg(verus_keep_ghost)]
use crate::session::path::view::PathTables;
#[cfg(verus_keep_ghost)]
use crate::session::path::InFlightSubmission;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::device_table::of_table;
use coral_runtime_table_checks::staged_facts::record_check::plain::{
    build_plain, PlainBlock, ProposingInvocation,
};
use coral_runtime_table_checks::staged_facts::record_uploads::BlockUploads;
use coral_runtime_table_checks::staged_facts::record_writer::plain::PlainRun;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::record_writer::plain::{
    plain_plan, runs_inside, words_placed, ProposingPlan, ProposingPlanWriter,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::record_check::plain_pages::passes_given;
use coral_runtime_table_checks::staged_facts::FactScratch;
#[cfg(verus_keep_ghost)]
use crate::session::opened_ok::{opened_ok, plan_ok};
#[cfg(verus_keep_ghost)]
use crate::session::opened_plans::{plain_opened, PlanOpened};
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::first_positions::FirstTable;
#[cfg(verus_keep_ghost)]
use crate::session::path::each_table::{
    lemma_plans_tabled, pages_aside, pass_table_index, pass_tabled, rows_list,
};
#[cfg(verus_keep_ghost)]
use crate::session::path::groups::{lemma_state_pages, lemma_state_rows};
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::table_of::pass_table;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::record_check::plain::plain_checked;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::record_check::plain::PlainCheckInputs;
use coral_runtime_table_checks::staged_facts::record_check::plain_pages::{PassPositions, PassInputs};
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::record_group::all_runs;
#[cfg(verus_keep_ghost)]
use crate::session::control::inbox_given::inbox_given;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::backend::frame_args;

verus! {

/// **What `send_pass` gives**: one record of plan `at.0` on the list, with its integers, its block
/// and no step; the block tables are unchanged. After an error the path has ended, and the record
/// is on the list if it reached the runner.
// verus-lint: allow(bytes): the block's bytes, as the record keeps them
#[verifier::opaque]
pub open(in crate::session) spec fn pass_gives<B: Backend, K: HostKernel<B>>(
    p: (PathView<B, K>, PathView<B, K>),
    tables: (PathTables, PathTables),
    at: (int, Seq<i64>, (Seq<InboxPart>, Seq<u8>)),
    r: Result<(), PathFault>,
) -> bool {
    alone_gives(p, tables, (at.0, at.1, no_step_record_keys(), at.2), r)
}

/// **What a submission of one record without an update gives** (`at`: its plan, integers, steps and
/// block): the record is on the list with these, under the next number, and the block tables are
/// unchanged. After an error the path has ended, no number was used up, and the record is on the
/// list if it reached the runner.
// verus-lint: allow(bytes): the block's bytes, as the record keeps them
// verus-lint: allow(no-new-open-spec): what the two calls that send such a record give, which each keeps under a name of its own
#[verifier::opaque]
pub open(in crate::session) spec fn alone_gives<B: Backend, K: HostKernel<B>>(
    p: (PathView<B, K>, PathView<B, K>),
    tables: (PathTables, PathTables),
    at: (int, Seq<i64>, InvocationSteps, (Seq<InboxPart>, Seq<u8>)),
    r: Result<(), PathFault>,
) -> bool {
    let (p0, p1) = p;
    let k = p0.lists.0.len() as int;
    &&& path_later(p0, p1) && ended_stays(p, tables.1, r is Err) && records_added(
        p0.opened.0.spec_plans(),
        p0.lists.2,
        p1.lists.2,
        0,
        at.0,
        at.2,
    )
    &&& p1.lists.1 == p0.lists.1 && p1.landed == p0.landed && p1.finished_records
        == p0.finished_records && p1.tables == p0.tables
    &&& p1.lists.0.len() == p1.lists.2.len() && k <= p1.lists.0.len() <= k + 1
    &&& p1.lists.0.len() == k + 1 ==> k < u64::MAX && record_given(p1, k, at.0, at.1, at.2, at.3)
    &&& p1.sides.live() == (r is Ok)
    &&& r is Ok ==> {
        &&& 1 <= k == p0.next && p1.next == k + 1 && p1.lists.0.len() == p1.next && sent_whole(
            p1.lists.0,
            k,
        )
        &&& lasts_of(p1.in_flight) == lasts_of(p0.in_flight).push(k as nat) && tables.1 == tables.0
    }
    &&& r is Err ==> tables.1 is None && p1.next <= k
    &&& r matches Err(e) ==> (p1.lists.0.len() == k + 1 <==> reached(e, k))
}

/// **What `pass_gives` says of the lists**, for a proof outside the path.
pub proof fn lemma_pass_listed<B: Backend, K: HostKernel<B>>(
    p: (PathView<B, K>, PathView<B, K>),
    tables: (PathTables, PathTables),
    at: (int, Seq<i64>, (Seq<InboxPart>, Seq<u8>)),
    r: Result<(), PathFault>,
    d: Deployment,
)
    requires
        pass_gives(p, tables, at, r),
        path_state(p.0, d) && path_state(p.1, d),
    ensures
        tables_stay(tables.0, tables.1),
        path_later(p.0, p.1),
        p.1.lists.1 == p.0.lists.1 && p.1.landed == p.0.landed && p.1.finished_records
            == p.0.finished_records && p.1.tables == p.0.tables,
        p.0.lists.2.is_prefix_of(p.1.lists.2) && p.1.lists.2.len() <= p.0.lists.2.len() + 1,
        p.1.lists.2.len() == p.0.lists.2.len() + 1 ==> {
            let k = p.0.lists.2.len() as int;
            let (x, s) = (p.1.lists.0[k], p.1.lists.2[k]);
            &&& k < u64::MAX && x.k == k && s.plan == at.0 && s.steps == no_step_record_keys().steps
                && s.names == no_step_record_keys().names
            &&& s.args == frame_args(x.frame) && s.args.ints == ints_den(at.1) && inbox_given(
                x.frame,
                x.ws,
                at.2.0,
                at.2.1,
            )
        },
        p.1.sides.live() == (r is Ok),
        r is Ok ==> p.0.next == p.0.lists.2.len() && p.1.next == p.0.next + 1 && p.1.lists.2.len()
            == p.1.next && p.1.in_flight.len() == p.0.in_flight.len() + 1,
        r is Err ==> p.1.next <= p.0.lists.2.len(),
{
    let (p0, p1) = p;
    lemma_state(p0, d);
    lemma_state(p1, d);
    lemma_listed_none(
        p0,
        d,
        StepSubmissionInvocations { first_record: p0.lists.0.len() as int, ..arbitrary() },
    );
    reveal(pass_gives);
    reveal(alone_gives);
    reveal(records_added);
    reveal(record_given);
    if r is Ok {
        assert(lasts_of(p1.in_flight).len() == p1.in_flight.len() && lasts_of(p0.in_flight).len()
            == p0.in_flight.len());
    }
}

/// Control: a pass whose record has a step is refused.
proof fn lemma_pass_with_step_refused<B: Backend, K: HostKernel<B>>(
    p: (PathView<B, K>, PathView<B, K>),
    tables: (PathTables, PathTables),
    at: (int, Seq<i64>, (Seq<InboxPart>, Seq<u8>)),
)
    requires
        p.1.lists.2.len() == p.0.lists.2.len() + 1 && p.0.lists.2.len() == p.0.lists.0.len(),
        p.1.lists.2.last().steps.len() > 0,
    ensures
        !pass_gives(p, tables, at, Ok(())),
{
    reveal(pass_gives);
    reveal(alone_gives);
    reveal(records_added);
}

/// A submission of one record without an update: its plan, integers, steps and block.
// verus-lint: allow(bytes): the block's bytes, as the record keeps them
// verus-lint: allow(no-new-open-spec): one constructor
pub open(super) spec fn alone_group<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    lists: Ragged<TableRun>,
    at: (int, Seq<i64>, InvocationSteps, (Seq<InboxPart>, Seq<u8>)),
) -> StepSubmissionInvocations {
    StepSubmissionInvocations {
        first_record: p.lists.0.len() as int,
        lists,
        runs: Seq::empty(),
        shapes: p.shapes(),
        plan: at.0,
        ints: at.1,
        steps: at.2,
        block: at.3,
    }
}

/// If no table has a run, there is no run at all.
proof fn lemma_no_runs(lists: Ragged<TableRun>, m: int)
    requires
        m <= lists@.len(),
        forall|t: int| 0 <= t < lists@.len() ==> (#[trigger] lists@[t]).len() == 0,
    ensures
        runs_of_tables_below(lists, m) == Seq::<TableRun>::empty(),
    decreases m,
{
    reveal(runs_of_tables_below);
    if m > 0 {
        lemma_no_runs(lists, m - 1);
        assert(lists@[m - 1].len() == 0);
        assert(runs_of_tables_below(lists, m) =~= Seq::empty());
    }
}

/// A submission without a run fits every table.
pub(super) proof fn lemma_alone_fits<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    lists: Ragged<TableRun>,
    at: (int, Seq<i64>, InvocationSteps, (Seq<InboxPart>, Seq<u8>)),
)
    requires
        lists@.len() == p.shapes().len(),
        forall|t: int| 0 <= t < lists@.len() ==> (#[trigger] lists@[t]).len() == 0,
    ensures
        lists_fit(alone_group(p, lists, at)),
{
    let g = alone_group(p, lists, at);
    lemma_no_runs(lists, lists@.len() as int);
    assert(g.runs == all_runs(lists));
    assert forall|t: int| 0 <= t < g.lists@.len() implies list_fits(
        g.shapes[t],
        t,
        #[trigger] g.lists@[t],
    ) by {
        reveal(list_fits);
        reveal(of_table);
    }
    reveal(lists_fit);
}

/// `alone_gives`, from what is known of the lists.
pub(super) proof fn lemma_alone_gives<B: Backend, K: HostKernel<B>>(
    p: (PathView<B, K>, PathView<B, K>),
    d: Deployment,
    tables: (PathTables, PathTables),
    g: StepSubmissionInvocations,
    r: Result<(), PathFault>,
)
    requires
        path_state(p.0, d) && path_state(p.1, d) && (!p.0.sides.live() ==> p.1 == p.0),
        submission_listed_below(p.0, p.1, g, p.1.lists.0.len() - g.first_record),
        g == alone_group(p.0, g.lists, (g.plan, g.ints, g.steps, g.block)) && 0 <= g.plan
            && lists_fit(g),
        p.1.sides.live() == (r is Ok) && p.1.next <= g.first_record + if r is Ok {
            1int
        } else {
            0int
        },
        r is Ok ==> p.1.lists.0.len() == g.first_record + 1 && submission_in_flight_below(
            p.0,
            p.1,
            g,
            1,
        ) && tables.1 == tables.0,
        r matches Err(e) ==> tables.1 is None && (p.1.lists.0.len() == g.first_record + 1
            <==> reached(e, g.first_record)),
    ensures
        alone_gives(p, tables, (g.plan, g.ints, g.steps, g.block), r),
{
    let (p0, p1) = p;
    lemma_added(p0, p1, g, p1.lists.0.len() - g.first_record);
    if r is Ok {
        reveal(submission_in_flight_below);
        assert(lasts_of(p1.in_flight) =~= lasts_of(p0.in_flight).push(g.first_record as nat)) by {
            assert forall|i: int| 0 <= i < p0.in_flight.len() implies p1.in_flight[i]
                == p0.in_flight[i] by {
                assert(p1.in_flight.drop_last()[i] == p1.in_flight[i]);
            }
        }
        lemma_state(p1, d);
        assert(sent_whole(p1.lists.0, g.first_record));
    }
    reveal(ended_stays);
    reveal(alone_gives);
}

/// `pass_gives` is `alone_gives` for a record without a step.
proof fn lemma_pass_gives<B: Backend, K: HostKernel<B>>(
    p: (PathView<B, K>, PathView<B, K>),
    tables: (PathTables, PathTables),
    at: (int, Seq<i64>, (Seq<InboxPart>, Seq<u8>)),
    r: Result<(), PathFault>,
)
    requires
        alone_gives(p, tables, (at.0, at.1, no_step_record_keys(), at.2), r),
    ensures
        pass_gives(p, tables, at, r),
{
    reveal(pass_gives);
}

/// An empty list of runs for each table.
pub(super) fn no_runs(n: usize) -> (l: Ragged<TableRun>)
    ensures
        l@.len() == n && forall|t: int| 0 <= t < n ==> (#[trigger] l@[t]).len() == 0,
{
    let mut l: Ragged<TableRun> = Ragged::new();
    let mut i: usize = 0;
    while i < n
        invariant
            i <= n && l@.len() == i && forall|t: int| 0 <= t < i ==> (#[trigger] l@[t]).len() == 0,
        decreases n - i,
    {
        l.append_row(Vec::new());
        i += 1;
    }
    l
}

/// What the passes of a record do in the plan's own cache.
#[derive(Clone, Copy)]
pub struct PassCacheInput<'a> {
    /// The rows of each pass, one entry for each batched request: how many rows are there, and how
    /// many it adds.
    pub requests: &'a [&'a [PassPositions]],
    /// The first row that the passes may read, one number for each batched request, the same for
    /// all passes. These are the session's numbers, never those of the caller of the pass.
    pub first: &'a [u32],
}

/// The tables of first rows that verified startup found in the plan.
// verus-lint: allow(no-new-open-spec): one field of the plan's writer, or nothing
pub open spec fn first_tables<U>(po: PlanOpened<U>) -> Seq<FirstTable> {
    match po.spec_plain_writer() {
        Some(w) => w.first@,
        None => Seq::empty(),
    }
}

/// **A block that was checked for a pass of plan `q`**: against the plan's own places and uploads,
/// and against the block table of the store that has its passes' positions, if there is one, with
/// the words that its last update sent.
// verus-lint: allow(no-new-open-spec): what the block was checked for, which the call that sends it hands on
pub open spec fn pass_made<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    q: int,
    m: PlainCheckInputs,
) -> bool {
    let (po, at) = (p.opened.0.spec_plans()[q], pass_table_index(p.stores.0));
    let table = pass_table(rows_list(p.update, p.shapes()), at);
    &&& m.plan == (ProposingPlan {
        d: p.opened.1.raw,
        q,
        places: po.spec_table_places(),
        uploads: po.spec_uploads(),
        table,
        first: first_tables(po),
        aside: pages_aside(po),
    })
    &&& 0 <= at < p.tables.len() ==> p.tables[at].notes.0.len() > 0 && m.words
        == p.tables[at].notes.0.last().update.after
}

/// The plan data by which a pass is checked, from verified startup and the tables.
proof fn lemma_pass_plan<B: Backend, K: HostKernel<B>>(p: PathView<B, K>, d: Deployment, q: int)
    requires
        path_state(p, d),
        0 <= q < p.opened.0.spec_plans().len()
            && p.opened.0.spec_plans()[q].spec_plan_invocation_kind() is Proposes,
    ensures
        q < p.opened.1.raw.plans@.len(),
        ({
            let (po, at) = (p.opened.0.spec_plans()[q], pass_table_index(p.stores.0));
            let t = pass_table(rows_list(p.update, p.shapes()), at);
            &&& po.spec_plain_writer() matches Some(w) && w.for_plan(
                ProposingPlan {
                    d: p.opened.1.raw,
                    q,
                    places: po.spec_table_places(),
                    uploads: po.spec_uploads(),
                    table: t,
                    first: first_tables(po),
                    aside: pages_aside(po),
                },
            )
            &&& 0 <= at < p.tables.len() ==> t.width == p.tables[at].shape.1
        }),
{
    lemma_state(p, d);
    reveal(opened_ok);
    assert(plan_ok::<B, K>(
        p.opened.0.spec_plans()[q],
        p.opened.1,
        p.host.0,
        p.opened.0.spec_hosts(),
        q,
    ));
    reveal(plan_ok);
    reveal(plain_opened);
    reveal(ProposingPlanWriter::writes_for);
    reveal(plain_plan);
    lemma_state_pages(p, d);
    lemma_plans_tabled(
        p.opened.1.raw,
        p.opened.0.spec_plans(),
        (p.pools, p.stores),
        p.update,
        p.shapes(),
    );
    lemma_state_rows(p);
    assert(pass_tabled(
        p.opened.0.spec_plans()[q],
        pass_table(rows_list(p.update, p.shapes()), pass_table_index(p.stores.0)),
    ));
}

impl<
    'a,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
> PathParts<'a, L, R, F, B, K> {
    /// Whether the copies to and from the host's memory have a queue of their own, which verified
    /// startup decided (`OpenedPlans::uses_copy_stream`).
    pub fn uses_copy_stream(&self) -> (r: bool)
        ensures
            r == self@.opened.0.spec_uses_copy_stream(),
    {
        proof {
            self.lemma_view_opened();
        }
        self.startup.plans().uses_copy_stream()
    }

    /// **Builds the block of a pass of plan `plan`** from the caller's words and checks it by every
    /// fact that the plan's copies state of them. The facts about the plan's own cache are checked
    /// by `stages`, the rows of each pass, and by block table number `table`, that of the store
    /// which has them, as it was last sent. The rows are counted from the first page that the table
    /// lists for a request. The first rows in `stages` are what each table of first rows in the
    /// block must hold. Nothing is sent. `scratch` is memory that the caller keeps from pass to
    /// pass. `None`: a word, a parameter or a row that the plan does not accept.
    pub fn build_pass(
        &self,
        plan: usize,
        params: &[i64],
        runs: &[PlainRun<'_>],
        stages: &PassCacheInput<'_>,
        table: usize,
        scratch: &mut FactScratch,
    ) -> (b: Option<PlainBlock>)
        requires
            self.inv(),
            plan < self@.opened.0.spec_plans().len()
                && self@.opened.0.spec_plans()[plan as int].spec_plan_invocation_kind() is Proposes,
            table == pass_table_index(self@.stores.0),
        ensures
            b matches Some(b) ==> b.made().params == params@ && pass_made(
                self@,
                plan as int,
                b.made(),
            ),
            // It holds these words, each in its place, and was checked with these rows.
            b matches Some(b) ==> words_placed(b.block(), runs@) && runs_inside(
                b.made().plan.places.parts@,
                runs@,
            ),
            b matches Some(b) ==> (self@.tables.len() > 0 ==> b.made().passes == passes_given(
                stages.requests@,
            ) && b.made().first == stages.first@),
    {
        proof {
            self.lemma_view_table();
            self.lemma_view_opened();
            lemma_state(self@, self.startup.served().d());
            lemma_pass_plan(self@, self.startup.served().d(), plan as int);
            lemma_state_rows(self@);
        }
        let raw = self.startup.deployment().data();
        let po = self.startup.plans().plan(plan);
        let writer = po.plain_writer()?;
        // If there is a block table, the pass is checked by it, whether its plan has a cache or
        // not.
        let pass = if self.update.rows() == 0 {
            None
        } else {
            Some(
                PassInputs {
                    passes: stages.requests,
                    table: self.sent_table(table)?,
                    first: stages.first,
                },
            )
        };
        let proposing = ProposingInvocation {
            writer,
            uploads: BlockUploads { contracts: raw.contracts.as_slice(), list: po.uploads() },
            ranges: raw.plans[plan].frame.params.as_slice(),
            params,
            runs,
            pass,
        };
        let of = Ghost(
            ProposingPlan {
                d: *raw,
                q: plan as int,
                places: po.spec_table_places(),
                uploads: po.spec_uploads(),
                table: pass_table(
                    rows_list(self@.update, self@.shapes()),
                    pass_table_index(self@.stores.0),
                ),
                first: first_tables(*po),
                aside: pages_aside(*po),
            },
        );
        build_plain(&proposing, of, Vec::new(), scratch).ok()
    }

    /// **Submits one record of plan `plan`, which only proposes, with the block `b` that was
    /// checked for this plan and for the block table as it was last sent**, and does not wait for
    /// it. After an error the path has ended.
    pub fn send_pass(&mut self, plan: usize, b: &PlainBlock) -> (r: Result<(), PathFault>)
        requires
            old(self).inv(),
            pass_made(old(self)@, plan as int, b.made()),
            old(self)@.sides.live() ==> steps_in_flight(old(self)@.in_flight) < old(self)@.depth,
        ensures
            final(self).inv() && final(self).startup() == old(self).startup(),
            pass_gives(
                (old(self)@, final(self)@),
                (old(self).table(), final(self).table()),
                (plan as int, b.made().params, (b.made().plan.places.parts@, b.block())),
                r,
            ),
    {
        let ghost (q, p0, d, t0) = (*self, self@, self.startup.served().d(), self.table);
        let ghost at = (plan as int, b.made().params, (b.made().plan.places.parts@, b.block()));
        proof {
            q.lemma_view();
            q.lemma_view_table();
            lemma_state(p0, d);
            reveal(table_kept);
            reveal(alone_gives);
        }
        let n = match &self.table {
            Some(t) => {
                proof {
                    lemma_table_open(p0, *t);
                }
                t.sizes().len()
            },
            None => self.update.rows(),
        };
        let lists = no_runs(n);
        let ghost all = (at.0, at.1, no_step_record_keys(), at.2);
        let ghost g = alone_group(p0, lists, all);
        proof {
            lemma_alone_fits(p0, lists, all);
            lemma_listed_none(p0, d, g);
        }
        if self.table.is_none() {
            proof {
                lemma_alone_gives((p0, p0), d, (t0, t0), g, Err(PathFault::Ended));
                lemma_pass_gives((p0, p0), (t0, t0), at, Err(PathFault::Ended));
            }
            return Err(PathFault::Ended);
        }
        let load = self.load_plan();
        proof {
            lemma_opened_plan::<B, K>(p0.opened.0, p0.opened.1, p0.host.0, load as int);
        }
        if self.next == 0 || plan >= self.startup.deployment().data().plans.len() || plan == load
            || self.plan_is_copy(plan) {
            let e = self.stop(PathFault::OutOfTurn);
            proof {
                self.lemma_view();
                self.lemma_view_table();
                lemma_listed_refused(p0, self@, d, g);
                lemma_alone_gives((p0, self@), d, (t0, self.table), g, Err(e));
                lemma_pass_gives((p0, self@), (t0, self.table), at, Err(e));
            }
            return Err(e);
        }
        self.prove_updates_take_one_slot();
        let bytes = b.bytes();
        proof {
            assert(parts_apart(at.2.0) && parts_inside(at.2.0, at.2.1.len() as int)) by {
                reveal(plain_checked);
            }
            assert(submission_in_flight_below(p0, p0, g, 0)) by {
                reveal(submission_in_flight_below);
            }
        }
        let given = give_block(b.parts(), bytes);
        let ask = InvocationRequest {
            plan,
            named_slots: &[],
            ints: b.params(),
            given: given.as_slice(),
            is_load: false,
            starts_submission: true,
            steps: Ghost(no_step_record_keys()),
            block: Ghost(at.2),
        };
        proof {
            assert(asks(p0.update@[g.table_at(0)], g, 0, ask.asked())) by {
                reveal(asks);
                reveal(requests_token_record);
            }
        }
        let r = self.send_next(&ask, Ghost(g), Ghost((p0, 0)));
        let ghost sent = *self;
        if r.is_err() {
            self.table = None;
        }
        proof {
            sent.lemma_view_noted(self);
            self.lemma_view();
            self.lemma_view_table();
            lemma_alone_gives((p0, self@), d, (t0, self.table), g, r);
            lemma_pass_gives((p0, self@), (t0, self.table), at, r);
        }
        r
    }
}

} // verus!
