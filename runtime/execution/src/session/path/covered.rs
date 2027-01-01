//! **What a path keeps to write its records' blocks** ([`CoveredPlans`]): the writer's side of each
//! plan of batch tokens, made by verified startup, which refuses a plan without one
//! (`PathRefused::Block`); and how many records were written, and how many were refused because
//! their numbers do not fit the plan.
#[cfg(verus_keep_ghost)]
use crate::session::opened_ok::OpenCtx;
#[cfg(verus_keep_ghost)]
use crate::session::opened_plans::{units_listed, OpenedPlans, PlanOpened};
use crate::session::path::PathParts;
use coral_runtime_table_checks::session_library::SessionLibrary;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::kept_block::step::BlockBuilderPlan;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::kept_block::kept::late_of;
use coral_runtime_table_checks::staged_facts::kept_block::step::BlockBuilder;
use coral_runtime_table_checks::staged_facts::record_writer::LeafWriteSpec;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::record_writer::PlanBlockWriter;
use coral_runtime_table_checks::staged_facts::row_lists::{row_lists, RowLists};
use coral_runtime_table_checks::staged_facts::written::rows_give::PageMarks;
use coral_runtime_plugin::plugin::backend::{Backend, HostKernel};
use coral_runtime_plugin::plugin::checkpoint::CheckpointFormat;
use coral_runtime_plugin::plugin::StepRule;
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::OpList;
#[cfg(verus_keep_ghost)]
use coral_graph_ir::data::reference_node_id;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::step_rule::plain_place;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::data::ContractData;
use coral_plan_dataflow::table_writer::TableWriter;
use vstd::prelude::*;

verus! {

/// The writers' sides and counters that the module describes.
pub struct CoveredPlans<W> {
    /// For each plan its side: `Some` if its records run batch tokens.
    pub(super) sides: Vec<Option<BlockBuilder<W>>>,
    /// Which pages a step has written: working memory of one check, kept between steps so that it
    /// is not allocated again.
    pub(super) marks: PageMarks,
    /// How many records of batch tokens were written, and how many refused. A refusal means that a
    /// caller asked for a step that no plan has; it never happens in a served run.
    pub(super) made: (u64, u64),
}

impl<W: TableWriter> CoveredPlans<W> {
    /// The sides that verified startup made, before the first block is written.
    pub(super) fn of(sides: Vec<Option<BlockBuilder<W>>>) -> (c: CoveredPlans<W>)
        ensures
            c.sides == sides && c.marks.ok(),
    {
        CoveredPlans { sides, marks: PageMarks::new(), made: (0, 0) }
    }

    /// Counts one more record, written or refused.
    pub(super) fn count(&mut self, written: bool)
        ensures
            final(self).sides == old(self).sides && final(self).marks == old(self).marks,
    {
        let (a, b) = self.made;
        self.made = if written {
            (a.saturating_add(1), b)
        } else {
            (a, b.saturating_add(1))
        };
    }
}

/// The part of each side that never changes.
// verus-lint: allow(no-new-open-spec): one map
pub(super) open(super) spec fn fixed_of<W: TableWriter>(sides: Seq<Option<BlockBuilder<W>>>) -> Seq<
    Option<BlockBuilderPlan>,
> {
    sides.map_values(
        |s: Option<BlockBuilder<W>>|
            match s {
                Some(s) => Some(s.fixed()),
                None => None::<BlockBuilderPlan>,
            },
    )
}

/// Writing a record leaves the fixed part of its side as it was.
pub(super) proof fn lemma_fixed_stays<W: TableWriter>(
    a: Seq<Option<BlockBuilder<W>>>,
    b: Seq<Option<BlockBuilder<W>>>,
    q: int,
)
    requires
        a.len() == b.len() && 0 <= q < a.len() && forall|i: int|
            0 <= i < a.len() && i != q ==> #[trigger] b[i] == a[i],
        a[q] matches Some(s) && b[q] matches Some(t) && t.fixed() == s.fixed(),
    ensures
        fixed_of(b) == fixed_of(a),
{
    assert(fixed_of(b) =~= fixed_of(a));
}

/// **The step rule accepts every leaf that a side ties to the steps' positions**
/// (`StepRule::is_place`), whatever was written since verified startup.
#[verifier::opaque]
pub open spec fn sides_tied<O: OpList, R: StepRule<O>>(
    rule: R,
    fixed: Seq<Option<BlockBuilderPlan>>,
) -> bool {
    forall|q: int, j: int|
        0 <= q < fixed.len() && fixed[q] is Some && 0 <= j < fixed[q]->0.tied().len()
            ==> plain_place::<O, R>(rule, reference_node_id((#[trigger] fixed[q]->0.tied()[j]).0))
}

/// Side `q` belongs to plan `q`.
// verus-lint: allow(no-new-open-spec): the term that `sides_match_plans` is matched on
pub(super) open(super) spec fn side_right<U, W: TableWriter>(
    ks: Seq<ContractData>,
    plans: Seq<PlanOpened<U>>,
    writers: Seq<Option<PlanBlockWriter>>,
    sides: Seq<Option<BlockBuilder<W>>>,
    q: int,
) -> bool {
    let p = plans[q];
    sides[q] matches Some(s) ==> {
        &&& q < writers.len()
        &&& writers[q] matches Some(w) && p.spec_params() matches Some(x) && s.right(
            w,
            p.spec_table_places(),
            p.spec_plan_entry_facts(),
            x.names,
            (ks, p.spec_uploads()),
        )
    }
}

/// Each side belongs to its plan. `ks`: the contracts that state the facts of the plans' uploads.
#[verifier::opaque]
pub(super) open(super) spec fn sides_match_plans<U, W: TableWriter>(
    ks: Seq<ContractData>,
    plans: Seq<PlanOpened<U>>,
    writers: Seq<Option<PlanBlockWriter>>,
    sides: Seq<Option<BlockBuilder<W>>>,
) -> bool {
    forall|q: int| 0 <= q < sides.len() ==> #[trigger] side_right(ks, plans, writers, sides, q)
}

/// `sides_match_plans` still holds after the host units move into the session's list.
pub(super) proof fn lemma_sides_moved<U, W: TableWriter>(
    ks: Seq<ContractData>,
    o: (Seq<PlanOpened<U>>, Seq<PlanOpened<U>>),
    list: Seq<U>,
    writers: Seq<Option<PlanBlockWriter>>,
    sides: Seq<Option<BlockBuilder<W>>>,
)
    requires
        sides_match_plans(ks, o.0, writers, sides) && sides.len() <= o.0.len() == o.1.len(),
        forall|p: int| 0 <= p < o.0.len() ==> units_listed(o.0[p], #[trigger] o.1[p], list),
    ensures
        sides_match_plans(ks, o.1, writers, sides),
{
    reveal(sides_match_plans);
    assert forall|q: int| 0 <= q < sides.len() implies #[trigger] side_right(
        ks,
        o.1,
        writers,
        sides,
        q,
    ) by {
        assert(side_right(ks, o.0, writers, sides, q) && units_listed(o.0[q], o.1[q], list));
        reveal(units_listed);
    }
}

/// **Each side belongs to its plan**, and the page marks are well formed.
// verus-lint: allow(no-new-open-spec): two parts, the wide one opaque
pub(super) open(super) spec fn sides_right<U, W: TableWriter>(
    opened: (OpenedPlans<U>, OpenCtx),
    writers: Seq<Option<PlanBlockWriter>>,
    c: CoveredPlans<W>,
) -> bool {
    c.marks.ok() && sides_match_plans(
        opened.1.raw.contracts@,
        opened.0.spec_plans(),
        writers,
        c.sides@,
    )
}

impl<
    'a,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
> PathParts<'a, L, R, F, B, K> {
    /// How many records of batch tokens were written, and how many refused.
    pub fn block_counts(&self) -> (n: (u64, u64)) {
        self.covered.made
    }

    /// **The client inputs of plan `plan`**, in the order in which a step gives its runs
    /// (`StepInvocationInputs::runs`), and which of them gets its words late. `None`: its records
    /// run no batch tokens.
    pub fn inputs(&self, plan: usize) -> (r: Option<(&[LeafWriteSpec], Option<usize>)>)
        ensures
            r matches Some((xs, late)) ==> ({
                let (sides, writers) = self.view().kept_sides();
                &&& plan < sides.len() && plan < writers.len()
                &&& writers[plan as int] matches Some(w) && xs@ == w.leaves_plan@
                &&& sides[plan as int] matches Some(s) && late == late_of(s.columns.late)
            }),
    {
        if plan >= self.covered.sides.len() || plan >= self.writers.len() {
            return None;
        }
        proof {
            reveal(PathParts::view);
        }
        match (&self.writers[plan], &self.covered.sides[plan]) {
            (Some(w), Some(s)) => Some((w.leaves_plan.as_slice(), s.late_input())),
            _ => None,
        }
    }

    /// How many plans of batch tokens hold their block, and how many such plans there are. The two
    /// are equal while no record is being written. For inspection only; no contract covers it.
    pub fn block_holder_counts(&self) -> (n: (usize, usize)) {
        let sides = &self.covered.sides;
        let (mut home, mut all, mut q) = (0usize, 0usize, 0usize);
        while q < sides.len()
            invariant
                home <= q && all <= q && q <= sides@.len(),
            decreases sides@.len() - q,
        {
            if let Some(s) = &sides[q] {
                all += 1;
                if s.is_home() {
                    home += 1;
                }
            }
            q += 1;
        }
        (home, all)
    }

    /// For each plan whose blocks are checked for facts that no law gives: the plan's index and the
    /// number of such facts, which each of its records pays for. For inspection only; no contract
    /// covers it.
    pub fn facts_asked(&self) -> (n: Vec<(usize, usize)>) {
        let sides = &self.covered.sides;
        let mut all: Vec<(usize, usize)> = Vec::new();
        let mut q: usize = 0;
        while q < sides.len()
            decreases sides@.len() - q,
        {
            if let Some(s) = &sides[q] {
                let n = s.asked().len();
                if n > 0 {
                    all.push((q, n));
                }
            }
            q += 1;
        }
        all
    }

    /// For each plan the places of its two lists of rows, which are the lengths of its own tables.
    /// `Err`: a plan whose lists do not fit each other. For the scheduler; no contract covers it,
    /// and nothing rests on it, since each step is counted again before a launch.
    pub fn row_lists(&self) -> (r: Result<Vec<Option<RowLists>>, &'static str>) {
        let mut all: Vec<Option<RowLists>> = Vec::new();
        let mut q: usize = 0;
        while q < self.writers.len()
            decreases self.writers@.len() - q,
        {
            all.push(
                match &self.writers[q] {
                    Some(w) => match row_lists(w.numbers_plan.as_slice()) {
                        Ok(of) => of,
                        Err(why) => return Err(why),
                    },
                    None => None,
                },
            );
            q += 1;
        }
        Ok(all)
    }
}

} // verus!
