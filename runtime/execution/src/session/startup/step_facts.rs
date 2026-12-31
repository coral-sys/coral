//! **What each step of a session reads that was computed once** ([`StepFacts`]): the leaves to
//! which the step rule gives values, and for each plan where it hands its outputs to the host.
//! `VerifiedStartup` holds these facts, so they are right for the rule and the deployment that run,
//! and no call can change them.
#![allow(
    non_shorthand_field_patterns,
    reason = "the verus! macro writes a field pattern `x` out as `x: x`"
)]
use super::super::leaves_given::{open_leaves, RuleLeaves};
use super::super::opened_plans::{OpenedPlans, PlanOpened};
use coral_runtime_table_checks::frame_names::kind::stepless;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::bounds::input_bounds_ok;
use coral_plan_ir::data::{AssertData, DeploymentData};
use coral_spec::model::value::WordKindData;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::data::{PlanData, ViewData};
#[cfg(verus_keep_ghost)]
use coral_plan_verifier::output_fact::output_fact_ok;
use coral_plan_verifier::output_fact::{output_fact, OutputFact};
use coral_plan_ir::plugin::library::FormatData;
use coral_plan_ir::plugin::links::Links;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::plugin::library::{decodes_word, format_ok, formats_ok};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::links::LinksV;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::Deployment;
use coral_spec::model::eval::CodecEnv;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::CodecId;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::word_width;
use vstd::prelude::*;
use coral_plan_ir::data::kind_width;

verus! {

/// What a plan's records hand to the host.
pub struct PlanOutput {
    /// Where the output rows lie in its readback, and the kind of their words. `None`: it hands the
    /// host none.
    pub output: Option<(OutputFact, WordKindData)>,
}

/// What a session computes once.
pub struct StepFacts {
    leaves: RuleLeaves,
    plans: Vec<PlanOutput>,
}

/// Unit `f.unit` is the only host read of the opened plan `po`, on the host (of `hosts`)
/// that `f` names.
// verus-lint: allow(no-new-open-spec): four fields compared; the session's reader of outboxes takes them as stated
pub open spec fn read_there<U>(po: PlanOpened<U>, hosts: Seq<u64>, f: OutputFact) -> bool {
    &&& po.spec_plan_host_reads().len() == 1 && po.spec_plan_host_reads()[0].0 == f.unit
    &&& po.spec_read_hosts().len() == 1 && po.spec_read_hosts()[0] < hosts.len()
        && hosts[po.spec_read_hosts()[0] as int] == f.host
}

/// The words that exit fact `f` of plan `q` states are integers of kind `w`: its codec decodes them
/// so, and each has the width of that kind.
// verus-lint: allow(no-new-open-spec): the session's outputs are read by it as stated (`backed::fact_of_plan`)
pub open spec fn words_right(
    d: Deployment,
    cx: CodecEnv,
    q: nat,
    f: OutputFact,
    w: WordKindData,
) -> bool {
    decodes_word(cx, d.plans[q as int].exit[f.exit as int]->Stores_view.codec, w.den()) && f.width
        == word_width(w.den())
}

/// Plan `q`, opened to `po` on the hosts `hosts`, hands the rule's output to the host as `x`
/// says: at its output fact, which the plan's one host read reads, in words of the kind that `x`
/// names. The plan was opened with the same fact, so all outputs of a record leave at one fact.
#[verifier::opaque]
pub open spec fn out_right<U>(
    d: Deployment,
    cx: CodecEnv,
    l: LinksV,
    q: nat,
    po: PlanOpened<U>,
    hosts: Seq<u64>,
    x: PlanOutput,
) -> bool {
    x.output matches Some(o) ==> output_fact_ok(d, q, l.output, o.0) && read_there(po, hosts, o.0)
        && words_right(d, cx, q, o.0, o.1) && po.spec_output() == Some(o.0)
}

/// The kind of the words that exit fact `f` of plan `q` states. `None`: they are not integers, or
/// `f` has another width than such a word.
fn find_word_kind(
    d: &DeploymentData,
    formats: &[FormatData],
    q: usize,
    f: &OutputFact,
    Ghost(cx): Ghost<CodecEnv>,
) -> (r: Option<WordKindData>)
    requires
        q < d.plans@.len(),
        formats_ok(cx, formats@),
    ensures
        r matches Some(w) ==> words_right(d.den(), cx, q as nat, *f, w),
{
    let exit = &d.plans[q].exit;
    if f.exit >= exit.len() as u64 {
        return None;
    }
    let AssertData::Stores { view, .. } = &exit[f.exit as usize] else {
        return None;
    };
    if view.codec >= formats.len() as u64 {
        return None;
    }
    let w = formats[view.codec as usize].word?;
    let fits = f.width == kind_width(&w);
    if !fits {
        return None;
    }
    proof {
        reveal(formats_ok);
        reveal(DeploymentData::den);
        reveal(PlanData::den);
        reveal(AssertData::den);
        reveal(ViewData::den);
        let c = view.codec as int;
        assert(format_ok(cx, CodecId(c as nat), formats@[c]));
        assert(d.den().plans[q as int].exit[f.exit as int] == exit@[f.exit as int].den());
        assert(d.den().plans[q as int].exit[f.exit as int]->Stores_view.codec == CodecId(c as nat));
    }
    Some(w)
}

/// If `true`, the one host read of `p` is unit `f.unit`, on the host of `hosts` that `f`
/// names.
fn check_only_host_read<U>(p: &PlanOpened<U>, hosts: &[u64], f: &OutputFact) -> (r: bool)
    ensures
        r ==> read_there(*p, hosts@, *f),
{
    let (reads, host_indices) = (p.reads(), p.read_rows());
    if reads.len() != 1 || host_indices.len() != 1 || host_indices[0] >= hosts.len() {
        return false;
    }
    let same = reads[0].0 as u64 == f.unit;
    same && hosts[host_indices[0]] == f.host
}

/// If `true`, the plan was opened with output fact `f`.
fn same_place(g: Option<OutputFact>, f: &OutputFact) -> (r: bool)
    ensures
        r ==> g == Some(*f),
{
    match g {
        Some(g) => g.exit == f.exit && g.unit == f.unit && g.writer == f.writer && g.host == f.host
            && g.buffer == f.buffer && g.at == f.at && g.n == f.n && g.width == f.width,
        None => false,
    }
}

impl StepFacts {
    /// The leaves to which the rule gives values.
    pub closed spec fn spec_rule_leaves(&self) -> RuleLeaves {
        self.leaves
    }

    /// What each plan hands to the host.
    pub closed spec fn spec_plan_outputs(&self) -> Seq<PlanOutput> {
        self.plans@
    }

    /// **These facts are right for deployment `d` with the codecs `cx` under the rule's links
    /// `l`**, whose plans opened to `o`.
    #[verifier::opaque]
    pub open spec fn right<U>(
        &self,
        d: Deployment,
        cx: CodecEnv,
        l: LinksV,
        o: OpenedPlans<U>,
    ) -> bool {
        &&& self.spec_rule_leaves().graph() == d.reference_graph && self.spec_rule_leaves().wf(l)
        &&& self.spec_plan_outputs().len() == d.plans.len() && forall|q: int|
            0 <= q < self.spec_plan_outputs().len() ==> out_right(
                d,
                cx,
                l,
                q as nat,
                o.spec_plans()[q],
                o.spec_hosts(),
                #[trigger] self.spec_plan_outputs()[q],
            )
    }

    /// The facts stay right for plans whose host units moved: each plan has the same host reads, on
    /// the same hosts, and the same output fact.
    pub proof fn lemma_right_moved<U>(
        &self,
        d: Deployment,
        cx: CodecEnv,
        l: LinksV,
        a: OpenedPlans<U>,
        b: OpenedPlans<U>,
    )
        requires
            self.right(d, cx, l, a),
            b.spec_hosts() == a.spec_hosts(),
            forall|q: int|
                0 <= q < d.plans.len() ==> (#[trigger] b.spec_plans()[q]).spec_plan_host_reads()
                    == a.spec_plans()[q].spec_plan_host_reads()
                    && b.spec_plans()[q].spec_read_hosts() == a.spec_plans()[q].spec_read_hosts()
                    && b.spec_plans()[q].spec_output() == a.spec_plans()[q].spec_output(),
        ensures
            self.right(d, cx, l, b),
    {
        reveal(StepFacts::right);
        reveal(out_right);
        assert forall|q: int| 0 <= q < self.spec_plan_outputs().len() implies out_right(
            d,
            cx,
            l,
            q as nat,
            b.spec_plans()[q],
            b.spec_hosts(),
            #[trigger] self.spec_plan_outputs()[q],
        ) by {
            assert(out_right(
                d,
                cx,
                l,
                q as nat,
                a.spec_plans()[q],
                a.spec_hosts(),
                self.spec_plan_outputs()[q],
            ));
        }
    }

    /// **What the output `out` of plan `q` says**, for a reader that reveals nothing here: its fact
    /// is where the plan hands the output over (`output_fact_ok`), an exit fact about a stored
    /// value. The plan's one host read reads it there (`read_there`), and its words are of the kind
    /// that `out` names (`words_right`).
    pub proof fn lemma_output<U>(
        &self,
        d: Deployment,
        cx: CodecEnv,
        l: LinksV,
        o: OpenedPlans<U>,
        q: int,
        out: (OutputFact, WordKindData),
    )
        requires
            self.right(d, cx, l, o),
            0 <= q < self.spec_plan_outputs().len() && self.spec_plan_outputs()[q].output == Some(
                out,
            ),
        ensures
            self.spec_plan_outputs().len() == d.plans.len(),
            output_fact_ok(d, q as nat, l.output, out.0),
            out.0.exit < d.plans[q].exit.len() && d.plans[q].exit[out.0.exit as int] is Stores,
            read_there(o.spec_plans()[q], o.spec_hosts(), out.0),
            words_right(d, cx, q as nat, out.0, out.1),
            o.spec_plans()[q].spec_output() == Some(out.0),
    {
        reveal(StepFacts::right);
        reveal(out_right);
        reveal(output_fact_ok);
        assert(out_right(
            d,
            cx,
            l,
            q as nat,
            o.spec_plans()[q],
            o.spec_hosts(),
            self.spec_plan_outputs()[q],
        ));
    }

    /// The leaves to which the rule gives values.
    pub fn rule_leaves(&self) -> (r: &RuleLeaves)
        ensures
            *r == self.spec_rule_leaves(),
    {
        &self.leaves
    }

    /// How many plans there are.
    pub fn plan_count(&self) -> (n: usize)
        ensures
            n == self.spec_plan_outputs().len(),
    {
        self.plans.len()
    }

    /// Where plan `q` hands its output rows to the host, and the kind of their words. `None`: it
    /// hands the host none.
    pub fn output(&self, q: usize) -> (r: Option<&(OutputFact, WordKindData)>)
        requires
            q < self.spec_plan_outputs().len(),
        ensures
            r is Some == self.spec_plan_outputs()[q as int].output is Some,
            r matches Some(x) ==> self.spec_plan_outputs()[q as int].output == Some(*x),
    {
        self.plans[q].output.as_ref()
    }

    /// The facts of deployment `d` under the rule's links `l`, where `formats` describes the codecs
    /// `cx` and the plans opened to `opened`. `None`: the rule cannot give some leaf a value, or a
    /// plan hands the output over in words that are not integers, at another fact than the one with
    /// which it was opened, or where its one host read does not read it.
    pub(super) fn find<U>(
        d: &DeploymentData,
        l: &Links,
        formats: &[FormatData],
        opened: &OpenedPlans<U>,
        Ghost(cx): Ghost<CodecEnv>,
    ) -> (r: Option<Self>)
        requires
            input_bounds_ok(*d),
            formats_ok(cx, formats@),
            opened.spec_plans().len() == d.plans@.len(),
        ensures
            r matches Some(x) ==> x.right(d.den(), cx, l@, *opened),
    {
        let leaves = open_leaves(&d.reference_graph, l)?;
        let mut plans: Vec<PlanOutput> = Vec::with_capacity(d.plans.len());
        let mut steps: u64 = 0;
        let mut q: usize = 0;
        while q < d.plans.len()
            invariant
                input_bounds_ok(*d),
                formats_ok(cx, formats@),
                opened.spec_plans().len() == d.plans@.len(),
                q <= d.plans@.len() && plans@.len() == q,
                forall|j: int|
                    0 <= j < q ==> out_right(
                        d.den(),
                        cx,
                        l@,
                        j as nat,
                        opened.spec_plans()[j],
                        opened.spec_hosts(),
                        #[trigger] plans@[j],
                    ),
            decreases d.plans@.len() - q,
        {
            let p = opened.plan(q);
            let runs = !stepless(p.plan_invocation_kind());
            let x = if runs {
                output_fact(d, q, l.output.0, &mut steps)
            } else {
                None
            };
            let output = match x {
                Some(f) => {
                    let w = find_word_kind(d, formats, q, &f, Ghost(cx))?;
                    // The same search found this fact when the plan was opened, so all records of
                    // the plan use one place.
                    if !check_only_host_read(p, opened.hosts(), &f) || !same_place(p.output(), &f) {
                        return None;
                    }
                    Some((f, w))
                },
                None => None,
            };
            let out = PlanOutput { output };
            proof {
                assert(out_right(
                    d.den(),
                    cx,
                    l@,
                    q as nat,
                    opened.spec_plans()[q as int],
                    opened.spec_hosts(),
                    out,
                )) by {
                    reveal(out_right);
                }
            }
            plans.push(out);
            q += 1;
        }
        let r = StepFacts { leaves, plans };
        proof {
            reveal(DeploymentData::den);
            reveal(StepFacts::right);
        }
        Some(r)
    }
}

} // verus!
