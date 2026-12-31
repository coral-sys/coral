//! **Where each plan's counts are in what the host reads** ([`PlanCounts`]). If several devices
//! each make the same decision, the plan compares what they took, and the count of the places where
//! they differ reaches the host after the step's words (`coral_plan_dataflow::lists_compared`).
//! This module checks that the host reads it: the plan's one read comes after the copy that brings
//! the count, it contains the count's word, and nothing writes that word in between. So the session
//! finds each count at a known place in the bytes of the read, and checks it before it notes any
//! word.
#![allow(
    clippy::len_zero,
    reason = "Verus specifies Vec::len, which the proofs read"
)]
#![allow(
    clippy::manual_map,
    reason = "Option::map takes a closure, which Verus does not specify"
)]
#![allow(
    clippy::question_mark,
    reason = "Verus reads the explicit match; `?` has no specification for a changed error"
)]
use super::super::opened_plans::{OpenedPlans, PlanOpened};
use coral_collections::ragged::Ragged;
use coral_runtime_table_checks::frame_names::kind::InvocationKind;
use coral_runtime_runner::host_units::PlanRead;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::bounds::input_bounds_ok;
use coral_plan_ir::data::{DeploymentData, LinearData, WordData};
use coral_plan_ir::ids::BufferIx;
use coral_plan_ir::plugin::library::FormatData;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::plugin::library::{decodes_word, env_of, format_ok, formats_ok};
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::{law::operator_semantics_of, op::attr_words};
use coral_plan_ir::plugin::codec::CodecList;
use coral_graph_ir::plugin::op::{OpClass, OpList};
use coral_plan_ir::refusal::Refusal;
use coral_plan_devices::copy::holds::check_block_holds;
#[cfg(verus_keep_ghost)]
use coral_plan_devices::copy::holds::block_holds;
use coral_plan_analysis::inside::check_view_fits;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::data::{TargetData, ViewData};
use coral_plan_dataflow::count_reaches_host::{build_count_view, check_count_reaches_host, SeenAt};
use coral_plan_dataflow::lists_compared::{check_plan_compared, LibrarySaid};
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::count_reaches_host::{count_reaches_host, count_view};
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::lists_compared::{plan_compared, ListCount};
use coral_plan_dataflow::values_disjoint::name_fits_x;
use coral_plan_dataflow::values_src::{check_between, contract_at};
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::values_src::{contracts_named, unit_contract, units_disjoint};
use coral_spec::execution::plan_verifier::SemanticsEnv;
use coral_spec::model::eval::CodecEnv;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::{CodecId, OperatorSemantics, Tensor};
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::OpId;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::WordKind;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::Linear;
use coral_spec::model::value::WordKindData;
use vstd::prelude::*;

pub use refusal::CountRefused;

/// The refusal, in a module of its own because Verus generates undocumented accessors for a
/// struct's fields.
mod refusal {
    #![allow(missing_docs, reason = "Verus generates undocumented accessors")]
    use vstd::prelude::*;

    verus! {

/// A plan whose devices may decide differently without the host learning of it.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct CountRefused {
    /// The plan.
    pub plan: usize,
    /// The unit that decides or counts. `None`: the check names none.
    pub unit: Option<u64>,
    /// The reason.
    pub why: &'static str,
}

} // verus!
}

verus! {

/// The count reaches the host's memory, but the host does not read it there, or reads it only after
/// it may have been overwritten.
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const UNREAD: &'static str = "the host does not read the count of a comparison";

/// Nobody waits for the load or for an update of the block table, and they leave nothing for the
/// host to read.
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const NOBODY_WAITS: &'static str =
    "the load or an update of the block table makes a decision on several devices, and nobody reads what it leaves";

/// Format `c` is a 32-bit integer: the core decodes each four bytes as one.
// verus-lint: allow(no-new-open-spec): either of two named facts
pub open spec fn whole_number(cx: CodecEnv, c: CodecId) -> bool {
    decodes_word(cx, c, WordKind::I32) || decodes_word(cx, c, WordKind::U32)
}

/// `whole` marks only formats of which every four bytes are an integer.
#[verifier::opaque]
pub open spec fn numbers_only(cx: CodecEnv, whole: Seq<bool>) -> bool {
    forall|c: int|
        0 <= c < whole.len() && #[trigger] whole[c] ==> whole_number(cx, CodecId(c as nat))
}

/// Finds the formats that consist only of integers of four bytes each.
fn number_formats(formats: &[FormatData], Ghost(cx): Ghost<CodecEnv>) -> (r: Vec<bool>)
    requires
        formats_ok(cx, formats@),
    ensures
        numbers_only(cx, r@),
{
    let mut r: Vec<bool> = Vec::with_capacity(formats.len());
    let mut c: usize = 0;
    proof {
        reveal(numbers_only);
    }
    while c < formats.len()
        invariant
            formats_ok(cx, formats@),
            c <= formats@.len() && r@.len() == c,
            forall|x: int| 0 <= x < c && #[trigger] r@[x] ==> whole_number(cx, CodecId(x as nat)),
        decreases formats@.len() - c,
    {
        let whole = matches!(formats[c].word, Some(WordKindData::I32 | WordKindData::U32));
        let ghost was = r@;
        r.push(whole);
        proof {
            let i = c as int;
            lemma_whole_number(cx, formats@, i);
            assert forall|x: int| 0 <= x < i + 1 && #[trigger] r@[x] implies whole_number(
                cx,
                CodecId(x as nat),
            ) by {
                if x < i {
                    assert(was[x]);
                }
            }
        }
        c += 1;
    }
    r
}

/// A format that is one 32-bit integer word decodes it as the core does.
proof fn lemma_whole_number(cx: CodecEnv, formats: Seq<FormatData>, c: int)
    requires
        formats_ok(cx, formats) && 0 <= c < formats.len(),
    ensures
        formats[c].word matches Some(k) ==> (k is I32 || k is U32 ==> whole_number(
            cx,
            CodecId(c as nat),
        )),
{
    reveal(formats_ok);
    assert(format_ok(cx, CodecId(c as nat), formats[c]));
    if let Some(k) = formats[c].word {
        assert(decodes_word(cx, CodecId(c as nat), k.den()));
    }
}

/// Operator `op` accepts a result only if it has an exact value for the inputs, so it leaves one
/// answer. (The core's `leaves_nothing_open`.)
#[verifier::opaque]
pub open spec fn one_answer(p: OperatorSemantics, op: OpId) -> bool {
    forall|ins: Seq<Seq<Tensor>>, x: Tensor| #[trigger]
        (p.rel)(op, ins, x) ==> (p.exact)(op, ins) is Some
}

/// `sure` marks only operators that leave one answer.
#[verifier::opaque]
pub open spec fn sure_of(p: OperatorSemantics, sure: Seq<bool>) -> bool {
    forall|o: int| 0 <= o < sure.len() && #[trigger] sure[o] ==> one_answer(p, OpId(o as nat))
}

/// **What the check of a plan's decisions took from the libraries is true**: a format said to
/// consist of integers does, and an operator said to leave one answer does.
// verus-lint: allow(no-new-open-spec): two named facts of one table
pub open spec fn library_right(pe: SemanticsEnv, said: LibrarySaid) -> bool {
    numbers_only(pe.codecs, said.whole@) && sure_of(pe.policy, said.sure@)
}

/// Finds the operators that leave one answer: those of the class `Exact`, which accept their exact
/// value and nothing else. An operator that decides is not marked, even if it has an exact value
/// for some inputs.
fn sure_operators<O: OpList, C: CodecList>(d: &DeploymentData) -> (r: Vec<bool>)
    ensures
        sure_of(env_of::<O, C>(*d).policy, r@),
{
    let n = d.policy.ops.len();
    let mut r: Vec<bool> = Vec::with_capacity(n);
    proof {
        reveal(sure_of);
    }
    if O::len_exec().is_none() {
        return r;
    }
    let mut o: usize = 0;
    while o < n
        invariant
            n == d.policy.ops@.len() && o <= n && r@.len() == o && O::len() <= usize::MAX,
            forall|x: int|
                0 <= x < o && #[trigger] r@[x] ==> one_answer(
                    env_of::<O, C>(*d).policy,
                    OpId(x as nat),
                ),
        decreases n - o,
    {
        let sure = is_sure::<O, C>(d, o);
        r.push(sure);
        o += 1;
    }
    r
}

/// Whether operator `o` of the plan's table leaves one answer. `false` says nothing.
#[allow(clippy::extra_unused_type_parameters, reason = "the environment that the statement names has the codecs too")]
fn is_sure<O: OpList, C: CodecList>(d: &DeploymentData, o: usize) -> (r: bool)
    requires
        o < d.policy.ops@.len() && O::len() <= usize::MAX,
    ensures
        r ==> one_answer(env_of::<O, C>(*d).policy, OpId(o as nat)),
{
    let spec = &d.policy.ops[o];
    let Some(i) = O::find(spec.id.as_str()) else {
        return false;
    };
    if O::check_at(i, spec.attributes.as_slice()).is_none() {
        return false;
    }
    let class = O::class_at_exec(i, spec.attributes.as_slice());
    let sure = matches!(class, Some(OpClass::Exact));
    proof {
        if sure {
            lemma_exact_is_sure::<O, C>(*d, o as int, i as int);
        }
    }
    sure
}

/// An operator of the class `Exact` leaves one answer.
proof fn lemma_exact_is_sure<O: OpList, C: CodecList>(d: DeploymentData, o: int, i: int)
    requires
        0 <= o < d.policy.ops@.len() && 0 <= i < O::len() && i == O::index_of(d.policy.ops@[o].id@),
        O::wf_at(i, attr_words(d.policy.ops@[o].attributes@)) && O::class_at(
            i,
            attr_words(d.policy.ops@[o].attributes@),
        ) is Exact,
    ensures
        one_answer(env_of::<O, C>(d).policy, OpId(o as nat)),
{
    reveal(operator_semantics_of);
    let (p, w) = (env_of::<O, C>(d).policy, attr_words(d.policy.ops@[o].attributes@));
    reveal(one_answer);
    assert forall|ins: Seq<Seq<Tensor>>, x: Tensor| #[trigger]
        (p.rel)(OpId(o as nat), ins, x) implies (p.exact)(OpId(o as nat), ins) is Some by {
        O::lemma_class_at(i, w, ins, x);
    }
}

/// `z` is the count's word in the host's buffer, at the place where `s` says that it arrives.
// verus-lint: allow(no-new-open-spec): three field comparisons of one word
pub open spec fn home_word(z: WordData, s: SeenAt) -> bool {
    z.kind is I32 && z.buffer.0 == s.host && z.index.den() == (Linear {
        constant: s.at as int,
        terms: seq![],
        stride_terms: seq![],
    })
}

/// **Unit `u` of plan `q` reads the count that `s` brought to the host**: it comes after the copy,
/// its one read is a run of bytes that contains the count's word for all arguments of the plan, and
/// no unit between the copy and it writes that word.
#[verifier::opaque]
pub open spec fn count_is_read(d: DeploymentData, q: int, u: int, s: SeenAt) -> bool {
    let k = unit_contract(d, q, u);
    &&& s.copy < u < d.plans@[q].units@.len() && k.events@.len() == 1 && k.events@[0].reads@.len()
        == 1
    &&& exists|z: WordData, v: ViewData, t: TargetData| #[trigger]
        home_word(z, s) && #[trigger] count_view(z, v, t) && units_disjoint(
            d,
            q,
            s.copy + 1,
            u,
            v,
            t,
        ) && block_holds(d.plans@[q].frame, k.events@[0].reads@[0], v)
}

/// Checks `count_is_read`.
fn count_is_read_x(d: &DeploymentData, q: usize, u: usize, s: &SeenAt, steps: &mut u64) -> (r: bool)
    requires
        q < d.plans@.len(),
        contracts_named(*d, q as int),
    ensures
        r ==> count_is_read(*d, q as int, u as int, *s),
{
    if u >= d.plans[q].units.len() || s.copy >= u as u64 || s.at > i64::MAX as u64 {
        return false;
    }
    let (f, k) = (&d.plans[q].frame, contract_at(d, q, u));
    if k.events.len() != 1 || k.events[0].reads.len() != 1 {
        return false;
    }
    let at = s.at as i64;
    let z = WordData {
        buffer: BufferIx(s.host),
        index: LinearData { constant: at, terms: vec![], stride_terms: vec![] },
        kind: WordKindData::I32,
    };
    let (v, t) = match build_count_view(&z, at) {
        Some(x) => x,
        None => return false,
    };
    proof {
        reveal(count_is_read);
        assert(z.index.den().terms =~= seq![] && z.index.den().stride_terms =~= seq![]);
        assert(home_word(z, *s));
    }
    let held = check_block_holds(f, &k.events[0].reads[0], &v, steps);
    held && check_view_fits(f, &v, steps) && name_fits_x(f, &v, &t, steps) && check_between(
        d,
        q,
        (s.copy as usize + 1, u),
        &v,
        &t,
        (Some(u), 0),
        steps,
    ).is_ok()
}

/// The comparisons `cs` of plan `q` are all that it needs, and count `i` of them is in the host's
/// bytes as `ss[i]` says, at 32-bit word `xs[i]`.
#[verifier::opaque]
pub open spec fn counted(
    d: DeploymentData,
    q: int,
    said: LibrarySaid,
    cs: Seq<ListCount>,
    ss: Seq<SeenAt>,
    xs: Seq<u64>,
) -> bool {
    &&& plan_compared(d, q, said, cs) && cs.len() == ss.len() && ss.len() == xs.len()
    &&& forall|i: int|
        0 <= i < cs.len() ==> #[trigger] count_reaches_host(d, q, cs[i], ss[i]) && ss[i].at == xs[i]
}

/// **`xs` are the places of plan `q`'s counts in the bytes that its one read returns**: one for
/// each comparison, and the comparisons are all that the plan needs.
#[verifier::opaque]
pub open spec fn counts_right<U>(
    d: DeploymentData,
    pe: SemanticsEnv,
    q: int,
    po: PlanOpened<U>,
    xs: Seq<u64>,
) -> bool {
    &&& xs.len() > 0 ==> po.spec_plan_host_reads().len() == 1 && !(
    po.spec_plan_invocation_kind() is Load) && !(po.spec_plan_invocation_kind() is Update)
    &&& exists|said: LibrarySaid, cs: Seq<ListCount>, ss: Seq<SeenAt>|
        {
            &&& #[trigger] counted(d, q, said, cs, ss, xs) && library_right(pe, said)
            &&& forall|i: int|
                0 <= i < ss.len() ==> count_is_read(
                    d,
                    q,
                    po.spec_plan_host_reads()[0].0 as int,
                    #[trigger] ss[i],
                )
        }
}

/// The places of the counts of plan `q`, opened as `po`, are known.
#[verifier::opaque]
pub open spec fn plan_counted<U>(
    d: DeploymentData,
    pe: SemanticsEnv,
    q: int,
    po: PlanOpened<U>,
) -> bool {
    exists|xs: Seq<u64>| #[trigger] counts_right(d, pe, q, po, xs)
}

/// `plan_counted` for each of the opened plans `ps`.
#[verifier::opaque]
pub open spec fn plans_counted<U>(
    d: DeploymentData,
    pe: SemanticsEnv,
    ps: Seq<PlanOpened<U>>,
) -> bool {
    forall|q: int| 0 <= q < ps.len() ==> plan_counted(d, pe, q, #[trigger] ps[q])
}

/// The refusal of a check of the plan data, as a refusal of this module.
fn refused(plan: usize, e: &Refusal) -> (r: CountRefused) {
    match e {
        Refusal::Failed { cause, site, .. } => CountRefused {
            plan,
            unit: match site.unit {
                Some(u) => Some(u.0),
                None => None,
            },
            why: cause,
        },
        Refusal::Unsupported(why) => CountRefused { plan, unit: None, why },
        Refusal::Library(_) => CountRefused { plan, unit: None, why: UNREAD },
    }
}

/// What the libraries `O` and `C` say about the operators and the codecs of deployment `d`, whose
/// formats are `formats`.
pub fn library_said<O: OpList, C: CodecList>(
    d: &DeploymentData,
    formats: &[FormatData],
    Ghost(pe): Ghost<SemanticsEnv>,
) -> (r: LibrarySaid)
    requires
        pe == env_of::<O, C>(*d) && formats_ok(pe.codecs, formats@),
    ensures
        library_right(pe, r),
{
    LibrarySaid {
        whole: number_formats(formats, Ghost(pe.codecs)),
        sure: sure_operators::<O, C>(d),
    }
}

/// **The places of plan `q`'s counts**, or why the host would not learn that devices decided
/// differently. `kind` and `reads` are those of the opened plan `po`.
pub fn open_counts<U>(
    d: &DeploymentData,
    q: usize,
    said: &LibrarySaid,
    (kind, reads): (InvocationKind, &[PlanRead]),
    Ghost(po): Ghost<PlanOpened<U>>,
    Ghost(pe): Ghost<SemanticsEnv>,
    steps: &mut u64,
) -> (r: Result<Vec<u64>, CountRefused>)
    requires
        input_bounds_ok(*d),
        q < d.plans@.len(),
        library_right(pe, *said),
        kind == po.spec_plan_invocation_kind() && reads@ == po.spec_plan_host_reads(),
    ensures
        r matches Ok(xs) ==> counts_right(*d, pe, q as int, po, xs@),
{
    proof {
        lemma_named(*d, q as int);
        reveal(counts_right);
        reveal(counted);
    }
    let cs = match check_plan_compared(d, q, said, steps) {
        Ok(cs) => cs,
        Err(e) => return Err(refused(q, &e)),
    };
    let mut xs: Vec<u64> = Vec::with_capacity(cs.len());
    let mut ss: Vec<SeenAt> = Vec::with_capacity(cs.len());
    if cs.len() == 0 {
        proof {
            assert(counted(*d, q as int, *said, cs@, ss@, xs@));
        }
        return Ok(xs);
    }
    if matches!(kind, InvocationKind::Load | InvocationKind::Update) {
        return Err(CountRefused { plan: q, unit: Some(cs[0].unit), why: NOBODY_WAITS });
    }
    if reads.len() != 1 {
        return Err(CountRefused { plan: q, unit: Some(cs[0].unit), why: UNREAD });
    }
    let u = reads[0].0;
    let mut i: usize = 0;
    while i < cs.len()
        invariant
            q < d.plans@.len(),
            contracts_named(*d, q as int),
            i <= cs@.len() && xs@.len() == i && ss@.len() == i,
            forall|x: int|
                0 <= x < i ==> #[trigger] count_reaches_host(*d, q as int, cs@[x], ss@[x])
                    && ss@[x].at == xs@[x],
            forall|x: int| 0 <= x < i ==> count_is_read(*d, q as int, u as int, #[trigger] ss@[x]),
        decreases cs@.len() - i,
    {
        if cs[i].unit >= d.plans[q].units.len() as u64 {
            return Err(CountRefused { plan: q, unit: None, why: UNREAD });
        }
        let s = match check_count_reaches_host(d, q, &cs[i], steps) {
            Ok(s) => s,
            Err(e) => return Err(refused(q, &e)),
        };
        let read = count_is_read_x(d, q, u, &s, steps);
        if !read {
            return Err(CountRefused { plan: q, unit: Some(cs[i].unit), why: UNREAD });
        }
        let ghost (seen, ats, s0) = (ss@, xs@, s);
        xs.push(s.at);
        ss.push(s);
        proof {
            assert(count_reaches_host(*d, q as int, cs@[i as int], s0));
            assert forall|x: int| 0 <= x < i + 1 implies #[trigger] count_reaches_host(
                *d,
                q as int,
                cs@[x],
                ss@[x],
            ) && ss@[x].at == xs@[x] by {
                if x < i {
                    assert(ss@[x] == seen[x] && xs@[x] == ats[x]);
                    assert(count_reaches_host(*d, q as int, cs@[x], seen[x]));
                } else {
                    assert(ss@[x] == s0);
                }
            }
        }
        i += 1;
    }
    proof {
        assert(counted(*d, q as int, *said, cs@, ss@, xs@));
    }
    Ok(xs)
}

/// Every unit of a plan within its bounds names a listed contract.
pub proof fn lemma_named(d: DeploymentData, q: int)
    requires
        input_bounds_ok(d),
        0 <= q < d.plans@.len(),
    ensures
        contracts_named(d, q),
{
    reveal(contracts_named);
    assert forall|u: int| 0 <= u < d.plans@[q].units@.len() implies (
    #[trigger] d.plans@[q].units@[u]).contract.0 < d.contracts@.len() by {
        coral_plan_ir::bounds::lemma_bounds_unit(d, q, u);
    }
}

/// Where each plan's counts are in the bytes that its host read returns, in 32-bit words.
pub struct PlanCounts {
    at: Ragged<u64>,
}

impl PlanCounts {
    /// The number of plans.
    pub closed spec fn plans_v(&self) -> nat {
        self.at@.len()
    }

    /// The places of plan `q`'s counts.
    pub closed spec fn places(&self, q: int) -> Seq<u64> {
        self.at@[q]
    }

    /// **The places are right for the deployment `d` with the policy environment `pe`**, whose
    /// plans opened to `o` (`counts_right`).
    #[verifier::opaque]
    pub open spec fn right<U>(
        &self,
        d: DeploymentData,
        pe: SemanticsEnv,
        o: OpenedPlans<U>,
    ) -> bool {
        self.plans_v() == d.plans@.len() && forall|q: int|
            0 <= q < d.plans@.len() ==> counts_right(
                d,
                pe,
                q,
                o.spec_plans()[q],
                #[trigger] self.places(q),
            )
    }

    /// They stay right after the plans' host units move, since each plan keeps its reads and its
    /// kind.
    pub proof fn lemma_right_moved<U>(
        &self,
        d: DeploymentData,
        pe: SemanticsEnv,
        a: OpenedPlans<U>,
        b: OpenedPlans<U>,
    )
        requires
            self.right(d, pe, a),
            forall|q: int|
                0 <= q < d.plans@.len() ==> (#[trigger] b.spec_plans()[q]).spec_plan_host_reads()
                    == a.spec_plans()[q].spec_plan_host_reads()
                    && b.spec_plans()[q].spec_plan_invocation_kind()
                    == a.spec_plans()[q].spec_plan_invocation_kind(),
        ensures
            self.right(d, pe, b),
    {
        reveal(PlanCounts::right);
        assert forall|q: int| 0 <= q < d.plans@.len() implies counts_right(
            d,
            pe,
            q,
            b.spec_plans()[q],
            #[trigger] self.places(q),
        ) by {
            assert(counts_right(d, pe, q, a.spec_plans()[q], self.places(q)));
            assert(b.spec_plans()[q].spec_plan_host_reads()
                == a.spec_plans()[q].spec_plan_host_reads());
            reveal(counts_right);
        }
    }

    /// `right` for plan `q`.
    pub proof fn lemma_right_at<U>(
        &self,
        d: DeploymentData,
        pe: SemanticsEnv,
        o: OpenedPlans<U>,
        q: int,
    )
        requires
            self.right(d, pe, o),
            0 <= q < d.plans@.len(),
        ensures
            self.plans_v() == d.plans@.len(),
            counts_right(d, pe, q, o.spec_plans()[q], self.places(q)),
    {
        reveal(PlanCounts::right);
    }

    /// If the places are right, those of every plan are known.
    pub proof fn lemma_plans_counted<U>(
        &self,
        d: DeploymentData,
        pe: SemanticsEnv,
        o: OpenedPlans<U>,
    )
        requires
            self.right(d, pe, o),
            o.spec_plans().len() == d.plans@.len(),
        ensures
            plans_counted(d, pe, o.spec_plans()),
    {
        reveal(plans_counted);
        assert forall|q: int| 0 <= q < o.spec_plans().len() implies plan_counted(
            d,
            pe,
            q,
            #[trigger] o.spec_plans()[q],
        ) by {
            self.lemma_right_at(d, pe, o, q);
            reveal(plan_counted);
        }
    }

    /// The places of plan `q`'s counts. Empty for a plan whose devices make no separate decisions.
    pub fn of(&self, q: usize) -> (r: &[u64])
        requires
            q < self.plans_v(),
        ensures
            r@ == self.places(q as int),
    {
        self.at.row(q)
    }

    /// The number of plans.
    pub fn plans(&self) -> (n: usize)
        ensures
            n == self.plans_v(),
    {
        self.at.rows()
    }

    /// Finds the places of the counts of deployment `d`, whose environment `pe` comes from the
    /// libraries `O` and `C`, with codecs as `formats` says, and whose plans opened to `opened`.
    /// Refused: the first plan of which the host would not learn that its devices decided
    /// differently.
    pub(super) fn find<O: OpList, C: CodecList, U>(
        d: &DeploymentData,
        formats: &[FormatData],
        opened: &OpenedPlans<U>,
        Ghost(pe): Ghost<SemanticsEnv>,
    ) -> (r: Result<Self, CountRefused>)
        requires
            input_bounds_ok(*d),
            pe == env_of::<O, C>(*d) && formats_ok(pe.codecs, formats@),
            opened.spec_plans().len() == d.plans@.len(),
        ensures
            r matches Ok(x) ==> x.right(*d, pe, *opened),
    {
        let said = library_said::<O, C>(d, formats, Ghost(pe));
        let mut at: Ragged<u64> = Ragged::new();
        let mut steps: u64 = 0;
        let mut q: usize = 0;
        while q < d.plans.len()
            invariant
                input_bounds_ok(*d),
                library_right(pe, said),
                opened.spec_plans().len() == d.plans@.len(),
                q <= d.plans@.len() && at@.len() == q,
                forall|p: int|
                    0 <= p < q ==> counts_right(
                        *d,
                        pe,
                        p,
                        opened.spec_plans()[p],
                        #[trigger] at@[p],
                    ),
            decreases d.plans@.len() - q,
        {
            let po = opened.plan(q);
            let xs = open_counts::<U>(
                d,
                q,
                &said,
                (po.plan_invocation_kind(), po.reads()),
                Ghost(*po),
                Ghost(pe),
                &mut steps,
            )?;
            at.append_row(xs);
            q += 1;
        }
        let r = PlanCounts { at };
        proof {
            reveal(PlanCounts::right);
            assert forall|p: int| 0 <= p < d.plans@.len() implies counts_right(
                *d,
                pe,
                p,
                opened.spec_plans()[p],
                #[trigger] r.places(p),
            ) by {
                assert(r.places(p) == at@[p]);
            }
        }
        Ok(r)
    }
}

} // verus!
