//! **The session's step rule, made from the deployment that it serves** (`open_rule`): the first
//! row of the verified deployment's decode table that names rule `R`, with the words of that row.
//! So a session cannot run a rule that the plan verifier did not check against its deployment.
//! `rule_checked`, on which the claim about a client's tokens depends, is therefore a fact of
//! verified startup (`lemma_opened_rule_checked`).
//!
//! A rule may have a feed edge: its steps may read a token on the device, and `check_filler` checks
//! what the leaf of such a step holds. Under any other rule no plan may start from an output that
//! the last record left on the device for the next one (`no_last_picks`).
//!
//! A rule that may add more than one step per record to a request is accepted only if the host
//! feeds each of its steps (`width_opens`). What the claim says about the tokens fed to its steps
//! covers only steps that the host feeds (`StepRule::lemma_committed_fed`), and a step that reads
//! its token on the GPU could stand beside a record whose proposed tokens are not judged yet.
//!
//! A rule must have output stages of its own (`stages_apart`). The claim reads from the step graph
//! alone which steps gave an output, and there an input step of a rule without them would look like
//! an output step.
#[cfg(verus_keep_ghost)]
use super::premises::{lemma_rule_checked, rule_checked};
use coral_runtime_session_tables::lineage::StepInputForm;
use coral_plan_ir::data::{AssertData, DeploymentData};
use coral_spec::model::value::{RuleIx, TensorCodec};
use coral_plan_dataflow::states_by_rows::find_state_by_position;
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::states_by_rows::states_named_by_rows;
use coral_plan_units::key_forms::check_is_constant;
#[cfg(verus_keep_ghost)]
use coral_plan_units::key_forms::is_const;
use coral_plan_ir::plugin::decode::DecodeAt;
use coral_graph_ir::plugin::list::IdList;
use coral_graph_ir::plugin::op::OpList;
use coral_runtime_table_checks::session_library::SessionLibrary;
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::law::operator_semantics_of;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::checkpoint::nats;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::step_rule::rule_of_row;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::links::LinksV;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::session::stages_apart;
#[cfg(verus_keep_ghost)]
use coral_spec::model::value::TensorDataV;
use coral_runtime_plugin::plugin::{StepRule, TensorRef};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::SemanticsEnv;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::Deployment;
use vstd::prelude::*;

pub use refusal::RuleRefusal;

/// Why a deployment has no step rule for the session. It is a module of its own because Verus
/// generates undocumented accessors for variants with data, and only this module allows them.
mod refusal {
    #![allow(
        missing_docs,
        reason = "Verus generates undocumented accessors for variants that carry data"
    )]
    use super::EntryFact;
    use coral_plan_dataflow::states_by_rows::StateByPosition;
    use vstd::prelude::*;

    verus! {

/// Why a deployment has no step rule for the session.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum RuleRefusal {
    /// No row of the decode table names the rule.
    NoRow,
    /// The rule refuses its row's words.
    Words,
    /// More decode rules are linked than fit in a machine word.
    TooMany,
    /// A record of the rule may add more than one step to a request (`StepRule::width`), but
    /// the rule's steps take in no token that the host feeds, or may read one on the GPU
    /// (`width_opens`).
    Width,
    /// An input step has the stage of the first output step or of a later one (`stages_apart`).
    OneStage,
    /// The rule has no feed edge, and this entry fact is about an output kept for the next
    /// record (`no_last_picks`).
    LastPick(EntryFact),
    /// The answers of the rule are blocks that rounds write, and this fact names the value of a
    /// state by a position of a request (`states_named_by_rows`).
    StateByPosition(StateByPosition),
}

} // verus!
}

verus! {

/// An entry fact of a plan.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct EntryFact {
    /// The plan.
    pub plan: usize,
    /// The index of the fact among the plan's entry facts.
    pub fact: usize,
}

/// The fact is about an output that the last record left on the device for the next one: the group
/// of its key is -4.
// verus-lint: allow(no-new-open-spec): one key form, which the engine's proof reads
pub open spec fn last_pick_fact(a: AssertData) -> bool {
    a matches AssertData::Stores { target, .. } && is_const(target.group.den(), -4)
}

/// **No plan starts from an output kept for the next record.** Only under a rule with a feed edge
/// does an earlier step leave one. Under any other rule no session has a source for such a fact.
#[verifier::opaque]
pub open spec fn no_last_picks(d: DeploymentData) -> bool {
    forall|q: int, x: int|
        0 <= q < d.plans@.len() && 0 <= x < d.plans@[q].entry@.len() ==> !last_pick_fact(
            #[trigger] d.plans@[q].entry@[x],
        )
}

/// `no_last_picks` for one entry fact.
pub(crate) proof fn lemma_no_last_pick(d: DeploymentData, q: int, x: int)
    requires
        no_last_picks(d),
        0 <= q < d.plans@.len() && 0 <= x < d.plans@[q].entry@.len(),
    ensures
        !last_pick_fact(d.plans@[q].entry@[x]),
{
    reveal(no_last_picks);
}

/// Checks `no_last_picks`. `Err` names the first fact that violates it.
fn check_no_last_picks(d: &DeploymentData) -> (r: Result<(), EntryFact>)
    ensures
        r is Ok ==> no_last_picks(*d),
{
    let count = d.plans.len();
    let mut q: usize = 0;
    while q < count
        invariant
            count <= d.plans@.len(),
            q <= count,
            forall|i: int, x: int|
                0 <= i < q && 0 <= x < d.plans@[i].entry@.len() ==> !last_pick_fact(
                    #[trigger] d.plans@[i].entry@[x],
                ),
        decreases count - q,
    {
        let es = &d.plans[q].entry;
        let mut x: usize = 0;
        while x < es.len()
            invariant
                q < d.plans@.len(),
                *es == d.plans@[q as int].entry,
                x <= es@.len(),
                forall|i: int| 0 <= i < x ==> !last_pick_fact(#[trigger] es@[i]),
            decreases es@.len() - x,
        {
            if let AssertData::Stores { target, .. } = &es[x] {
                if check_is_constant(&target.group, -4) {
                    return Err(EntryFact { plan: q, fact: x });
                }
            }
            x += 1;
        }
        q += 1;
    }
    proof {
        reveal(no_last_picks);
    }
    Ok(())
}

/// **How many steps a record of a rule may add to a request**: one, or more if the host feeds each
/// step its token and none reads it on the GPU.
///
/// The two cannot be combined. Every step of a link has the link's parent on the feed edge
/// (`Lineage::parents_after`), so a batched request that takes a token on the GPU adds one step. A
/// proposed token after that token would be recorded as that same token. A proposed token that only
/// the GPU has would need an edge of its own: over the feed edge it would be recorded as the output
/// before it, and would always count as right.
// verus-lint: allow(no-new-open-spec): one condition, which the claim's proof reads
pub open spec fn width_opens(width: nat, l: LinksV) -> bool {
    width == 1 || width > 1 && l.fed && l.feed is None
}

/// Controls: a rule with no step is refused, and so is a rule with several steps that takes in no
/// token or may read one on the GPU.
proof fn lemma_widths_refused(width: nat, l: LinksV)
    ensures
        !width_opens(0, l),
        width > 1 && !l.fed ==> !width_opens(width, l),
        width > 1 && l.feed is Some ==> !width_opens(width, l),
{
}

/// The first row of `d`'s decode table that names rule `R`, and the rule that its words describe.
/// If that rule has no feed edge, no plan starts from an output kept for the next record
/// (`no_last_picks`). If its steps go back to the step before on an edge of its own, as rounds do,
/// every value of a state is named by a row of its record (`states_named_by_rows`). If a record of
/// it may add several steps to a request, the host feeds each of them (`width_opens`). Its output
/// stages are its own (`stages_apart`).
pub fn open_rule<L: SessionLibrary, R: StepRule<L::Ops>, I>(d: &DeploymentData) -> (r: Result<
    (R, RuleIx),
    RuleRefusal,
>) where L::Decodes: DecodeAt<L::Ops, R, I>
    ensures
// The row's ID leads to `R`'s own place in the linked list, so the verifier checked the row
// as a row of `R`.

        r matches Ok((rule, ix)) ==> rule_of_row::<L::Ops, R>(*d, rule, ix) && L::Decodes::index_of(
            d.policy.decode@[ix.0 as int].id@,
        ) == <L::Decodes as DecodeAt<L::Ops, R, I>>::pos() && (R::links(rule.words()).feed is None
            ==> no_last_picks(*d)) && (R::links(rule.words()).across != R::links(
            rule.words(),
        ).input_edge ==> states_named_by_rows::<L::Kinds>(*d)) && width_opens(
            rule.width(),
            R::links(rule.words()),
        ) && stages_apart(R::links(rule.words())),
{
    if <L::Decodes as IdList>::len_exec().is_none() {
        return Err(RuleRefusal::TooMany);
    }
    let Some(pos) = <L::Decodes as DecodeAt<L::Ops, R, I>>::pos_exec() else {
        return Err(RuleRefusal::TooMany);
    };
    let specs = &d.policy.decode;
    let mut i: usize = 0;
    while i < specs.len()
        invariant
            i <= specs@.len(),
            specs == &d.policy.decode,
            pos == <L::Decodes as DecodeAt<L::Ops, R, I>>::pos(),
            <L::Decodes as IdList>::len() <= usize::MAX,
        decreases specs@.len() - i,
    {
        if let Some(at) = <L::Decodes as IdList>::find(specs[i].id.as_str()) {
            if at == pos {
                proof {
                    <L::Decodes as DecodeAt<L::Ops, R, I>>::lemma_at();
                }
                let words = specs[i].attributes.as_slice();
                let Some(rule) = R::of_words(words) else {
                    return Err(RuleRefusal::Words);
                };
                let links = R::links_exec(words);
                let feeds = links.feed.is_some();
                let by_host = links.fed && !feeds;
                let wide = rule.width_exec() != 1 && !by_host;
                if wide {
                    return Err(RuleRefusal::Width);
                }
                if links.input_stage == links.first_stage || links.input_stage == links.stage {
                    return Err(RuleRefusal::OneStage);
                }
                if !feeds {
                    if let Err(fact) = check_no_last_picks(d) {
                        return Err(RuleRefusal::LastPick(fact));
                    }
                }
                if links.across != links.input_edge {
                    if let Some(fact) = find_state_by_position::<L::Kinds>(d, &mut 0) {
                        return Err(RuleRefusal::StateByPosition(fact));
                    }
                }
                return Ok((rule, RuleIx(i as u64)));
            }
        }
        i += 1;
    }
    Err(RuleRefusal::NoRow)
}

/// **The rule of such a row was checked against the deployment**: what the plan verifier proved
/// about the data, for this one rule.
pub proof fn lemma_opened_rule_checked<L: SessionLibrary, R: StepRule<L::Ops>, I>(
    d: Deployment,
    pe: SemanticsEnv,
    dd: DeploymentData,
    rule: R,
    ix: RuleIx,
) where L::Decodes: DecodeAt<L::Ops, R, I>
    requires
        coral_plan_verifier::verify::verified(d, pe),
        coral_plan_verifier::verify::library_facts::<L>(dd),
        d == dd.den(),
        pe == L::env(dd),
        rule_of_row::<L::Ops, R>(dd, rule, ix),
        L::Decodes::index_of(dd.policy.decode@[ix.0 as int].id@) == <L::Decodes as DecodeAt<
            L::Ops,
            R,
            I,
        >>::pos(),
    ensures
        rule_checked::<L::Ops, R>(d, pe, rule),
{
    assert(pe.policy == operator_semantics_of::<L::Ops>(dd.policy.ops@));
    lemma_rule_checked::<L::Ops, R, I, L::Decodes>(d, pe, dd, ix.0 as int, rule);
}

// ---------------------------------------------------------------- The filler of a feed rule
/// Why the filler of a rule with a feed edge was refused.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum FillerRefusal {
    /// It does not have the length of one row.
    Width,
    /// The format of the rows and that of the input leaf do not both read it as words, or they read
    /// different words.
    Codecs,
    /// It is an output that the rule accepts, so a step could be fed it as a token.
    Word,
}

/// **The filler is not a token of the rule, and both formats read it as the same words.** The host
/// writes the filler into the input leaf of a step that reads its token on the device. `t` is the
/// filler as one row of the request's rows, which is how the step graph reads it. `leaf` is the
/// format of the leaf's staged fact. Both formats read the bytes as words, and as the same ones,
/// and `t` is none of the outputs that the rule accepts. That last clause is about the rows'
/// reading, but the leaf's reading has the same words.
#[verifier::opaque]
pub open spec fn filler_ok<O: OpList, R: StepRule<O>>(
    rule: R,
    t: TensorDataV,
    leaf: TensorCodec,
) -> bool {
    let as_leaf = TensorDataV { codec: leaf, ..t };
    &&& t.wf() && t.codec is Int && as_leaf.wf() && as_leaf.codec is Int
    &&& t.words() == as_leaf.words()
    &&& !rule.valid_set().contains(t)
}

/// Whether both tensors are words, and the same ones.
fn same_numbers(a: &TensorRef<'_>, b: &TensorRef<'_>) -> (r: bool)
    ensures
        r ==> a@.wf() && a@.codec is Int && b@.wf() && b@.codec is Int && a@.words() == b@.words(),
{
    let (Some(x), Some(y)) = (a.words(), b.words()) else {
        return false;
    };
    let n = x.len();
    if y.len() != n {
        return false;
    }
    let mut i: usize = 0;
    while i < n
        invariant
            i <= n,
            n == x@.len(),
            n == y@.len(),
            forall|j: int| 0 <= j < i ==> x@[j] == y@[j],
        decreases n - i,
    {
        match (x.word(i), y.word(i)) {
            (Some(p), Some(q)) => if p != q {
                return false;
            },
            _ => return false,
        }
        i += 1;
    }
    assert(x@ =~= y@);
    true
}

/// Checks `filler_ok`, or gives the cause. **No rule with a feed edge is accepted without it**: the
/// session calls it once the form of the rows and the format of the leaf are both known, before any
/// step is given out.
pub fn check_filler<O: OpList, R: StepRule<O>>(
    rule: &R,
    filler: &[u8],
    input_form: &StepInputForm,
    leaf: TensorCodec,
) -> (r: Result<(), FillerRefusal>)
    ensures
        r is Ok ==> filler@.len() == input_form.width && filler_ok::<O, R>(
            *rule,
            TensorDataV { codec: input_form.codec, shape: nats(input_form.shape@), bytes: filler@ },
            leaf,
        ),
{
    if filler.len() != input_form.width {
        return Err(FillerRefusal::Width);
    }
    let as_row = TensorRef {
        codec: input_form.codec,
        shape: input_form.shape.as_slice(),
        bytes: filler,
    };
    let as_leaf = TensorRef { codec: leaf, shape: input_form.shape.as_slice(), bytes: filler };
    assert(as_leaf@ == (TensorDataV { codec: leaf, ..as_row@ }));
    if as_row.words().is_none() || as_leaf.words().is_none() {
        return Err(FillerRefusal::Codecs);
    }
    let same = same_numbers(&as_row, &as_leaf);
    if !same {
        return Err(FillerRefusal::Codecs);
    }
    let word = rule.valid(&as_row);
    if word {
        return Err(FillerRefusal::Word);
    }
    proof {
        reveal(filler_ok);
    }
    Ok(())
}

} // verus!
