//! What a record is that runs one request alone ([`single`]): it takes in the request's whole
//! input, or it runs one step after the input. The plans of such records keep the input and the
//! last output on the GPU (`buffer_parts`). So no plan exists for a link that takes in only a part
//! of the input, feeds a token, or continues from anywhere else.
use super::{StepsToLink, LinkInputs, CallRefusal};
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::lineage::shape_ok;
use coral_runtime_session_tables::lineage::Lineage;
use coral_runtime_table_checks::staged_facts::record_keys::OneRequestEntry;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::frame_names::last_step::{
    last_step_names, lemma_last_step_names, OneRequestInvocation,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::lineage::{
    is_chain_to, input_edge, lemma_chain_prefix, lemma_chain_unique, new_steps, StepSchema,
    StepHandle,
};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::ItemKey;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::{parent, EdgeId, StageId, StepGraph, StepId};
use vstd::prelude::*;

pub mod ends;

verus! {

/// In this schema, each step after the input follows the one before it on the chain edge, which is
/// the edge between records, and all of them keep one input step on the input edge.
pub(crate) closed spec fn steps_apart(g: StepSchema) -> bool {
    g.chain == g.rule.across && g.chain < g.edges@.len() && g.input < g.edges@.len()
        && g.edges@[g.input as int].kept && g.chain != g.input
}

/// **The steps that a record names if it runs link `l` alone** (`InvocationBatch::Last`). Its new
/// steps are numbered from the run's length on.
pub closed spec fn last_step_of_link(d: Lineage, l: StepsToLink) -> OneRequestInvocation {
    let n = d.step_graph().steps.len();
    match l.take {
        LinkInputs::Input { hi, .. } => OneRequestInvocation {
            input: Seq::new(hi as nat, |i: int| StepId((n + i) as nat)),
            last: None,
            back: None,
        },
        _ => OneRequestInvocation {
            input: d.fact_of(l.parent(d.input_parent_index(l))).chain,
            last: Some(StepId(n)),
            back: d.fact_of(l.parent(d.schema().rule.across as int)).step,
        },
    }
}

/// Link `l` takes in the whole input of its request, or it takes in nothing and continues, on the
/// input edge, from an input step whose chain took in the whole input. The client sent all of that
/// input, and the engine fed none of it.
pub closed spec fn runs_one(d: Lineage, l: StepsToLink) -> bool {
    let rule = d.schema().rule;
    match l.take {
        LinkInputs::Input { root, lo, hi } => lo == 0 && hi * d.width() == d.fact_of(
            *root,
        ).input.len(),
        LinkInputs::Fed { .. } | LinkInputs::Delivered { .. } => false,
        LinkInputs::Parent => {
            let p = d.fact_of(l.parent(d.input_parent_index(l)));
            &&& p.input_done && p.token_ids is Some && p.fed is None
            &&& p.step matches Some(s) && s.0 < d.step_graph().steps.len()
                && d.step_graph().steps[s.0 as int].stage == StageId(rule.input_stage as nat)
        },
    }
}

/// **The definition of `last_step_of_link`, and what `runs_one` says of the link**, for a proof
/// outside this module.
pub proof fn lemma_one_rows(d: Lineage, l: StepsToLink)
    ensures
        last_step_of_link(d, l) == match l.take {
            LinkInputs::Input { hi, .. } => OneRequestInvocation {
                input: Seq::new(
                    hi as nat,
                    |i: int| StepId((d.step_graph().steps.len() + i) as nat),
                ),
                last: None,
                back: None,
            },
            _ => OneRequestInvocation {
                input: d.fact_of(l.parent(d.input_parent_index(l))).chain,
                last: Some(StepId(d.step_graph().steps.len())),
                back: d.fact_of(l.parent(d.schema().rule.across as int)).step,
            },
        },
        runs_one(d, l) ==> !(l.take is Fed) && !(l.take is Delivered),
        runs_one(d, l) ==> (l.take matches LinkInputs::Input { root, lo, hi } ==> lo == 0 && hi
            * d.width() == d.fact_of(*root).input.len()),
        runs_one(d, l) && l.take is Parent ==> ({
            let p = d.fact_of(l.parent(d.input_parent_index(l)));
            &&& p.input_done && p.token_ids is Some && p.fed is None
            &&& p.step matches Some(s) && s.0 < d.step_graph().steps.len()
                && d.step_graph().steps[s.0 as int].stage == StageId(
                d.schema().rule.input_stage as nat,
            )
        }),
{
}

/// **The record that runs link `l` alone, for its buffer part, its frame and the check of its
/// client leaves**: which steps its keys name ([`OneRequestEntry`]). It is computed before the link
/// is made, so the link's new steps are numbered from the run's length on.
///
/// Refused with `Unsupported`: a graph whose one-request records do not have this form, and a link
/// that takes in a part of the input or fed tokens. Refused with `BadBinding`: a link that
/// continues, on the input edge, from a step that is no input step, or from an input step that is
/// not the last one. That a later step keeps the same input step is checked with the link itself
/// (`check_link`, the kept edge).
pub fn single(d: &Lineage, l: &StepsToLink) -> (r: Result<OneRequestEntry, CallRefusal>)
    requires
        d.inv(),
        shape_ok(d.schema(), *l),
        d.live_ok(*l),
        d.inputs_continue_request(*l),
        d.parents_ok(*l),
    ensures
        r matches Ok(e) ==> {
            &&& runs_one(*d, *l)
            &&& e.wf() && e.den() == last_step_of_link(*d, *l) && e.load@ == StepId(0)
            &&& e.den().steps().len() == new_steps(d.schema(), *l)
            &&& forall|i: int|
                0 <= i < new_steps(d.schema(), *l) ==> #[trigger] e.den().steps()[i] == StepId(
                    (d.step_graph().steps.len() + i) as nat,
                )
        },
        r matches Err(why) ==> !(why is Faulted),
{
    let g = d.step_schema();
    let (ip, ap) = (g.input, g.rule.across);
    if g.chain != ap || ap >= g.edges.len() || ip >= g.edges.len() || ap == ip
        || !g.edges[ip].kept {
        return Err(CallRefusal::Unsupported);
    }
    let Some(first) = d.next_number() else {
        return Err(CallRefusal::OutOfRange);
    };
    proof {
        Lineage::lemma_shape(d.schema(), *l);
    }
    let (input_tokens, takes_input, back) = match &l.take {
        LinkInputs::Input { root, lo, hi } => {
            let Some(token_ids) = d.input_token_ids(root) else {
                return Err(CallRefusal::NotLive);
            };
            let tokens = *hi as usize;
            match tokens.checked_mul(g.input_form.width) {
                Some(n) if *lo == 0 && n == token_ids.len() => {},
                _ => return Err(CallRefusal::Unsupported),
            }
            if first.checked_add(tokens).is_none() {
                return Err(CallRefusal::OutOfRange);
            }
            (tokens, true, None)
        },
        LinkInputs::Fed { .. } | LinkInputs::Delivered { .. } => return Err(
            CallRefusal::Unsupported,
        ),
        LinkInputs::Parent => {
            let input = l.parents[ip].1[0];
            match d.step_stage(input) {
                Some(s) if s == g.rule.input_stage => {
                    proof {
                        d.lemma_after_input(*l, ip as int);
                    }
                },
                _ => return Err(CallRefusal::BadBinding),
            }
            if !d.is_last_input(input) {
                return Err(CallRefusal::BadBinding);
            }
            let Some(input_tokens) = d.input_steps(input) else {
                return Err(CallRefusal::OutOfRange);
            };
            proof {
                d.lemma_chain_no_load(*input);
                d.lemma_chain_parents(*input);
            }
            let before = l.parents[ap].1[0];
            if d.input_token_ids(before).is_some() {
                (input_tokens, false, None)
            } else {
                match d.step_number(before) {
                    Some(b) => (input_tokens, false, Some(b)),
                    None => return Err(CallRefusal::OutOfRange),
                }
            }
        },
    };
    proof {
        lemma_batched_requests_wf(*d, *l);
        reveal(OneRequestEntry::wf);
    }
    Ok(
        OneRequestEntry {
            first,
            input_tokens,
            takes_input,
            back,
            den: Ghost(last_step_of_link(*d, *l)),
            load: Ghost(StepId(0)),
        },
    )
}

/// **The steps that the record names are well formed**: the input steps ascend, the step before
/// comes after them, and the new steps are numbered from the run's length on.
proof fn lemma_batched_requests_wf(d: Lineage, l: StepsToLink)
    requires
        d.inv(),
        shape_ok(d.schema(), l),
        d.live_ok(l),
        d.parents_ok(l),
        steps_apart(d.schema()),
        runs_one(d, l),
        l.take is Parent ==> d.fact_of(l.parent(d.input_parent_index(l))).chain[0].0 > 0,
    ensures
        last_step_of_link(d, l).wf(StepId(0)),
        last_step_of_link(d, l).steps().len() == new_steps(d.schema(), l),
        forall|i: int|
            0 <= i < new_steps(d.schema(), l) ==> #[trigger] last_step_of_link(d, l).steps()[i]
                == StepId((d.step_graph().steps.len() + i) as nat),
{
    reveal(OneRequestInvocation::wf);
    let g = d.schema();
    d.lemma_load(StepId(0));
    Lineage::lemma_shape(g, l);
    if l.take is Parent {
        let t = l.parent(d.input_parent_index(l));
        d.lemma_live_parent(l, d.input_parent_index(l));
        d.lemma_step_in_run(t);
        d.lemma_chain_parents(t);
        lemma_rises(d, d.fact_of(t).chain, input_edge(g)->0);
        let p = l.parent(g.chain as int);
        d.lemma_live_parent(l, g.chain as int);
        if d.fact_of(p).step is Some {
            d.lemma_step_in_run(p);
            d.lemma_kept_parent_of(l);
        }
    }
}

/// Each step has the one before it as parent on edge `e`.
#[verifier::opaque]
spec fn each_after(step_graph: StepGraph, c: Seq<StepId>, e: EdgeId) -> bool {
    forall|k: int| 0 < k < c.len() ==> parent(step_graph, #[trigger] c[k], e) == Some(c[k - 1])
}

/// So it stands after that one.
proof fn lemma_after(step_graph: StepGraph, c: Seq<StepId>, e: EdgeId, k: int)
    requires
        each_after(step_graph, c, e) && 0 < k < c.len(),
    ensures
        c[k - 1].0 < c[k].0,
{
    assert(parent(step_graph, c[k], e) == Some(c[k - 1])) by {
        reveal(each_after);
    }
}

/// And after every earlier one.
proof fn lemma_after_all(step_graph: StepGraph, c: Seq<StepId>, e: EdgeId, i: int, j: int)
    requires
        each_after(step_graph, c, e) && 0 <= i < j < c.len(),
    ensures
        c[i].0 < c[j].0,
    decreases j - i,
{
    lemma_after(step_graph, c, e, j);
    if i < j - 1 {
        lemma_after_all(step_graph, c, e, i, j - 1);
    }
}

/// If each step has the one before it as its parent on one edge, the step numbers ascend.
proof fn lemma_rises(d: Lineage, c: Seq<StepId>, e: EdgeId)
    requires
        forall|k: int|
            0 < k < c.len() ==> parent(d.step_graph(), #[trigger] c[k], e) == Some(c[k - 1]),
    ensures
        forall|i: int, j: int| 0 <= i < j < c.len() ==> (#[trigger] c[i]).0 < (#[trigger] c[j]).0,
{
    assert(each_after(d.step_graph(), c, e)) by {
        reveal(each_after);
    }
    assert forall|i: int, j: int| 0 <= i < j < c.len() implies (#[trigger] c[i]).0 < (
    #[trigger] c[j]).0 by {
        lemma_after_all(d.step_graph(), c, e, i, j);
    }
}

/// **After a record that `runs_one`, the chain of its request's last input step is the input that
/// the record names.**
proof fn lemma_input_after(d: Lineage, l: StepsToLink, o: Seq<StepHandle>, d2: Lineage)
    requires
        d.inv(),
        shape_ok(d.schema(), l),
        d.live_ok(l),
        d.inputs_continue_request(l),
        runs_one(d, l),
        d2.inv(),
        d2.linked(d, l, o),
    ensures
        d2.requests().reqs[d.taker(l)].last matches Some(x) && x.0 < d2.step_graph().steps.len()
            && is_chain_to(
            d2.step_graph(),
            x,
            input_edge(d.schema())->Some_0,
            last_step_of_link(d, l).input,
        ),
{
    Lineage::lemma_linked_grows(d, d2, l, o);
    if l.take is Input {
        Lineage::lemma_linked_input(d, d2, l, o);
        d2.lemma_input_last(o.last());
        d2.lemma_fact_chain(o.last());
    } else {
        let p = l.parent(d.input_parent_index(l));
        d.lemma_fits(l);
        d.lemma_live_parent(l, d.input_parent_index(l));
        Lineage::lemma_fact_kept(d, d2, l, o, p);
        d2.lemma_input_last(p);
        d2.lemma_fact_chain(p);
    }
}

/// **A record that continues from its request's input names, as its input, the chain of the
/// request's last input step.**
proof fn lemma_input_now(d: Lineage, l: StepsToLink)
    requires
        d.inv(),
        shape_ok(d.schema(), l),
        d.live_ok(l),
        runs_one(d, l),
        l.take is Parent,
    ensures
        d.requests().reqs[d.taker(l)].last matches Some(x) && is_chain_to(
            d.step_graph(),
            x,
            input_edge(d.schema())->Some_0,
            last_step_of_link(d, l).input,
        ),
{
    let p = l.parent(d.input_parent_index(l));
    d.lemma_fits(l);
    d.lemma_live_parent(l, d.input_parent_index(l));
    d.lemma_input_last(p);
    d.lemma_fact_chain(p);
}

/// **Two records that each run one and the same request alone name the same steps by the keys they
/// share.** Link `le` links record `e`, from session `de` to `de2`. Record `r` is any later record
/// of the request. It is checked on session `dr`, whose step graph extends that of `de2` and which
/// keeps the request's last input step.
///
/// Key `(-1, 0)` names the load step in both. Key `(0, j)` is a key of both or of neither, and
/// names one step, since both read the request's input. If `e` continues from the input, and `r`
/// continues from `e`'s step on the edge between records, then `(-3, 0)` of `r` names that step,
/// which is `(-2, 0)` of `e`.
///
/// If `e` takes the input in, it has no `(-2, 0)`, and nothing is said of `(-3, 0)`.
pub(crate) proof fn lemma_round_names(
    de: Lineage,
    le: StepsToLink,
    oe: Seq<StepHandle>,
    de2: Lineage,
    dr: Lineage,
    lr: StepsToLink,
)
    requires
        de.inv(),
        shape_ok(de.schema(), le),
        de.live_ok(le),
        de.inputs_continue_request(le),
        runs_one(de, le),
        de2.inv(),
        de2.linked(de, le, oe),
        dr.inv(),
        dr.schema() == de.schema(),
        shape_ok(dr.schema(), lr),
        dr.live_ok(lr),
        dr.inputs_continue_request(lr),
        runs_one(dr, lr),
        dr.taker(lr) == de.taker(le),
        de2.step_graph().steps.is_prefix_of(dr.step_graph().steps),
        de2.requests().reqs[de.taker(le)].last is Some ==> dr.requests().reqs[de.taker(le)].last
            == de2.requests().reqs[de.taker(le)].last,
    ensures
        ({
            let ne = last_step_names(last_step_of_link(de, le), StepId(0));
            let nr = last_step_names(last_step_of_link(dr, lr), StepId(0));
            let key = |g: int, x: int| ItemKey { group: g, index: x };
            &&& ne.contains_key(key(-1, 0)) && nr.contains_key(key(-1, 0)) && nr[key(-1, 0)]
                == ne[key(-1, 0)]
            &&& forall|j: int|
                #![trigger ne.contains_key(ItemKey { group: 0, index: j })]
                #![trigger nr.contains_key(ItemKey { group: 0, index: j })]
                nr.contains_key(key(0, j)) == ne.contains_key(key(0, j)) && (ne.contains_key(
                    key(0, j),
                ) ==> nr[key(0, j)] == ne[key(0, j)])
            &&& le.take is Parent && lr.parent(dr.schema().rule.across as int) == oe.last()
                && dr.keeps(de2, oe.last()) ==> {
                &&& nr.contains_key(key(-3, 0)) && ne.contains_key(key(-2, 0))
                &&& nr[key(-3, 0)] == ne[key(-2, 0)]
            }
        }),
{
    let q = de.taker(le);
    let ie = input_edge(de.schema())->Some_0;
    let ie_rows = last_step_of_link(de, le).input;
    let ir_rows = last_step_of_link(dr, lr).input;
    lemma_input_after(de, le, oe, de2);
    let x = de2.requests().reqs[q].last->Some_0;
    if lr.take is Input {
        dr.lemma_last_open(lr);
        assert(dr.completed_input_request(lr) == Some(q));
        assert(false);
    }
    lemma_input_now(dr, lr);
    assert forall|i: int| 0 <= i < de2.step_graph().steps.len() implies dr.step_graph().steps[i]
        == de2.step_graph().steps[i] by {
        assert(de2.step_graph().steps == dr.step_graph().steps.subrange(
            0,
            de2.step_graph().steps.len() as int,
        ));
    }
    lemma_chain_prefix(de2.step_graph(), dr.step_graph(), x, ie, ie_rows);
    lemma_chain_unique(dr.step_graph(), x, ie, ie_rows, ir_rows);
    lemma_last_step_names(last_step_of_link(de, le), StepId(0));
    lemma_last_step_names(last_step_of_link(dr, lr), StepId(0));
    let ne = last_step_names(last_step_of_link(de, le), StepId(0));
    let nr = last_step_names(last_step_of_link(dr, lr), StepId(0));
    let k = |j: int| ItemKey { group: 0, index: j };
    assert forall|j: int|
        #![trigger ne.contains_key(ItemKey { group: 0, index: j })]
        #![trigger nr.contains_key(ItemKey { group: 0, index: j })]
        nr.contains_key(k(j)) == ne.contains_key(k(j)) && (ne.contains_key(k(j)) ==> nr[k(j)]
            == ne[k(j)]) by {
        if 0 <= j < ie_rows.len() {
            assert(ie_rows[j] == ir_rows[j]);
        }
    }
    if le.take is Parent && lr.parent(dr.schema().rule.across as int) == oe.last() && dr.keeps(
        de2,
        oe.last(),
    ) {
        de.lemma_fits(le);
        Lineage::lemma_linked_last(de, de2, le, oe);
        let s = StepId(de.step_graph().steps.len());
        assert(de2.fact_of(oe.last()).step == Some(s));
        assert(dr.fact_of(oe.last()) == de2.fact_of(oe.last()));
        assert(last_step_of_link(dr, lr).back == Some(s));
        assert(last_step_of_link(de, le).last == Some(s));
    }
}

} // verus!
#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, reason = "a test that cannot set up fails")]
    use super::*;
    use coral_runtime_session_tables::lineage::{
        FedToken, StepInputForm, RuleStages, StepEdge, StepSchema, StepHandle,
    };
    use coral_spec::model::value::WordKindData;
    use coral_spec::model::value::TensorCodec;
    use coral_spec::serving::request::ReqId;

    /// Input steps chain on edge 2. Each later step follows the one before it on edge 0 and the
    /// last input step on edge 2.
    fn schema() -> StepSchema {
        let edge = |id, chains, kept| StepEdge { id, chains, kept };
        StepSchema {
            rule: RuleStages {
                stage: 1,
                input_stage: 0,
                first_stage: 1,
                input_first: false,
                fed: false,
                across: 1,
                within: 1,
                feed: None,
            },
            edges: vec![edge(2, true, true), edge(0, false, false)],
            input: 0,
            chain: 1,
            windows: Vec::new(),
            load_edge: 1,
            load_stage: 2,
            input_form: StepInputForm {
                codec: TensorCodec::Int(WordKindData::U32),
                shape: Vec::new(),
                width: 4,
            },
            values: Vec::new(),
            numbers: coral_runtime_session_tables::lineage::keys::ledger_for_kinds(&[], 0),
        }
    }

    /// Whether the record has these values of `first`, `input_tokens`, `takes_input` and `back`.
    fn is(
        e: &OneRequestEntry,
        first: usize,
        input_tokens: usize,
        takes_input: bool,
        back: Option<usize>,
    ) -> bool {
        (e.first, e.input_tokens, e.takes_input, e.back) == (first, input_tokens, takes_input, back)
    }

    /// What `single` says of the link with these parents on edges 2 and 0.
    fn look(
        d: &Lineage,
        on: [&StepHandle; 2],
        take: LinkInputs<'_>,
    ) -> Result<OneRequestEntry, CallRefusal> {
        let l = StepsToLink {
            parents: &[(2, &[on[0]]), (0, &[on[1]])],
            take,
            marks: &[],
        };
        d.check_link(&l)?;
        single(d, &l)
    }

    /// The same, but the link is made too. Also returns the link's last step.
    fn add(
        d: &mut Lineage,
        on: [&StepHandle; 2],
        take: LinkInputs<'_>,
    ) -> (OneRequestEntry, StepHandle) {
        let l = StepsToLink {
            parents: &[(2, &[on[0]]), (0, &[on[1]])],
            take,
            marks: &[],
        };
        d.check_link(&l).unwrap();
        (single(d, &l).unwrap(), d.link(&l).pop().unwrap())
    }

    fn register(d: &mut Lineage, q: u64, input_tokens: u32) -> StepHandle {
        let token_ids = (0..input_tokens).flat_map(u32::to_le_bytes).collect();
        d.register(
            ReqId(q),
            token_ids,
            Ghost::assume_new(),
            Ghost::assume_new(),
            Ghost::assume_new(),
        )
        .ok()
        .unwrap()
    }

    #[test]
    fn a_request_takes_its_input_in_and_goes_on_a_step_at_a_time() {
        assert!(Lineage::check_schema(&schema()));
        let mut d = Lineage::open(schema(), 1);
        let a = register(&mut d, 0, 3);
        // Steps 1 to 3. Step 0 is the load step.
        let (x, last) = add(
            &mut d,
            [&a, &a],
            LinkInputs::Input {
                root: &a,
                lo: 0,
                hi: 3,
            },
        );
        assert!(is(&x, 1, 3, true, None));
        // Another request's records come in between.
        let b = register(&mut d, 1, 1);
        let (x, b1) = add(
            &mut d,
            [&b, &b],
            LinkInputs::Input {
                root: &b,
                lo: 0,
                hi: 1,
            },
        );
        assert!(is(&x, 4, 1, true, None));
        // Each record reads its own request's input, whatever ran in between.
        let (x, s1) = add(&mut d, [&last, &a], LinkInputs::Parent);
        assert!(is(&x, 5, 3, false, None));
        let (x, _) = add(&mut d, [&b1, &b], LinkInputs::Parent);
        assert!(is(&x, 6, 1, false, None));
        let (x, s2) = add(&mut d, [&last, &s1], LinkInputs::Parent);
        assert!(is(&x, 7, 3, false, Some(5)));
        // A link from an older step is allowed. Whether the GPU still holds what it needs is for
        // the buffer part to say.
        assert!(is(
            &look(&d, [&last, &s1], LinkInputs::Parent).unwrap(),
            8,
            3,
            false,
            Some(5)
        ));
        assert!(is(
            &look(&d, [&last, &s2], LinkInputs::Parent).unwrap(),
            8,
            3,
            false,
            Some(7)
        ));
    }

    #[test]
    fn a_step_goes_on_from_the_last_input_step_only() {
        let refused = |r: Result<OneRequestEntry, CallRefusal>| r.err();
        let mut d = Lineage::open(schema(), 1);
        let a = register(&mut d, 0, 2);
        // No plan takes in only a part of the input.
        assert_eq!(
            refused(look(
                &d,
                [&a, &a],
                LinkInputs::Input {
                    root: &a,
                    lo: 0,
                    hi: 1
                }
            )),
            Some(CallRefusal::Unsupported)
        );
        let (_, last) = add(
            &mut d,
            [&a, &a],
            LinkInputs::Input {
                root: &a,
                lo: 0,
                hi: 2,
            },
        );
        let (_, s1) = add(&mut d, [&last, &a], LinkInputs::Parent);
        // On the input edge: from a step that is no input step, and from the request's root.
        assert_eq!(
            refused(look(&d, [&s1, &s1], LinkInputs::Parent)),
            Some(CallRefusal::BadBinding)
        );
        assert_eq!(
            refused(look(&d, [&s1, &a], LinkInputs::Parent)),
            Some(CallRefusal::BadBinding)
        );
        assert!(look(&d, [&a, &s1], LinkInputs::Parent).is_err());
        // From an earlier input step. No plan takes the input in over two records, but the step
        // table can hold such steps.
        let c = register(&mut d, 1, 2);
        let l = StepsToLink {
            parents: &[(2, &[&c]), (0, &[&c])],
            take: LinkInputs::Input {
                root: &c,
                lo: 0,
                hi: 1,
            },
            marks: &[],
        };
        d.check_link(&l).unwrap();
        let c1 = d.link(&l).pop().unwrap();
        assert!(look(&d, [&c1, &c], LinkInputs::Parent).is_err());
        // Another request's last input step.
        assert!(look(&d, [&last, &c], LinkInputs::Parent).is_err());
    }

    #[test]
    fn a_step_goes_on_from_no_fed_step() {
        // Fed steps of the input stage: the one after the input is no input step, though its chain
        // took in all of the input.
        let mut g = schema();
        g.rule.stage = 0;
        g.rule.fed = true;
        let mut d = Lineage::open(g, 1);
        let a = register(&mut d, 0, 1);
        let (_, last) = add(
            &mut d,
            [&a, &a],
            LinkInputs::Input {
                root: &a,
                lo: 0,
                hi: 1,
            },
        );
        let l = StepsToLink {
            parents: &[(2, &[&last]), (0, &[&a])],
            take: LinkInputs::Fed {
                token_count: 1,
                token_id: FedToken::Known(&[5, 0, 0, 0]),
            },
            marks: &[],
        };
        d.check_link(&l).unwrap();
        let fed = d.link(&l).pop().unwrap();
        assert_eq!(
            look(&d, [&fed, &a], LinkInputs::Parent).err(),
            Some(CallRefusal::BadBinding)
        );
        assert!(look(&d, [&last, &a], LinkInputs::Parent).is_ok());
    }

    #[test]
    fn a_graph_of_another_form_has_no_such_record() {
        // An input edge that is not kept: the step before may have had another input step.
        let mut g = schema();
        g.edges[0].kept = false;
        let mut d = Lineage::open(g, 1);
        let a = register(&mut d, 0, 2);
        assert_eq!(
            look(
                &d,
                [&a, &a],
                LinkInputs::Input {
                    root: &a,
                    lo: 0,
                    hi: 2
                }
            )
            .err(),
            Some(CallRefusal::Unsupported)
        );
    }
}
