//! Which batched requests take their token from a step that has not ended, and the lists that name
//! those steps.
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::control::{Lineage, StepsToLink, lemma_one_rows, table_order};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::control::apart_rows::{lemma_link_next, links_next};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::control::rows::{
    lemma_next_before, lemma_next_chain_at, lemma_next_first, next_are, next_chain,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::control::writes::{in_turn, links_of, steps_before_request};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::build::{StepInvocationInputs, rows_of};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::calls::numbers_match_leaves;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::calls::given::lemma_judged_rows;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::numbers::{lemma_step_numbered, step_inputs_valid};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::view::PathView;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::frame_names::last_step::OneRequestInvocation;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::record_group::{
    CheckedStep, CheckedStepInvocations, fed_given, fed_step_matches_links, fed_steps_match_links,
    judged_for,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::record_keys::OneRequestEntry;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::store_driver::{is_step_before_run, last_steps_match};
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::StepId;
#[cfg(verus_keep_ghost)]
use super::{batch_as, fed_links, fed_matches, kind_of_keys, one_right, request_of_link};
#[cfg(verus_keep_ghost)]
use super::super::checks::BufferPartEntry;
#[cfg(verus_keep_ghost)]
use super::super::super::last_picks::{fed_steps_below, leaves_right, up_of_link};
#[cfg(verus_keep_ghost)]
use super::super::super::steps::submit::{kind_matches_links, last_step_matches_link, steps_between};
use coral_runtime_execution::session::control::{FedToken, LinkInputs, OpList};
use coral_runtime_execution::session::control::rows::{BatchedRequestNumbers, InvocationPart};
use coral_runtime_table_checks::batch::Batch;
use coral_runtime_table_checks::staged_facts::record_keys::InvocationKeys;
use coral_runtime_table_checks::store_driver::RequestAndLastStep;
use coral_spec::model::eval::Env;
use super::super::parts::*;
use super::super::super::*;
use super::super::super::last_picks::steps_left;
use vstd::prelude::*;

verus! {

/// The fed tokens of the batched requests, in order, and for the proof the ones that they belong
/// to.
pub(in crate::execution_state::submit) fn fed_of<'t>(
    parts: &[InvocationPart<'t>],
    Ghost(at): Ghost<FedInputMeaning>,
    Ghost(xs): Ghost<Seq<BatchedRequestNumbers>>,
    Ghost(env): Ghost<Env>,
) -> (fed: Vec<FedToken<'t>>)
    requires
        fed_tokens_in_env_below(at, parts@, xs, env, parts@.len() as int),
    ensures
        fed_matches(fed@, fed_links(at, parts@, xs, parts@.len() as int), env),
{
    let mut fed: Vec<FedToken<'t>> = Vec::new();
    let mut i: usize = 0;
    proof {
        reveal(fed_matches);
    }
    while i < parts.len()
        invariant
            i <= parts@.len(),
            fed_tokens_in_env_below(at, parts@, xs, env, parts@.len() as int),
            fed_matches(fed@, fed_links(at, parts@, xs, i as int), env),
        decreases parts@.len() - i,
    {
        proof {
            reveal(fed_matches);
            reveal(fed_tokens_in_env_below);
            assert(parts@[i as int] == parts@[i as int]);
        }
        if let LinkInputs::Fed { token_id, .. } = &parts[i].link.take {
            fed.push(*token_id);
        }
        i += 1;
    }
    fed
}

/// **The step whose output each batch token takes in on the GPU is what the links say of it**
/// (`fed_steps_match_links`), for the first `n` batched requests. Their steps are numbered one
/// after another from `n0` on, and a batched request that takes in such an output runs one step.
pub(super) proof fn lemma_fed_steps_match_links(
    at: FedInputMeaning,
    parts: Seq<InvocationPart>,
    xs: Seq<BatchedRequestNumbers>,
    n0: nat,
    n: int,
)
    requires
        0 <= n <= parts.len() == xs.len(),
        in_turn(xs, n0 as int),
        forall|i: int|
            0 <= i < parts.len() && up_of_link((#[trigger] parts[i]).link) is Some
                ==> xs[i].steps.count == 1,
    ensures
        fed_steps_match_links(
            fed_links(at, parts, xs, n),
            steps_between(n0, (n0 + steps_before_request(xs, n0 as int, n)) as nat),
            fed_steps_below(parts, xs, n),
        ),
        steps_before_request(xs, n0 as int, n) >= 0,
    decreases n,
{
    let (links, ups) = (fed_links(at, parts, xs, n), fed_steps_below(parts, xs, n));
    let steps = steps_between(n0, (n0 + steps_before_request(xs, n0 as int, n)) as nat);
    reveal(fed_steps_match_links);
    reveal(fed_step_matches_links);
    if n > 0 {
        let (links0, ups0, c0) = (
            fed_links(at, parts, xs, n - 1),
            fed_steps_below(parts, xs, n - 1),
            steps_before_request(xs, n0 as int, n - 1),
        );
        let steps0 = steps_between(n0, (n0 + c0) as nat);
        let (x, up) = (xs[n - 1].steps, up_of_link(parts[n - 1].link));
        lemma_fed_steps_match_links(at, parts, xs, n0, n - 1);
        assert(x.first == n0 + c0 && x.count >= 1);
        assert(steps.len() == c0 + x.count && ups0.len() == c0 && links0.is_prefix_of(links));
        // The older links are of older steps, and the new one, if the batched request is fed, is of
        // its first step.
        assert forall|i: int| 0 <= i < links0.len() implies links[i] == links0[i] && (
        #[trigger] links0[i]).leaf.step.0 < n0 + c0 by {
            let t = choose|t: int| 0 <= t < steps0.len() && steps0[t] == links0[i].leaf.step;
            assert(steps0.contains(links0[i].leaf.step));
        }
        assert(steps[c0] == StepId(x.first as nat));
        assert forall|t: int| 0 <= t < ups.len() implies fed_step_matches_links(
            links,
            steps[t],
            #[trigger] ups[t],
        ) by {
            if t < c0 {
                assert(ups[t] == ups0[t] && steps[t] == steps0[t] && fed_step_matches_links(
                    links0,
                    steps0[t],
                    ups0[t],
                ));
                if let Some(p) = ups0[t] {
                    let i = choose|i: int|
                        0 <= i < links0.len() && (#[trigger] links0[i]).leaf.step == steps0[t]
                            && links0[i].token_id == FedToken::FromStep(p);
                    assert(links[i] == links0[i]);
                }
            } else {
                assert(ups[t] == up);
                if up is Some {
                    assert(t == c0 && links.len() == links0.len() + 1);
                    assert(links[links0.len() as int].leaf.step == steps[t]);
                }
            }
        }
        assert forall|i: int| 0 <= i < links.len() implies steps.contains(
            (#[trigger] links[i]).leaf.step,
        ) by {
            if i < links0.len() {
                assert(links[i] == links0[i]);
                let t = links0[i].leaf.step.0 - n0;
                assert(steps0.contains(links0[i].leaf.step));
                let z = choose|z: int| 0 <= z < steps0.len() && steps0[z] == links0[i].leaf.step;
                assert(steps[z] == steps0[z]);
            } else {
                assert(steps[c0] == links[i].leaf.step);
            }
        }
    }
}

// ---------------------------------------------------------------- A record of one request
/// The record that runs link `l` alone runs the steps that the link will get.
pub(super) proof fn lemma_one_steps(
    d: Lineage,
    l: StepsToLink,
    e: OneRequestInvocation,
    x: BatchedRequestNumbers,
)
    requires
        last_step_matches_link(d, l, e),
        next_are(d, l, x.steps.first as int, x.steps),
        x.steps.first == d.step_graph().steps.len(),
    ensures
        e.steps() == steps_between(
            d.step_graph().steps.len(),
            (x.steps.first + x.steps.count) as nat,
        ),
{
    lemma_one_rows(d, l);
    lemma_next_first(d, l, x.steps.first as int, x.steps);
    assert(e.steps() =~= steps_between(
        d.step_graph().steps.len(),
        (x.steps.first + x.steps.count) as nat,
    ));
}

/// What the path is asked for the step `s` is what `build_asks` says.
pub(super) proof fn lemma_step_asked<B: Backend, K: HostKernel<B>>(
    s: StepInvocationInputs,
    p: PathView<B, K>,
    q: int,
    g: CheckedStep,
)
    requires
        rows_of(s, p.opened, q, g) && step_inputs_valid(p.kept_sides(), q, s),
        s.keys.wf() && (s.feed matches Some(f) ==> fed_steps_match_links(
            s.links@,
            s.keys.steps(),
            f.ups@,
        )),
        fed_matches(s.fed@, s.links@, s.env@),
    ensures
        g.keys.wf() && g.leaves.wf() && g.uploads.wf() && fed_given(g) && numbers_match_leaves(
            p,
            g,
            q,
        ),
{
    lemma_judged_rows(s, p.opened, q, g);
    lemma_step_numbered(p, q, s, g);
    reveal(fed_matches);
    reveal(fed_given);
}

/// The steps whose outputs a record of `keys` leaves on the GPU, if its plan writes them.
pub(in crate::execution_state::submit) fn left_for(
    keys: &InvocationKeys<'_>,
    keeps: bool,
    Ghost(buffer_part): Ghost<u32>,
) -> (r: Option<Vec<usize>>)
    requires
        keys.wf(),
    ensures
        leaves_right(r, keeps, kind_of_keys(*keys, buffer_part)),
{
    proof {
        reveal(leaves_right);
    }
    if keeps {
        Some(steps_left(keys))
    } else {
        None
    }
}

/// The batch that a block was judged for is the one of its keys.
pub(super) proof fn lemma_batch_judged(c: CheckedStepInvocations, g: CheckedStep)
    requires
        judged_for(c.record(), g),
    ensures
        c.record().made().batch == match *g.keys {
            InvocationKeys::Tokens(b) => Some(*b),
            InvocationKeys::Last(_) => None,
        },
{
    reveal(judged_for);
}

/// The words that a block was judged for are those that the step gave.
pub(in crate::execution_state::submit) proof fn lemma_words_judged(
    c: CheckedStepInvocations,
    g: CheckedStep,
)
    requires
        judged_for(c.record(), g),
    ensures
        c.record().made().words == g.words.den(),
{
    reveal(judged_for);
}

/// **The keys that the step gives are the record's**: batch tokens by the batch, or those of the
/// one request by its buffer part. `x`: the numbers and ends of the batched requests.
pub(super) proof fn lemma_keys_judged(
    d: Lineage,
    parts: Seq<InvocationPart>,
    x: (Seq<BatchedRequestNumbers>, Seq<BatchedRequestEnds>),
    one: Option<&BufferPartEntry>,
    keys: InvocationKeys,
    buffer_part: u32,
    b: Batch,
)
    requires
        x.0.len() == parts.len() && parts.len() > 0 && x.0[0].steps.first
            == d.step_graph().steps.len(),
        next_are(d, parts[0].link, x.0[0].steps.first as int, x.0[0].steps),
        batch_as(d, parts, x.0, x.1, b),
        match one {
            Some(s) => keys == InvocationKeys::Last(&s.entry) && parts.len() == 1 && one_right(
                d,
                parts[0].link,
                *s,
            ),
            None => keys == InvocationKeys::Tokens(&b),
        },
    ensures
        keys.load() == StepId(0) && kind_matches_links(
            d,
            links_of(parts),
            kind_of_keys(keys, buffer_part),
        ),
        keys.steps() == steps_between(
            d.step_graph().steps.len(),
            (d.step_graph().steps.len() + steps_before_request(
                x.0,
                d.step_graph().steps.len() as int,
                x.0.len() as int,
            )) as nat,
        ),
{
    match one {
        Some(s) => {
            assert(links_of(parts)[0] == parts[0].link);
            lemma_one_steps(d, parts[0].link, s.entry.den(), x.0[0]);
            assert(s.entry.den().wf(StepId(0))) by {
                reveal(OneRequestEntry::wf);
            }
        },
        None => {
            reveal(batch_as);
            b.lemma_batch();
        },
    }
}

/// An entry of the batch that runs a step is of a batched request of the record, and its older
/// steps end where that request's numbers say.
pub(super) proof fn lemma_whose_batched_request<O: OpList, R: StepRule<O>>(
    h: EngineHandle<O, R>,
    parts: Seq<InvocationPart>,
    xs: Seq<BatchedRequestNumbers>,
    ends: Seq<BatchedRequestEnds>,
    b: Batch,
    s: int,
) -> (i: int)
    requires
        h.inv() && links_next(h.steps(), parts, xs) && batch_as(h.steps(), parts, xs, ends, b),
        0 <= s < b.den().len() && b.den()[s].count > 0,
    ensures
        0 <= i < parts.len() && parts[i].batch_index == s && is_step_before_run(
            b.den()[s],
            xs[i].steps.before,
        ),
{
    reveal(batch_as);
    b.lemma_batch();
    assert(b.requests@[s].count > 0);
    assert(exists|i: int| 0 <= i < parts.len() && (#[trigger] parts[i]).batch_index == s);
    let i = choose|i: int| 0 <= i < parts.len() && (#[trigger] parts[i]).batch_index == s;
    let r = xs[i].steps;
    lemma_link_next(h.steps(), parts, xs, i);
    assert(b.requests@[parts[i].batch_index as int].chain@ == next_chain(
        h.steps(),
        parts[i].link,
        r,
    ));
    lemma_next_chain_at(h.steps(), parts[i].link, r, 0);
    lemma_next_before(h, parts[i].link, r);
    i
}

/// **The request of each batch entry** (`last_steps_match`). A batch entry that the record does not
/// use is given no request.
pub(super) fn requests_by_batch_index<O: OpList, R: StepRule<O>>(
    parts: &[InvocationPart<'_>],
    xs: &[BatchedRequestNumbers],
    b: &Batch,
    Ghost(h): Ghost<EngineHandle<O, R>>,
    Ghost(ends): Ghost<Seq<BatchedRequestEnds>>,
) -> (r: Vec<RequestAndLastStep>)
    requires
        h.inv() && links_next(h.steps(), parts@, xs@) && batch_as(h.steps(), parts@, xs@, ends, *b)
            && table_order(parts@),
    ensures
        last_steps_match(b.den(), r@),
{
    let nobody = RequestAndLastStep { request: 0, last: None };
    let mut r: Vec<RequestAndLastStep> = Vec::with_capacity(b.requests.len());
    while r.len() < b.requests.len()
        invariant
            r@.len() <= b.requests@.len(),
        decreases b.requests@.len() - r@.len(),
    {
        r.push(nobody);
    }
    proof {
        reveal(batch_as);
        reveal(links_next);
    }
    let mut i: usize = 0;
    while i < parts.len()
        invariant
            i <= parts@.len() == xs@.len() && r@.len() == b.requests@.len() && table_order(parts@),
            forall|j: int|
                0 <= j < parts@.len() ==> (#[trigger] parts@[j]).batch_index < b.requests@.len(),
            forall|j: int|
                0 <= j < i ==> r@[(#[trigger] parts@[j]).batch_index as int] == request_of_link(
                    xs@[j],
                ),
        decreases parts@.len() - i,
    {
        let x = &xs[i].steps;
        assert(parts@[i as int].batch_index < b.requests@.len());
        r.set(
            parts[i].batch_index as usize,
            RequestAndLastStep { request: x.req.0, last: x.before },
        );
        i += 1;
    }
    proof {
        b.lemma_batch();
        assert forall|s: int|
            0 <= s < b.den().len() && (#[trigger] b.den()[s]).count > 0 implies is_step_before_run(
            b.den()[s],
            r@[s].last,
        ) by {
            let j = lemma_whose_batched_request(h, parts@, xs@, ends, *b, s);
            assert(r@[parts@[j].batch_index as int] == request_of_link(xs@[j]));
        }
        reveal(last_steps_match);
    }
    r
}

} // verus!
