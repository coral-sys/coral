//! **The parts of a record that a submission is made of**: the step tokens that its batched
//! requests' names stand for ([`ResolvedBatchedRequestInput`]), the links over them
//! ([`record_parts`]), and what is known of each one's last step ([`BatchedRequestEnds`]). Nothing
//! here reads or changes a session.
use coral_runtime_execution::session::control::rows::InvocationPart;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::control::rows::BatchedRequestNumbers;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::control::Lineage;
use coral_runtime_execution::session::control::StepSchema;
use coral_runtime_execution::session::control::{
    FedToken, StepsToLink, StepInputForm, StepHandle, LinkInputs,
};
use coral_runtime_execution::session::leaves_given::StepStage;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::names::served::serves_at;
#[cfg(verus_keep_ghost)]
use coral_plan_units::key_forms::Use;
use coral_plan_units::key_forms::StageUses;
use coral_collections::{ragged::Ragged, short::ShortBytes};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::names::staged::gives_as;
use coral_runtime_table_checks::batch::OutputSteps;
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::lineage::{fed_bytes, first_out_ok, new_steps};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::links::LinksV;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::checkpoint::nats;
use coral_runtime_execution::session::control::deliver::NotedToken;
use coral_spec::model::eval::CodecEnv;
use coral_spec::model::graph::GraphNodeId;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::Env;
#[cfg(verus_keep_ghost)]
use coral_spec::model::value::TensorDataV;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::Outcome;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::{StageId, StepId, ValueId};
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::mul::lemma_mul_is_distributive_add_other_way;
use vstd::prelude::*;

verus! {

/// What a batched request's new steps take in, with the step tokens that the session looked up.
pub(in crate::execution_state) enum ResolvedInputSource {
    /// Tokens `lo..hi` of the input of the request with this root.
    Input {
        /// The root.
        root: StepHandle,
        /// The first token.
        lo: u32,
        /// One past the last token.
        hi: u32,
    },
    /// Tokens `lo..hi` of those delivered to the client before the later run with this root.
    Delivered {
        /// The root.
        root: StepHandle,
        /// The first token.
        lo: u32,
        /// One past the last token.
        hi: u32,
    },
    /// Token IDs of outputs, in the form of input tokens.
    Fed {
        /// How many.
        token_count: u32,
        /// Their bytes.
        token_ids: ShortBytes,
        /// The output's number, when it waits for its delivery.
        ready: Option<u64>,
    },
    /// The output of this step, which only the GPU has.
    FromStep {
        /// The step's number.
        number: usize,
    },
    /// Nothing.
    Parent,
}

/// The names of one batched request, looked up: a step token for each.
pub(in crate::execution_state) struct ResolvedBatchedRequestInput<'a> {
    /// The parents, one for each edge.
    pub(in crate::execution_state) parents: &'a [(u64, StepHandle)],
    /// What the steps take in.
    pub(in crate::execution_state) take: ResolvedInputSource,
}

/// Part `p` of the record is made of `t`, at batch index `at.0`, with the marks `at.1`.
#[verifier::opaque]
pub(in crate::execution_state) open spec fn part_is(
    p: InvocationPart,
    t: ResolvedBatchedRequestInput,
    at: (u32, Seq<u32>),
) -> bool {
    &&& p.batch_index == at.0 && p.link.marks@ == at.1
    &&& p.link.parents@.len() == t.parents@.len() && forall|k: int|
        0 <= k < t.parents@.len() ==> (#[trigger] p.link.parents@[k]).0 == t.parents@[k].0
            && p.link.parents@[k].1@.len() == 1 && *p.link.parents@[k].1@[0] == t.parents@[k].1
    &&& match t.take {
        ResolvedInputSource::Input { root, lo, hi } => p.link.take matches LinkInputs::Input {
            root: r,
            lo: a,
            hi: b,
        } && *r == root && a == lo && b == hi,
        ResolvedInputSource::Delivered {
            root,
            lo,
            hi,
        } => p.link.take matches LinkInputs::Delivered { root: r, lo: a, hi: b } && *r == root && a
            == lo && b == hi,
        ResolvedInputSource::Fed {
            token_count: tokens,
            token_ids,
            ..
        } => p.link.take matches LinkInputs::Fed { token_count: n, token_id: FedToken::Known(b) }
            && n == tokens && b@ == token_ids@,
        ResolvedInputSource::FromStep { number } => p.link.take == (LinkInputs::Fed {
            token_count: 1,
            token_id: FedToken::FromStep(number),
        }),
        ResolvedInputSource::Parent => p.link.take is Parent,
    }
}

/// A parent edge by its number, and the step on it.
pub(in crate::execution_state) type Edge<'t> = (u64, &'t [&'t StepHandle]);

/// Entry `k` of `a` names the step of entry `k` of `all`.
pub(in crate::execution_state) closed spec fn steps_named(
    a: Seq<[&StepHandle; 1]>,
    all: Seq<(u64, StepHandle)>,
) -> bool {
    a.len() == all.len() && forall|k: int| 0 <= k < all.len() ==> *(#[trigger] a[k])@[0] == all[k].1
}

/// The edges `e` are the parents `all`, one edge for each entry.
pub(in crate::execution_state) closed spec fn edges_named(
    e: Seq<Edge>,
    all: Seq<(u64, StepHandle)>,
) -> bool {
    e.len() == all.len() && forall|k: int|
        0 <= k < e.len() ==> (#[trigger] e[k]).0 == all[k].0 && e[k].1@.len() == 1 && *e[k].1@[0]
            == all[k].1
}

/// **The steps on all parent edges of a record's batched requests**, in the order of `parents`. The
/// token that a batched request takes in is no part of them, so they stay right while it is in
/// flight.
pub(in crate::execution_state) fn parent_steps<'t>(parents: &'t Ragged<(u64, StepHandle)>) -> (r:
    Vec<[&'t StepHandle; 1]>)
    ensures
        steps_named(r@, parents.flat()),
{
    let all = parents.items();
    let mut r: Vec<[&'t StepHandle; 1]> = Vec::with_capacity(all.len());
    let mut k: usize = 0;
    while k < all.len()
        invariant
            all@ == parents.flat() && k <= all@.len() && r@.len() == k,
            forall|j: int| 0 <= j < k ==> *(#[trigger] r@[j])@[0] == all@[j].1,
        decreases all@.len() - k,
    {
        r.push([&all[k].1]);
        k += 1;
    }
    r
}

/// The edges themselves, each with its step. They borrow `parents` and `steps`, which must stay
/// where they are as long as the edges are used. So a caller that keeps the edges over a wait has
/// all three in one call.
pub(in crate::execution_state) fn parent_edges<'t>(
    parents: &'t Ragged<(u64, StepHandle)>,
    steps: &'t [[&'t StepHandle; 1]],
) -> (r: Vec<Edge<'t>>)
    requires
        steps_named(steps@, parents.flat()),
    ensures
        edges_named(r@, parents.flat()),
{
    let all = parents.items();
    let mut r: Vec<Edge<'t>> = Vec::with_capacity(all.len());
    let mut k: usize = 0;
    while k < all.len()
        invariant
            all@ == parents.flat() && steps_named(steps@, all@) && k <= all@.len() && r@.len() == k,
            forall|j: int|
                0 <= j < k ==> (#[trigger] r@[j]).0 == all@[j].0 && r@[j].1@.len() == 1
                    && *r@[j].1@[0] == all@[j].1,
        decreases all@.len() - k,
    {
        assert(*steps@[k as int]@[0] == all@[k as int].1);
        r.push((all[k].0, steps[k].as_slice()));
        k += 1;
    }
    r
}

/// **The batched requests as the engine links them.** They borrow their step tokens and token IDs
/// from `requests`: part `i` has batch index `at[i].0` and marks the steps `at[i].1`. A part names
/// no page: the pages are its request slot's.
pub(in crate::execution_state) fn record_parts<'t>(
    requests: &'t [ResolvedBatchedRequestInput<'t>],
    parents: &'t Ragged<(u64, StepHandle)>,
    edges: &'t [Edge<'t>],
    at: &'t [(u32, &'t [u32])],
) -> (r: Vec<InvocationPart<'t>>)
    requires
        edges_named(edges@, parents.flat()),
        parents@.len() == requests@.len() && forall|i: int|
            0 <= i < requests@.len() ==> (#[trigger] requests@[i]).parents@ == parents@[i],
        at@.len() == requests@.len(),
    ensures
        r@.len() == requests@.len() && forall|i: int|
            0 <= i < requests@.len() ==> part_is(
                #[trigger] r@[i],
                requests@[i],
                (at@[i].0, at@[i].1@),
            ),
{
    let mut out: Vec<InvocationPart<'t>> = Vec::with_capacity(requests.len());
    let mut i: usize = 0;
    while i < requests.len()
        invariant
            edges_named(edges@, parents.flat()),
            parents@.len() == requests@.len() && forall|i: int|
                0 <= i < requests@.len() ==> (#[trigger] requests@[i]).parents@ == parents@[i],
            at@.len() == requests@.len(),
            i <= requests@.len() && out@.len() == i,
            forall|j: int|
                0 <= j < i ==> part_is(#[trigger] out@[j], requests@[j], (at@[j].0, at@[j].1@)),
        decreases requests@.len() - i,
    {
        let take = match &requests[i].take {
            ResolvedInputSource::Input { root, lo, hi } => LinkInputs::Input {
                root,
                lo: *lo,
                hi: *hi,
            },
            ResolvedInputSource::Delivered { root, lo, hi } => LinkInputs::Delivered {
                root,
                lo: *lo,
                hi: *hi,
            },
            ResolvedInputSource::Fed { token_count: tokens, token_ids, .. } => LinkInputs::Fed {
                token_count: *tokens,
                token_id: FedToken::Known(token_ids.as_slice()),
            },
            ResolvedInputSource::FromStep { number } => LinkInputs::Fed {
                token_count: 1,
                token_id: FedToken::FromStep(*number),
            },
            ResolvedInputSource::Parent => LinkInputs::Parent,
        };
        let (a, b) = parents.span(i);
        let part = InvocationPart {
            batch_index: at[i].0,
            link: StepsToLink {
                parents: vstd::slice::slice_subrange(edges, a, b),
                take,
                marks: at[i].1,
            },
        };
        proof {
            let (t, n) = (requests@[i as int], i as int);
            assert(t.parents@ == parents.flat().subrange(a as int, b as int));
            assert forall|k: int| 0 <= k < t.parents@.len() implies (
            #[trigger] part.link.parents@[k]).0 == t.parents@[k].0 && part.link.parents@[k].1@.len()
                == 1 && *part.link.parents@[k].1@[0] == t.parents@[k].1 by {
                assert(part.link.parents@[k] == edges@[a + k]);
            }
            assert(part_is(part, t, (at@[n].0, at@[n].1@))) by {
                reveal(part_is);
            }
        }
        out.push(part);
        i += 1;
    }
    out
}

/// What is known of a batched request's steps before it is linked.
pub(in crate::execution_state) struct BatchedRequestEnds {
    /// The stage of each step but the last.
    pub(in crate::execution_state) inner: StepStage,
    /// The stage of the last.
    pub(in crate::execution_state) last: StepStage,
    /// Which steps give an output.
    pub(in crate::execution_state) gives: OutputSteps,
    /// The last step gives the batched request's one output, and that may be the request's first.
    pub(in crate::execution_state) first: bool,
}

/// The number of stage `st` in the rule of schema `g`.
pub(in crate::execution_state) open spec fn stage_num(g: StepSchema, st: StepStage) -> u64 {
    match st {
        StepStage::Input => g.rule.input_stage,
        StepStage::First => g.rule.first_stage,
        StepStage::Later => g.rule.stage,
    }
}

/// **`r` says what link `l` will end in**, once it is made on the lineage `d`: the stage of each
/// new step, which of them give an output, and whether the last one's may be its request's first.
#[verifier::opaque]
pub(in crate::execution_state) open spec fn stages_match_link(
    d: Lineage,
    l: StepsToLink,
    lk: LinksV,
    r: BatchedRequestEnds,
) -> bool {
    &&& gives_as(d, l, r.gives) && (r.first ==> r.gives.count == 1 && r.gives.first + 1
        == new_steps(d.schema(), l))
    &&& forall|j: int|
        0 <= j < new_steps(d.schema(), l) ==> #[trigger] d.stage_after(l, j) == StageId(
            stage_num(
                d.schema(),
                if j + 1 == new_steps(d.schema(), l) {
                    r.last
                } else {
                    r.inner
                },
            ) as nat,
        )
    // At the end of a later run's prompt nobody reads the output, so it is not marked as a first
    // output.
    &&& r.first == (d.may_end_at_first_output(l) && r.gives.count > 0)
}

/// **Each new step of the links is of a stage that the plan serves**: `p` are the plan's entries,
/// and a batch token of the plan may be a step of a stage whose entry says so. A plan of prompts
/// computes nothing of a round, and a plan of rounds nothing of a prompt.
#[verifier::opaque]
pub(in crate::execution_state) open spec fn stages_in_plan(
    p: Seq<StageUses>,
    d: Lineage,
    links: Seq<StepsToLink>,
) -> bool {
    forall|i: int, j: int|
        0 <= i < links.len() && 0 <= j < new_steps(d.schema(), links[i]) ==> serves_at(
            p,
            #[trigger] d.stage_after(links[i], j),
            Use::BatchToken,
        )
}

/// Whether stage number `s` serves the batch tokens of the plan with the entries `p`.
pub(in crate::execution_state) fn serves_rows(p: &[StageUses], s: u64) -> (b: bool)
    ensures
        b == serves_at(p@, StageId(s as nat), Use::BatchToken),
{
    s < p.len() as u64 && p[s as usize].batch_token
}

/// The number of stage `st` in the rule of `g`.
pub(in crate::execution_state) fn stage_number(g: &StepSchema, st: StepStage) -> (n: u64)
    ensures
        n == stage_num(*g, st),
{
    match st {
        StepStage::Input => g.rule.input_stage,
        StepStage::First => g.rule.first_stage,
        StepStage::Later => g.rule.stage,
    }
}

/// Token `j` of `bytes`, as a tensor of the form `f`.
// verus-lint: allow(bytes): the bytes of a client's rows, which `TensorDataV` holds
pub(in crate::execution_state) open spec fn row_at(
    f: StepInputForm,
    bytes: Seq<u8>,
    j: int,
) -> TensorDataV {
    TensorDataV {
        codec: f.codec,
        shape: nats(f.shape@),
        bytes: bytes.subrange(j * f.width, j * f.width + f.width),
    }
}

/// Token `i` of `bytes`, a tensor like `form`. `None`: there is none.
pub(in crate::execution_state) fn one_row(form: &StepInputForm, bytes: &[u8], i: u32) -> (r: Option<
    NotedToken,
>)
    ensures
        r matches Some(t) ==> t@ == row_at(*form, bytes@, i as int),
        (i + 1) * form.width <= bytes@.len() ==> r is Some,
{
    proof {
        lemma_mul_is_distributive_add_other_way(form.width as int, i as int, 1);
        assert(vstd::slice::spec_slice_len(bytes) == bytes@.len());  // a machine word
    }
    let a = (i as usize).checked_mul(form.width)?;
    let b = a.checked_add(form.width)?;
    if b > bytes.len() {
        return None;
    }
    let input_token = ShortBytes::of(vstd::slice::slice_subrange(bytes, a, b));
    let mut shape: Vec<u64> = Vec::with_capacity(form.shape.len());
    shape.extend_from_slice(form.shape.as_slice());
    assert(input_token@ =~= bytes@.subrange(a as int, b as int) && shape@ =~= form.shape@);
    Some(NotedToken { codec: form.codec, shape, bytes: input_token })
}

// ---------------------------------------------------------------- The fed tokens
/// The leaf that takes in the token of a batched request that is fed: the input node of its first
/// new step.
pub(in crate::execution_state) open spec fn fed_leaf(
    x: BatchedRequestNumbers,
    input: GraphNodeId,
) -> ValueId {
    ValueId { step: StepId(x.steps.first as nat), node: input }
}

/// What fed tokens mean in the leaves: the codecs, the form of a token, the input node, and the
/// filler that the leaf holds where only the GPU has the token.
// verus-lint: allow(bytes): one row of bytes, as the step graph keeps it
pub(in crate::execution_state) type FedInputMeaning = (
    CodecEnv,
    StepInputForm,
    GraphNodeId,
    Seq<u8>,
);

/// **`env` has the token of each fed one of the first `n` batched requests** at its leaf, as the
/// run will take it in: the filler, where only the GPU has the token.
#[verifier::opaque]
pub(in crate::execution_state) open spec fn fed_tokens_in_env_below(
    at: FedInputMeaning,
    parts: Seq<InvocationPart>,
    xs: Seq<BatchedRequestNumbers>,
    env: Env,
    n: int,
) -> bool {
    forall|i: int|
        0 <= i < n ==> ((#[trigger] parts[i]).link.take matches LinkInputs::Fed { token_id, .. }
            ==> env.contains_pair(
            fed_leaf(xs[i], at.2),
            Outcome::Ok(row_at(at.1, fed_bytes(at.3, token_id), 0).meaning(at.0)->0),
        ))
}

} // verus!
