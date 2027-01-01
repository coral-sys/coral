//! **Steps 1 to 3 of the real session are the prompt's token and two rounds of one request**, and
//! so each record is what the example says: record 1 took the prompt in, records 2 and 3 each ran
//! one round (`lemma_rows_are`). A program looks at the three live steps (`looks_right`): it
//! compares their numbers, their stage, their request and the steps that each follows. The
//! session's invariant (`ExecutionParts::holds`) gives the rest.
//!
//! No contract of a submission says which plan a record runs, and two plans here take a record of
//! one request. The looks settle it. Step 1 follows no step, so record 1 ran no round: a round
//! follows the prompt. Steps 2 and 3 follow step 1 on the prompt edge, so neither is a prompt of
//! its own.
#[cfg(verus_keep_ghost)]
use {
    super::deploy::one_d,
    super::is_run::OneParts,
    super::linked::{OneOps, OneRule},
    super::world::{node, value_at},
    crate::model::block_words,
    coral_decode_rules::block::graph::round_links,
    coral_runtime_execution::session::control::PageReusePolicy,
    coral_runtime_session::execution_state::built_of::shown::{ints_of, ShownRound, ShownStep},
    coral_runtime_execution::session::names::SubmittedAs,
    coral_runtime_table_checks::frame_names::last_step::OneRequestInvocation,
    coral_plan_ir::plugin::decode::DecodeSpec,
    coral_runtime_plugin::plugin::backend::Backend,
    coral_spec::model::graph::StepId,
    coral_spec::execution::memory::decode_word,
};
#[cfg(verus_keep_ghost)]
use coral_spec::model::value::{WordKindData, numel, TensorCodec, TensorDataV};
use vstd::prelude::*;

verus! {

/// The bytes of the word 1, the whole prompt.
// verus-lint: allow(bytes): the four bytes of one word, which the example compares with the session's
pub open spec fn prompt_bytes() -> Seq<u8> {
    seq![1u8, 0u8, 0u8, 0u8]
}

/// The word 1 as the row of one step: the prompt is a list of tokens, so a row of it has no axis.
pub open spec fn prompt_row() -> TensorDataV {
    TensorDataV {
        codec: TensorCodec::Int(WordKindData::U32),
        shape: Seq::empty(),
        bytes: prompt_bytes(),
    }
}

/// Round `c` of request `q` is step `n`: it follows the prompt's token, step 1, and goes on from
/// step `back`.
pub open spec fn round_is(c: ShownRound, q: u64, n: usize, back: Option<usize>) -> bool {
    c.number == n && c.request == q && c.stage == 1 && c.before == Some(1usize) && c.back == back
}

/// **What the program saw**: step 1, the first of its request, took in the word 1; steps 2 and 3 of
/// the same request are rounds, the first with none before it, the second after the first.
pub open spec fn looks_right<P: PageReusePolicy, B: Backend, W>(
    x: OneParts<P, B, W>,
    a: ShownStep,
    b: ShownRound,
    c: ShownRound,
) -> bool {
    &&& x.step_shown(a, prompt_bytes()) && x.round_shown(b) && x.round_shown(c)
    &&& a.number == 1 && a.before is None && a.stage == 0 && a.input_token@ == prompt_row()
    &&& round_is(b, a.request, 2, None) && round_is(c, a.request, 3, Some(2usize))
}

/// The rows of record `k`: the prompt's one step; and of a round its own step and the round before,
/// if there is one.
pub open spec fn rows_at(k: nat) -> OneRequestInvocation {
    OneRequestInvocation {
        input: seq![StepId(1)],
        last: if k >= 2 {
            Some(StepId(k))
        } else {
            None
        },
        back: if k == 3 {
            Some(StepId(2))
        } else {
            None
        },
    }
}

/// The same, of two functions that say whom a step follows, on the prompt edge (`before`) and on
/// the round edge (`back`).
proof fn lemma_rows_by(
    before: spec_fn(StepId) -> Option<StepId>,
    back: spec_fn(StepId) -> Option<StepId>,
    k: nat,
    last_step: OneRequestInvocation,
)
    requires
        1 <= k <= 3,
        last_step.wf(StepId(0)) && last_step.steps() == seq![StepId(k)],
        forall|i: int|
            0 <= i < last_step.input.len() ==> before(#[trigger] last_step.input[i]) == if i == 0 {
                None
            } else {
                Some(last_step.input[i - 1])
            },
        last_step.last matches Some(s) ==> before(s) == Some(last_step.input.last()) && back(s)
            == last_step.back,
        before(StepId(1)) is None,
        k > 1 ==> before(StepId(k)) == Some(StepId(1)),
        k == 2 ==> back(StepId(2)) is None,
        k == 3 ==> back(StepId(3)) == Some(StepId(2)),
    ensures
        last_step == rows_at(k),
{
    reveal(OneRequestInvocation::wf);
    let n = last_step.input.len() as int;
    assert(n > 0);
    assert(last_step.steps()[0] == StepId(k));
    if k == 1 {
        // A step after the prompt has the prompt's last one before it, and step 1 has none.
        assert(last_step.last is None);
    } else {
        // Without a step after the prompt, the record's one step would be the prompt's first, which
        // has none before it.
        assert(last_step.last == Some(StepId(k))) by {
            if last_step.last is None {
                assert(last_step.input[0] == StepId(k));
            }
        }
    }
    assert(last_step.input.last() == last_step.input[n - 1] && last_step.input[n - 1] == StepId(1));
    // Step 1 has none before it, so it is the first of the prompt's.
    assert(before(last_step.input[n - 1]) == if n - 1 == 0 {
        None
    } else {
        Some(last_step.input[n - 2])
    });
    assert(n == 1);
    assert(last_step.input =~= seq![StepId(1)]);
}

/// **The rows of record `k`, one of one request that ran step `k`, are the example's.** So record 1
/// took the prompt in, and records 2 and 3 ran a round.
pub proof fn lemma_rows_are<P: PageReusePolicy, B: Backend, W>(
    x: OneParts<P, B, W>,
    a: ShownStep,
    b: ShownRound,
    c: ShownRound,
    k: nat,
    last_step: OneRequestInvocation,
    buffer_part: u32,
)
    requires
        x.holds() && !x.stopped && looks_right(x, a, b, c),
        1 <= k <= 3 && k < x.path.lists.2.len(),
        x.kinds[k as int] == (SubmittedAs::OneRequest { last_step, buffer_part }),
        // Both from `lemma_read_last`: the record's one step, and rows that are well formed.
        last_step.steps() == seq![StepId(k)] && last_step.wf(StepId(0)),
    ensures
        last_step == rows_at(k),
{
    x.lemma_last_before(k as int, last_step, buffer_part);
    x.lemma_shown_before(a, prompt_bytes());
    x.lemma_round_before(b);
    x.lemma_round_before(c);
    let (before, back) = (|s: StepId| x.before(s), |s: StepId| x.back(s));
    assert forall|i: int| 0 <= i < last_step.input.len() implies before(
        #[trigger] last_step.input[i],
    ) == if i == 0 {
        None
    } else {
        Some(last_step.input[i - 1])
    } by {
        assert(before(last_step.input[i]) == x.before(last_step.input[i]));
    }
    lemma_rows_by(before, back, k, last_step);
}

// ---------------------------------------------------------------- The client's one value
/// The rule takes the prompt's token in at node 0, and no request brings a value beside its tokens.
proof fn lemma_input_node<P: PageReusePolicy, B: Backend, W>(x: OneParts<P, B, W>)
    requires
        <OneRule as DecodeSpec<OneOps>>::words(&x.startup.rule) == block_words(),
    ensures
        x.links().input_node == node(0) && x.links().aux_input_kinds.len() == 0
            && x.links().feed is None,
{
    x.lemma_links_are();
    reveal(round_links);
}

/// The word 1 means the number 1.
proof fn lemma_prompt_row()
    ensures
        ints_of(prompt_row()) == seq![1real],
{
    let r = prompt_row();
    assert(numel(Seq::<nat>::empty()) == 1);
    assert(r.cell_width() == 4 && r.cell(0) =~= prompt_bytes());
    reveal(decode_word);
    assert(r.words()[0] == 1);
    assert(ints_of(r) =~= seq![1real]);
}

/// **What step 1 took in**: the word 1. No other value comes from outside: a round takes in
/// nothing.
pub proof fn lemma_took_in<P: PageReusePolicy, B: Backend, W>(
    x: OneParts<P, B, W>,
    a: ShownStep,
    b: ShownRound,
    c: ShownRound,
)
    requires
        x.holds() && !x.stopped && x.startup.d == one_d() && <OneRule as DecodeSpec<OneOps>>::words(
            &x.startup.rule,
        ) == block_words(),
        looks_right(x, a, b, c),
    ensures
        x.took.values.contains_key(value_at(1, 0)) && x.took.values[value_at(1, 0)] == seq![1real],
{
    lemma_input_node(x);
    x.lemma_shown_row(a, prompt_bytes());
    lemma_prompt_row();
}

} // verus!
