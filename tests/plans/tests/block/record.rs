//! The two records of a block-diffusion request through the checks a session runs before it submits
//! one: the input record and a round after it, on the model's real plans. Both get their parameters
//! from [`InvocationParams`] and pass `check_one_request_record`. The input record's block holds
//! the prompt, and each of its tokens is compared with the request's. A round stages nothing: its
//! facts about the prompt come out as carried, since the input record left the prompt in the
//! request's buffer part.
use coral_runtime_table_checks::frame_names::kind::InvocationKind;
use coral_runtime_table_checks::staged_facts::record_states::UnitWordsByStore;
use coral_runtime_table_checks::staged_facts::elems::Elems;
use coral_runtime_table_checks::staged_facts::leaves::{LeafCause, LeafValue};
use coral_runtime_table_checks::staged_facts::opened::open_plan;
use coral_runtime_table_checks::staged_facts::last_record::{
    check_one_request_record, InvocationInputs,
};
use coral_runtime_table_checks::staged_facts::record_check::InvocationFault;
use coral_runtime_table_checks::staged_facts::record_keys::{OneRequestEntry, InvocationKeys};
use coral_runtime_table_checks::staged_facts::record_leaves::{leaf_places, LeafInputs};
use coral_runtime_table_checks::staged_facts::record_open::open_places;
use coral_runtime_table_checks::staged_facts::record_params::{ParamNames, InvocationParams};
use coral_runtime_table_checks::staged_facts::rows_most::BatchNumbers;
use coral_format_tensor::numeric::{F32, I64};
use coral_model_diffusion::graph::nodes;
use coral_planner_block_diffusion::plan::{INPUT_PLAN, ROUND_PLAN, UNIT};
use coral_graph_ir::data::NodeIdData;
use coral_graph_rewrites::derived::derive_expansions;
use coral_plan_units::key_plans::check_key_forms;
use coral_graph_ir::list;
use coral_plan_ir::plugin::library::formats;
use coral_test_plans::block::{config, plans};
use coral_test_plans::read::{node, ReadBlockPlan};
use vstd::prelude::Ghost;

/// The prompt has room for this many tokens.
const ROOM: usize = 6;
const PROMPT: [i64; 3] = [4, 9, 2];

/// What passed: the parameters, the block's length and the entry facts that an earlier record's
/// memory must still show.
#[derive(Debug)]
struct Passed {
    params: Vec<i64>,
    block: usize,
    carried: Vec<usize>,
    /// The entry facts about the prompt.
    leaves: Vec<usize>,
}

/// The record of `keys` on plan `q`, at request slot 2, with `block` for its inboxes and `words` as
/// the request's prompt.
fn record(
    b: &ReadBlockPlan,
    q: usize,
    keys: &OneRequestEntry,
    block: Vec<u8>,
    words: &[i64],
) -> Result<Passed, InvocationFault> {
    let d = &b.data;
    let p = &d.plans[q];
    let (ns, t) =
        derive_expansions(&d.reference_graph, &d.cert, &mut 0).expect("the plans' own graph");
    let forms = check_key_forms(d, &ns, &t, &mut 0).expect("known keys");
    let places = open_places(d, q, &mut 0).expect("places");
    let names = ParamNames::new(&forms.parts, places.requests_param, Some(UNIT.0), None);
    // The kind of the record itself, so that a record on another plan's places gets as far as the
    // record check.
    let kind = if keys.takes_input {
        InvocationKind::TakesInput
    } else {
        InvocationKind::RunsStep
    };
    let keys = InvocationKeys::Last(keys);
    let params = InvocationParams::open(&p.frame.params, names, kind)
        .expect("named")
        .of(&keys, &BatchNumbers::none(), 2, 0);
    let params = params.expect("parameters");
    let fs = formats::<(), list![F32, I64]>(d).expect("the formats");
    let opened =
        open_plan(&p.entry, &d.reference_graph, &fs, Ghost::assume_new()).expect("entry facts");
    let at = leaf_places(&p.entry, &opened);
    // The prompt's tokens by the step that takes each in: the request's input record ran steps 1, 2
    // and 3.
    let prompt = nodes(&mut config(ROOM as i64)).expect("nodes").prompt;
    let values: Vec<LeafValue> = words
        .iter()
        .zip(1..)
        .map(|(w, step)| LeafValue {
            step,
            node: NodeIdData {
                base: node(prompt),
                sub: 0,
            },
            elems: Elems::one(*w),
        })
        .collect();
    let leaves = LeafInputs {
        facts: &p.entry,
        opened: &opened,
        at: &at,
        runs: &[],
        late: &[],
        values: &values,
        env: Ghost::assume_new(),
        cx: Ghost::assume_new(),
    };
    let n = block.len();
    check_one_request_record(
        &places,
        &keys,
        &[],
        InvocationInputs {
            feed: None,
            recurrent_states: &UnitWordsByStore::new(),
            aux_inputs: &[],
        },
        block,
        &params,
        &leaves,
    )
    .map_err(|e| e.0)
    .map(|c| Passed {
        params,
        block: n,
        carried: c.carried().to_vec(),
        leaves: at.iter().map(|x| x.1).collect(),
    })
}

/// A record that takes in three tokens as steps 1 to 3, or runs step `first` after them.
fn entry(first: usize, takes_input: bool, back: Option<usize>) -> OneRequestEntry {
    OneRequestEntry {
        first,
        input_tokens: 3,
        takes_input,
        back,
        den: Ghost::assume_new(),
        load: Ghost::assume_new(),
    }
}

/// The tokens of the prompt, then zeros to the end of its room.
fn staged(words: &[i64]) -> Vec<u8> {
    let mut b: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    b.resize(ROOM * 8, 0);
    b
}

#[test]
fn an_input_record_and_the_rounds_after_it_pass_the_record_check() {
    let b = plans(config(ROOM as i64)).expect("a plan");
    let input = record(
        &b,
        INPUT_PLAN,
        &entry(1, true, None),
        staged(&PROMPT),
        &PROMPT,
    )
    .expect("the input record");
    // One token row in every plan, three input steps, no step before, request slot 2.
    assert_eq!(input.params, [1, 3, 0, 2]);
    assert!(
        !input.leaves.is_empty() && input.carried.is_empty(),
        "{input:?}"
    );
    // The first round, and one after a round. Another request's record ran in between.
    for (first, back, before) in [(4, None, 0), (9, Some(4), 1)] {
        let round = record(
            &b,
            ROUND_PLAN,
            &entry(first, false, back),
            Vec::new(),
            &PROMPT,
        )
        .expect("a round");
        assert_eq!(
            (round.params.as_slice(), round.block),
            ([1, 3, before, 2].as_slice(), 0)
        );
        assert!(!round.leaves.is_empty(), "a round reads the prompt");
        assert_eq!(round.carried, round.leaves);
    }
}

/// The controls: a prompt token that is not the request's or that the request says nothing of, a
/// block of another length, the input record's keys on the round's plan, and a round that stages
/// something.
#[test]
fn a_block_that_is_not_the_records_is_refused() {
    let b = plans(config(ROOM as i64)).expect("a plan");
    let input =
        |block, words: &[i64]| record(&b, INPUT_PLAN, &entry(1, true, None), block, words).err();
    let wrong = input(staged(&[4, 9, 3]), &PROMPT);
    assert!(
        matches!(wrong, Some(InvocationFault::Leaves(LeafCause::Wrong, _))),
        "{wrong:?}"
    );
    // The request says nothing of its third token.
    let unknown = input(staged(&PROMPT), &PROMPT[..2]);
    assert!(
        matches!(
            unknown,
            Some(InvocationFault::Leaves(LeafCause::NoExpected, _))
        ),
        "{unknown:?}"
    );
    assert_eq!(input(vec![0; 8], &PROMPT), Some(InvocationFault::Parts));
    // A record that takes an input in gives no output, so it is none of the round's plan.
    let input_as_round = record(&b, ROUND_PLAN, &entry(1, true, None), Vec::new(), &PROMPT).err();
    assert_eq!(input_as_round, Some(InvocationFault::Keys));
    let round = record(
        &b,
        ROUND_PLAN,
        &entry(4, false, None),
        staged(&PROMPT),
        &PROMPT,
    )
    .err();
    assert_eq!(round, Some(InvocationFault::Parts));
}
