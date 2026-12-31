//! Tests of the keys of a prompt with auxiliary inputs, by which the prefix cache finds what an
//! earlier prompt left.
use super::super::{Request, StepSchema};
use super::{key_at, keyed_rows};
use coral_runtime_session_tables::lineage::{
    keys::ledger_for_kinds, StepInputForm, RuleStages, StepEdge, AuxValueKind,
};
use coral_runtime_session_tables::numbers::AuxiliaryInput;
use coral_runtime_plugin::plugin::tensor::{NamedTensor, TensorData};
use coral_spec::model::value::{RuleIx, TensorCodec, WordKindData};
use vstd::prelude::Ghost;

const WORDS: TensorCodec = TensorCodec::Int(WordKindData::U32);
/// The token of an auxiliary input's first row, and how many rows it has.
const PLACE: u32 = 100;
const ROWS: u32 = 3;

fn schema() -> StepSchema {
    let values = vec![AuxValueKind {
        id: 1,
        stage: 4,
        first: PLACE,
        tokens: ROWS,
        together: true,
    }];
    let numbers = ledger_for_kinds(&values, 8);
    StepSchema {
        rule: RuleStages {
            stage: 0,
            input_stage: 2,
            first_stage: 3,
            input_first: true,
            fed: true,
            across: 0,
            within: 0,
            feed: None,
        },
        edges: vec![
            StepEdge {
                id: 0,
                chains: true,
                kept: false,
            },
            StepEdge {
                id: 1,
                chains: false,
                kept: true,
            },
        ],
        input: 0,
        chain: 0,
        windows: vec![],
        load_edge: 9,
        load_stage: 1,
        input_form: StepInputForm {
            codec: WORDS,
            shape: vec![],
            width: 4,
        },
        values,
        numbers,
    }
}

fn tensor(token_ids: &[u32]) -> TensorData {
    TensorData {
        codec: WORDS,
        shape: vec![token_ids.len() as u64],
        bytes: token_ids.iter().flat_map(|w| w.to_le_bytes()).collect(),
    }
}

/// The keys of two text tokens, an auxiliary input with these bytes, and two more tokens.
fn keys(g: &StepSchema, value: &[u32]) -> Vec<u32> {
    let prompt: Vec<u32> = [7, 8]
        .into_iter()
        .chain(PLACE..PLACE + ROWS)
        .chain([9, 10])
        .collect();
    let token_ids = tensor(&prompt);
    let bytes = token_ids.bytes.clone();
    let named = |name: &str, data| NamedTensor {
        name: name.into(),
        data,
    };
    let r = Request {
        inputs: vec![named("prompt", token_ids), named("value-0", tensor(value))],
        params: vec![],
        rule: RuleIx(0),
    };
    let number = g.numbers.number(&tensor(value)).expect("a number");
    let aux_inputs = [AuxiliaryInput {
        kind: 0,
        token_index: 2,
        value: number,
    }];
    let keys = keyed_rows(
        g,
        bytes,
        &r,
        &aux_inputs,
        Ghost::assume_new(),
        Ghost::assume_new(),
    );
    let keys = keys.unwrap_or_else(|_| panic!("the prompt is a right one"));
    (0..prompt.len()).map(|i| key_at(&keys, i)).collect()
}

/// **A cached prefix does not match past a different auxiliary input.** Two prompts of the same
/// tokens with different auxiliary inputs have the same keys in the tokens before the input, and
/// different keys at every row of it. The cache compares only keys, so it stops there. If the bytes
/// are the same, whoever sends them, all keys are the same.
#[test]
fn the_same_tokens_with_another_value_have_other_keys() {
    let g = schema();
    let (first, other, again) = (
        keys(&g, &[1, 2, 3]),
        keys(&g, &[1, 2, 4]),
        keys(&g, &[1, 2, 3]),
    );
    assert_eq!(first, again, "one value, two requests");
    let same: Vec<bool> = first.iter().zip(&other).map(|(a, b)| a == b).collect();
    assert_eq!(
        same,
        [true, true, false, false, false, true, true],
        "a stranger's value has the keys of this one: {first:?}"
    );
}
