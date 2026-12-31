//! What a session keeps of the auxiliary inputs of its requests, and which value its ledger gives
//! up for a new one.
use super::*;
use crate::numbers::{AuxiliaryInput, ValueNumbers};
use std::sync::Arc;

/// A session whose ledger has room for `room` values.
fn session(room: usize) -> (Lineage, Arc<ValueNumbers>) {
    let numbers = Arc::new(ValueNumbers::new(100, room));
    (
        Lineage::open(
            StepSchema {
                numbers: numbers.clone(),
                ..rounds_schema(true)
            },
            1,
        ),
        numbers,
    )
}

/// The number of the value whose bytes are all `x`, as a client's thread asks for it.
fn asked(of: &ValueNumbers, x: u8) -> AuxiliaryInput {
    let data = TensorData {
        codec: TensorCodec::Int(WordKindData::U8),
        shape: vec![40],
        bytes: vec![x; 40],
    };
    AuxiliaryInput {
        kind: 0,
        token_index: 0,
        value: of.number(&data).expect("a number"),
    }
}

/// **A request that is refused, or whose client gives up before the session lets it in, holds no
/// value back**: its value makes room for a new one before that of a later request that the session
/// served. A request that the session let in holds its value until it is over.
#[test]
fn a_request_that_never_came_in_holds_no_value_back() {
    let (mut s, of) = session(2);
    // Numbered, and dropped with its request: each refusal ends so.
    drop(asked(&of, 1));
    let served = asked(&of, 2);
    s.keep_aux_inputs(ReqId(0), vec![served], vec![]);
    s.release_aux_inputs(ReqId(0));
    let live = asked(&of, 3);
    assert_eq!(live.value.number(), 2);
    assert_eq!(
        asked(&of, 2).value.number(),
        1,
        "the one that was served is known still"
    );
    // `3` is the older one here, but its request is not over, so `2` makes room for the next.
    s.keep_aux_inputs(ReqId(1), vec![live], vec![]);
    assert_eq!([4, 3].map(|x| asked(&of, x).value.number()), [3, 2]);
    s.release_aux_inputs(ReqId(1));
    assert!(s.requests_with_aux_inputs().is_empty());
}

/// **A request's auxiliary inputs are kept under its client's number for all its runs**:
/// registering a later run moves and copies nothing, and they are let go once, when the client is
/// over.
#[test]
fn what_a_request_brought_stays_its_clients_when_it_runs_again() {
    let (mut s, of) = session(2);
    let prompt = vec![7, 0, 0, 0];
    let root = s
        .register(
            ReqId(0),
            prompt.clone(),
            Ghost::assume_new(),
            Ghost::assume_new(),
            Ghost::assume_new(),
        )
        .ok()
        .expect("a root");
    let value = asked(&of, 1);
    let number = value.value.number();
    s.keep_aux_inputs(ReqId(0), vec![value], prompt.clone());
    assert!(s
        .register_resumed_run(ReqId(5), &root, vec![8, 0, 0, 0])
        .is_some());
    let numbers = |s: &Lineage, q| {
        s.aux_inputs_of(ReqId(q))
            .map(|v| v.iter().map(|x| x.value.number()).collect::<Vec<_>>())
    };
    assert_eq!(numbers(&s, 0), Some(vec![number]));
    assert_eq!(s.aux_input_prompt_token_ids(ReqId(0)), Some(&prompt));
    // Asking by the later run's own number finds nothing: the client's number is the one to ask by.
    assert!(numbers(&s, 5).is_none() && s.aux_input_prompt_token_ids(ReqId(5)).is_none());
    s.release_aux_inputs(ReqId(0));
    assert!(s.requests_with_aux_inputs().is_empty());
}
