//! What a ledger that has given out all its numbers says to a request with an auxiliary input.
use super::AuxiliaryInputLedger;
use crate::numbers::ValueNumbers;
use coral_graph_ir::ids::NodeIx;
use coral_plan_ir::plugin::links::{AuxInputKindData, Links, PlaceholderTokensData};
use coral_runtime_plugin::plugin::aux_inputs::AuxiliaryInputRefusal;
use coral_runtime_plugin::plugin::tensor::{NamedTensor, TensorData};
use coral_runtime_plugin::plugin::{Request, SubmitError};
use coral_spec::model::value::{CodecIx, RuleIx, TensorCodec};
use std::sync::Arc;

/// The rule takes pictures of 16 bytes. The tokens 100 and 101 stand for one.
fn links() -> Links {
    let codec = TensorCodec::Table(CodecIx(4));
    let places = Some(PlaceholderTokensData {
        first: 100,
        rows: 2,
        together: true,
    });
    let picture = AuxInputKindData {
        name: "picture".into(),
        codec,
        shape: vec![2, 2],
        edge: 5,
        stage: 3,
        leaf: NodeIx(7),
        places,
    };
    Links {
        across: 0,
        within: 0,
        kept: vec![],
        input_edge: 0,
        input_node: NodeIx(0),
        input_first: true,
        input_stage: 0,
        first_stage: 1,
        stage: 1,
        fed: true,
        feed: None,
        output: NodeIx(1),
        leaves: vec![],
        load_edge: 1,
        load_stage: 2,
        aux_input_kinds: vec![picture],
    }
}

/// A prompt with one picture for each number in `pictures`; all bytes of a picture are that number.
fn asked(pictures: &[u8]) -> Request {
    let mut words = vec![1];
    let mut inputs = vec![];
    for x in pictures {
        words.extend([100, 101, 2]);
        let data = TensorData {
            codec: TensorCodec::Table(CodecIx(4)),
            shape: vec![2, 2],
            bytes: vec![*x; 16],
        };
        inputs.push(NamedTensor {
            name: "picture".into(),
            data,
        });
    }
    inputs.insert(
        0,
        NamedTensor {
            name: "prompt".into(),
            data: TensorData::of_u32s(&words),
        },
    );
    Request {
        inputs,
        params: vec![],
        rule: RuleIx(0),
    }
}

/// **When every number is given out, a request with a new value is refused with a reason of its
/// own, and not as `Busy`**, since waiting does not help it. A request whose values the ledger
/// still knows is served, and so is one of tokens alone.
#[test]
fn a_new_value_without_a_number_is_refused_by_its_name() {
    let ledger = AuxiliaryInputLedger::new(links(), Arc::new(ValueNumbers::new(2, 8)));
    let numbers = |pictures: &[u8]| -> Result<Vec<(usize, u32)>, SubmitError> {
        ledger.of(&asked(pictures)).map(|vs| {
            vs.iter()
                .map(|v| (v.token_index, v.value.number()))
                .collect()
        })
    };
    assert!(matches!(numbers(&[7, 8]).as_deref(), Ok([(1, 0), (4, 1)])));
    for _ in 0..2 {
        // The second picture is new: it is input 2 of the request.
        assert!(matches!(
            numbers(&[7, 9]),
            Err(SubmitError::AuxiliaryInputRefused {
                why: AuxiliaryInputRefusal::NoNumber,
                at: 2
            })
        ));
    }
    assert!(matches!(numbers(&[8, 7]).as_deref(), Ok([(1, 1), (4, 0)])));
    assert!(matches!(numbers(&[]).as_deref(), Ok([])));
}
