//! An operand that takes a value of another item names a node that the contract has.
use super::*;

fn number(constant: i64) -> AffineData {
    AffineData {
        linear: LinearData {
            constant,
            terms: vec![],
            stride_terms: vec![],
        },
        words: vec![],
    }
}

/// Why a contract of one node over `of` is refused here.
fn why(of: OperandData) -> Option<WhyNot> {
    refuses(&ContractData {
        events: vec![],
        items: number(1),
        inputs: vec![],
        body: vec![BodyNodeData {
            op: 0,
            args: vec![of],
            len: number(1),
        }],
        outputs: vec![],
    })
}

#[test]
fn an_operand_that_takes_from_a_node_that_is_not_there_is_refused() {
    let carry = |body| OperandData::Carry {
        init: 0,
        body,
        cont: number(-1),
    };
    let extended = |body| OperandData::Extended {
        init: 0,
        body,
        count: number(2),
        own: OwnItemsData::up_to_reader(),
    };
    assert_eq!((why(carry(0)), why(extended(0))), (None, None));
    assert_eq!(
        why(carry(1)),
        Some("an item goes on from the next node of the text, and there is none")
    );
    assert_eq!(why(extended(1)), Some(EXTENDS_BY_NONE));
}
