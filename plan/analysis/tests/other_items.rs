//! A contract with an operand that takes a value of another item is told from one without.
use coral_plan_analysis::carries::check_no_other_items;
use coral_plan_ir::data::*;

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

/// A contract with two body nodes, the second over `last`.
fn over(last: OperandData) -> ContractData {
    let node = |args| BodyNodeData {
        op: 0,
        args,
        len: number(1),
    };
    ContractData {
        events: vec![],
        items: number(1),
        inputs: vec![],
        body: vec![
            node(vec![OperandData::Input(0)]),
            node(vec![OperandData::Body(0), last]),
        ],
        outputs: vec![],
    }
}

#[test]
fn an_operand_that_takes_a_value_of_another_item_is_found() {
    let (init, body) = (0, 0);
    let carry = OperandData::Carry {
        init,
        body,
        cont: number(-1),
    };
    let extended = OperandData::Extended {
        init,
        body,
        count: number(2),
        own: OwnItemsData::up_to_reader(),
    };
    assert!(check_no_other_items(&over(OperandData::Input(0))));
    assert!(check_no_other_items(&over(OperandData::Body(0))));
    assert!(!check_no_other_items(&over(carry)));
    assert!(!check_no_other_items(&over(extended)));
}
