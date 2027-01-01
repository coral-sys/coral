//! What the check says of a unit whose ports leave a part of the experts' matrices unread. The
//! program multiplies with the whole array, so a value there that is no number would leave the sum
//! unknown, where the contract has one.
use super::by_hand::Hand;
use super::checked_experts::{nodes, said, says};
use super::experts::behind_one_gate;
use crate::calls::Generation;
use crate::emit::experts::tests::{D, F, X};
use coral_plan_schema::data::{OperandWire, PortWire};

/// The numbers of one of a rank's matrices.
const HALF: i64 = (F / super::experts::RANKS * D) as i64;

/// The port that operand `arg` of node `b` is.
fn port(h: &mut Hand, b: usize, arg: usize) -> &mut PortWire {
    let OperandWire::Input(at) = h.contract.body[b].args[arg] else {
        panic!("operand {arg} of node {b} is no port")
    };
    &mut h.contract.inputs[usize::try_from(at).expect("a port")]
}

/// What the check has to say of node `b`.
fn unread(b: usize) -> String {
    format!("Node({b}, \"an array of which no port of the unit reads some part")
}

/// **A matrix that no port reads is refused, at the routed experts' node, which reads its own part
/// as it should.** Once the shared expert reads the first of the routed ones again and nothing
/// reads the last matrix; once it leaves out that matrix's last number alone.
#[test]
fn a_part_of_the_experts_array_that_no_port_reads_is_refused() {
    let h = behind_one_gate(true);
    let (routed, own) = (nodes(&h, "coral/expert-product"), nodes(&h, "coral/matmul"));
    // Of the first rank: the product back of the routed experts, and that of the shared one.
    let (back, shared) = (routed[2], own[2]);
    let first = 2 * (X as i64 - 1) * HALF;
    let changed = |change: &dyn Fn(&mut Hand)| said(&h, Generation::V6e, |h| change(h), |_| {});
    let again = changed(&|h| {
        let at = &mut port(h, shared, 1).view.cells[0].offset.linear.constant;
        assert_eq!(*at, first, "the port of the last matrix");
        *at = 0;
    });
    says(&again, &unread(back));
    let short = changed(&|h| port(h, shared, 1).view.bounds[2].constant -= 1);
    says(&short, &unread(back));
    // Another rank's arrays are its own, and nothing is said of them.
    assert!(!again.contains(&unread(routed[5])), "{again}");
}
