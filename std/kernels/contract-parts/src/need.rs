//! What the catalogs of both devices ask of a plan's need before they give a contract.
use coral_plan_schema::contract_data::NodeIdWire;

/// Refuses an operation that does not read the parts of its own node, two or more, in their order:
/// a join puts together what a split took apart. `inputs` are the values that `node` reads. How
/// many a contract joins its operator's words say, and that the plan has as many GPUs is asked when
/// the contract's launches are placed.
///
/// # Errors
/// Another operation of the same kind, such as a sum of two different values.
pub fn joins_its_parts(node: &NodeIdWire, inputs: &[NodeIdWire]) -> Result<(), &'static str> {
    let parts = (1..=inputs.len() as u64).map(|sub| (node.base, sub));
    if inputs.len() >= 2 && inputs.iter().map(|n| (n.base, n.sub)).eq(parts) {
        Ok(())
    } else {
        Err("the combine does not join the parts of its node")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use coral_plan_schema::ids::NodeIxWire;

    fn of(base: u64, sub: u64) -> NodeIdWire {
        NodeIdWire {
            base: NodeIxWire(base),
            sub,
        }
    }

    /// Two parts and four are joined; one alone, two exchanged, one twice, another node's and the
    /// whole value among them are not.
    #[test]
    fn a_join_reads_the_parts_of_its_node_in_order() {
        let asked = |inputs: &[(u64, u64)]| {
            let inputs: Vec<_> = inputs.iter().map(|(base, sub)| of(*base, *sub)).collect();
            joins_its_parts(&of(7, 0), &inputs).is_ok()
        };
        assert!(asked(&[(7, 1), (7, 2)]) && asked(&[(7, 1), (7, 2), (7, 3), (7, 4)]));
        for wrong in [
            &[][..],
            &[(7, 1)],
            &[(7, 1), (7, 2), (7, 4), (7, 3)],
            &[(7, 1), (7, 2), (7, 2), (7, 4)],
            &[(7, 1), (7, 2), (8, 3), (7, 4)],
            &[(7, 0), (7, 1), (7, 2), (7, 3)],
        ] {
            assert!(!asked(wrong), "{wrong:?}");
        }
    }
}
