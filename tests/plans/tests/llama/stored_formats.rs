//! **An operator's format word names the format that its output is stored in**, in every contract
//! of the served plans. The operator's relation takes the size of a unit from its word, the kernel
//! stores by the output port's codec, and the plan verifier does not compare the two. A word of a
//! finer format than the port's would claim more than any kernel gives, a coarser one would allow a
//! worse kernel.
//!
//! A contract with a wrong word gets no line: the judge of the tests reads the port's bytes in the
//! word's format, so it finds another number of results than the operator has. Where both formats
//! have the same width it finds the right number of them and reads wrong values.
use crate::plans;
use coral_oracle::judge::stored::Elem;
use coral_oracle::oracle::Op;
use coral_plan_ir::data::{DeploymentData, OperandData};

/// An operator's id, the format that its word names, and the one that its output is stored in.
type Formats = (String, Elem, Elem);

/// Each output that is stored in another format than its operator's word names, and how many
/// outputs were compared.
fn differ(d: &DeploymentData) -> Result<(Vec<Formats>, usize), String> {
    let (mut found, mut compared) = (Vec::new(), 0);
    for c in &d.contracts {
        for o in &c.outputs {
            let OperandData::Body(j) = o.source else {
                continue;
            };
            let node = c.body.get(j as usize).ok_or("an output of no node")?;
            let spec = d
                .policy
                .ops
                .get(node.op as usize)
                .ok_or("a node of no operator")?;
            // An operator without a format word moves data: it stores what it read.
            let Some(says) = Op::from_attributes(&spec.id, &spec.attributes)?.1 else {
                continue;
            };
            let codec = d
                .policy
                .codecs
                .get(o.view.codec as usize)
                .ok_or("a view of no codec")?;
            let stored = Elem::of_codec(&codec.id, &codec.attributes)?;
            compared += 1;
            if says != stored {
                found.push((spec.id.clone(), says, stored));
            }
        }
    }
    Ok((found, compared))
}

/// Control: with the format word of every operator, its last one, changed to the other format,
/// every output compared before is named.
#[test]
fn an_operators_word_names_the_format_that_its_output_is_stored_in() -> Result<(), String> {
    for gpus in [1, 2] {
        let mut d = plans(gpus)?.deployment.clone();
        let (found, compared) = differ(&d)?;
        assert_eq!(found, [], "{gpus} GPUs");
        assert!(compared > 0, "{gpus} GPUs: no output compared");
        for row in &mut d.policy.ops {
            // Rows of the model's graph that no kernel computes, as its inputs, have no meaning in
            // the tester.
            if let Ok((_, Some(_))) = Op::from_attributes(&row.id, &row.attributes) {
                let word = row.attributes.last_mut().ok_or("no words")?;
                *word = 1 - *word;
            }
        }
        let (found, again) = differ(&d)?;
        assert_eq!((found.len(), again), (compared, compared), "{gpus} GPUs");
    }
    Ok(())
}
