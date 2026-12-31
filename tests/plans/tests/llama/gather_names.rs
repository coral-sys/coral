//! Llama 3.1 8B on two MI210s: each rank's gather of the final norm (`head_rows_bf16.copy`, the
//! head rows' code object with one port and no body) reads a value an earlier unit of its plan
//! stored under that node and copy, the rank's own. A gather that names the whole value (sub 0)
//! would read rows that nothing stored.
use crate::plans;

#[test]
fn each_ranks_gather_reads_its_ranks_stored_copy() -> Result<(), String> {
    let p = plans(2)?;
    let name = |t: &coral_plan_ir::data::TargetData| (t.node.base.0, t.node.sub);
    let digest = coral_kernel_mi210::declared::table_digest_of(
        coral_kernel_mi210::binaries::code::HEAD_ROWS_BF16.entry,
    )
    .ok_or("not in the table")?;
    let (mut gathers, mut unsourced) = (0, vec![]);
    for (q, plan) in p.deployment.plans.iter().enumerate() {
        for (i, u) in plan.units.iter().enumerate() {
            let b = &u.binding;
            let c = &p.deployment.contracts[u.contract.0 as usize];
            // The head rows' code object (shared with the embedding, which has two ports): one
            // port, no body.
            let gather = c
                .events
                .first()
                .and_then(|e| e.launches.first())
                .is_some_and(|l| l.digest == digest)
                && b.inputs.len() == 1
                && b.body_nodes.is_empty();
            if !gather {
                continue;
            }
            gathers += 1;
            let stored = plan.units[..i].iter().any(|e| {
                e.binding
                    .outputs
                    .iter()
                    .any(|t| name(t) == name(&b.inputs[0]))
            });
            if !stored {
                unsourced.push(format!("plan {q} unit {i} reads {:?}", name(&b.inputs[0])));
            }
        }
    }
    assert!(gathers > 0, "no gather found");
    assert_eq!(unsourced, Vec::<String>::new());
    Ok(())
}
