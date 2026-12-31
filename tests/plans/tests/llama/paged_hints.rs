//! Every read of the real Llama 3.1 8B plans whose cells lie where a table's word says (a kept
//! value's rows through the page table, or the row a gather picks) has a hint in its plan: two
//! pieces for kept rows, one for a gather.
use crate::plans;
use coral_test_plans::llama::catalog;
use coral_plan_schema::planned::Placement;
use coral_plan_ir::data::{AssertData, DeploymentData, ProofHint, ViewData};
use coral_test_plans::llama::{plans_of_text, EIGHT_B};
use coral_test_plans::read::ReadPlans;

/// A deployment's reads through a table: how many have a hint of two pieces (at a unit's port or at
/// the plan's exit) or of one (a gather), and how many have none.
#[derive(Default, Debug, PartialEq, Eq)]
struct Count {
    kept_reads: usize,
    kept_exits: usize,
    gathers: usize,
    without: usize,
}

fn count_of(d: &DeploymentData) -> Count {
    let by_word = |v: &ViewData| v.cells.iter().any(|c| !c.offset.words.is_empty());
    let mut n = Count::default();
    for p in &d.plans {
        let mut reads: Vec<(Option<u64>, usize, &ViewData)> = vec![];
        for (u, unit) in p.units.iter().enumerate() {
            let k = &d.contracts[unit.contract.0 as usize];
            reads.extend(
                k.inputs
                    .iter()
                    .enumerate()
                    .map(|(i, x)| (Some(u as u64), i, &x.view)),
            );
        }
        reads.extend(p.exit.iter().enumerate().filter_map(|(i, a)| match a {
            AssertData::Stores { view, .. } => Some((None, i, view)),
            _ => None,
        }));
        for (at, port, _) in reads.into_iter().filter(|r| by_word(r.2)) {
            let row = p.hints.iter().find_map(
                |ProofHint::Pieces {
                     unit,
                     port: x,
                     pieces,
                     ..
                 }| {
                    (unit.map(|u| u.0) == at && *x == port as u64).then_some(pieces.len())
                },
            );
            match (row, at) {
                (Some(2), Some(_)) => n.kept_reads += 1,
                (Some(2), None) => n.kept_exits += 1,
                (Some(1), _) => n.gathers += 1,
                _ => n.without += 1,
            }
        }
    }
    n
}

fn count(gpus: u64) -> Result<Count, String> {
    Ok(count_of(&plans(gpus)?.deployment))
}

fn two_layer_zero_pages(gpus: u64) -> Result<ReadPlans, String> {
    let text = EIGHT_B.replace("\"num_hidden_layers\":32", "\"num_hidden_layers\":2");
    assert_ne!(text, EIGHT_B, "num_hidden_layers");
    let at = Placement {
        device_kind: "hip:gfx90a:64".into(),
        backend: "hip:gfx90a".into(),
        devices: (1..=gpus).collect(),
        rows_per_page: 16,
        pages: vec![0],
        slots: 32,
        recurrent_states: None,
        copy_digest: vec![0; 32],
        host_copy_digest: vec![1; 32],
        host_read_digest: vec![2; 32],
        host_slice_digest: vec![6; 32],
    };
    plans_of_text(&text, &catalog(), &at).map(ReadPlans::from)
}

#[test]
fn every_read_through_a_table_has_a_hint_on_one_gpu() -> Result<(), String> {
    // 31 serving plans of 32 layers, keys and values; 23 of them gather the rows whose tokens are
    // picked.
    assert_eq!(
        count(1)?,
        Count {
            kept_reads: 1984,
            kept_exits: 1984,
            gathers: 23,
            without: 0
        }
    );
    Ok(())
}

#[test]
fn every_read_through_a_table_has_a_hint_on_two_gpus() -> Result<(), String> {
    // 33 serving plans of 32 layers on two ranks; 25 of them gather, each rank its own copy.
    assert_eq!(
        count(2)?,
        Count {
            kept_reads: 4224,
            kept_exits: 4224,
            gathers: 50,
            without: 0
        }
    );
    Ok(())
}

/// With a pool of 0 pages, no kept-rows read or exit fits in the pool, so none gets a paged hint
/// row.
#[test]
fn zero_page_pool_has_no_kept_hints_on_one_gpu() -> Result<(), String> {
    // 31 serving plans * 2 layers * 2 (K, V) * 2 (read, exit) = 248 unhinted on 1 GPU.
    assert_eq!(
        count_of(&two_layer_zero_pages(1)?.deployment),
        Count {
            kept_reads: 0,
            kept_exits: 0,
            gathers: 23,
            without: 248
        },
    );
    Ok(())
}

#[test]
fn zero_page_pool_has_no_kept_hints_on_two_gpus() -> Result<(), String> {
    // 33 serving plans * 2 ranks * 2 layers * 2 (K, V) * 2 (read, exit) = 528 unhinted on 2 GPUs.
    assert_eq!(
        count_of(&two_layer_zero_pages(2)?.deployment),
        Count {
            kept_reads: 0,
            kept_exits: 0,
            gathers: 50,
            without: 528
        },
    );
    Ok(())
}
