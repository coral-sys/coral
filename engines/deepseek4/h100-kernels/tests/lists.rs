//! At which steps each entry of the lists stands.
#![allow(clippy::expect_used, reason = "a test: it fails loudly")]
use coral_deepseek4_h100_kernels::joins;
use coral_plan_schema::declared::OpModeWire;
use coral_plan_schema::kernel::{KernelEntryWire, PartPatternWire, BatchBucketWire};

/// The rows that a card owns, by the contract's own numbers; four cards have the step's.
const OWN: [i64; 4] = [128, 256, 512, 1024];
const CARDS: i64 = 4;

/// The catalog has each for a step by rows of its own size alone.
#[test]
fn the_catalog_has_each_for_the_size_that_its_text_is_for() {
    let sizes = [512, 1_024, 2_048, 4_096].map(|steps| BatchBucketWire {
        requests: 32,
        tokens: steps,
    });
    let all = joins::by_contract(&sizes);
    for name in ["sum_to_owner_join", "gather_rows_join"] {
        let (_, entries) = all.iter().find(|(n, _)| *n == name).expect("a line");
        let entries = entries.as_ref().expect("entries");
        let covers: Vec<_> = entries
            .iter()
            .map(|e| (e.covers.buckets.clone(), e.covers.parts.clone()))
            .collect();
        let want = OWN.map(|own| {
            let steps = (CARDS * own) as u64;
            (
                vec![BatchBucketWire {
                    requests: 32,
                    tokens: steps,
                }],
                vec![PartPatternWire::ByRows { count: 4 }],
            )
        });
        let kinds: Vec<_> = covers.chunks(OWN.len()).collect();
        assert_eq!(
            kinds,
            vec![&want[..]; if name == "sum_to_owner_join" { 1 } else { 2 }],
            "{name}"
        );
        let made = |e: &KernelEntryWire| (e.covers.ops[0].op.clone(), e.covers.ops[0].mode);
        let ops: Vec<_> = entries.iter().step_by(OWN.len()).map(made).collect();
        let of = |op: &str, mode| (op.to_string(), mode);
        let named = match name {
            "sum_to_owner_join" => vec![of("coral/add", OpModeWire::Compute)],
            _ => vec![
                of("coral/rms-norm", OpModeWire::Gather),
                of("coral/hyper-in", OpModeWire::Gather),
            ],
        };
        assert_eq!(ops, named, "{name}");
    }
}
