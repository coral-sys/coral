//! **Which kernels read their own scratch before a launch is stated to write it**, and why each
//! contract says that no result hangs on it. Every declaration of every contract, at every row and
//! size that `src/sizes.rs` asks, is held to the rule that a start asks (`reads_named`), and so is
//! each half of a contract whose first launches run once a step. The list is exact: a name that a
//! contract adds or takes away is seen here.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "a test: a broken setup must stop it"
)]
use coral_plan_devices::declared::check_reads_named;
use coral_plan_kernel_declarations::kernel_of;
use coral_plan_schema::declared::OwnReadWhyWire::{ChangesNothing, WrittenInside};
use coral_plan_schema::declared::{DeclaredWire, OwnReadWhyWire, ONCE};
use coral_plan_schema::normal::normal;
use coral_test_contract_answers::{contracts, each, name_of, sizes_of, ContractText};
use std::collections::BTreeSet;

/// A contract, its buffer and the reason that its text gives.
type Named = (String, &'static str, OwnReadWhyWire);

/// The contracts that name a read, whose kernel's source shows the reason: each text has the lines.
const SHOWN_BY_SOURCE: &[(&str, &str, OwnReadWhyWire)] = &[
    ("H100/conv_drafts_step", "conv_state_index", ChangesNothing),
    ("H100/conv_drafts_step", "front", ChangesNothing),
    ("H100/conv_drafts_step", "window", ChangesNothing),
    ("H100/embed", "err", ChangesNothing),
    ("H100/embed_alike", "err", ChangesNothing),
    ("H100/gated_delta_drafts_and_runs", "asked", WrittenInside),
    ("H100/gated_delta_drafts_and_runs", "k", ChangesNothing),
    ("H100/gated_delta_drafts_and_runs", "keep", ChangesNothing),
    (
        "H100/gated_delta_drafts_and_runs",
        "load_maps",
        WrittenInside,
    ),
    ("H100/gated_delta_drafts_and_runs", "maps", WrittenInside),
    (
        "H100/gated_delta_drafts_and_runs",
        "move_by",
        ChangesNothing,
    ),
    ("H100/gated_delta_drafts_and_runs", "q", ChangesNothing),
    ("H100/gated_delta_drafts_and_runs", "raw", ChangesNothing),
    ("H100/gated_delta_drafts_and_runs", "v", ChangesNothing),
    ("H100/gated_delta_drafts_and_runs", "wide", ChangesNothing),
    ("H100/gated_delta_drafts_step", "asked", WrittenInside),
    ("H100/gated_delta_drafts_step", "places", WrittenInside),
    ("H100/gated_delta_drafts_step", "wide", ChangesNothing),
    ("H100/gated_delta_prompt", "k", ChangesNothing),
    ("H100/gated_delta_prompt", "keep", ChangesNothing),
    ("H100/gated_delta_prompt", "load_maps", WrittenInside),
    ("H100/gated_delta_prompt", "maps", WrittenInside),
    ("H100/gated_delta_prompt", "move_by", ChangesNothing),
    ("H100/gated_delta_prompt", "q", ChangesNothing),
    ("H100/gated_delta_prompt", "v", ChangesNothing),
    ("H100/head_rows", "err", ChangesNothing),
    ("H100/kept_row_norm", "err", ChangesNothing),
    ("H100/norm_by_width", "err", ChangesNothing),
    ("H100/rope", "err", ChangesNothing),
    ("MI210/draft_start_rows", "err", ChangesNothing),
    ("MI210/embed", "err", ChangesNothing),
    ("MI210/embed_none_auxiliary", "err", ChangesNothing),
    ("MI210/head_rows", "err", ChangesNothing),
    (
        "MI210/norm_add_norm_add_norm_generated",
        "exact",
        WrittenInside,
    ),
    ("MI210/rope", "err", ChangesNothing),
];

/// The work areas of the vendors' libraries, whose source we do not have. No sentence of a vendor
/// says that what stood there before changes no result: it is believed.
const OF_A_LIBRARY: &[(&str, &str, OwnReadWhyWire)] = &[
    ("H100/draft_head_start", "workspace", ChangesNothing),
    ("H100/latent_rows_long", "keys_space", ChangesNothing),
    ("H100/latent_rows_long", "values_space", ChangesNothing),
    ("H100/matmul1", "workspace", ChangesNothing),
    ("H100/matmul1_f32", "workspace", ChangesNothing),
    ("H100/matmul2", "workspace", ChangesNothing),
    ("H100/matmul2_f32", "workspace", ChangesNothing),
    ("H100/matmul3", "workspace", ChangesNothing),
    ("H100/matmul5_f32", "workspace", ChangesNothing),
    ("H100/mtp_in_fc", "workspace", ChangesNothing),
    ("MI210/matmul1", "workspace", ChangesNothing),
    ("MI210/matmul1_by_input", "workspace", ChangesNothing),
    ("MI210/matmul2", "workspace", ChangesNothing),
    ("MI210/matmul2_by_input", "workspace", ChangesNothing),
    ("MI210/matmul3_by_input", "workspace", ChangesNothing),
];

/// What the card declares of the two halves of `text`, whose first launches run once a step.
fn halves(text: &ContractText, row: u64, args: &[i64]) -> Vec<DeclaredWire> {
    let declared = match text.0 {
        "H100" => coral_kernel_h100::declared::declared,
        "MI210" => coral_kernel_mi210::declared::declared,
        _ => return vec![],
    };
    let names = [text.1.to_owned(), format!("{}{ONCE}", text.1)];
    let half = |name: &String| declared(name, row, args);
    names.iter().filter_map(half).collect()
}

/// What a start says of the reads of `x`: why it refuses them, with the buffer's name, or that it
/// does not. None: no start takes the declaration at all, for a count of it has no legal range
/// (`kernel_of`).
fn refused(x: &DeclaredWire) -> Option<Result<(), String>> {
    let mut x = x.clone();
    x.contract = normal(x.contract).expect("facts in an order");
    let names: Vec<_> = x.buffers.iter().map(|b| b.name).collect();
    if x.params.iter().any(|p| p.range.is_none()) {
        return None;
    }
    let told = check_reads_named(&kernel_of(x).expect("a kernel"));
    Some(told.map_err(|old| {
        let name = names.get(usize::try_from(old.buffer).expect("a buffer"));
        format!("launch {}, {name:?}: {}", old.event, old.cause)
    }))
}

#[test]
fn every_declaration_tells_its_reads_and_the_list_names_who_names_one() {
    let asked = each(contracts::ALL, |text| {
        let (mut named, mut wrong, mut of) = (BTreeSet::new(), BTreeSet::new(), [0; 4]);
        for (row, args) in sizes_of(text).0 {
            let Some(x) = (text.2)(row, &args) else {
                continue;
            };
            for o in &x.own_reads {
                let b = usize::try_from(o.view.cells[0].buffer.0).expect("a buffer");
                named.insert((name_of(text), x.buffers[b].name, o.why));
            }
            let cut = if x.once_launches > 0 {
                halves(text, row, &args)
            } else {
                vec![]
            };
            of[1] += cut.len();
            for x in cut.iter().chain([&x]) {
                of[0] += 1;
                match refused(x) {
                    None => of[3] += 1,
                    Some(Ok(())) => of[2] += 1,
                    Some(Err(why)) => {
                        wrong.insert(format!("{} row {row}: {why}", name_of(text)));
                    }
                }
            }
        }
        (named, wrong, of)
    });
    let [all, halves, good, none] =
        [0, 1, 2, 3].map(|n| asked.iter().map(|a| a.2[n]).sum::<usize>());
    let silent = asked.iter().filter(|a| a.2[0] == a.2[3]).count();
    println!(
        "{} contracts, {silent} of which no start takes a declaration; declarations {all}, {halves} of them halves; told {good}, taken by no start {none}",
        asked.len()
    );
    for (text, a) in contracts::ALL
        .iter()
        .zip(&asked)
        .filter(|(_, a)| a.2[3] > 0)
    {
        println!("NONE {} {} of {}", name_of(text), a.2[3], a.2[0]);
    }
    let wrong: Vec<&String> = asked.iter().flat_map(|a| &a.1).collect();
    for w in &wrong {
        println!("RED {w}");
    }
    let named: BTreeSet<Named> = asked.iter().flat_map(|a| a.0.iter().cloned()).collect();
    let listed: BTreeSet<Named> = [SHOWN_BY_SOURCE, OF_A_LIBRARY]
        .into_iter()
        .flatten()
        .map(|(k, b, w)| ((*k).to_owned(), *b, *w))
        .collect();
    for n in named.symmetric_difference(&listed) {
        println!("LIST {n:?}");
    }
    assert!(silent == 0 && halves > 0, "a contract was not asked");
    assert!(
        wrong.is_empty() && good + none == all,
        "{} declarations refused",
        all - good - none
    );
    assert_eq!(named, listed);
}
