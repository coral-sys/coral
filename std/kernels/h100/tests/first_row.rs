//! **The attention with a first row for each request** (`contracts/paged/first_row.rs`): Qwen3.6's
//! `fa3_split`, which `tests/flash_split.rs` holds against vLLM's launches. Each row here gives its
//! launches the same numbers in the same order, but for one: the schedule and the attention get the
//! table of first rows where the others get none. And its rows of keys and values are the others'
//! from that row on.
//!
//! Not held: that the kernel leaves the rows before it out. An H100 showed that, bit for bit
//! against a request that is cut there.
#![allow(clippy::expect_used, reason = "a test fails loudly")]
use coral_kernel_h100::binaries::code;
use coral_kernel_h100::contracts::paged::first_row::fa3_split_from;
use coral_kernel_h100::contracts::paged::flash_split::fa3_split;
use coral_kernel_h100::pools::{most_pages, HEADS_16_2};
use coral_plan_schema::data::*;
use coral_plan_schema::ids::BufferIxWire;
use coral_plan_schema::ids::ParamIxWire;
use std::collections::BTreeSet;

type Built = (ContractWire, Vec<&'static str>);

/// The rows and the requests of each row of `fa3_split_from`.
const SIZES: [(usize, usize); 19] = [
    (1, 1),
    (2, 2),
    (3, 3),
    (4, 4),
    (7, 7),
    (8, 8),
    (16, 16),
    (24, 24),
    (32, 32),
    (64, 32),
    (96, 32),
    (512, 32),
    (4, 1),
    (8, 2),
    (16, 4),
    (32, 8),
    (64, 16),
    (96, 24),
    (128, 32),
];
/// The rows of `fa3_split` before Qwen3.6's: Llama's.
const LLAMAS: usize = 3;

macro_rules! built {
    ($contract:ident, $nth:expr, $rows:expr, $requests:expr) => {{
        let [rows, requests, pages, slots] = [0, 1, 2, 3].map(ParamIxWire);
        let variant = $contract::variant(
            $nth,
            rows,
            $rows,
            requests,
            $requests,
            pages,
            most_pages(&HEADS_16_2),
            slots,
        )?;
        (
            variant.contract()?,
            variant
                .buffers()?
                .into_iter()
                .map(|b| b.1)
                .collect::<Vec<_>>(),
        )
    }};
}

/// `part` in words, with its buffers by their names.
fn said<T: std::fmt::Debug>(part: &T, names: &[&str]) -> String {
    let all = names.iter().enumerate();
    all.fold(format!("{part:?}"), |text, (n, name)| {
        text.replace(&format!("{:?}", BufferIxWire(n as u64)), name)
    })
}

/// Every number that one of them gives a launch and the other does not, by the build and the
/// parameter's name.
fn other_numbers((a, x): &Built, (b, y): &Built) -> BTreeSet<(String, String, String)> {
    assert_eq!(a.events.len(), b.events.len());
    let mut out = BTreeSet::new();
    for (p, q) in a.events.iter().zip(&b.events) {
        assert_eq!((p.launches.len(), q.launches.len()), (1, 1));
        let (p, q) = (&p.launches[0], &q.launches[0]);
        assert_eq!(p.args.len(), q.args.len());
        let mut fits = code::ALL.iter().filter(|c| c.params.len() == p.args.len());
        // The numbers of launches have a build each, and no two of these three builds have as many
        // parameters.
        let build = fits
            .find(|c| c.entry.starts_with("fa3_") && c.entry.contains(kind(p.args.len())))
            .expect("a build");
        for ((param, one), other) in build.params.iter().zip(&p.args).zip(&q.args) {
            if said(one, x) != said(other, y) {
                assert_eq!(
                    said(one, x),
                    format!("{:?}", ArgWire::Null),
                    "{}",
                    param.name
                );
                out.insert((
                    kind(p.args.len()).to_string(),
                    param.name.to_string(),
                    said(other, y),
                ));
            }
        }
    }
    out
}

/// Which of the three builds has `params` parameters.
fn kind(params: usize) -> &'static str {
    ["prepare", "hd256_bf16_paged_split", "combine"]
        .into_iter()
        .find(|kind| {
            code::ALL
                .iter()
                .any(|c| c.entry.contains(kind) && c.params.len() == params)
        })
        .expect("a build with so many parameters")
}

/// The contract with first rows against the one without.
fn differs_by_the_first_row(plain: &Built, from: &Built) {
    let table = said(
        &ArgWire::Ptr {
            buffer: BufferIxWire(
                from.1
                    .iter()
                    .position(|n| *n == "first_row")
                    .expect("the table") as u64,
            ),
            offset: AffineWire {
                linear: LinearWire {
                    constant: 0,
                    terms: vec![],
                    stride_terms: vec![],
                },
                words: vec![],
            },
        },
        &from.1,
    );
    let others = other_numbers(plain, from);
    let names: Vec<_> = others
        .iter()
        .map(|(kind, name, _)| (kind.as_str(), name.as_str()))
        .collect();
    assert_eq!(
        names,
        [
            ("hd256_bf16_paged_split", "params.mainloop.leftpad_k"),
            ("prepare", "leftpad_k_ptr")
        ]
    );
    assert!(others.iter().all(|(.., to)| *to == table), "{others:?}");
    // The operator, its queries and its result.
    assert_eq!(
        (&plain.0.items, &plain.0.body),
        (&from.0.items, &from.0.body)
    );
    assert_eq!(plain.0.inputs.len(), from.0.inputs.len());
    let mut hidden = 0;
    for (a, b) in plain.0.inputs.iter().zip(&from.0.inputs) {
        let guards = |v: &ViewWire, names: &[&str]| {
            v.guards
                .iter()
                .map(|g| said(g, names))
                .collect::<BTreeSet<_>>()
        };
        let (x, y) = (guards(&a.view, &plain.1), guards(&b.view, &from.1));
        assert!(x.is_subset(&y), "{x:?} {y:?}");
        let more: Vec<_> = y.difference(&x).collect();
        assert_eq!(said(&a.view.cells, &plain.1), said(&b.view.cells, &from.1));
        assert!(
            more.iter().all(|g| g.contains("first_row")) && more.len() <= 1,
            "{more:?}"
        );
        hidden += more.len();
    }
    assert_eq!(hidden, 2, "the keys and the values");
}

#[test]
fn only_the_first_row_differs() -> Result<(), &'static str> {
    for (nth, (rows, requests)) in SIZES.into_iter().enumerate() {
        let plain: Built = built!(fa3_split, LLAMAS + nth, rows, requests);
        let from: Built = built!(fa3_split_from, nth, rows, requests);
        differs_by_the_first_row(&plain, &from);
    }
    let [rows, requests, pages, slots] = [0, 1, 2, 3].map(ParamIxWire);
    // Behind these stand the twelve of DeepSeek-V2-Lite's drafter, which no contract without first
    // rows has: `tests/flash_split.rs` holds them against the host code.
    let behind =
        fa3_split_from::variant(SIZES.len() + 12, rows, 8, requests, 8, pages, 1_024, slots).err();
    assert_eq!(
        behind,
        Some("the contract has no such variant"),
        "every row is asked"
    );
    Ok(())
}

/// The control: a contract that gives the attention alone the table, and one that reads every row,
/// are not that.
#[test]
fn a_launch_without_the_table_is_found() -> Result<(), &'static str> {
    let plain: Built = built!(fa3_split, LLAMAS, 1, 1);
    let right: Built = built!(fa3_split_from, 0, 1, 1);
    let told = |change: &dyn Fn(&mut ContractWire)| {
        let mut wrong = right.clone();
        change(&mut wrong.0);
        std::panic::catch_unwind(|| differs_by_the_first_row(&plain, &wrong)).is_err()
    };
    assert!(!told(&|_| {}));
    let at = plain.0.events[0].launches[0]
        .args
        .iter()
        .zip(&right.0.events[0].launches[0].args);
    let at = at
        .enumerate()
        .find(|(_, (a, b))| **a == ArgWire::Null && a != b)
        .expect("the schedule's argument")
        .0;
    assert!(told(&|c| c.events[0].launches[0].args[at] = ArgWire::Null));
    let keys = &plain.0.inputs[1].view.guards;
    assert!(told(&|c| c.inputs[1].view.guards.truncate(keys.len())));
    Ok(())
}
