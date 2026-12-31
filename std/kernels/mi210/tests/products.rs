//! The matrix products' catalog entries, on the library's builds and on the small-batch kernel,
//! which share an entry: each held whole by its pin, in every class and on every rank. What a
//! launch passes is held from outside too: the library's in `recorded_products.rs`, the small-batch
//! kernel's here, by vLLM's own rule for its twelve words, since no launch of it was recorded.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "test helpers fail the test loudly"
)]
mod common;

use common::pinned::{answers, hold_all};
use common::pins::PRODUCTS;
use common::recorded::{bytes_of, names, unlike, Given, Said};
use coral_kernel_mi210::binaries::code::WVSPLITK_BF16_MF_Y2_U1_N4;
use coral_kernel_mi210::declared::table_digest_of;
use coral_kernel_mi210::picks::WV_BY_ROWS;
use coral_plan_schema::binary::Binary;
use coral_plan_schema::data::{ArgWire, EventWire, LaunchWire};
use coral_plan_schema::kernel::BuiltWire;

#[test]
fn every_product_is_the_pinned_one_and_a_changed_one_is_not() {
    hold_all(&PRODUCTS);
}

/// What vLLM passes to the small-batch kernel for a product.
struct Small {
    /// The product's entry.
    id: &'static str,
    /// The inputs of a row, and the outputs of a row over every weight.
    k: i64,
    outputs: i64,
    /// The outputs of the last weight, where there are several.
    last: i64,
    /// The rows it is served at, and the waves a group there: the fewest that take no more passes
    /// over the outputs than 16 do, tried from 4 up. Worked out by hand from `mindiv` in vLLM's
    /// `skinny_gemms.cu`; the builds for 1 and 2 rows compute 2 outputs a pass, the one for 4 rows
    /// 4, and the one for 4 rows with the matrix instructions, which the four products of a layer
    /// on two GPUs take, 2.
    waves: &'static [(u64, i64)],
}

#[rustfmt::skip]
const SMALL: [Small; 12] = [
    Small { id: "lt_l31_tp1_qkv", k: 4096, outputs: 6144, last: 1024, waves: &[(1, 15), (2, 15), (4, 15)] },
    Small { id: "lt_l31_tp1_o", k: 4096, outputs: 4096, last: 0, waves: &[(1, 10), (2, 10), (4, 10)] },
    Small { id: "lt_l31_tp1_gate_up", k: 4096, outputs: 28_672, last: 14_336, waves: &[(1, 16), (2, 16), (4, 14)] },
    Small { id: "lt_l31_tp1_down", k: 14_336, outputs: 4096, last: 0, waves: &[(1, 10), (2, 10)] },
    Small { id: "lt_l31_tp1_head", k: 4096, outputs: 128_256, last: 0, waves: &[(1, 16), (2, 16), (4, 16)] },
    Small { id: "lt_l31_tp1_head_emitting", k: 4096, outputs: 128_256, last: 0, waves: &[] },
    Small { id: "lt_l31_tp2_qkv", k: 4096, outputs: 3072, last: 512, waves: &[(1, 15), (2, 15), (4, 15)] },
    Small { id: "lt_l31_tp2_o", k: 2048, outputs: 4096, last: 0, waves: &[(1, 10), (2, 10), (4, 10)] },
    Small { id: "lt_l31_tp2_gate_up", k: 4096, outputs: 14_336, last: 7168, waves: &[(1, 14), (2, 14), (4, 14)] },
    Small { id: "lt_l31_tp2_down", k: 7168, outputs: 4096, last: 0, waves: &[(1, 10), (2, 10), (4, 10)] },
    Small { id: "lt_l31_tp2_head", k: 4096, outputs: 64_128, last: 0, waves: &[(1, 16), (2, 16), (4, 16)] },
    Small { id: "lt_l31_tp2_head_emitting", k: 4096, outputs: 64_128, last: 0, waves: &[] },
];

/// What vLLM passes in one slot.
#[derive(Debug)]
enum Passed {
    Number(i64),
    /// A pointer to the start of a buffer of so many bytes, which the launch writes or does not.
    Start {
        bytes: i64,
        written: bool,
    },
    Null,
}

/// The slots of a launch of `build` that do not hold what vLLM passes for product `of` at `rows`
/// rows.
fn wrong(
    of: &Small,
    (rows, waves): (i64, i64),
    build: &Binary,
    built: &BuiltWire,
    event: &EventWire,
) -> Vec<String> {
    let [launch] = &event.launches[..] else {
        panic!("{}: one launch", of.id)
    };
    let passed = |name: &str| match name {
        "K" | "Kbp" | "Kap" => Passed::Number(of.k),
        "M" => Passed::Number(of.outputs),
        "Bx" | "By" => Passed::Number(1),
        "B" => Passed::Start {
            bytes: of.k * of.outputs * 2,
            written: false,
        },
        "A" => Passed::Start {
            bytes: rows * of.k * 2,
            written: false,
        },
        "BIAS" => Passed::Null,
        "C" => Passed::Start {
            bytes: rows * of.outputs * 2,
            written: true,
        },
        "_WvPrGrp" => Passed::Number(waves),
        "CuCount" => Passed::Number(104),
        other => panic!("vLLM's kernel has no parameter {other}"),
    };
    let words: Vec<Passed> = build.params.iter().map(|p| passed(p.name)).collect();
    assert_eq!(words.len(), 12, "{}", of.id);
    let writes = |buffer| {
        event
            .writes
            .iter()
            .flat_map(|v| &v.cells)
            .any(|c| c.buffer.0 == buffer)
    };
    let same = |_: &str, said: Said, word: &Passed| match (said, word) {
        (Said::Number { value, width: 4 }, Passed::Number(n)) => value == *n,
        (
            Said::Buffer {
                buffer,
                from: 0,
                bytes,
            },
            Passed::Start {
                bytes: want,
                written,
            },
        ) => bytes as i64 == *want && writes(buffer) == *written,
        (Said::Null, Passed::Null) => true,
        _ => false,
    };
    let want = Given {
        grid: vec![104, 1, 1],
        block: vec![64, 16, 1],
        words,
    };
    unlike(build, launch, &bytes_of(&built.buffers), &want, same)
}

/// Runs `check` on each launch of the small-batch kernel in the products' answers, with its
/// product, its rows and its waves there.
fn each_small(check: impl Fn(&Small, (i64, i64), &Binary, &BuiltWire)) {
    for (e, of) in PRODUCTS.iter().zip(&SMALL) {
        assert_eq!(e.id, of.id);
        let mut served = vec![];
        for a in answers(e).1 {
            // The gathered rows are one a request; else every row of the class is computed.
            let rows = if e.id.ends_with("_emitting") {
                a.class.requests
            } else {
                a.class.tokens
            };
            let digest = &a.built.contract.events[0].launches[0].digest;
            let build = WV_BY_ROWS
                .iter()
                .chain(&[&WVSPLITK_BF16_MF_Y2_U1_N4])
                .find(|b| table_digest_of(b.entry).is_some_and(|d| d[..] == digest[..]));
            let Some(build) = build else { continue };
            assert!(
                build.entry.ends_with(&format!("_n{rows}")),
                "{} at {rows} rows takes {}",
                e.id,
                build.entry
            );
            let waves = of
                .waves
                .iter()
                .find(|w| w.0 == rows)
                .unwrap_or_else(|| panic!("{} at {rows} rows", e.id))
                .1;
            check(of, (rows as i64, waves), build, &a.built);
            served.push(rows);
        }
        served.sort_unstable();
        served.dedup();
        assert_eq!(
            served,
            of.waves.iter().map(|w| w.0).collect::<Vec<_>>(),
            "{}: the rows it is served at",
            e.id
        );
    }
}

#[test]
fn the_small_batch_kernel_gets_what_vllm_passes() {
    each_small(|of, at, build, built| {
        assert_eq!(
            wrong(of, at, build, built, &built.contract.events[0]),
            Vec::<String>::new(),
            "{} at {at:?}",
            of.id
        );
    });
}

/// Planted: weight and rows exchanged, the last weight's outputs left out, one wave fewer, one
/// group. Each is named by its slot.
#[test]
fn a_changed_small_launch_is_named_by_its_slot() {
    each_small(|of, at, build, built| {
        let slot = |name: &str| {
            build
                .params
                .iter()
                .position(|p| p.name == name)
                .expect("a parameter")
        };
        let less = |l: &mut LaunchWire, name: &str, n: i64| match &mut l.args[slot(name)] {
            ArgWire::Scalar { value, .. } => value.linear.constant -= n,
            other => panic!("{name}: {other:?}"),
        };
        let named = |change: &dyn Fn(&mut LaunchWire)| {
            let mut event = built.contract.events[0].clone();
            change(&mut event.launches[0]);
            names(&wrong(of, at, build, built, &event)).join(" ")
        };
        assert_eq!(
            named(&|l| l.args.swap(slot("B"), slot("A"))),
            "B A",
            "{}",
            of.id
        );
        if of.last != 0 {
            assert_eq!(named(&|l| less(l, "M", of.last)), "M", "{}", of.id);
        }
        assert_eq!(named(&|l| less(l, "_WvPrGrp", 1)), "_WvPrGrp", "{}", of.id);
        assert_eq!(
            named(&|l| l.grid[0].linear.constant = 1),
            "grid",
            "{}",
            of.id
        );
    });
}
