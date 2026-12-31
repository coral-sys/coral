//! **The page stride a pool kernel is launched with is the one its contract's views step by**, for
//! K and for V, at every class: the word is taken from the launch, the bytes a page from the views,
//! and neither from the other. The plan verifier checks the views; that the kernel follows them
//! with these words is the contract's own statement, which is trusted (trust assumption
//! `kernel-declarations`). So a word that parts from the views is caught here, before a GPU runs
//! it.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "test helpers fail the test loudly"
)]
mod common;

use coral_plan_schema::data::*;
use common::paged::{over_the_pool, Paged};

const BF16: i64 = 2;
/// The layer's pool buffer, in every pool kernel's own numbering.
const KV: u64 = 2;
/// A launch that reads or writes the pool, by the number of its event, with the slots of a pool
/// pointer and of its page stride, K's and then V's.
#[derive(Clone, Copy)]
struct Slots {
    event: usize,
    of: [(usize, usize); 2],
}
/// Their names in the builds: `kv_write` has one stride for both.
const NAMES: [[&[&str]; 2]; 2] = [
    [
        &["key_cache_ptr", "K_cache", "k"],
        &[
            "stride_k_cache_0",
            "stride_k_cache_bs",
            "block_stride",
            "page_stride",
        ],
    ],
    [
        &["value_cache_ptr", "V_cache", "v"],
        &[
            "stride_v_cache_0",
            "stride_v_cache_bs",
            "block_stride",
            "page_stride",
        ],
    ],
];

/// The views of event `event` (what it reads and writes), and those of the contract's ports and
/// outputs (what it computes).
fn views(k: &ContractWire, event: usize) -> [Vec<&ViewWire>; 2] {
    let events = k.events[event]
        .reads
        .iter()
        .chain(&k.events[event].writes)
        .collect();
    [
        events,
        k.inputs
            .iter()
            .map(|p| &p.view)
            .chain(k.outputs.iter().map(|o| &o.view))
            .collect(),
    ]
}

/// The cells of a view in the pool, those it writes included.
fn in_pool(v: &ViewWire) -> Vec<&CellWire> {
    v.cells
        .iter()
        .chain(&v.write_units)
        .filter(|c| c.buffer.0 == KV)
        .collect()
}

/// The bytes a page of a cell in the pool: the coefficient of its page, a coordinate (the write) or
/// a table's word (a read).
fn page_bytes(c: &CellWire) -> i64 {
    match &c.offset.words[..] {
        [] => c
            .offset
            .linear
            .terms
            .iter()
            .map(|(k, _)| *k)
            .max()
            .expect("a page term"),
        [(k, _)] => *k,
        _ => panic!("one page word a cell"),
    }
}

/// Whether the launch's words agree with every view of the pool. Each pointer has at least one view
/// among the events' and one among the ports' and outputs', every cell of it steps by the pointer's
/// stride word, and no cell of the pool starts anywhere else. Else what is wrong.
fn agree(k: &ContractWire, slots: Slots) -> Result<(), String> {
    let args = &k.events[slots.event].launches[0].args;
    let mut starts = vec![];
    for (pointer, stride) in slots.of {
        let ArgWire::Ptr { buffer, offset } = &args[pointer] else {
            return Err(format!("slot {pointer}: no pointer"));
        };
        let ArgWire::Scalar { value, .. } = &args[stride] else {
            return Err(format!("slot {stride}: no scalar"));
        };
        assert!(buffer.0 == KV && value.words.is_empty() && value.linear.terms.is_empty());
        starts.push((
            offset.linear.constant,
            pointer,
            stride,
            value.linear.constant,
        ));
    }
    for (views, of) in views(k, slots.event)
        .iter()
        .zip(["events", "ports and outputs"])
    {
        let mut seen = [0; 2];
        for cells in views.iter().map(|v| in_pool(v)).filter(|c| !c.is_empty()) {
            let start = cells[0].offset.linear.constant;
            let Some(at) = starts.iter().position(|s| s.0 == start) else {
                return Err(format!(
                    "{of}: a view of the pool starts at {start}, where no pointer does"
                ));
            };
            let (_, _, stride, word) = starts[at];
            for c in cells {
                if c.offset.linear.constant != start {
                    return Err(format!("{of}: one view starts at two places"));
                }
                if page_bytes(c) != word * BF16 {
                    return Err(format!(
                        "slot {stride}: {word} elements, a view of {} bytes",
                        page_bytes(c)
                    ));
                }
            }
            seen[at] += 1;
        }
        if let Some(at) = seen.iter().position(|n| *n == 0) {
            return Err(format!(
                "{of}: no view starts where slot {} points",
                starts[at].1
            ));
        }
    }
    Ok(())
}

/// Every pool kernel's contract at every class where it is served, with the slots of each launch
/// that has the pool.
fn contracts() -> Vec<(String, ContractWire, Slots)> {
    let slots = |of: &Paged, event: usize| {
        let at = |names: &[&str]| {
            of.builds[event]
                .params
                .iter()
                .position(|p| names.contains(&p.name))
        };
        let [k, v] = NAMES.map(|[pointer, stride]| Some((at(pointer)?, at(stride)?)));
        Some(Slots {
            event,
            of: [k?, v?],
        })
    };
    let each = |of: Paged| {
        // Every launch is an event of its own, so the builds stand in the events' order.
        assert_eq!(of.builds.len(), of.contract.events.len(), "{}", of.name());
        let all: Vec<_> = (0..of.builds.len())
            .filter_map(|event| slots(&of, event))
            .collect();
        // The two attentions of a step whose answers go apart.
        let want = if ["starts_parted", "prompts_parted"]
            .iter()
            .any(|two| of.name().starts_with(two))
        {
            2
        } else {
            1
        };
        assert_eq!(
            all.len(),
            want,
            "{}: launches that have the pool",
            of.name()
        );
        all.into_iter().map(move |s| {
            (
                format!("{}, launch {}", of.name(), s.event),
                of.contract.clone(),
                s,
            )
        })
    };
    over_the_pool().into_iter().flat_map(each).collect()
}

#[test]
fn every_pool_kernels_stride_words_are_its_views_page() {
    for (name, k, slots) in contracts() {
        assert_eq!(agree(&k, slots), Ok(()), "{name}");
    }
}

/// The views of the pool alone that `of` picks, for a control to change.
fn pool_views(k: &mut ContractWire, event: usize, of: usize) -> Vec<&mut ViewWire> {
    let all: Vec<&mut ViewWire> = if of == 0 {
        let e = &mut k.events[event];
        e.reads.iter_mut().chain(&mut e.writes).collect()
    } else {
        k.inputs
            .iter_mut()
            .map(|p| &mut p.view)
            .chain(k.outputs.iter_mut().map(|o| &mut o.view))
            .collect()
    };
    all.into_iter().filter(|v| !in_pool(v).is_empty()).collect()
}

/// Controls, for each contract: K's word alone, V's word alone; and each view of the pool alone, at
/// another page size, moved to where no pointer points, and gone.
#[test]
fn a_stride_word_that_parts_from_the_views_is_named() {
    for (name, k, slots) in contracts() {
        for (_, stride) in slots.of {
            let mut wrong = k.clone();
            let ArgWire::Scalar { value, .. } =
                &mut wrong.events[slots.event].launches[0].args[stride]
            else {
                panic!("a scalar")
            };
            value.linear.constant *= 32;
            let why = agree(&wrong, slots).expect_err(&name);
            assert!(
                why.starts_with(&format!("slot {stride}: ")),
                "{name}: {why}"
            );
        }
        for of in [0, 1] {
            let n = pool_views(&mut k.clone(), slots.event, of).len();
            assert_eq!(n, 2, "{name}: K's view and V's");
            for i in 0..n {
                let changed = |change: fn(&mut CellWire)| {
                    let mut wrong = k.clone();
                    let mut views = pool_views(&mut wrong, slots.event, of);
                    let v = &mut *views[i];
                    v.cells
                        .iter_mut()
                        .chain(&mut v.write_units)
                        .for_each(change);
                    agree(&wrong, slots).expect_err(&name)
                };
                let page = changed(|c| {
                    let page = page_bytes(c);
                    c.offset.words.iter_mut().for_each(|(k, _)| *k *= 32);
                    c.offset
                        .linear
                        .terms
                        .iter_mut()
                        .filter(|(k, _)| *k == page)
                        .for_each(|(k, _)| *k *= 32);
                });
                assert!(page.contains("a view of"), "{name}: {page}");
                let moved = changed(|c| c.offset.linear.constant += 256);
                assert!(moved.contains("where no pointer does"), "{name}: {moved}");
                let gone = changed(|c| c.buffer.0 = u64::MAX);
                assert!(gone.contains("no view starts where"), "{name}: {gone}");
            }
        }
    }
}
