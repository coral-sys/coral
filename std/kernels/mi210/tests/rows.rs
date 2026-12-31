//! The catalog's answers for the row kernels and the joins of two GPUs: each held whole by its pin,
//! and its launches against what is known of them from outside this crate, the manifests and the
//! launch words of the frozen lowered programs of both Llama 3.1 8B plans
//! (`data/*_launch_words.tsv`).
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "test helpers fail the test loudly"
)]
mod common;

use common::pinned::{all_answers, answers, each, hold_all};
use common::pins::{PAGED, PRODUCTS, ROWS};
use common::recorded::{bytes_of, recorded, unlike, Given, Recorded, Word};
use common::slots::{check_slots, manifest, manifest_slots, unlisted_pointers};
use common::{build, launches, launches_at};
use common::catalog;
use coral_kernel_mi210::declared::table_digest_of;
use coral_plan_schema::kernel::BatchBucketWire;

#[test]
fn every_answer_is_the_pinned_one_and_a_changed_one_is_not() {
    hold_all(&ROWS);
}

/// The catalog has no entry without a pin, and no pin is of an entry that the catalog lacks.
#[test]
fn every_entry_has_one_pin() {
    let mut pinned: Vec<String> = ROWS
        .iter()
        .chain(&PAGED)
        .chain(&PRODUCTS)
        .map(|e| format!("coral.mi210/{}", e.id))
        .collect();
    let mut served: Vec<String> = catalog().entries.into_iter().map(|e| e.id).collect();
    pinned.sort();
    served.sort();
    // One name can stand there for steps of one row a request and again for those of several: its
    // pin is over both.
    served.dedup();
    assert_eq!(pinned, served);
}

/// Whether `name` is a call of the communication library: it has no manifest.
fn is_call(name: &str) -> bool {
    name.starts_with("rccl_")
}

/// Each launch has the digest of its manifest's row in the table and an argument for each slot of
/// the manifest, and no pointer goes to a buffer that no read or write of its event names.
#[test]
fn every_launch_is_its_manifests() {
    each(&ROWS, |e| {
        for a in answers(e).1 {
            for (name, launch) in launches(e.id, &a.built) {
                assert_eq!(
                    Some(&launch.digest[..]),
                    table_digest_of(name).as_ref().map(|d| &d[..]),
                    "{name}"
                );
                if !is_call(name) {
                    assert_eq!(
                        check_slots(&launch.args, &manifest_slots(&manifest(name))),
                        Ok(()),
                        "{name}"
                    );
                }
            }
            for event in &a.built.contract.events {
                assert_eq!(
                    unlisted_pointers(event),
                    vec![],
                    "{}: a pointer that no read or write names",
                    e.id
                );
            }
        }
    });
}

/// The frozen programs' launches of these kernels, with how many lines each file has.
const SERVED: [(&str, usize); 6] = [
    (include_str!("data/embed_launch_words.tsv"), 17 + 48),
    (include_str!("data/gated_act_launch_words.tsv"), 17 + 48),
    (include_str!("data/head_rows_launch_words.tsv"), 9 + 32),
    (include_str!("data/rope_rows_launch_words.tsv"), 17 + 48),
    (include_str!("data/sample_launch_words.tsv"), 17 + 24),
    (include_str!("data/logits_permute_launch_words.tsv"), 48),
];

/// Every launch that the frozen programs make of these kernels is one that the catalog's contract
/// makes at that class and rank, with the same grid, block and words. One GPU's program and two
/// GPUs' name one kernel by one name, so a class that both have is met by either entry.
#[test]
fn the_frozen_programs_launches_are_the_catalogs() {
    let all = all_answers(&ROWS);
    let made = |of: &Recorded, given: &Given<Word>| {
        let class = BatchBucketWire {
            requests: of.number("rows"),
            tokens: of.number("tokens"),
        };
        let name = of.field("entry");
        let ours = launches_at(&all, class, of.number("rank"), name);
        assert!(!ours.is_empty(), "no launch of {name} there: {}", of.line);
        let same = |_: &str, said, word: &Word| word.is(said);
        ours.iter().any(|(l, built)| {
            unlike(build(name), l, &bytes_of(&built.buffers), given, same).is_empty()
        })
    };
    for (file, count) in SERVED {
        let lines = recorded(file);
        assert_eq!(lines.len(), count);
        for of in lines {
            let mut given = of.given("args");
            assert!(made(&of, &given), "{}", of.line);
            let Word::Buffer { bytes, .. } = &mut given.words[0] else {
                panic!("a buffer first: {}", of.line)
            };
            *bytes += 1;
            assert!(
                !made(&of, &given),
                "a byte more in the first buffer is no launch of the catalog's: {}",
                of.line
            );
        }
    }
}

/// The two stores of the generated add and norm are its two outputs, the norm to `out_ptr1` and the
/// sum to `out_ptr2`, and both come from the f32 sum: no line reads a stored value back. So the
/// contract has the add twice.
#[test]
fn the_add_and_norm_never_reads_the_sum_it_stores() {
    let path = format!(
        "{}/kernels/gfx90a/src/inductor/k_5727e995.py",
        env!("CARGO_MANIFEST_DIR")
    );
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{path}: {e}"));
    let line = |n: usize| text.lines().nth(n - 1).expect("a line").trim();
    assert_eq!(line(39), "tmp4 = tmp1 + tmp3");
    assert_eq!(line(40), "tmp5 = tmp4 * tmp4");
    assert_eq!(line(56), "tmp13 = tmp10 + tmp12");
    assert_eq!(
        [line(61), line(62)],
        ["tmp18 = tl.rsqrt(tmp17)", "tmp19 = tmp13 * tmp18"]
    );
    assert_eq!(
        [line(64), line(65)],
        ["tmp22 = tmp20 * tmp21", "tmp23 = tmp13.to(tl.float32)"]
    );
    assert!(line(66).starts_with("tl.store(out_ptr1 + ") && line(66).contains(", tmp22, "));
    assert!(line(67).starts_with("tl.store(out_ptr2 + ") && line(67).contains(", tmp23, "));
    assert_eq!(text.matches("tl.store(").count(), 2);
    assert_eq!(text.matches("tl.load(out_ptr").count(), 0);
}
