//! **Each target on a TPU has the texts of one commit of the emitter** (`support/mesh_targets.rs`).
//! Asked here: that the table names every target, that only one on v5e is frozen, that the texts of
//! every target that is not are asked of today's emitter, and that the frozen texts are still what
//! a start takes: by their digests and questions in the kernel library's tables, and by their first
//! lines with the vendor's row. Nothing here makes a text.
#![allow(clippy::expect_used, clippy::panic, reason = "a test: it fails loudly")]
#[path = "../support/mesh_targets.rs"]
mod mesh_targets;

use coral_device_tpu::{ProgramVendor, V5e};
use coral_device_tpu_vendor::TpuVendor;
use coral_kernel_tpu::launch_digests::LAUNCH_DIGESTS;
use coral_lowering_stablehlo::emit::NormInput;
use coral_kernel_tpu::programs::{PROGRAMS, PROGRAM_DIGESTS, V6E};
use coral_plan_program_head::check_head;
use coral_plan_schema::program::ProgramWire;
use coral_tcb::digest::sha256;
use mesh_targets::{target, TextsTarget, WhoseTexts, TARGETS};
use std::collections::BTreeSet;
use std::path::Path;

/// A program as [`mesh_targets::Program`] has it.
type Row = [String; 3];

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

fn digest(hex: &str) -> [u8; 32] {
    let byte = |at: usize| u8::from_str_radix(&hex[2 * at..][..2], 16).expect("a digest");
    std::array::from_fn(byte)
}

/// The programs with a text in the kernel library's tables of v5e. One without a text has the
/// digest of words that say so.
fn listed() -> BTreeSet<Row> {
    let waits = |name: &str| hex(&sha256(format!("no text yet: {name}").as_bytes()));
    let alone = LAUNCH_DIGESTS.iter().filter(|(n, d)| *d != waits(n));
    let alone = alone.map(|(n, d)| [n.to_string(), d.to_string(), String::new()]);
    let merged = PROGRAMS.iter().map(|(question, name)| {
        let of = PROGRAM_DIGESTS.iter().find(|(n, _)| n == name);
        let digest = of.expect("a digest for each program").1;
        let asked = hex(&sha256(question.as_bytes()));
        [name.to_string(), digest.to_string(), asked]
    });
    alone.chain(merged).collect()
}

/// The programs of the frozen targets, as the table of the targets has them.
fn frozen() -> BTreeSet<Row> {
    let mut all = BTreeSet::new();
    for t in TARGETS {
        if let WhoseTexts::Frozen { programs, .. } = t.texts {
            assert!(!programs.is_empty(), "{}", t.name);
            for p in programs {
                assert!(all.insert(p.map(str::to_string)), "{}: twice", p[0]);
            }
        }
    }
    all
}

/// What stands on one side alone.
fn differ(one: &BTreeSet<Row>, other: &BTreeSet<Row>) -> Vec<String> {
    one.symmetric_difference(other)
        .map(|r| r[0].clone())
        .collect()
}

/// **The list of the frozen programs is the kernel library's, both ways**: no program of the list
/// is missing there or has another digest or question, and no other program with a text stands
/// there.
#[test]
fn the_tables_have_the_frozen_programs_and_no_other() {
    let (ours, theirs) = (frozen(), listed());
    assert_eq!(differ(&ours, &theirs), Vec::<String>::new());
    println!("{} of {} programs", ours.len(), theirs.len());
    assert!(!theirs.is_empty());
    // One digit of each digest and of each question, on either side, a program too many and one too
    // few.
    let mut planted = 0;
    for row in &theirs {
        for part in [1, 2] {
            if row[part].is_empty() {
                continue;
            }
            let mut other = row.clone();
            let digit = if other[part].ends_with('0') { "1" } else { "0" };
            other[part].replace_range(63.., digit);
            let mut changed = theirs.clone();
            changed.remove(row);
            changed.insert(other);
            assert_eq!(differ(&ours, &changed), [&row[0][..]; 2]);
            assert_eq!(differ(&changed, &theirs), [&row[0][..]; 2]);
            planted += 1;
        }
        let mut fewer = theirs.clone();
        fewer.remove(row);
        assert_eq!(differ(&ours, &fewer), [&row[0][..]]);
        assert_eq!(differ(&fewer, &theirs), [&row[0][..]]);
    }
    assert!(planted > theirs.len(), "{planted}");
}

/// Each text of a file of first lines: its digest, its program, and the lines.
fn texts(file: &'static str) -> Vec<(&'static str, &'static str, String)> {
    let mut all: Vec<(&str, &str, String)> = vec![];
    for line in file.lines() {
        if let Some(of) = line.strip_prefix("text ") {
            let (digest, name) = of.split_once(' ').expect("a digest and a name");
            all.push((digest, name, String::new()));
        } else {
            let (.., lines) = all.last_mut().expect("a text before its lines");
            lines.push_str(line);
            lines.push('\n');
        }
    }
    all
}

/// What a start works with as the data of the program with this text.
fn wire(hex: &str) -> ProgramWire {
    TpuVendor::<V5e>::wire_of(b"", &digest(hex))
        .unwrap_or_else(|| panic!("{hex}: the table has no row"))
}

/// **A start of this tree still takes the frozen texts by their first lines**, and refuses each if
/// one digit of any line is another. So the form of these lines may not change under them.
#[test]
fn a_start_takes_the_first_lines_of_the_frozen_texts() {
    for t in TARGETS {
        let WhoseTexts::Frozen {
            programs,
            first_lines,
            ..
        } = t.texts
        else {
            continue;
        };
        let texts = texts(first_lines);
        let mut of_file: Vec<_> = texts.iter().map(|t| [t.1, t.0]).collect();
        of_file.sort_unstable();
        let of_list: Vec<_> = programs.iter().map(|p| [p[0], p[1]]).collect();
        assert_eq!(of_file, of_list, "{}", t.name);
        let mut planted = 0;
        for (at_text, (hex, name, lines)) in texts.iter().enumerate() {
            let wire = wire(hex);
            let text = format!("{lines}module @step");
            assert!(check_head(text.as_bytes(), &wire), "{name}");
            let mut bytes = text.clone().into_bytes();
            for at in 0..lines.len() {
                let own = bytes[at];
                if own.is_ascii_digit() {
                    bytes[at] = if own == b'9' { b'8' } else { b'9' };
                    assert!(!check_head(&bytes, &wire), "{name}: at {at}");
                    bytes[at] = own;
                    planted += 1;
                }
            }
            // Another program's first lines, and all lines but the last.
            let others = &texts[(at_text + 1) % texts.len()].2;
            assert!(!check_head(others.as_bytes(), &wire), "{name}");
            let short = lines.trim_end().rfind('\n').expect("many lines");
            assert!(!check_head(&bytes[..=short], &wire), "{name}");
        }
        println!(
            "{}: {} texts, {planted} digits changed",
            t.name,
            texts.len()
        );
        assert!(planted > 1000, "{}: {planted}", t.name);
    }
}

/// **No norm of a target reads a sum before its rounding.** The texts of every target were judged
/// with the stored sum, and none of them asks for another. Planted: one that does.
#[test]
fn no_target_reads_sums_before_their_rounding() {
    let asks = |t: &&TextsTarget| t.norms != NormInput::AsStored;
    let who =
        |all: &[TextsTarget]| -> Vec<&str> { all.iter().filter(asks).map(|t| t.name).collect() };
    assert_eq!(who(TARGETS), Vec::<&str>::new());
    let mut planted = TARGETS.to_vec();
    planted[0].norms = NormInput::BeforeRounding;
    assert_eq!(who(&planted), [TARGETS[0].name]);
}

/// **Only a target on v5e is frozen.** Planted: one on v6e that says it is.
#[test]
fn a_target_on_v6e_is_never_frozen() {
    for t in TARGETS {
        t.asks_this_tree().unwrap_or_else(|why| panic!("{why}"));
    }
    let planted = TextsTarget {
        name: "tpu-planted",
        chips: V6E,
        ..TARGETS[0]
    };
    let why = planted.asks_this_tree().expect_err("a refusal");
    assert!(
        why.starts_with("tpu-planted: its texts are said to be frozen"),
        "{why}"
    );
    let of_today = TextsTarget {
        texts: WhoseTexts::OfThisTree,
        ..planted
    };
    assert_eq!(of_today.asks_this_tree(), Ok(true));
}

/// The names in quotes that follow one of `before` in the files of `folder` that `of` takes, by
/// their paths; the folder is read whole.
fn named(folder: &Path, of: &dyn Fn(&str) -> bool, before: &[&str]) -> BTreeSet<String> {
    let mut found = BTreeSet::new();
    let mut folders = vec![folder.to_path_buf()];
    while let Some(at) = folders.pop() {
        for entry in std::fs::read_dir(&at).expect("a folder of the tree") {
            let path = entry.expect("an entry").path();
            if path.is_dir() {
                folders.push(path);
            } else if of(&path.to_string_lossy()) {
                let text = std::fs::read_to_string(&path).expect("a text");
                for b in before {
                    let after = text.split(b).skip(1);
                    let names = after.filter_map(|rest| rest.split('"').next());
                    found.extend(names.map(str::to_string));
                }
            }
        }
    }
    found
}

/// The targets whose texts are this tree's and that are not among `asked`, those whose texts a test
/// asks.
fn unasked(targets: &[TextsTarget], asked: &BTreeSet<String>) -> Vec<&'static str> {
    let own = targets.iter().filter(|t| t.asks_this_tree() == Ok(true));
    own.map(|t| t.name)
        .filter(|name| !asked.contains(*name))
        .collect()
}

/// **No target is forgotten**: the table has each that an application on a TPU says, and no other;
/// and the texts of each that is not frozen are asked by a test of `count_merged`, which holds them
/// to what this tree's emitter writes. Planted: one whose texts no test asks.
#[test]
fn every_target_is_in_the_table_and_its_texts_are_asked() {
    let here = Path::new(env!("CARGO_MANIFEST_DIR"));
    let ours: BTreeSet<String> = TARGETS.iter().map(|t| t.name.to_string()).collect();
    // Each is found by its name, once, and another name by none.
    assert_eq!(ours.len(), TARGETS.len());
    for t in TARGETS {
        assert_eq!(target(t.name).map(|found| found.chips), Ok(t.chips));
    }
    assert!(target("tpu-planted").is_err());
    let applications = |path: &str| path.contains("/tpu/src/") && path.ends_with(".rs");
    let says = ["        name: \"", "const NAME: &'static str = \""];
    let mut there = named(&here.join("../../engines"), &applications, &says);
    there.retain(|name| name.starts_with("tpu"));
    assert_eq!(ours, there, "the table, and the applications' own names");
    let of_texts = |path: &str| path.ends_with("_texts.rs") && path.contains("/tests/mesh_");
    let mut asked = named(&here.join("tests"), &of_texts, &["Some(\"", "target(\""]);
    asked.retain(|name| name.starts_with("tpu"));
    assert!(!asked.is_empty() && asked.is_subset(&ours), "{asked:?}");
    assert_eq!(unasked(TARGETS, &asked), Vec::<&str>::new());
    let planted = TextsTarget {
        name: "tpu-planted",
        chips: V6E,
        norms: NormInput::AsStored,
        texts: WhoseTexts::OfThisTree,
    };
    let more = [TARGETS, &[planted]].concat();
    assert_eq!(unasked(&more, &asked), ["tpu-planted"]);
}
