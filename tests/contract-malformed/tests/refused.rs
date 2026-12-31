//! Each recorded wrong text of the old macro on meaning and on tables is refused in the new form
//! for its own reason, or stands here with why the new form has no words for it. Its honest twin is
//! taken.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "a test: a broken setup must stop it"
)]
use coral_test_contract_malformed::{judged, texts, TextAnswer, Came, TextRunner, TextToAsk, Texts};
use std::collections::BTreeMap;
use std::path::Path;

/// How many texts the old macro was recorded to refuse for their meaning or for a table: a line
/// that is lost shows.
const RECORDED: usize = 602;
/// How many more the crate of the parts asked of it.
const BY_PARTS: usize = 41;

fn read(path: &Path) -> String {
    std::fs::read_to_string(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
}

/// The files of `tests/texts`, in the order of their names.
fn all() -> Texts {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/texts");
    let mut files: Vec<_> = std::fs::read_dir(&dir)
        .expect("the folder of the texts")
        .map(|f| f.expect("a file").path())
        .collect();
    files.sort();
    let named = |p: &std::path::PathBuf| (p.display().to_string(), read(p));
    texts(&files.iter().map(named).collect::<Vec<_>>()).unwrap_or_else(|why| panic!("{why}"))
}

/// A fault that a start refuses names the test that shows it, and that test speaks of the text and
/// of the answer.
fn shown_at_a_start(says: &str, of: &str) -> bool {
    let Some((file, words)) = says.strip_prefix("start ").and_then(|s| s.split_once(": ")) else {
        return false;
    };
    let test = Path::new(env!("CARGO_MANIFEST_DIR")).join(format!("tests/{file}.rs"));
    let test = std::fs::read_to_string(test).unwrap_or_default();
    test.contains(of) && test.contains(words)
}

/// The word of the table.
fn word(came: Came) -> &'static str {
    match came {
        Came::Refused => "REFUSED",
        Came::AtStart => "START",
        Came::Taken => "TAKEN",
        Came::Other => "OTHER",
        Came::NoTwin => "TWIN",
        Came::Right => "RIGHT",
        Came::Cannot => "CANNOT",
        Came::Open => "OPEN",
    }
}

/// The answers to the texts that `file` lists, out of `table`: a line `row` for each, and a line
/// `head` of the counts. Whether there are `of_all`, each has its answer and none is taken.
fn settled(
    (file, row, head): (&str, &str, &str),
    of_all: usize,
    table: &mut BTreeMap<&str, (Came, String)>,
) -> bool {
    let recorded = read(
        &Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests")
            .join(file),
    );
    let mut counts: BTreeMap<Came, usize> = BTreeMap::new();
    for line in recorded.lines().filter(|l| !l.starts_with('#')) {
        let [rule, of, _] = line.splitn(3, " | ").collect::<Vec<_>>()[..] else {
            panic!("no line of the recorded texts: {line:?}")
        };
        let (came, why) = table
            .remove(of)
            .unwrap_or((Came::Open, "nobody has written it".into()));
        *counts.entry(came).or_default() += 1;
        println!("{row} {of} | {rule} | {} | {why}", word(came));
    }
    let count = |of: Came| counts.get(&of).copied().unwrap_or(0);
    let all: usize = counts.values().sum();
    println!(
        "{head} {} of {all}: {} refused for their own reason, {} refused at a start, {} taken, {} taken and no fault today, {} cannot be written, {} refused for another, {} without an honest twin, {} open",
        all - count(Came::Open),
        count(Came::Refused),
        count(Came::AtStart),
        count(Came::Taken),
        count(Came::Right),
        count(Came::Cannot),
        count(Came::Other),
        count(Came::NoTwin),
        count(Came::Open),
    );
    assert_eq!(all, of_all, "lines of {file}");
    count(Came::Refused) + count(Came::AtStart) + count(Came::Right) + count(Came::Cannot) == all
}

#[test]
fn every_recorded_wrong_text_is_refused_for_its_own_reason() {
    let all = all();
    let honest = all.honest.iter().map(|h| TextToAsk {
        code: &h.code,
        asks: &h.asks,
        alone: false,
    });
    let faults = all.faults.iter().map(|f| TextToAsk {
        code: &f.code,
        asks: &f.asks,
        alone: f.says.starts_with("rustc ") || f.says.starts_with("form "),
    });
    let right = all.right.iter().map(|r| TextToAsk {
        code: &r.code,
        asks: &r.asks,
        alone: false,
    });
    let asks: Vec<_> = honest.chain(faults).chain(right).collect();
    let run =
        TextRunner::new(Path::new(env!("CARGO_TARGET_TMPDIR"))).unwrap_or_else(|e| panic!("{e}"));
    let came = run.ask(&asks).unwrap_or_else(|e| panic!("{e}"));
    let twins: BTreeMap<&str, &TextAnswer> = all
        .honest
        .iter()
        .map(|h| h.name.as_str())
        .zip(&came)
        .collect();
    for (name, came) in twins.iter().filter(|t| *t.1 != &TextAnswer::Taken) {
        println!("NOT TAKEN {name}: {came:?}");
    }
    let mut table: BTreeMap<&str, (Came, String)> = BTreeMap::new();
    let mut twice = vec![];
    for (fault, came) in all.faults.iter().zip(&came[all.honest.len()..]) {
        let said = judged(fault, came, twins[fault.twin.as_str()]);
        assert!(
            said.0 != Came::AtStart || shown_at_a_start(&fault.says, &fault.of),
            "no test shows what a start says of {}: {}",
            fault.of,
            fault.says
        );
        if table.insert(&fault.of, said).is_some() {
            twice.push(&fault.of);
        }
    }
    for (right, came) in all
        .right
        .iter()
        .zip(&came[all.honest.len() + all.faults.len()..])
    {
        let said = match came {
            TextAnswer::Taken => (Came::Right, right.why.clone()),
            _ => (
                Came::Other,
                format!("{came:?}, and not taken: {}", right.why),
            ),
        };
        if table.insert(&right.of, said).is_some() {
            twice.push(&right.of);
        }
    }
    for left in &all.left {
        if table
            .insert(&left.of, (Came::Cannot, left.why.clone()))
            .is_some()
        {
            twice.push(&left.of);
        }
    }
    let recorded = settled(("recorded.txt", "ROW", "RECORDED"), RECORDED, &mut table);
    let by_parts = settled(
        ("recorded_by_parts.txt", "PART", "OF THE PARTS"),
        BY_PARTS,
        &mut table,
    );
    let taken = |c: &&&TextAnswer| ***c == TextAnswer::Taken;
    println!(
        "HONEST texts taken {} of {}",
        twins.values().filter(taken).count(),
        twins.len()
    );
    // Faults of our own, beside the recorded ones: each has to be refused, and none is counted.
    let ours: Vec<_> = table
        .keys()
        .filter(|of| of.starts_with("beside/"))
        .copied()
        .collect();
    let mut not_refused = vec![];
    for of in ours {
        if let Some((came, why)) = table.remove(of) {
            println!("BESIDE {of} | {} | {why}", word(came));
            if came != Came::Refused {
                not_refused.push(of);
            }
        }
    }
    assert!(not_refused.is_empty(), "taken: {not_refused:?}");
    assert!(twice.is_empty(), "written twice: {twice:?}");
    assert!(table.is_empty(), "no recorded text: {:?}", table.keys());
    assert!(
        recorded,
        "a recorded text is taken, or refused for another reason"
    );
    assert!(
        by_parts,
        "a text of the parts is taken, or refused for another reason"
    );
    assert!(twins.values().all(|c| **c == TextAnswer::Taken));
}

#[test]
fn a_refusal_at_a_start_needs_its_test() {
    assert!(shown_at_a_start(
        "start two_rows: Ambiguous",
        "lists/8f35ba"
    ));
    assert!(!shown_at_a_start(
        "start no_file: Ambiguous",
        "lists/8f35ba"
    ));
    assert!(!shown_at_a_start(
        "start two_rows: Ambiguous",
        "lists/c613ef"
    ));
    assert!(!shown_at_a_start(
        "start two_rows: another answer",
        "lists/8f35ba"
    ));
    assert!(!shown_at_a_start("start two_rows", "lists/8f35ba"));
}
