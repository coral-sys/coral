//! Host-side checks: the command line, the pairs a case asks about, the graph of statement 2, and a
//! cell's verdict.
use super::*;
use rig::{Call, Kind, CHAIN, IN, MID, ROUNDS};

fn args(s: &str) -> Vec<String> {
    s.split_whitespace().map(str::to_string).collect()
}

/// Each case and count parses; refused: no case or an unknown one, a count of zero, a statement
/// this program lacks, a flag without its value, an unknown flag, no vendor or an unknown one, and
/// `cuda` with a case other than `one`.
#[test]
fn options_parse_and_refuse() {
    let o = parse(args(
        "--vendor hip --case two --trials 3 --limit 9 --only 1,11 --repo r",
    ))
    .unwrap();
    assert_eq!(
        (o.case, o.trials, o.limit, o.only.as_slice(), o.dry),
        (Case::Two, 3, 9, &[1, 11][..], false)
    );
    assert_eq!(o.path("--repo").unwrap(), PathBuf::from("r"));
    assert!(o.path("--objects").is_err());
    assert!(
        parse(args("--vendor hip --case args --dry-run"))
            .unwrap()
            .dry
    );
    for bad in [
        "",
        "--case three",
        "--case one --trials 0",
        "--case one --only 6",
        "--case one --repo",
        "--case one --x 1",
    ] {
        assert!(
            parse(args(&format!("--vendor hip {bad}"))).is_err(),
            "{bad}"
        );
    }
    assert!(parse(args("--vendor cuda --case one")).unwrap().cuda);
    for bad in [
        "--case one",
        "--vendor nvidia --case one",
        "--vendor cuda --case two",
        "--vendor cuda --case args",
    ] {
        assert!(parse(args(bad)).is_err(), "{bad}");
    }
}

/// Every pair meets in `MID`, no pair twice; two GPUs add the collectives with every other kind,
/// both ways round, but not two all-reduces.
#[test]
fn the_pairs_are_every_two_kinds() {
    for (gpus, kinds) in [(1, 5), (2, 7)] {
        let pairs = orders::pairs(gpus);
        assert_eq!(pairs.len(), 2 * kinds * kinds - 2 * (gpus - 1));
        assert!(pairs
            .iter()
            .all(|(a, b)| a.heavy && !b.heavy && (a.to == MID) != (b.to == MID)));
        assert!(pairs
            .iter()
            .enumerate()
            .all(|(i, p)| !pairs[..i].contains(p)));
        assert_eq!(
            pairs
                .iter()
                .any(|(a, b)| a.kind == Kind::Reduce && b.kind == Kind::Gather),
            gpus == 2
        );
        assert!(pairs
            .iter()
            .all(|(a, b)| a.kind != Kind::Reduce || b.kind != Kind::Reduce));
    }
}

/// Statement 2's calls: each reads the block the one before wrote, and the two that the control
/// swaps share a block.
#[test]
fn the_graph_is_one_chain() {
    for (gpus, each) in [(1, 3), (2, 4)] {
        let calls = orders::chain_calls(gpus);
        assert_eq!(calls.len(), each * ROUNDS);
        let mut last = IN;
        for c in &calls {
            match *c {
                Call::Norm { from, to } | Call::Product { from, to } => {
                    assert_eq!(from, last);
                    assert!(to.0 >= CHAIN);
                    last = to;
                }
                Call::Reduce { at } => assert_eq!(at, last),
                _ => panic!("scratch work in the chain"),
            }
        }
        let at = orders::swapped_at(calls.len());
        let Call::Product { to, .. } = calls[at] else {
            panic!("the control swaps a product and what reads it")
        };
        assert!(
            matches!(calls[at + 1], Call::Reduce { at } if at == to)
                || matches!(calls[at + 1], Call::Norm { from, .. } if from == to)
        );
    }
}

/// A cell passes only when every run held, the earlier work was once still running, and the control
/// was caught.
#[test]
fn a_cell_needs_its_control_and_work_still_running() {
    let made = |bad: bool, queued: bool, caught: bool| {
        let mut c = Cell::new("c".into());
        c.run(None, queued);
        c.run(bad.then(|| "wrong".to_string()), queued);
        c.out.control(caught);
        c.pass()
    };
    assert!(made(false, true, true));
    assert!(!made(true, true, true), "a run that did not hold");
    assert!(!made(false, false, true), "nothing was running any more");
    assert!(!made(false, true, false), "a control that never caught");
    assert!(!Cell::new("c".into()).pass(), "no run");
}

/// A page is DeepSeek-V2-Lite's, a kernel writes a part of it alone, and the pages lie on the
/// vendors' 256 bytes.
#[test]
fn a_kernel_writes_a_part_of_its_page() {
    assert_eq!((pages::PAGE, pages::PART), (18_432, 16_384));
    assert!(
        pages::PART < pages::PAGE
            && pages::PAGE.is_multiple_of(256)
            && pages::PAGES.is_multiple_of(2)
    );
}
