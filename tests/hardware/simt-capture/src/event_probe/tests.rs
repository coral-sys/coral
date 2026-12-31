//! Host-side checks of the probe: the command line, the launches resolved on a made-up frame, the
//! slot conversion, and the verdict rule (a statement passes only when every plain run held and its
//! control caught a failure).
use super::*;
use coral_runtime_plugin::plugin::resolve::ResolvedWord;

fn args(s: &str) -> Vec<String> {
    s.split_whitespace().map(str::to_string).collect()
}

const REQUIRED_PATH_ARGS: &str = "--vendor cuda --repo r --objects o --root c";

/// Defaults, counts and the commit; negative controls: a GPU run without a commit, a short or
/// upper-case commit, a zero count, a missing path and an unknown flag are refused.
#[test]
fn options_parse_and_refuse() {
    let sha = "0123456789abcdef0123456789abcdef01234567";
    let o = parse(args(&format!("{REQUIRED_PATH_ARGS} --commit {sha}"))).unwrap();
    assert_eq!(
        (o.trials, o.query_trials, o.chain, o.chain_short, o.limit),
        (20, 1000, 250, 25, 60)
    );
    assert!(!o.dry && !o.fault);
    let o = parse(args(&format!(
        "{REQUIRED_PATH_ARGS} --commit {sha} --trials 3 --chain 9 --fault --limit 30"
    )))
    .unwrap();
    assert_eq!((o.trials, o.chain, o.fault, o.limit), (3, 9, true, 30));
    let dry = parse(args(&format!("--dry-run {REQUIRED_PATH_ARGS}"))).unwrap();
    assert_eq!(dry.commit, "0".repeat(40), "a dry run needs no commit");
    assert!(dry.cuda && dry.root.as_path() == std::path::Path::new("c"));
    assert!(
        !parse(args("--dry-run --vendor hip --repo r --objects o --root c"))
            .unwrap()
            .cuda
    );
    for vendor in ["", "--vendor", "--vendor nvidia"] {
        assert!(
            parse(args(&format!(
                "--dry-run --repo r --objects o --root c {vendor}"
            )))
            .is_err(),
            "`{vendor}`"
        );
    }
    assert!(
        parse(args(REQUIRED_PATH_ARGS)).is_err(),
        "a GPU run names its commit"
    );
    assert!(parse(args(&format!("{REQUIRED_PATH_ARGS} --commit abc"))).is_err());
    assert!(parse(args(&format!(
        "{REQUIRED_PATH_ARGS} --commit {}",
        sha.to_uppercase()
    )))
    .is_err());
    assert!(parse(args(&format!(
        "{REQUIRED_PATH_ARGS} --commit {sha} --trials 0"
    )))
    .is_err());
    assert!(parse(args("--dry-run --repo r")).is_err());
    assert!(parse(args(&format!("--dry-run {REQUIRED_PATH_ARGS} --bogus"))).is_err());
}

/// Every launch resolves on the made-up frame to the kernel's words and a grid; the checked write
/// and the fault launch point at `ys`, the second reader reads `ys`, the slow chain writes the
/// scratch rows.
#[test]
fn the_launches_resolve_on_a_made_up_frame() {
    let bases = made_up();
    let at = |b: BufferIx| Slot::Ptr(bases[b.0 as usize]);
    for cuda in [false, true] {
        for n in [BIG_NORM, WRITE_YS, READ_YS, FAULT] {
            let (slots, grid) = slots_of(cuda, &n, &bases).unwrap();
            assert!(grid.iter().all(|&g| g > 0), "{}", n.name);
            assert!(
                slots.contains(&at(n.x)) && slots.contains(&at(n.y)) && slots.contains(&at(W)),
                "{}: {slots:?}",
                n.name
            );
        }
        let (big, _) = slots_of(cuda, &BIG_NORM, &bases).unwrap();
        assert!(!big.contains(&at(YS)), "the slow chain never writes ys");
        assert!(
            slots_of(cuda, &READ_YS, &bases)
                .unwrap()
                .0
                .contains(&at(YS)),
            "the second reader reads ys"
        );
    }
    // The buffers do not overlap on the made-up frame.
    for (i, (&a, &(_, len))) in bases.iter().zip(&BUFFERS).enumerate() {
        if let Some(&next) = bases.get(i + 1) {
            assert!(a + len <= next);
        }
    }
}

/// A scalar keeps its width's bits; a pointer of another device is refused.
#[test]
fn resolved_words_become_slots() {
    assert_eq!(
        slot_of(&ResolvedWord::Ptr {
            device: DEV,
            offset: 64
        }),
        Ok(Slot::Ptr(64))
    );
    assert!(slot_of(&ResolvedWord::Ptr {
        device: DEV + 1,
        offset: 64
    })
    .is_err());
    assert_eq!(
        slot_of(&ResolvedWord::Scalar {
            value: -1,
            width: 4
        }),
        Ok(Slot::Scalar {
            value: 0xffff_ffff,
            width: 4
        })
    );
    assert_eq!(
        slot_of(&ResolvedWord::Scalar { value: 7, width: 8 }),
        Ok(Slot::Scalar { value: 7, width: 8 })
    );
    assert!(slot_of(&ResolvedWord::Scalar { value: 7, width: 9 }).is_err());
    assert_eq!(slot_of(&ResolvedWord::Null), Ok(Slot::Null));
}

/// A statement passes only when every plain run held and the control caught at least once: a failed
/// run, a control that never caught, and no run at all each fail.
#[test]
fn the_verdict_needs_every_run_and_a_caught_control() {
    let mut o = Outcome::new();
    assert!(!o.pass(), "no run");
    o.plain(None);
    o.control(false);
    assert!(!o.pass(), "a control that never caught");
    o.control(true);
    assert!(o.pass());
    o.plain(Some("ys: byte 3".into()));
    assert!(!o.pass(), "a run that did not hold");
    assert_eq!(o.first_failure.as_deref(), Some("ys: byte 3"));
    let line = result_line(1, &"0".repeat(40), &o);
    assert!(
        line.starts_with("statement 1: launch then event record") && line.contains("FAIL"),
        "{line}"
    );
}

/// The host helpers: bf16 rounding, the poison is non-finite, the first difference names the byte.
#[test]
fn host_helpers() {
    assert_eq!(to_bf16(1.0), 0x3f80);
    assert_eq!(non_finite(&[POISON; 8]), 4);
    let a = Lcg(3).bytes(64, 1.0);
    assert_eq!(non_finite(&a), 0);
    assert_eq!(a, Lcg(3).bytes(64, 1.0));
    assert_eq!(first_difference(&[1, 2], &[1, 2]), None);
    assert_eq!(
        first_difference(&[1, 9], &[1, 2]).as_deref(),
        Some("byte 1: 0x09, want 0x02")
    );
    assert!(first_difference(&[1], &[1, 2]).is_some());
}

/// Statement 9's command line; refused: no vendor, another vendor, a short commit, a share of 0, an
/// unknown flag.
#[test]
fn stored_again_options_parse_and_refuse() {
    let sha = "0123456789abcdef0123456789abcdef01234567";
    let all = format!("--vendor cuda --repo r --root c --commit {sha}");
    let o = stored_again::parse(false, args(&all)).unwrap();
    assert!(o.cuda && !o.dry && o.share == 1 && o.root.to_str() == Some("c"));
    let o = stored_again::parse(
        false,
        args(&format!("{all} --vendor hip --share 100 --dry-run")),
    )
    .unwrap();
    assert!(!o.cuda && o.dry && o.share == 100);
    for bad in [
        "--vendor intel",
        "--commit abc",
        "--share 0",
        "--bogus 1",
        "--root",
    ] {
        assert!(
            stored_again::parse(false, args(&format!("{all} {bad}"))).is_err(),
            "{bad}"
        );
    }
    assert!(
        stored_again::parse(false, args(&format!("--repo r --root c --commit {sha}"))).is_err()
    );
    // Statement 10 needs the folder of its kernel's object, and only it takes one.
    let objects = format!("{all} --objects k");
    assert_eq!(
        stored_again::parse(true, args(&objects)).unwrap().beside,
        Some(PathBuf::from("k"))
    );
    assert!(
        stored_again::parse(true, args(&all)).is_err()
            && stored_again::parse(false, args(&objects)).is_err()
    );
}

/// Statement 9's judge names what came: the right bytes, those of before, the other slot's, or the
/// first wrong byte.
#[test]
fn stored_again_names_what_came() {
    use stored_again::{judge, Got, Rng};
    let mut g = Rng(7);
    let (want, before, other) = (g.bytes(4099), g.bytes(4099), g.bytes(4099));
    let is = |got: &[u8]| judge(got, &want, &before, &other);
    assert_eq!(
        (is(&want), is(&before), is(&other)),
        (Got::Stored, Got::Before, Got::Another)
    );
    let mut one = want.clone();
    one[4098] ^= 1;
    assert_eq!(
        is(&one),
        Got::Wrong {
            at: 4098,
            got: one[4098],
            want: want[4098],
            count: 1
        }
    );
    let mut half = want.clone();
    half[..2048].copy_from_slice(&before[..2048]);
    assert!(matches!(is(&half), Got::Wrong { count, .. } if count > 2000));
    let at = g.start(1 << 24, 4096, usize::MAX);
    assert!((0..1000).all(
        |_| g.start(1 << 24, 4096, at) != at && g.start(1 << 24, 4096, at).is_multiple_of(256)
    ));
}

/// A round whose new bytes are the slot's bytes of before shows nothing, and is refused.
#[test]
#[should_panic(expected = "a round that could not fail")]
fn stored_again_refuses_a_round_that_could_not_fail() {
    stored_again::judge(&[1, 2], &[1, 2], &[1, 2], &[3, 4]);
}
