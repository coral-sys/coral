//! **When no fault may be said**: each check that the command asks has compared something of each
//! contract that it names.
use super::*;

/// The end of a run that asked the one contract, after `change`.
fn ended(change: impl FnOnce(&mut Contract, &mut Vec<Try>)) -> (End, String) {
    let (mut c, mut t) = (contract(), tries());
    change(&mut c, &mut t);
    let said = verdict(&c, &t);
    end(&[(c, said)], None, &[])
}

/// `check` has the answer `a` in each run.
fn all_say(t: &mut [Try], check: Check, a: &Answer) {
    t.iter_mut()
        .flat_map(|t| &mut t.answers)
        .filter(|x| x.0 == check)
        .for_each(|x| x.1 = a.clone());
}

/// **A check that compared nothing in any run of the contract takes the yes away**, by its name,
/// whatever the others found right: it is blind where it ran and compared nothing, and not asked,
/// with its own reason, where it had no answer in any run; so it is where it says that there is
/// nothing to ask of a contract of 32 rows that states a value. One run in which it compared
/// something is enough.
#[test]
fn a_check_that_compared_nothing_takes_the_yes_away() {
    let nothing = Answer::Asked(Found {
        caught: vec!["a byte planted: Unwritten".into()],
        ..Found::default()
    });
    let none = Answer::NotAsked("no input is written for it".into());
    for check in CHECKS {
        let name = format!("{check:?}");
        let (code, last) = ended(|_, t| all_say(t, check, &nothing));
        assert!(
            code == End::Blind && last.contains(&name),
            "{name} compared nothing: {code:?}, {last}"
        );
        let (code, last) = ended(|_, t| all_say(t, check, &none));
        assert!(
            code == End::NotAsked && last.contains(&name),
            "{name} was not asked: {code:?}, {last}"
        );
        assert!(last.contains("no input is written for it"), "{last}");
        let (code, last) = ended(|_, t| {
            t.iter_mut()
                .for_each(|t| t.answers.retain(|a| a.0 != check))
        });
        assert!(
            code != End::NoFault && last.contains(&name),
            "{name} has no answer: {code:?}, {last}"
        );
        let one = |t: &mut Vec<Try>| {
            t.truncate(2);
            all_say(&mut t[1..], check, &none);
        };
        let (code, last) = ended(|_, t| one(t));
        // The first run is of one row, which has no neighbour: of the 32 rows of the other nobody
        // asked for one.
        let is = if check == Check::Neighbours {
            End::NotAsked
        } else {
            End::NoFault
        };
        assert_eq!(code, is, "{name}, one of two runs: {last}");
    }
    for (check, a) in [
        (Check::Neighbours, Answer::OneItem),
        (Check::Values, Answer::StatesNoValue),
    ] {
        let (code, last) = ended(|_, t| all_say(t, check, &a));
        assert!(
            code != End::NoFault && last.contains(&format!("{check:?}")),
            "{check:?} says {a:?}: {last}"
        );
    }
}

/// Where there is nothing to ask that is an answer: a contract whose every step has one row has no
/// neighbour, and one that states no value is asked for its memory and its graph alone.
#[test]
fn nothing_to_ask_is_an_answer() {
    assert_eq!(ended(|_, t| t.truncate(1)).0, End::NoFault, "one row");
    let (code, last) = ended(|c, t| {
        c.states_value = false;
        all_say(t, Check::Neighbours, &Answer::OneItem);
        all_say(t, Check::Values, &Answer::StatesNoValue);
    });
    assert_eq!(code, End::NoFault, "{last}");
}

/// **A check that the command left out is named in the last line**, beside those that were asked,
/// and is no blindness; what the others found keeps its word.
#[test]
fn a_check_that_the_command_left_out_is_named() {
    let out = Answer::NotAsked(LEFT_OUT.into());
    let of = |change: &dyn Fn(&mut Vec<Try>)| {
        ended(|_, t| {
            all_say(t, Check::Neighbours, &out);
            all_say(t, Check::Graph, &out);
            change(t);
        })
    };
    let named = "asked: Memory, Values; left out by the command: Neighbours, Graph";
    let (code, last) = of(&|_| {});
    assert!(
        code == End::NoFault && last.contains(named),
        "{code:?}, {last}"
    );
    assert!(
        !ended(|_, _| ()).1.contains("left out"),
        "nothing was left out"
    );
    let fault = of(&|t| {
        found(&mut t[1], Check::Values)
            .faults
            .push("row 3 is wrong".into())
    });
    assert!(
        fault.0 == End::Fault && fault.1.contains(named),
        "{fault:?}"
    );
    let none = of(&|t| {
        all_say(
            t,
            Check::Values,
            &Answer::NotAsked("no input is written for it".into()),
        )
    });
    assert!(
        none.0 == End::NotAsked && none.1.contains("Values") && none.1.contains(named),
        "{none:?}"
    );
}

/// **Values that nobody has judged yet are no yes**: beside a card whose calls are judged later the
/// run has not found that there is no fault.
#[test]
fn values_left_for_later_are_no_yes() {
    // `two_steps::LATER`.
    let why = "the values are judged later, from the file of the calls";
    let (code, last) = ended(|_, t| all_say(t, Check::Values, &Answer::NotAsked(why.into())));
    assert!(
        code == End::NotAsked && last.contains("Values") && last.contains(why),
        "{code:?}, {last}"
    );
}

/// **A contract that no step asked is told by its name**, beside another in which no fault was
/// found.
#[test]
fn a_contract_that_no_step_asked_is_told_by_name() {
    let other = Contract {
        digest: "cd34".repeat(16),
        program: "silu".into(),
        ..contract()
    };
    let none = verdict(&other, &[]);
    let (code, last) = end(
        &[(contract(), after(|_, _| ())), (other.clone(), none)],
        None,
        &[],
    );
    assert!(
        code == End::NotAsked && last.contains(&other.name()),
        "{code:?}, {last}"
    );
}

/// **Each contract that the command names is wanted**, by the digits of its digest, a kernel's name
/// or an operator's id, whichever plans the run takes: what drops one here drops it from the last
/// line.
#[test]
fn each_named_contract_is_wanted() {
    let of = |digest: &str, program: &str, plan: usize| Contract {
        digest: digest.repeat(16),
        program: program.into(),
        plans: BTreeSet::from([plan]),
        ..contract()
    };
    let all = [
        of("ab12", "add+norm", 3),
        of("cd34", "add", 5),
        // As a pretend card has it, which tells no kernel's name.
        Contract {
            operators: BTreeSet::from(["coral/gated-silu".into(), "coral/slice".into()]),
            ..of("ab77", "silu", 7)
        },
    ];
    let named = |only: &[&str]| {
        wanted(
            &all,
            &only.iter().map(|x| x.to_string()).collect::<Vec<_>>(),
        )
    };
    for (only, is) in [
        (&["ab12"][..], &[0][..]),
        (&["ab"], &[0, 2]),
        (&["add"], &[0, 1]),
        (&["silu", "cd34"], &[1, 2]),
        (&["coral/gated-silu"], &[2]),
        (&["coral/add", "coral/slice"], &[0, 1, 2]),
        (&["ad"], &[]),
        (&["coral/gated"], &[]),
    ] {
        assert_eq!(named(only), is.iter().copied().collect(), "{only:?}");
    }
}

/// **A named contract that no taken plan runs is left out only by a kernel's name of which another
/// one is asked**: one that is named by its own digits stays, and so do all of a name of which none
/// is asked. Nobody asked those.
#[test]
fn a_named_contract_is_left_out_only_beside_another_of_its_name() {
    let of = |digest: &str, program: &str| Contract {
        digest: digest.repeat(16),
        program: program.into(),
        ..contract()
    };
    let all = [
        of("ab12", "add+norm"),
        of("cd34", "add"),
        of("ef56", "silu"),
    ];
    let left = |only: &[&str], asked: &[usize]| {
        let only: Vec<String> = only.iter().map(|x| x.to_string()).collect();
        beside(
            &all,
            &only,
            &wanted(&all, &only),
            &asked.iter().copied().collect(),
        )
    };
    for (only, asked, is) in [
        (&["add"][..], &[0][..], &[1][..]),
        (&["add"], &[0, 1], &[]),
        (&["add"], &[], &[]),
        (&["add", "cd34"], &[0], &[]),
        (&["cd34"], &[0], &[]),
        (&["add", "silu"], &[0], &[1]),
    ] {
        assert_eq!(
            left(only, asked),
            is.iter().copied().collect(),
            "{only:?}, asked {asked:?}"
        );
    }
}

/// **A tape that is not whole gives no yes and no no**: one without the mark of its end, which is
/// written last, and one of which a file did not load. The last line says which, and what was found
/// all the same.
#[test]
fn a_tape_that_is_not_whole_is_broken_off() {
    let clean = || (End::NoFault, "NO FAULT FOUND; 1 contracts".to_string());
    assert_eq!(judged(clean(), true, &[]), clean());
    let blind = (End::Blind, "BLIND: a check".to_string());
    assert_eq!(judged(blind.clone(), true, &[]), blind);
    let cut = judged(clean(), false, &[]);
    assert!(
        cut.0 == End::Broken && !cut.1.starts_with("NO FAULT"),
        "{cut:?}"
    );
    let file = "values-00003.calls: No such file or directory";
    let lost = judged(clean(), true, &[file.into()]);
    assert!(
        lost.0 == End::Broken && lost.1.contains(file) && !lost.1.starts_with("NO FAULT"),
        "{lost:?}"
    );
    let fault = judged(
        (End::Fault, "FAULT in add, the first: row 3".into()),
        false,
        &[],
    );
    assert!(
        fault.0 == End::Broken && fault.1.contains("FAULT in add, the first: row 3"),
        "{fault:?}"
    );
}

/// **A run that plants nothing asks memory and values alone**: whoever names no check, or one whose
/// control launches a fault, is refused before anything starts, and so is a broken kernel.
#[test]
fn a_run_without_plants_refuses_what_plants() {
    for checks in [
        &[Check::Memory][..],
        &[Check::Values],
        &[Check::Values, Check::Memory],
    ] {
        assert_eq!(without_plants(checks, false), Ok(()), "{checks:?}");
        let why = without_plants(checks, true).expect_err("a broken kernel");
        assert!(why.contains("broken kernel"), "{why}");
    }
    for (checks, named) in [
        (&[][..], "Neighbours"),
        (&[Check::Memory, Check::Graph], "Graph"),
        (&[Check::Neighbours], "Neighbours"),
    ] {
        let why = without_plants(checks, false).expect_err("it plants");
        assert!(
            why.contains(named) && why.contains("--plants none"),
            "{why}"
        );
    }
}

/// **A program shares its GPUs only where it says so and may**: on a card with `--plants none`
/// alone, on pretend GPUs always; a word that is no number is refused, and so is one beside a
/// judge.
#[test]
fn a_shared_gpu_is_asked_for_by_a_number_and_beside_no_fault() {
    let gib = std::num::NonZeroU64::new(12 << 30);
    assert_eq!(shared(None, true, false, false), Ok(None));
    assert_eq!(shared(Some("12"), true, true, false), Ok(gib));
    assert_eq!(shared(Some("12"), false, false, false), Ok(gib));
    let why = shared(Some("12"), true, false, false).expect_err("it plants on a card");
    assert!(why.contains("--plants none"), "{why}");
    let why = shared(Some("12"), true, true, true).expect_err("a judge");
    assert!(why.contains("--judge"), "{why}");
    for word in ["", "0", "-1", "12G", "many", "18446744073709551615"] {
        let why = shared(Some(word), false, true, false).expect_err(word);
        assert!(why.contains("no number of GiB"), "{word}: {why}");
    }
}

/// **The way that a pack takes reads the word**: before a GPU is opened. READ in the text, for a
/// whole start takes minutes; it stood in the other way once, and each tester had its GPUs alone
/// without a word.
#[test]
fn the_way_with_qualify_shares_before_it_opens_a_gpu() {
    let way = include_str!("../graph_order/qualify/mod.rs");
    let at = |what: &str| {
        assert_eq!(way.matches(what).count(), 1, "{what}");
        way.find(what)
    };
    assert!(at(r#"named("SHARE_GPU")"#) < at("crate::run::share(bytes)"));
    assert!(at("crate::run::share(bytes)") < at("gpu::boot(&args)"));
}

/// **A broken kernel asked after the right ones and one in a right one's place are two runs**: both
/// at once are refused before anything starts, for nobody could say whose fault was told. So is a
/// word that is set and names none.
#[test]
fn broken_beside_planted_is_refused() {
    let (broken, planted) = (Some("a.manifest:a.hsaco"), Some("b.manifest:b.hsaco"));
    let why = apart(broken, planted).expect_err("both at once");
    assert!(why.contains("BROKEN") && why.contains("PLANTED"), "{why}");
    for (b, p) in [(broken, None), (None, planted), (None, None)] {
        assert_eq!(apart(b, p), Ok(()), "{b:?}, {p:?}");
    }
    // One that is set and names none would end as if a broken kernel had been tried.
    for (b, p, word) in [
        (Some(""), None, "BROKEN"),
        (Some(" , "), None, "BROKEN"),
        (None, Some(""), "PLANTED"),
    ] {
        let why = apart(b, p).expect_err("it names none");
        assert!(
            why.contains(word) && why.contains("names no broken kernel"),
            "{why}"
        );
    }
}
