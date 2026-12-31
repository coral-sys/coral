//! **What the steps of a run left open, told by name**: the longest request, the ways to lay a
//! schedule, and a changed word of the pool's last page. None of them changes the word of the rest.
use super::*;

/// The open questions after `change`, of a contract in which nothing else is wrong.
fn open(change: impl FnOnce(&mut Vec<Try>)) -> Vec<String> {
    let said = after(|_, t| change(t));
    assert_eq!(said.word(), "NO FAULT", "{said:?}");
    assert_eq!(
        end(&[(contract(), said.clone())], None, &[]).0,
        End::NoFault
    );
    said.open
}

/// **One step of a plan has the longest request that a step of it can have**, or it is told once
/// for the plan: a second step in which a request begins is short by right, and another plan's step
/// is no answer. A request that is longer than a step can have is told too.
#[test]
fn one_step_of_a_plan_has_the_longest_request() {
    let of = |all: [u64; 2]| {
        open(|t| (t[1].window, t[2].window) = (Some((all[0], 2048)), Some((all[1], 2048))))
    };
    assert_eq!(of([2048, 32]), [""; 0]);
    assert_eq!(of([32, 2048]), [""; 0]);
    let short = of([2047, 32]);
    let told = |x: &str| {
        x.contains("plan 5")
            && x.contains("the longest request has 2047 rows")
            && x.contains("2048")
    };
    assert!(matches!(&short[..], [x] if told(x)), "{short:?}");
    let long = of([2049, 32]);
    assert!(
        matches!(&long[..], [x] if x.contains("plan 5") && x.contains("2049")),
        "{long:?}"
    );
    assert_eq!(
        open(|t| t.iter_mut().for_each(|t| t.window = None)),
        [""; 0],
        "it reads no kept row"
    );
}

/// **A schedule that may be another one is laid by hand in each of its ways**, at the sizes of the
/// step: each way that no run of these sizes had is told by its name.
#[test]
fn each_way_to_lay_a_schedule_is_asked_or_told() {
    let of = |all: Vec<Try>| open(|t| *t = [vec![run(3, 1)], all].concat());
    let laid = |ways: &[&str]| -> Vec<Try> {
        [scheduled(None)]
            .into_iter()
            .chain(ways.iter().map(|w| scheduled(Some(w))))
            .collect()
    };
    assert_eq!(of(laid(&LAID_WAYS)), [""; 0]);
    for (k, way) in LAID_WAYS.iter().enumerate() {
        let others: Vec<&str> = LAID_WAYS.into_iter().filter(|w| w != way).collect();
        let told =
            |x: &String| x.contains("no run has the schedule laid by hand") && x.ends_with(way);
        let left = of(laid(&others));
        assert!(matches!(&left[..], [x] if told(x)), "{way}: {left:?}");
        // In a step of other sizes it was another schedule.
        let mut all = laid(&LAID_WAYS);
        all[k + 1].sizes = sizes(&[(7, 24), (9, 4096)]);
        let left = of(all);
        assert!(
            left.iter().any(|x| told(x) && x.contains("7=32")),
            "{way}, of other sizes: {left:?}"
        );
    }
    assert_eq!(of(laid(&[])).len(), LAID_WAYS.len());
    let mut fixed = scheduled(None);
    fixed.reached = vec![format!(
        "{MADE_FOR_LAUNCHES}splits: 1 to 7, by the entry facts: fixed"
    )];
    assert_eq!(of(vec![fixed]), [""; 0], "the facts allow no other");
}

/// Without the lines that a changed word of a last page was seen.
fn unseen(t: &mut [Try]) {
    t.iter_mut().for_each(|t| {
        found(t, Check::Memory)
            .caught
            .retain(|x| !x.starts_with(WORD_OF_LAST_PAGE))
    });
}

/// **A changed word of the last page is seen on each GPU that the contract runs on**, or that is
/// told, whether or not a step names the question: one step's word is enough, and another GPU's is
/// no answer. A contract without kept rows has no such page.
#[test]
fn a_changed_word_of_the_last_page_has_to_be_seen() {
    let of = |named: bool, seen: Option<usize>| {
        let left = open(|t| {
            unseen(t);
            let name =
                format!("{WORD_OF_LAST_PAGE}, GPU 0, Pool(0): no row of this step lies there");
            found(&mut t[2], Check::Memory)
                .open
                .extend(named.then_some(name));
            found(&mut t[1], Check::Memory)
                .caught
                .extend(seen.map(last_page_word));
        });
        left.iter()
            .filter(|x| x.contains(WORD_OF_LAST_PAGE) && x.contains("GPU 0"))
            .count()
    };
    for named in [false, true] {
        assert!(
            of(named, None) > 0 && of(named, Some(1)) > 0,
            "named by a step: {named}"
        );
        assert_eq!(of(named, Some(0)), 0, "named by a step: {named}");
    }
    let two = |seen: &[usize]| {
        let left = open(|t| {
            unseen(t);
            for t in t.iter_mut() {
                let second = Ran {
                    rank: 1,
                    ..t.ran[0].clone()
                };
                t.ran.push(second);
            }
            found(&mut t[1], Check::Memory)
                .caught
                .extend(seen.iter().map(|g| last_page_word(*g)));
        });
        left.len()
    };
    assert_eq!([two(&[]), two(&[0]), two(&[1]), two(&[0, 1])], [2, 1, 1, 0]);
    let none = open(|t| {
        unseen(t);
        t.iter_mut().for_each(|t| t.window = None);
    });
    assert_eq!(none, [""; 0], "it reads no kept row");
}

/// **A state that is stored where it was read answers for the last place of its store by the exact
/// values**, all of it in one run. The texts are those of a card's log, of a decode step whose
/// store holds states and no pages. Planted: each condition taken out, and all of them spread over
/// two runs.
#[test]
fn a_state_in_the_last_place_answers_for_a_changed_word() {
    let reached = format!("GPU 0, Pool(1): {LAST_PAGE}");
    let refused = "outputs in place: the outputs 0 as they were are refused in every item";
    let changed = |n: i64| {
        format!("outputs in place: every one of {n} items changed what stood there, and one put back by hand was told")
    };
    let of = |change: &dyn Fn(&mut Vec<Try>)| {
        let left = open(|t| {
            unseen(t);
            t.iter_mut().for_each(|t| t.keeps_pages = false);
            let left = |why: &str| format!("{WORD_OF_LAST_PAGE}, GPU 0, Pool(1): {why}");
            found(&mut t[1], Check::Memory)
                .open
                .push(left("no word that leads there was changed and seen"));
            found(&mut t[2], Check::Memory)
                .open
                .push(left("no row of this step lies there"));
            t[1].reached.push(reached.clone());
            found(&mut t[1], Check::Memory).caught.push(changed(32));
            found(&mut t[1], Check::Values).caught.push(refused.into());
            change(t);
        });
        left.iter()
            .filter(|x| x.contains(WORD_OF_LAST_PAGE))
            .count()
    };
    let without = |t: &mut Try, check, line: &str| found(t, check).caught.retain(|x| x != line);
    assert_eq!(of(&|_| {}), 0);
    type Change<'c> = &'c dyn Fn(&mut Vec<Try>);
    let no: [(&str, Change<'_>); 10] = [
        ("a store of pages", &|t| {
            t.iter_mut().for_each(|t| t.keeps_pages = true)
        }),
        ("not reached", &|t| t[1].reached.clear()),
        ("on another GPU", &|t| {
            t[1].reached = vec![reached.replace("GPU 0", "GPU 1")]
        }),
        ("in another pool", &|t| {
            t[1].reached = vec![reached.replace("(1)", "(2)")]
        }),
        ("not refused", &|t| {
            without(&mut t[1], Check::Values, refused)
        }),
        ("two outputs in place", &|t| {
            without(&mut t[1], Check::Values, refused);
            found(&mut t[1], Check::Values)
                .caught
                .push(refused.replace("outputs 0", "outputs 0 to 1"));
        }),
        ("an item did not change", &|t| {
            without(&mut t[1], Check::Memory, &changed(32));
            found(&mut t[1], Check::Memory).caught.push(changed(31));
        }),
        ("pages beside", &|t| {
            t[1].reached.push(reached.replace("(1)", "(6)"))
        }),
        ("a store past a border", &|t| {
            let border = format!("{WORD_OF_LAST_PAGE}, taken 2 GiB too low, GPU 0, Pool(1): no word that leads there");
            found(&mut t[1], Check::Memory).open.push(border);
        }),
        ("in two runs", &|t| {
            without(&mut t[1], Check::Values, refused);
            found(&mut t[2], Check::Values).caught.push(refused.into());
        }),
    ];
    for (why, change) in no {
        assert!(of(change) > 0, "{why}");
    }
}

/// **A row that fits nowhere in one step is closed by a run of the contract that laid it**, as a
/// word of the vocabulary in a step whose every row is a picture's: by the values check alone, by
/// the row's own name, and where that run is right and saw its planted mistakes.
#[test]
fn a_row_that_fits_nowhere_is_closed_by_a_run_that_laid_it() {
    let row = |name: &str| format!("{OF_A_ROW}{name}: judged at the items that take it");
    let of = |change: &dyn Fn(&mut [Try])| {
        let said = after(|_, t| {
            let left = "last-word: port 0: 63 is not in 64 to 67, which the plan's facts allow at this item";
            found(&mut t[1], Check::Values)
                .open
                .push(format!("{OF_A_ROW}{left}"));
            change(t);
        });
        said.open.len()
    };
    assert_eq!(of(&|_| {}), 1);
    assert_eq!(
        of(&|t| found(&mut t[0], Check::Values).asked.push(row("last-word"))),
        0
    );
    assert_eq!(
        of(&|t| found(&mut t[0], Check::Memory).asked.push(row("last-word"))),
        1,
        "another check"
    );
    assert_eq!(
        of(&|t| found(&mut t[0], Check::Values).asked.push(row("a-word"))),
        1,
        "another row"
    );
    assert_eq!(
        of(&|t| found(&mut t[1], Check::Values).asked.push(row("last-word"))),
        1,
        "its own word"
    );
    for spoil in [
        &(|f: &mut Found| f.caught.clear()) as &dyn Fn(&mut Found),
        &|f| f.faults.push("row 3".into()),
        &|f| f.missed.push("a value: too large".into()),
    ] {
        let spoilt = |t: &mut [Try]| {
            found(&mut t[0], Check::Values).asked.push(row("last-word"));
            spoil(found(&mut t[0], Check::Values));
        };
        assert_eq!(of(&spoilt), 1, "a run that is not whole");
    }
}
