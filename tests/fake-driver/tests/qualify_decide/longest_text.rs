//! **A contract that goes by a request's length is asked whole only with the longest text**: an
//! answer without it is no yes.
use super::*;

/// The last row that a request can have, of 2,048 on pages of 16: none uses the last page.
const LAST: u64 = 2032;

/// The runs of a contract whose steps have texts of `rows` rows, of 2,048 that the table has for
/// one.
fn of(rows: [u64; 3]) -> Vec<Try> {
    let with = |rows| (Some((rows, 2048)), windows::is_the_longest(rows, 2048, 16));
    let of = |(t, (window, longest_text))| Try {
        window,
        longest_text,
        ..t
    };
    tries().into_iter().zip(rows.map(with)).map(of).collect()
}

/// **The longest text ends a page before the table does**: 131,056 rows of 131,072, as the servers'
/// own steps have it; a page less is not the longest, nor is any in a pool that is too small for
/// it.
#[test]
fn the_longest_text_ends_a_page_before_the_table() {
    let is = |had| windows::is_the_longest(had, 131_072, 16);
    assert!(is(131_056) && is(131_072) && !is(131_055) && !is(30_661));
    assert!(
        !windows::is_the_longest(0, 16, 16),
        "a table of one page has no such text"
    );
}

/// **A step with texts of many lengths is asked what a kernel reads and its numbers, and stands for
/// no full step**: a fault there counts, its two answers are enough of it, and a contract that has
/// such steps alone, by `--windows lengths`, says what the command left out. An answer that such a
/// step owes and does not give is told.
#[test]
fn a_step_of_many_lengths_owes_two_answers() {
    let c = contract();
    let of_lengths = |t: Try| Try {
        part: true,
        lengths: true,
        longest_text: false,
        answers: t
            .answers
            .into_iter()
            .filter(|(c, _)| decide::OF_LENGTHS.contains(c))
            .collect(),
        ..t
    };
    let [one, _] = [run(3, 1), run(5, 32)];
    let mut with = tries();
    assert_eq!(verdict(&c, &with).word(), "NO FAULT");
    with.push(of_lengths(run(5, 32)));
    let said = verdict(&c, &with);
    assert_eq!(said.word(), "NO FAULT", "{said:?}");
    assert!(said.left_out.is_empty());

    // It cannot fill in for the full steps.
    let part = [Try { part: true, ..one }, of_lengths(run(5, 32))];
    assert_eq!(verdict(&c, &part).word(), "NOT ASKED");

    // Its fault is the contract's, and an answer that is not there is no yes.
    let last = |t: &mut Vec<Try>| t.len() - 1;
    let mut wrong = with.clone();
    let at = last(&mut wrong);
    let Some((_, Answer::Asked(f))) = wrong[at].answers.iter_mut().find(|a| a.0 == Check::Values)
    else {
        panic!("numbers")
    };
    f.faults.push("row 257 is wrong".into());
    assert_eq!(verdict(&c, &wrong).word(), "FAULT");
    let mut short = with.clone();
    let at = last(&mut short);
    short[at].answers.pop();
    assert_eq!(verdict(&c, &short).word(), "NOT ASKED");

    // Such steps alone.
    let alone = verdict(&c, &with[3..]);
    assert_eq!(alone.word(), "NO FAULT", "{alone:?}");
    assert_eq!(
        alone.left_out,
        [Check::Neighbours, Check::Graph].into_iter().collect()
    );
    assert!(alone.open.iter().any(|x| x.contains(NO_LONGEST_TEXT)));

    // The command had them asked for all: then each owes every answer, and a fault of the graph
    // counts.
    let all = |t: Try| Try {
        part: true,
        lengths: true,
        ..t
    };
    let mut every = vec![all(run(3, 1)), all(run(5, 32))];
    let said = verdict(&c, &every);
    assert_eq!(said.word(), "NO FAULT", "{said:?}");
    assert!(said.left_out.is_empty());
    let graph = every[1].answers.iter().position(|a| a.0 == Check::Graph);
    let (_, gone) = every[1].answers.remove(graph.expect("a graph"));
    assert_eq!(verdict(&c, &every).word(), "NOT ASKED");
    let Answer::Asked(mut found) = gone else {
        panic!("a graph")
    };
    found.faults.push("the graph leaves other bytes".into());
    every[1].answers.push((Check::Graph, Answer::Asked(found)));
    assert_eq!(verdict(&c, &every).word(), "FAULT");
}

/// **A plan has a step whose longest text ends its page, and one whose longest text ends inside a
/// page**: 131,056 rows, and half a page less. So a contract that gives the rows of whole pages to
/// one kernel and those behind them to another is asked for both beside such a text. A request
/// alone has the two as well: there every row of the step is its own. A plan of one row for a
/// request alone has the first of them; its one row is one kernel's.
#[test]
fn the_longest_text_ends_a_page_in_one_step_and_not_in_another() {
    for (cells, most) in [(16, 131_056), (64, 131_008)] {
        let of = |size| {
            let taken = windows::taken(&[(size, true)], false, true, (40_000, cells, most));
            let long = taken
                .iter()
                .filter_map(|(step, _, ends)| windows::grown(step, *ends, most, 40_000, cells, 0));
            long.map(|step| (step.rows(), *step.requests.last().expect("a request")))
                .collect::<Vec<_>>()
        };
        for (size, all, part) in [
            ((1, 1024), 1024, 768),
            ((32, 1024), 1024, 768),
            ((1, 2048), 2048, 1536),
        ] {
            let [(a, (ends, before)), (b, (inside, from))] = of(size)[..] else {
                panic!("{size:?}: {:?}", of(size))
            };
            assert_eq!(
                (a, b, ends, inside),
                (all, part, most, most - cells / 2),
                "{size:?} on pages of {cells}"
            );
            // Rows of the step stand on both sides of the last whole page's end.
            let whole = inside / cells * cells;
            assert!(
                ends % cells == 0 && before < ends && from < whole && whole < inside,
                "{size:?}: {before}, {from}"
            );
        }
        assert_eq!(
            of((1, 1)).into_iter().map(|x| x.1).collect::<Vec<_>>(),
            [(most, most - 1)]
        );
        // Without the further steps, as `--steps full` has it, nothing asks for the rows behind the
        // last whole page.
        let full = windows::taken(&[((1, 1024), true)], false, false, (40_000, cells, most));
        assert!(
            full.iter()
                .all(|x| x.2 != windows::Longest::EndsInside && x.1.is_some()),
            "{full:?}"
        );
    }
}

fn ends(said: &Verdict) -> End {
    end(&[(contract(), said.clone())], None, &[]).0
}

/// **A kernel that is right for each short text and wrong at the longest**: with that step it is a
/// fault, and without it nobody says that there is none.
#[test]
fn a_kernel_that_is_wrong_beyond_some_length_never_passes() {
    let mut all = of([300, LAST, 300]);
    found(&mut all[1], Check::Values)
        .faults
        .push("large, request 1's last row, item 1: too far".into());
    let said = verdict(&contract(), &all);
    assert_eq!(
        (said.word(), ends(&said)),
        ("FAULT", End::Fault),
        "{said:?}"
    );
    all.remove(1);
    for all in [all, of([300, 1900, 300])] {
        let said = verdict(&contract(), &all);
        assert_eq!(
            (said.word(), ends(&said)),
            ("NOT ASKED", End::NotAsked),
            "{said:?}"
        );
        assert!(
            said.unasked
                .iter()
                .any(|x| x.starts_with(NO_LONGEST_TEXT) && x.contains("of 2048")),
            "{said:?}"
        );
    }
    assert_eq!(
        ends(&verdict(&contract(), &of([300, LAST, 300]))),
        End::NoFault
    );
}

/// **The step with the longest text has to have a whole answer of each check that the command
/// asks**, the values with every set of made numbers at that text.
#[test]
fn the_longest_text_wants_each_check_and_each_set_of_numbers() {
    let after = |change: &dyn Fn(&mut Try)| {
        let mut all = of([300, LAST, 300]);
        change(&mut all[1]);
        verdict(&contract(), &all)
    };
    let not = |t: &mut Try, check: Check, why: &str| {
        t.answers
            .iter_mut()
            .filter(|a| a.0 == check)
            .for_each(|a| a.1 = Answer::NotAsked(why.into()));
    };
    let line = |said: &Verdict, x: &str| {
        said.unasked
            .iter()
            .any(|l| l.starts_with(NO_LONGEST_TEXT) && l.contains(x))
    };
    for check in CHECKS {
        let said = after(&|t| not(t, check, "no room"));
        assert!(
            line(&said, &format!("{check:?}")) && line(&said, "no room"),
            "{check:?}: {said:?}"
        );
    }
    let sets = format!("{SETS_AT_THE_LONGEST}: not large, of 64 numbers");
    let said = after(&|t| found(t, Check::Values).open.push(sets.clone()));
    assert!(
        ends(&said) == End::NotAsked && line(&said, "not large"),
        "{said:?}"
    );
    // What the command leaves out is told beside the word, and is not owed here.
    let mut all = of([300, LAST, 300]);
    all.iter_mut().for_each(|t| not(t, Check::Graph, LEFT_OUT));
    assert_eq!(ends(&verdict(&contract(), &all)), End::NoFault);
}

/// A contract without kept rows has no such question, and a run with a broken kernel, which takes
/// one full step, is not judged by it.
#[test]
fn who_has_no_such_question() {
    let none: Vec<Try> = of([300; 3])
        .into_iter()
        .map(|t| Try { window: None, ..t })
        .collect();
    assert_eq!(ends(&verdict(&contract(), &none)), End::NoFault);
    let said = verdict(&contract(), &of([300; 3])).of_one_step();
    assert_eq!(ends(&said), End::NoFault, "{said:?}");
    assert!(
        said.open.iter().any(|x| x.starts_with(NO_LONGEST_TEXT)),
        "it is told: {said:?}"
    );
}
