//! A step under a schedule that another unit made, and what a step left around it.
use super::*;

/// **A schedule that could not be laid in a step is told of that step**, and of its runs that
/// follow, though another step had it laid.
#[test]
fn a_schedule_that_one_step_did_not_lay_is_told() {
    let mut t: Vec<Try> = [run(3, 1), scheduled(None)]
        .into_iter()
        .chain(LAID_WAYS.map(|w| scheduled(Some(w))))
        .collect();
    assert!(verdict(&contract(), &t).open.is_empty());
    t.push(scheduled(None));
    let mut gaps = vec![];
    not_laid(&mut gaps, &mut t, "Most: entry fact 3");
    let said = verdict(&contract(), &t);
    assert!(
        matches!(&said.open[..], [x] if x.ends_with("was not laid by hand, Most: entry fact 3")),
        "{said:?}"
    );
    assert_eq!(gaps.len(), 1);
}

/// **Whether a row goes by another one's schedule is answered by the values check alone**, in a run
/// of the same sizes that found all right and saw its planted mistakes.
#[test]
fn anothers_schedule_is_closed_by_right_values_alone() {
    let of = |change: &dyn Fn(&mut Vec<Try>)| {
        let said = after(|_, t| {
            found(&mut t[1], Check::Neighbours)
                .open
                .push(format!("{OTHERS_SCHEDULE}: 28 bytes"));
            change(t);
        });
        // This question alone: a run whose check compared nothing is told as one more.
        said.open
            .iter()
            .filter(|x| x.contains(OTHERS_SCHEDULE))
            .count()
    };
    let asks = |t: &mut Try, check| {
        found(t, check)
            .asked
            .push(format!("{OTHERS_SCHEDULE}: in one of 3 layings"))
    };
    assert_eq!(of(&|_| {}), 1);
    assert_eq!(of(&|t| asks(&mut t[1], Check::Values)), 0);
    assert_eq!(
        of(&|t| asks(&mut t[1], Check::Neighbours)),
        1,
        "no other check answers it"
    );
    assert_eq!(
        of(&|t| asks(&mut t[0], Check::Values)),
        1,
        "nor a step of other sizes"
    );
    for spoil in [
        &(|f: &mut Found| f.caught.clear()) as &dyn Fn(&mut Found),
        &|f| f.compared = 0,
        &|f| {
            f.faults
                .push("row 3 is wrong, laid by hand, Each(1)".into())
        },
        &|f| {
            f.missed
                .push("a value: too large, laid by hand, Each(1)".into())
        },
    ] {
        let spoilt = |t: &mut Vec<Try>| {
            asks(&mut t[1], Check::Values);
            spoil(found(&mut t[1], Check::Values));
        };
        assert_eq!(of(&spoilt), 1, "it is worth what the check found");
    }
}

/// **What the values said by Each stands in the run's own answer**: the question is asked where all
/// of them, and the run's own, are right and saw a mistake. A fault or a missed mistake is told
/// with its laying, one that has no answer is told, and words that the facts fix alike are left
/// open by their name.
#[test]
fn what_the_values_said_by_each_is_told_in_the_runs_answer() {
    let right = || Found {
        compared: 8,
        caught: vec!["a value: too large".into()],
        ..Found::default()
    };
    let asked = |f: &Found| f.asked.iter().any(|x| question(x) == OTHERS_SCHEDULE);
    let of = |own: Found, said: Vec<Found>, fixed| {
        let mut own = own;
        by_each(
            &mut own,
            said.into_iter().map(Answer::Asked).collect(),
            fixed,
        );
        own
    };
    let all = of(right(), vec![right(), right()], 0);
    assert!(
        asked(&all) && all.open.is_empty() && all.compared == 24,
        "{all:?}"
    );
    // The facts fix all words of the step: its own schedule is the only one.
    let fixed = of(right(), vec![], 4);
    assert!(
        asked(&fixed) && fixed.open == [format!("{FIXED_SCHEDULE}: 16 bytes")],
        "{fixed:?}"
    );
    let wrong = Found {
        faults: vec!["row 3 is wrong".into()],
        ..right()
    };
    let told = of(right(), vec![right(), wrong], 0);
    assert!(
        !asked(&told) && told.faults == ["row 3 is wrong, laid by hand, Each(1)"],
        "{told:?}"
    );
    let blind = Found {
        missed: vec!["a value: too large".into()],
        caught: vec![],
        ..right()
    };
    let told = of(right(), vec![blind], 0);
    assert!(
        !asked(&told) && told.missed == ["a value: too large, laid by hand, Each(0)"],
        "{told:?}"
    );
    for poor in [
        Found {
            compared: 0,
            ..right()
        },
        Found {
            caught: vec![],
            ..right()
        },
    ] {
        assert!(!asked(&of(poor.clone(), vec![right()], 0)), "the run's own");
        assert!(!asked(&of(right(), vec![poor], 0)), "one by Each");
    }
    let open = Found {
        open: vec!["a number: 3".into()],
        ..right()
    };
    assert_eq!(
        of(open.clone(), vec![open.clone(), open], 0).open,
        ["a number: 3"],
        "once"
    );
    let mut own = right();
    by_each(
        &mut own,
        vec![
            Answer::NotAsked("a word of its own".into()),
            Answer::Asked(right()),
        ],
        0,
    );
    assert!(!asked(&own) && own.compared == 16, "{own:?}");
    let [left] = &own.open[..] else {
        panic!("{own:?}")
    };
    // Not under the question's own name, which another run of these sizes may answer.
    assert!(
        question(left) != OTHERS_SCHEDULE && left.contains("Each(0): the values check said"),
        "{left}"
    );
}

/// **A broken kernel is held against the right one under the same schedule**: the step's own, not
/// the last one laid by hand.
#[test]
fn a_broken_kernel_is_held_against_the_steps_own_schedule() {
    let mut t: Vec<Try> = [scheduled(None)]
        .into_iter()
        .chain(LAID_WAYS.map(|w| scheduled(Some(w))))
        .collect();
    found(&mut t[0], Check::Values)
        .missed
        .push("a wrong kernel".into());
    let right = by_the_steps_own_schedule(&t).expect("a run");
    assert_eq!(right.reached.len(), 1);
    let told = [(
        Check::Values,
        Answer::Asked(Found {
            faults: vec!["row 3 is wrong".into()],
            ..Found::default()
        }),
    )];
    assert!(
        !refused(Some(right), &told).1,
        "the values check was not whole there"
    );
    assert!(
        refused(t.last(), &told).1,
        "and it was under the schedule laid last"
    );
}

/// **What the right kernels' step left wrong around it is told of each of its runs**: a broken
/// kernel is refused by none of them then.
#[test]
fn what_a_step_left_around_it_is_against_each_of_its_runs() {
    let mut t: Vec<Try> = [scheduled(None)]
        .into_iter()
        .chain(LAID_WAYS.map(|w| scheduled(Some(w))))
        .collect();
    let told = [(
        Check::Values,
        Answer::Asked(Found {
            faults: vec!["row 3 is wrong".into()],
            ..Found::default()
        }),
    )];
    assert!(refused(by_the_steps_own_schedule(&t), &told).1);
    // Of a step before it nothing is said.
    left_around(&mut t[1..], &["a page has changed".into()]);
    assert!(refused(by_the_steps_own_schedule(&t), &told).1);
    t.push(scheduled(None));
    let own = t.len() - 1;
    t.push(scheduled(Some("Turns")));
    left_around(&mut t[own..], &["a page has changed".into()]);
    assert!(
        !refused(by_the_steps_own_schedule(&t), &told).1,
        "the step's own run is not whole"
    );
}
