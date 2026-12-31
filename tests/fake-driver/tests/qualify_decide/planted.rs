//! Broken kernels and planted mistakes: who refuses them.
use super::*;

/// A broken kernel is refused by a fault that a check tells, and only where that very check was
/// whole on the right kernel.
#[test]
fn a_broken_kernel_is_refused_by_a_fault_alone() {
    let Answer::Asked(clean) = good() else {
        panic!("asked")
    };
    let faulty = Answer::Asked(Found {
        faults: vec!["row 3 follows row 4".into()],
        ..clean.clone()
    });
    let blind = Answer::Asked(Found {
        missed: vec!["a byte planted: Unwritten".into()],
        ..clean.clone()
    });
    let nothing = Answer::Asked(Found {
        compared: 0,
        ..clean
    });
    let right = |neighbours: Answer, around: Vec<String>| Try {
        around,
        answers: vec![(Check::Memory, good()), (Check::Neighbours, neighbours)],
        ..run(3, 1)
    };
    let broken = [(Check::Memory, good()), (Check::Neighbours, faulty.clone())];
    let by = vec!["Neighbours: row 3 follows row 4".to_string()];
    assert_eq!(
        refused(Some(&right(good(), vec![])), &broken),
        (by.clone(), true)
    );
    // Memory was whole on the right kernel, and it is not the one that told the fault.
    for not_whole in [
        faulty,
        blind.clone(),
        nothing,
        Answer::OneItem,
        Answer::NotAsked("left out".into()),
    ] {
        assert_eq!(
            refused(Some(&right(not_whole.clone(), vec![])), &broken),
            (by.clone(), false),
            "{not_whole:?}"
        );
    }
    assert_eq!(
        refused(Some(&right(good(), vec!["a stray byte".into()])), &broken),
        (by.clone(), false)
    );
    assert_eq!(refused(None, &broken), (by, false));
    let none = [
        (Check::Memory, blind),
        (Check::Neighbours, Answer::OneItem),
        (Check::Graph, Answer::StatesNoValue),
    ];
    assert_eq!(
        refused(Some(&right(good(), vec![])), &none),
        (vec![], false)
    );
}

/// **A planted fault that shows nothing at one size is asked of the others**: a launch without
/// work, a pointer without a number, an exit fact that speaks of nothing where a request has
/// nothing left. A word of a table that nobody missed is told at once.
#[test]
fn an_exit_fact_may_be_idle_at_a_size() {
    for told in [
        "launch 1 left out",
        "launch 0 with the pointer in slot 2 moved: Blind(None)",
        "an exit fact broken by hand: [8, 9, 10] of 11 still hold",
    ] {
        assert!(decide::may_be_idle(told), "{told}");
    }
    assert!(!decide::may_be_idle("word 3 of table.1: Blind(None)"));
}

/// **A planted fault that changes nothing in one step has to be caught in another**, by the same
/// check and under the same name, whatever stands after that. Idle in every step, or missed in one,
/// it is blind there.
#[test]
fn what_is_idle_in_one_step_is_caught_in_another() {
    for (check, idle, caught) in [
        (Check::Memory, "launch 2 left out", "launch 2 left out"),
        (
            Check::Memory,
            "launch 0 with the pointer in slot 2 moved: Blind(None)",
            "launch 0 with the pointer in slot 2 moved: Seen(256)",
        ),
        (
            Check::Memory,
            "an exit fact broken by hand: [8, 9, 10] of 11 still hold",
            decide::EXIT_FACT,
        ),
        (
            Check::Neighbours,
            "each row with the next one's whole numbers",
            "each row with the next one's whole numbers",
        ),
        (
            Check::Neighbours,
            "a pointer to the rows moved by one row, in launch 3",
            "a pointer to the rows moved by one row, in launch 3",
        ),
        (
            Check::Values,
            "a later row's key: it cannot be made here",
            "a later row's key: by large",
        ),
    ] {
        let of = |change: &dyn Fn(&mut Vec<Try>)| {
            let said = after(|_, t| {
                found(&mut t[1], check).idle.push(idle.into());
                change(t);
            });
            assert!(
                said.word() != "BLIND" || said.blind.iter().any(|x| x.contains(question(idle))),
                "{said:?}"
            );
            said.word()
        };
        assert_eq!(
            of(&|t| found(&mut t[2], check).caught.push(caught.into())),
            "NO FAULT",
            "{idle}"
        );
        assert_eq!(of(&|_| {}), "BLIND", "{idle}: nobody caught it");
        assert_eq!(
            of(&|t| found(&mut t[2], check).idle.push(idle.into())),
            "BLIND",
            "{idle}: idle in both"
        );
        assert_eq!(
            of(&|t| found(&mut t[2], check).missed.push(caught.into())),
            "BLIND",
            "{idle}: missed in the other"
        );
        let twice = |t: &mut Vec<Try>| {
            found(&mut t[2], check).caught.push(caught.into());
            found(
                &mut t[0],
                if check == Check::Neighbours {
                    Check::Memory
                } else {
                    check
                },
            )
            .missed
            .push(caught.into());
        };
        assert_eq!(
            of(&twice),
            "BLIND",
            "{idle}: a miss counts whatever another step saw"
        );
        let other = if check == Check::Graph {
            Check::Values
        } else {
            Check::Graph
        };
        assert_eq!(
            of(&|t| found(&mut t[2], other).caught.push(caught.into())),
            "BLIND",
            "{idle}: another check"
        );
    }
}

/// **A broken kernel in a right one's place for the whole run** has to be told as a fault: where
/// none is found the checks are blind, though nothing else is wrong.
#[test]
fn a_planted_kernel_that_nobody_tells_is_a_blind_run() {
    let (c, what) = (contract(), Some("bad.manifest:bad.hsaco"));
    let clean = after(|_, _| ());
    assert_eq!(
        end(&[(c.clone(), clean.clone())], None, &[]).0,
        End::NoFault
    );
    let (code, last) = end(&[(c.clone(), clean)], what, &[]);
    assert!(
        code == End::Blind && last.contains("bad.hsaco stood in the place of the right kernel"),
        "{last}"
    );
    let told = after(|_, t| {
        found(&mut t[1], Check::Values)
            .faults
            .push("row 3 is wrong".into())
    });
    assert_eq!(end(&[(c, told)], what, &[]).0, End::Fault);
}

/// **Each launch's planted fault has to be caught**, since each may have the rows of its own
/// requests: where only the first one's is, the contract is blind by the other one's name.
#[test]
fn a_planted_fault_that_one_launch_caught_says_nothing_of_another() {
    let of = |launch: usize| format!("a pointer to the rows moved by one row, in launch {launch}");
    let said = |second: bool| {
        after(|_, t| {
            found(&mut t[1], Check::Neighbours)
                .idle
                .extend([of(1), of(3)]);
            found(&mut t[2], Check::Neighbours).caught.push(of(1));
            if second {
                found(&mut t[2], Check::Neighbours).caught.push(of(3));
            }
        })
    };
    assert_eq!(said(true).word(), "NO FAULT");
    let one = said(false);
    assert_eq!(one.word(), "BLIND");
    assert!(
        one.blind.iter().all(|x| x.contains(&of(3))) && !one.blind.is_empty(),
        "{one:?}"
    );
}
