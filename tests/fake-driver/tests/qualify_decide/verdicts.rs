//! What a verdict has, and what changes it.
use super::*;

/// **A right kernel is told as one without a fault, and a fault with its check, its place and its
/// contract**, in the verdict, in the lines of its run and in the last line.
#[test]
fn a_fault_is_told_with_its_place() {
    let clean = after(|_, _| ());
    assert_eq!(
        (clean.word(), clean.lines(&contract()).len()),
        ("NO FAULT", 1),
        "{clean:?}"
    );
    // How much each check compared, in all runs of all contracts: the run of one row has no
    // neighbour.
    let (code, last) = end(&[(contract(), clean)], None, &[]);
    assert_eq!(code, End::NoFault);
    assert!(
        last.starts_with("NO FAULT FOUND; 1 contracts, 0 questions not asked"),
        "{last}"
    );
    assert!(
        last.ends_with("compared: Memory 192, Neighbours 128, Values 192, Graph 192"),
        "{last}"
    );
    let what = "unit 6, item 3, output 0, element 17: 0.5 stored, 0.25 is right";
    let (c, mut t) = (contract(), tries());
    found(&mut t[1], Check::Values).faults.push(what.into());
    let said = verdict(&c, &t);
    let place = format!("Values, plan 5 at 7=32,9=4096: {what}");
    assert_eq!(
        (said.word(), &said.faults[..]),
        ("FAULT", &[place.clone()][..])
    );
    assert_eq!(
        said.lines(&c),
        [
            "FAULT ab12ab12ab12 add+norm".to_string(),
            format!("  FAULT {place}")
        ]
    );
    let lines = run_lines(&c, 1, &t[1]);
    assert_eq!(
        lines[0],
        "RUN ab12ab12ab12 add+norm, plan 5 full at 7=32,9=4096, 32 items"
    );
    assert!(
        lines.contains(&format!("  Values FAULT {what}"))
            && !lines.iter().any(|l| l.contains("both GPUs")),
        "{lines:?}"
    );
    let (code, last) = end(&[(c, said)], None, &[]);
    assert_eq!(code, End::Fault);
    let begins = format!(
        "FAULT in ab12ab12ab12 add+norm, the first: {place}; 1 contracts, 0 questions not asked"
    );
    assert!(last.starts_with(&begins), "{last}");
}

/// Each change is told by its own word and reason.
#[test]
fn each_thing_that_is_wrong_or_missing_is_told() {
    type Change = fn(&mut Contract, &mut Vec<Try>);
    let all: [(&str, &str, Change); 15] = [
        (
            "FAULT",
            "around the step, plan 3 at 7=1,9=4096: a weight has changed",
            |_, t| t[0].around.push("a weight has changed".into()),
        ),
        (
            "FAULT",
            "Graph, plan 5 at 7=24,9=4096: sent again",
            |_, t| {
                found(&mut t[2], Check::Graph)
                    .faults
                    .push("sent again".into())
            },
        ),
        ("BLIND", "did not catch a left-out launch", |_, t| {
            found(&mut t[1], Check::Memory)
                .missed
                .push("a left-out launch".into())
        }),
        ("BLIND", "no other run caught it", |_, t| {
            found(&mut t[1], Check::Memory)
                .idle
                .push("launch 2 left out".into())
        }),
        (
            "BLIND",
            "Neighbours, plan 5 at 7=32,9=4096: no planted fault was tried",
            |_, t| found(&mut t[1], Check::Neighbours).caught.clear(),
        ),
        // What the memory check names beside its planted faults only answers a question.
        (
            "BLIND",
            "Memory, plan 5 at 7=32,9=4096: no planted fault was tried",
            |_, t| {
                found(&mut t[1], Check::Memory).caught = vec![
                format!("{JUNK}: 12 bytes held it, and nothing else came out"),
                "entry fact 3 of event 0 at its edge: 0 <= 0 + 1 * a word of buffer 7 under 0 guards, and one less would break it".into(),
                "its buffers at another address: moved by [-64, 64] bytes, it gives the same 12 bytes".into(),
            ];
            },
        ),
        ("NO FAULT", "compared nothing", |_, t| {
            found(&mut t[0], Check::Graph).compared = 0
        }),
        ("NOT ASKED", "0 answers", |_, t| drop(t[1].answers.pop())),
        ("NOT ASKED", "2 answers", |_, t| {
            t[1].answers.push((Check::Values, good()))
        }),
        ("NO FAULT", "no input is written for it", |_, t| {
            t[1].answers[2].1 = Answer::NotAsked("no input is written for it".into());
        }),
        // One item is an answer for the neighbours alone, and only where there is one: no other
        // full step compared any.
        ("NOT ASKED", "it has 32", |_, t| {
            t[1].answers[1].1 = Answer::OneItem
        }),
        ("NO FAULT", "it has 1", |_, t| {
            t[0].answers[2].1 = Answer::OneItem
        }),
        // A contract that states a value is not done by its memory alone.
        ("NO FAULT", "the contract states one", |_, t| {
            t[1].answers[2].1 = Answer::StatesNoValue
        }),
        (
            "NOT ASKED",
            "two of its runs launched other objects",
            |_, t| t[1].ran[0].digest = "00".repeat(32),
        ),
        ("NOT ASKED", "no step of the run asked it", |_, t| t.clear()),
    ];
    for (word, why, change) in all {
        let said = after(change);
        assert_eq!(said.word(), word, "{why}: {said:?}");
        let lines = said.lines(&contract());
        assert!(lines.iter().any(|l| l.contains(why)), "{why}: {lines:?}");
        // Whatever was not asked is counted in the last line.
        let (code, last) = end(&[(contract(), said)], None, &[]);
        assert!(
            !last.starts_with("NO FAULT FOUND; 1 contracts, 0 questions not asked"),
            "{why}: {last}"
        );
        assert_eq!(code == End::NoFault, word == "NO FAULT", "{why}: {last}");
    }
    // Without a value the memory answers alone.
    let alone = after(|c, t| {
        c.states_value = false;
        t.iter_mut().for_each(|t| {
            (t.answers[1].1, t.answers[2].1) = (Answer::OneItem, Answer::StatesNoValue)
        });
    });
    assert_eq!(
        (alone.word(), alone.lines(&contract()).len()),
        ("NO FAULT", 1),
        "{alone:?}"
    );
}

/// **A check that no kernel ran for is worth nothing, and one that kernels ran for keeps its
/// word**, whoever judges: the file of the calls says it.
#[test]
fn an_answer_without_kernels_is_worth_nothing() {
    assert_eq!(worth(good(), true), good());
    let none = worth(good(), false);
    assert!(
        matches!(&none, Answer::NotAsked(why) if why.starts_with("no kernel runs on this GPU")),
        "{none:?}"
    );
    let said = after(|_, t| {
        t.iter_mut()
            .flat_map(|t| &mut t.answers)
            .for_each(|a| a.1 = none.clone())
    });
    assert_eq!(said.word(), "NOT ASKED");
    assert_eq!(end(&[(contract(), said)], None, &[]).0, End::NotAsked);
}

/// **A question that nobody asked is told once, by name and with why**, and leaves the word of the
/// rest as it is.
#[test]
fn a_question_that_was_not_asked_is_told_once() {
    for (check, open) in [
        (
            Check::Memory,
            "junk in its own pages: cells there that no port names are not filled",
        ),
        (
            Check::Memory,
            "local memory: nothing fills it before a launch",
        ),
        (
            Check::Memory,
            "launch 0 with the pointer in slot 2 moved: NotMoved(Fixed)",
        ),
        (
            Check::Values,
            "bytes that the tape lacks: 64 of them were taken as 0",
        ),
    ] {
        let said = after(|_, t| {
            t[1..]
                .iter_mut()
                .for_each(|t| found(t, check).open.push(open.into()))
        });
        assert_eq!(
            (said.word(), &said.open[..]),
            (
                "NO FAULT",
                &[format!("{check:?}, plan 5 at 7=32,9=4096: {open}")][..]
            )
        );
        let (code, last) = end(&[(contract(), said)], None, &[]);
        assert!(
            code == End::NoFault
                && last.starts_with("NO FAULT FOUND; 1 contracts, 1 questions not asked"),
            "{last}"
        );
    }
}

/// **A table of which no word was ever another one is not asked**, and its contract is told so and
/// not as one without a fault: that was said of six contracts whose facts over words of their own
/// refused every other word. A word that stopped the launches on the way answers no more than a
/// refused one. One word of the table that was seen answers for it in its plan, and in no other: a
/// buffer's number is a plan's own. A table whose words the facts fix owes none, nor do the words
/// of rows that are not there.
#[test]
fn a_table_of_which_no_word_was_changed_is_not_asked() {
    // Try 1 is of plan 5, and `at` the one that saw.
    let with_at = |at: usize, caught: &[&str], open: &[&str]| {
        let said = after(|_, t| {
            found(&mut t[at], Check::Memory)
                .caught
                .extend(caught.iter().map(|x| x.to_string()));
            found(&mut t[1], Check::Memory)
                .open
                .extend(open.iter().map(|x| x.to_string()));
        });
        let (code, last) = end(&[(contract(), said.clone())], None, &[]);
        (said.word(), code, last)
    };
    let with = |caught: &[&str], open: &[&str]| with_at(1, caught, open);
    let refused = "word 3 of buffer 0: NoCandidateFound(16)";
    let (word, code, last) = with(&["word 1 of Value(0, 0): Seen(Word(5))"], &[refused]);
    assert_eq!((word, code), ("NOT ASKED", End::NotAsked), "{last}");
    assert!(
        last.contains("Memory, plan 5: no run went to its end with another word of buffer 0: ")
            && last.contains("1 questions not asked (1 another word in a table)"),
        "{last}"
    );
    let (seen, stopped) = (
        "word 7 of buffer 0: Seen(Beside(1))",
        "word 4 of buffer 0: Stopped(Word(5))",
    );
    assert_eq!(
        with(&[], &[stopped]).0,
        "NOT ASKED",
        "the launches after it were not made"
    );
    assert_eq!(
        with(&[], &[stopped, refused]).0,
        "NOT ASKED",
        "stopped, or refused"
    );
    assert_eq!(
        with(&[seen], &[stopped, refused]).0,
        "NO FAULT",
        "another word of the table was seen"
    );
    assert_eq!(
        with_at(0, &[seen], &[refused]).0,
        "NOT ASKED",
        "seen in another plan, whose buffer 0 is another one"
    );
    for open in [
        "word 3 of buffer 0: FixedByFacts".to_string(),
        format!("word 3 of buffer 0, {SHUT}: NoCandidateFound(4)"),
    ] {
        assert_eq!(with(&[], &[&open]).0, "NO FAULT", "{open}");
    }
    let (_, _, last) = with(
        &[],
        &[
            "entry fact 3 of event 1 at its edge: no point has it",
            "launch 0 with the pointer in slot 2 moved: NotMoved(Edge)",
            "local memory: nothing fills it",
        ],
    );
    assert!(
        last.contains(
            "3 questions not asked (1 a moved pointer, 1 an entry fact at its edge, 1 others)"
        ),
        "{last}"
    );
}

/// An open question is answered by the same check in another run, and by a fault that another check
/// caught in the same run. Another question's name answers nothing, and neither does a run that is
/// not right or saw no planted fault. **No run answers what it left open itself, and a step that
/// leaves a part of its plan unused answers nothing for a full one.**
#[test]
fn an_open_question_is_closed_by_whoever_asked_it() {
    let open = "outputs in place: 512 bytes start as an input";
    let told = |change: &dyn Fn(&mut Vec<Try>)| {
        let said = after(|_, t| {
            // Another full step of the larger plan.
            t.push(t[1].clone());
            found(&mut t[1], Check::Memory).open.push(open.into());
            change(t);
        });
        // This question alone: a run whose check compared nothing is told as one more.
        said.open.iter().filter(|x| x.contains(open)).count()
    };
    for (at, check, caught, left) in [
        (1, Check::Values, "outputs in place: a row left alone", 0),
        (0, Check::Values, "outputs in place: a row left alone", 1),
        (0, Check::Memory, "outputs in place: a row left alone", 0),
        (1, Check::Values, "outputs: a row left alone", 1),
    ] {
        assert_eq!(
            told(&|t| found(&mut t[at], check).caught.push(caught.into())),
            left,
            "{caught} by {check:?} of run {at}"
        );
    }
    let asks = |t: &mut Vec<Try>, at: usize, check| {
        found(&mut t[at], check)
            .asked
            .push("outputs in place: each".into())
    };
    assert_eq!(
        told(&|t| asks(t, 3, Check::Memory)),
        0,
        "it says that it asked it"
    );
    assert_eq!(
        told(&|t| asks(t, 3, Check::Values)),
        1,
        "another check in another run"
    );
    assert_eq!(told(&|t| asks(t, 1, Check::Memory)), 1, "its own word");
    assert_eq!(
        told(&|t| asks(t, 2, Check::Memory)),
        1,
        "a step that leaves a part unused"
    );
    for spoil in [
        &(|f: &mut Found| f.caught.clear()) as &dyn Fn(&mut Found),
        &|f| f.compared = 0,
        &|f| f.faults.push("a byte".into()),
        &|f| f.missed.push("a byte planted".into()),
    ] {
        let spoilt = |t: &mut Vec<Try>| {
            asks(t, 3, Check::Memory);
            spoil(found(&mut t[3], Check::Memory));
        };
        assert_eq!(told(&spoilt), 1, "a run that is not whole answers nothing");
    }
    // The entries are part of the question: a request of 22 pages does not answer for one of 7,500.
    let of = |entries: &str| format!("whole numbers of input 2, index word 0, entries {entries}");
    let asked = |entries: &str| {
        let said = after(|_, t| {
            t.push(t[1].clone());
            found(&mut t[1], Check::Neighbours)
                .open
                .push(format!("{}: one value in the whole step", of("0 to 7500")));
            found(&mut t[3], Check::Neighbours).asked.push(of(entries));
        });
        said.open.len()
    };
    assert_eq!((asked("0 to 7500"), asked("0 to 21")), (0, 1));
}

/// **A graph that kept a table is one question under one name**: a step that saw it answers it for
/// a step whose tables could not show it.
#[test]
fn a_kept_table_that_one_step_saw_is_not_open() {
    let name = "a graph that keeps Shared(\"lens\")";
    let said = |caught: bool| {
        after(|_, t| {
            found(&mut t[2], Check::Graph).open.push(format!(
                "{name}: an entry fact breaks beside the other tables"
            ));
            found(&mut t[1], Check::Graph)
                .caught
                .extend(caught.then(|| name.to_string()));
        })
    };
    assert!(said(true).open.is_empty());
    assert_eq!(said(false).open.len(), 1);
}

/// **A page that one step of the plan had is not told as missed**: the pool's last page, for a
/// contract that reads kept rows, and the last place of a store of values, for every one. A step
/// that says both had it not, and neither another plan's step nor another GPU's page is an answer.
#[test]
fn a_last_page_is_reached_by_one_step_of_the_plan() {
    for (no, yes, of_values) in [
        (NO_LAST_PAGE, LAST_PAGE, false),
        (NO_LAST_PLACE, LAST_PLACE, true),
    ] {
        let gap = |gpu: usize| format!("GPU {gpu}, Pool(0): {no}");
        let page = |gpu: usize| format!("GPU {gpu}, Pool(0): {yes}");
        let told = |change: &dyn Fn(&mut Vec<Try>)| {
            let said = after(|_, t| {
                t[2].gaps.push(gap(0));
                t[1].reached.push(page(0));
                change(t);
            });
            assert_eq!(said.word(), "NO FAULT");
            said.open.len()
        };
        assert_eq!(told(&|_| {}), 0);
        assert_eq!(
            told(&|t| t[1].reached.clear()),
            1,
            "the full step says nothing of it"
        );
        assert_eq!(told(&|t| t[1].gaps.push(gap(0))), 1, "it says both");
        assert_eq!(
            told(&|t| t[1].window = None),
            usize::from(!of_values),
            "it reads no kept row"
        );
        assert_eq!(
            told(&|t| t[2].gaps.push(gap(1))),
            1,
            "nobody has the other GPU's"
        );
        assert_eq!(told(&|t| t[1].plan = 3), 1, "another plan's step");
        assert_eq!(
            told(&|t| t[2].gaps.push("four entry facts".into())),
            1,
            "another gap"
        );
    }
}

/// **The worst is told first**, over all contracts, and the codes are what a script goes by.
#[test]
fn the_worst_is_the_end() {
    let of = |v: Verdict| (contract(), v);
    let clean = || of(after(|_, _| ()));
    let missed = |t: &mut Vec<Try>| found(&mut t[1], Check::Values).missed.push("x".into());
    let fault = of(after(|_, t| {
        missed(t);
        found(&mut t[1], Check::Graph).faults.push("y".into());
    }));
    let blind = of(after(|_, t| missed(t)));
    let none = of(after(|_, t| t.clear()));
    assert_eq!(fault.1.word(), "FAULT");
    assert_eq!(
        end(&[clean(), none.clone(), blind.clone(), fault], None, &[]).0,
        End::Fault
    );
    assert_eq!(
        end(&[clean(), none.clone(), blind], None, &[]).0,
        End::Blind
    );
    assert_eq!(end(&[clean(), none], None, &[]).0, End::NotAsked);
    assert_eq!(end(&[], None, &[]).0, End::NotAsked);
    assert_eq!(
        end(&[clean()], None, &["bad".into()]).0,
        End::Blind,
        "a broken kernel that nothing refused"
    );
    let codes = [
        End::NoFault,
        End::Fault,
        End::Blind,
        End::NotAsked,
        End::Broken,
    ]
    .map(|e| e as i32);
    assert_eq!(codes, [0, 1, 2, 3, 4]);
}

/// **A contract is named by the first digits of its digest or by one of its kernels**, whole.
#[test]
fn a_contract_is_named_by_its_digits_or_a_kernel() {
    let c = contract();
    for (x, is) in [
        ("ab12", true),
        ("ab12ab12ab12", true),
        ("add", true),
        ("norm", true),
        ("add+norm", false),
        ("ad", false),
        ("b12", false),
    ] {
        assert_eq!(c.is_named(x), is, "{x}");
    }
}

/// **Only a unit whose contract the run asks is asked, and of each contract the first one**: for
/// all others nothing of what they read is there. Planted: a broken kernel sought by its contract's
/// number alone stands at such a unit in both cases.
#[test]
fn a_unit_that_is_only_run_is_never_asked() {
    let by_number = |contracts: &[usize]| {
        let mut seen = BTreeSet::new();
        (0..contracts.len())
            .filter(|u| seen.insert(contracts[*u]))
            .collect::<Vec<usize>>()
    };
    // The run leaves out contract 4, whose units come first.
    let contracts = [4, 5, 4, 5];
    assert_eq!(
        asked_units(&contracts, |k| (k == 5).then_some(9)),
        BTreeMap::from([(1, 9)])
    );
    assert_eq!(by_number(&contracts), [0, 1], "unit 0 is only run");
    // Contracts 3 and 7 have one digest, and both are asked.
    let contracts = [3, 7, 3, 8];
    let asked = asked_units(&contracts, |k| Some(if k == 8 { 2 } else { 1 }));
    assert_eq!(asked, BTreeMap::from([(0, 1), (3, 2)]));
    assert_eq!(by_number(&contracts), [0, 1, 3], "unit 1 is only run");
    assert_eq!(asked_units(&contracts, |_| None), BTreeMap::new());
}
