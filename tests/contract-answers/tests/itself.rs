//! **The comparison itself**, before it judges anything: green on a contract against itself, red on
//! each number changed by one, on each list and name changed, and an error where nothing was
//! compared. The cases are C1 to C6 of `CASES.md`.
#![allow(
    clippy::expect_used,
    clippy::panic,
    clippy::unwrap_used,
    reason = "a test: a broken setup must stop it"
)]
use coral_plan_schema::declared::DeclaredWire;
use coral_test_contract_answers::offers::*;
use coral_test_contract_answers::*;

/// One size that each row takes.
const SIZE: [i64; 3] = [8, 8, 64];

/// The contract that is asked here.
const NAME: &str = "H100/kv_write";

/// What stands beside a declaration where a test holds declarations alone.
const BESIDE: &str = "BesideWire { once: Ok(0) }";

fn kv_write() -> &'static ContractText {
    let mut all = contracts::ALL.iter();
    all.find(|t| name_of(t) == NAME)
        .expect("the H100 has the contract")
}

fn declared(row: u64) -> DeclaredWire {
    (kv_write().2)(row, &SIZE).expect("the contract takes the size")
}

/// What `kv_write` said at [`SIZE`] alone, at each row.
fn at_one_size() -> SaidContract {
    let asked = (0..kv_write().3).map(|row| AskedRow {
        row,
        args: SIZE.to_vec(),
        answer: Some(ContractAnswer::of("H100", declared(row), BESIDE.into())),
    });
    SaidContract {
        name: NAME.into(),
        rows: kv_write().3,
        text: text_of(NAME),
        most: None,
        asked: asked.collect(),
        offers: Offers::new(),
    }
}

/// The judge where the new side is the contract itself, each answer changed by `edit`.
fn with(edit: &dyn Fn(&mut DeclaredWire)) -> ContractVerdict {
    judge(&at_one_size(), &text_of(NAME), |row, args| {
        Ok((kv_write().2)(row, args).map(|mut x| {
            edit(&mut x);
            ContractAnswer::of("H100", x, BESIDE.into())
        }))
    })
}

#[test]
fn c1_c6_a_contract_is_equal_to_itself() {
    let old = said(kv_write()).expect("each row has an answer");
    let v = judge(&old, &text_of(NAME), |row, args| ask(kv_write(), row, args));
    println!("C1 {}", v.told(3));
    assert!(v.green(), "{}", v.told(3));
    assert_eq!(v.rows, (4, 4));
    assert_eq!((v.as_written, v.whole), (v.answers, v.answers));
    // Of the sizes that the text takes and a start does not, as no page at all, there is no
    // ContractData: they are counted apart.
    assert!(v.data.0 == v.data.1 && v.data.0 >= 16 && v.data.1 <= v.answers);
    // Both kinds of answer were seen, and all that was asked was counted.
    assert_eq!(v.answers + v.both_refuse, old.asked.len());
    assert!(v.answers >= 16 && v.both_refuse >= 16 && v.bytes > 0);
    // A page over the most of the pool is among the sizes, for the two kinds of page.
    for most in [1 << 27, 1 << 25] {
        let past = |a: &&AskedRow| a.answer.is_none() && a.args.get(2) == Some(&most);
        assert!(old.asked.iter().any(|a| past(&a)), "{most} pages");
    }
}

#[test]
fn c2_each_number_changed_by_one_is_red_at_its_place() {
    let mut seen = 0;
    for row in 0..kv_write().3 {
        let old = declared(row);
        let before = places(&format!("{old:?}"));
        // The numbers as the printed text has them, found without the visitor that changes them.
        let printed: Vec<&PrintedPlace> = before
            .iter()
            .filter(|p| p.value.parse::<i128>().is_ok())
            .collect();
        assert_eq!(
            printed.len(),
            numbers(&old),
            "row {row}: a number is not visited"
        );
        let whole = ContractAnswer::of("H100", old.clone(), BESIDE.into());
        let nth: Vec<usize> = (0..printed.len()).collect();
        let faults: Vec<String> = each(&nth, |&at| {
            let place = &printed[at].path;
            let new = change(&old, at);
            let after = places(&format!("{new:?}"));
            let moved: Vec<&PrintedPlace> = before
                .iter()
                .zip(&after)
                .filter(|(x, y)| x != y)
                .map(|(x, _)| x)
                .collect();
            let new = ContractAnswer::of("H100", new, BESIDE.into());
            let one = after.len() == before.len() && moved.len() == 1 && moved[0].path == *place;
            let red = new.whole != whole.whole && !parted(&whole.whole, &new.whole).is_empty();
            (!one || !red || new.written == whole.written).then(|| format!("row {row}, {place}"))
        })
        .into_iter()
        .flatten()
        .collect();
        assert!(faults.is_empty(), "not red at their place: {faults:?}");
        seen += printed.len();
    }
    println!("C2 {seen} of {seen} numbers changed by one, each red at its own place");
    assert!(seen > 1_000);
}

/// A change and the place where it has to be red.
type Case = (&'static str, fn(&mut DeclaredWire), &'static str);

#[test]
fn c3_c4_each_list_and_name_is_held() {
    let cases: [Case; 15] = [
        (
            "a launch's last argument left out",
            |x| drop(x.contract.events[0].launches[0].args.pop()),
            "contract.events[0].launches[0].args[15]",
        ),
        (
            "two arguments exchanged",
            |x| x.contract.events[0].launches[0].args.swap(0, 1),
            "contract.events[0].launches[0].args[0]",
        ),
        (
            "a read left out",
            |x| drop(x.contract.events[0].reads.pop()),
            "contract.events[0].reads",
        ),
        (
            "a write left out",
            |x| drop(x.contract.events[0].writes.pop()),
            "contract.events[0].writes",
        ),
        (
            "a fact asked left out",
            |x| drop(x.contract.events[0].int_pre.pop()),
            "contract.events[0].int_pre",
        ),
        (
            "a guard of an output left out",
            |x| drop(x.contract.outputs[0].view.guards.pop()),
            "contract.outputs[0].view.guards",
        ),
        (
            "a port left out",
            |x| drop(x.contract.inputs.pop()),
            "contract.inputs",
        ),
        (
            "two outputs exchanged",
            |x| x.contract.outputs.swap(0, 1),
            "contract.outputs[0]",
        ),
        (
            "two bounds exchanged",
            |x| x.contract.outputs[0].view.bounds.swap(1, 2),
            "contract.outputs[0].view.bounds",
        ),
        (
            "an operation by another name",
            |x| x.ops[0].0 = "coral/other",
            "ops[0]",
        ),
        ("two operations exchanged", |x| x.ops.swap(0, 1), "ops[0]"),
        ("another build", |x| x.builds[0] = "another", "builds[0]"),
        (
            "a buffer by another name",
            |x| x.buffers[0].name = "another",
            "buffers[0].name",
        ),
        (
            "a parameter by another name",
            |x| x.params[0].name = "another",
            "params[0].name",
        ),
        (
            "a parameter without a range",
            |x| x.params[0].range = None,
            "params[0].range",
        ),
    ];
    for (what, edit, at) in cases {
        let v = with(&edit);
        assert_eq!(v.rows, (0, 4), "{what}: {}", v.told(1));
        assert!(v.parts_at(at), "{what} is not told at {at}: {}", v.told(1));
        println!("C3/C4 red, {what}: {}", v.faults[0].parted[0]);
    }
}

/// Facts are a set: another order is equal for a start, and told apart from equal as written.
#[test]
fn facts_in_another_order_are_equal_and_told_apart() {
    let v = with(&|x| x.contract.events[0].int_pre.reverse());
    assert!(v.green(), "{}", v.told(1));
    assert_eq!((v.whole, v.as_written), (4, 0));
}

#[test]
fn c5_nothing_compared_is_an_error() {
    let itself = |row, _: &[i64]| {
        Ok(at_one_size()
            .asked
            .into_iter()
            .find(|a| a.row == row)
            .and_then(|a| a.answer))
    };
    let none = SaidContract {
        rows: 0,
        asked: vec![],
        ..at_one_size()
    };
    let v = judge(&none, &text_of(NAME), itself);
    assert!(!v.green() && v.parts_at(NO_ROWS));
    let no_answer = SaidContract {
        asked: vec![],
        ..at_one_size()
    };
    let v = judge(&no_answer, &text_of(NAME), itself);
    assert!(!v.green() && v.parts_at(NO_ANSWER));
    // One row more than has an answer.
    let v = judge(
        &SaidContract {
            rows: 5,
            ..at_one_size()
        },
        &text_of(NAME),
        itself,
    );
    assert!(!v.green() && v.rows == (4, 5) && v.parts_at(NO_ANSWER));
}

/// An answer, or a refusal, of one side alone is red, and a panic is.
#[test]
fn c6_an_answer_of_one_side_alone_is_red() {
    let old = said(kv_write()).expect("each row has an answer");
    let always = ContractAnswer::of("H100", declared(0), BESIDE.into());
    let v = judge(&old, &text_of(NAME), |_, _| Ok(Some(always.clone())));
    assert!(!v.green() && v.parts_at(TAKES));
    let v = judge(&old, &text_of(NAME), |_, _| Ok(None));
    assert!(!v.green() && v.parts_at(REFUSES) && v.answers > 0);
    let v = judge(&old, &text_of(NAME), |_, _| Err(Panicked));
    assert!(!v.green() && v.parts_at(PANICS));
}

#[test]
fn a_file_reads_as_it_was_written_and_a_cut_one_is_refused() {
    let mut one = at_one_size();
    one.offers = [((0, vec![4, 2, 1]), true), ((3, vec![]), false)].into();
    let all = vec![said(kv_write()).expect("each row has an answer"), one];
    let text = file::written(&all);
    assert_eq!(file::read(&text), Ok(all));
    let lines: Vec<&str> = text.lines().collect();
    for cut in [0, 1, lines.len() / 2, lines.len() - 1] {
        assert!(file::read(&lines[..cut].join("\n")).is_err(), "{cut} lines");
    }
    // A line taken from the middle.
    let mut less = lines.clone();
    less.remove(3);
    assert!(file::read(&(less.join("\n") + "\n")).is_err());
    assert!(file::read(&text[..text.len() - 1]).is_err());
}

/// A size that a catalog had and has no more is told where the old side could be built there. One
/// that nothing was ever built of stands apart, and one that nobody offered is not missed.
#[test]
fn c7_a_size_that_is_offered_no_more_is_told() {
    let own = said(kv_write()).expect("each row has an answer");
    let mut old = offers(
        kv_write(),
        own.most.as_deref(),
        &own.asked,
        &Offers::new(),
        WHOLE,
    );
    let built = |row: u64, args: &[i64]| is_built(kv_write(), row, args);
    let still = held(&old, |row, args| is_offered(NAME, row, args), built);
    assert!(
        still.gone.is_empty() && still.never_built.is_empty(),
        "{still:?}"
    );
    assert_eq!(still.asked, old.len());
    // Each row at 4,096 rows of 32 requests, with the least pages and with the most.
    let at = |args: &[i64]| args[..2] == [4_096, 32];
    let there = old.keys().filter(|(_, args)| at(args)).count();
    assert_eq!(there, 2 * 4, "of {} sizes", old.len());
    let refusing = |old: &Offers| {
        held(
            old,
            |row, args| !at(args) && is_offered(NAME, row, args),
            built,
        )
    };
    let less = refusing(&old);
    assert_eq!((less.gone.len(), less.never_built.len()), (there, 0));
    assert!(less.gone.iter().all(|g| at(&g.args)));
    println!(
        "C7 red, {there} of {} sizes gone: {:?}",
        less.asked, less.gone[0]
    );
    // Offered still, and refused when the contract is built.
    let late = held(
        &old,
        |row, args| is_offered(NAME, row, args),
        |row, args| !at(args) && built(row, args),
    );
    assert_eq!((late.gone.len(), late.never_built.len()), (there, 0));
    // The same sizes, had the first form offered them and never been built there.
    old.iter_mut()
        .for_each(|((_, args), built)| *built = !at(args));
    let less = refusing(&old);
    assert_eq!((less.gone.len(), less.never_built.len()), (0, there));
}

/// Each thing that a contract says beside its declaration, changed alone, is red at its name.
#[test]
fn c4_what_stands_beside_the_declaration_is_held() {
    let old = said(kv_write()).expect("each row has an answer");
    let red = |name: &str, from: &str, to: &str| {
        let v = judge(&old, &text_of(NAME), |row, args| {
            Ok(ask(kv_write(), row, args)?.map(|a| ContractAnswer {
                beside: a.beside.replacen(from, to, 1),
                ..a
            }))
        });
        let at = format!("beside.{name}");
        assert!(!v.green() && v.parts_at(&at), "{name}: {}", v.told(1));
        println!("C4 red, beside, {name}: {}", v.faults[0].parted[0]);
    };
    for name in [
        "ops", "copies", "keyed", "keys", "formats", "once", "origin",
    ] {
        red(name, &format!("{name}: Ok("), &format!("{name}: Err("));
    }
    // A stored value told as a computed one: the declaration's own list of operations has not how
    // each is done.
    red("ops", "Store(1)", "Compute");
}

/// The text's name, the builds that it names and those that it launches.
#[test]
fn c4_what_the_text_says_for_all_rows_is_held() {
    let (old, text) = (at_one_size(), text_of(NAME));
    let itself = |row, args: &[i64]| {
        Ok(at_one_size()
            .asked
            .into_iter()
            .find(|a| a.row == row && a.args == args)
            .and_then(|a| a.answer))
    };
    assert!(judge(&old, &text, itself).green());
    for (name, from, to) in [
        ("name", "\"kv_write\"", "\"kv_writes\""),
        ("named", "false", "true"),
        ("launched", "launched: [[\"vllm", "launched: [[\"other"),
    ] {
        let v = judge(&old, &text.replacen(from, to, 1), itself);
        assert!(
            !v.green() && v.parts_at(&format!("text.{name}")),
            "{name}: {}",
            v.told(1)
        );
        println!("C4 red, the text, {name}: {}", v.faults[0].parted[0]);
    }
}

/// A refusal of the new side alone is no fault over the most that a plan may ask, by the card's
/// table, and one at it. An answer of the new side alone is a fault there too: it shows a bound
/// that was lost.
#[test]
fn c6_only_a_refusal_over_the_most_is_no_fault() {
    let old = said(kv_write()).expect("each row has an answer");
    let most = old.most.clone().expect("the H100's table has the contract");
    // The new side refuses from `least` requests on.
    let refusing = |old: &SaidContract, least: i64| {
        judge(old, &text_of(NAME), |row, args| {
            let refuses = args.get(1).is_some_and(|n| *n >= least);
            ask(kv_write(), row, args).map(|a| a.filter(|_| !refuses))
        })
    };
    let v = refusing(&old, most[1] + 1);
    assert!(v.green() && v.past_most > 0, "{}", v.told(1));
    println!("over the most of {most:?}: {} refusals, green", v.past_most);
    let v = refusing(&old, most[1]);
    assert!(!v.green() && v.parts_at(REFUSES), "{}", v.told(1));
    // Without a table nothing is over the most.
    let v = refusing(
        &SaidContract {
            most: None,
            ..old.clone()
        },
        most[1] + 1,
    );
    assert!(!v.green() && v.past_most == 0, "{}", v.told(1));
    let always = ContractAnswer::of("H100", declared(0), BESIDE.into());
    let v = judge(&old, &text_of(NAME), |row, args| {
        let own = ask(kv_write(), row, args)?;
        let past = args.get(2).is_some_and(|n| *n > most[2]);
        Ok(own.or_else(|| past.then(|| always.clone())))
    });
    assert!(!v.green() && v.parts_at(TAKES), "{}", v.told(1));
}
