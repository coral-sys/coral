//! **Every contract says what it said when its digest was written into the list**
//! (`src/contracts.rs`), and offers a catalog the sizes that it did (`src/offered.rs`), so an edit
//! of a text, a part, a form or a builder that changes what some contract says is seen, with the
//! contract's name. A digest is a sign that something changed and no proof that either was right.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "a test: a broken setup must stop it"
)]
use coral_test_contract_answers::hold::*;
use coral_test_contract_answers::offers::{in_short, offers, Offers, PINNED};
use coral_test_contract_answers::*;
use std::collections::BTreeSet;

/// The contracts of the MI210, of the mesh of TPU chips and of the simulated device. The H100's are
/// in the three files beside this one.
#[test]
fn every_contract_says_what_its_digest_was_made_of() {
    let HeldPart {
        contracts,
        sizes,
        plans,
        wrong,
    } = hold(FILES[0]);
    println!("{contracts} contracts held, {sizes} sizes, {plans} answers to a plan");
    assert!(
        wrong.is_empty() && contracts > 0 && sizes > 0 && plans > 0,
        "{}\n{PIN}",
        wrong.join("\n")
    );
}

/// The contract that the planted faults are put into.
fn kv_write() -> &'static ContractText {
    let text = contracts::ALL
        .iter()
        .find(|t| name_of(t) == "H100/kv_write");
    text.expect("the H100 has it")
}

/// **Each contract is in the part of one test file, and each part has its file**, so none is left
/// out by the cut. Planted: a part that is missing.
#[test]
fn every_contract_is_held_by_one_file() {
    let held = |files: &[FilePart]| -> Vec<String> {
        let mut all: Vec<_> = files.iter().flat_map(|f| part(*f)).map(name_of).collect();
        all.sort();
        all
    };
    let mut names: Vec<_> = contracts::ALL.iter().map(name_of).collect();
    names.sort();
    assert!(!names.is_empty());
    assert_eq!(held(FILES), names);
    assert_ne!(held(&FILES[..3]), names);
    for nth in 1..FILES.len() {
        let path = format!("{}/tests/pinned_h100_{nth}.rs", env!("CARGO_MANIFEST_DIR"));
        let file = std::fs::read_to_string(&path).expect(&path);
        assert!(file.contains(&format!("hold(FILES[{nth}])")), "{path}");
    }
    let listed: BTreeSet<_> = [
        offered::ALL.iter().map(|l| l.0).collect::<Vec<_>>(),
        firsts::ALL.iter().map(|l| l.0).collect(),
    ]
    .concat()
    .into_iter()
    .map(String::from)
    .collect();
    let apart: Vec<_> = listed
        .difference(&names.iter().cloned().collect())
        .cloned()
        .collect();
    assert!(apart.is_empty(), "lines of no contract: {apart:?}");
}

/// What stands for `said_from` in a test.
type Says = fn(u64, &str, u64, &[i64]) -> Option<Result<String, String>>;

/// `said_from`, and `edit` of what a plan's proposal is told.
fn edited(
    (from, name, row, args): (u64, &str, u64, &[i64]),
    edit: fn(String) -> Result<String, String>,
) -> Option<Result<String, String>> {
    let said = said_from(from, name, row, args)?;
    Some(if from == OWN {
        said.and_then(edit)
    } else {
        said
    })
}

/// **Each of the four things that a contract is held to is told by [`hold_to`]**, once and alone.
/// Planted, one at a time: another digest, a first size that the row refuses, a line with a size
/// more, and a plan's numbers refused at the first size that they are asked at.
#[test]
fn each_fault_of_a_held_contract_is_told_once() {
    let (text, list) = (kv_write(), start_of("H100/kv_write"));
    let good = hold_to(&[text], |_| list, offered::ALL, said_from);
    println!("{good:?}");
    assert!(good.wrong.is_empty() && good.contracts == 1 && good.sizes > 0 && good.plans > 0);
    let told = |kind: &str, now: HeldPart| {
        println!("red: {:?}", now.wrong);
        assert!(
            now.wrong.len() == 1
                && now.wrong[0].starts_with("H100/kv_write")
                && now.wrong[0].contains(kind),
            "{kind}: {now:?}"
        );
        assert_eq!(
            (now.contracts, now.sizes, now.plans),
            (good.contracts, good.sizes, good.plans)
        );
    };
    let mut other = *text;
    other.4 = "another digest";
    told(
        "says something else than before",
        hold_to(&[&other], |_| list, offered::ALL, said_from),
    );
    let refused = vec![0; list.firsts[1].len()];
    let mut old = list.firsts.to_vec();
    old[1] = &refused;
    told(
        "the first sizes of its rows",
        hold_to(&[text], |_| beginning(&old, list), offered::ALL, said_from),
    );
    let lines = offered::ALL.iter().filter(|l| l.0 == "H100/kv_write");
    let more: Vec<_> = lines.map(|l| (l.0, l.1 + 1, l.2, l.3)).collect();
    told(
        "H100/kv_write offers ",
        hold_to(&[text], |_| list, &more, said_from),
    );
    let first = std::cell::Cell::new(true);
    told(
        "refuses it: a number that no plan gives",
        hold_to(
            &[text],
            |_| list,
            offered::ALL,
            |from, name, row, args| {
                if from == OWN && first.take() {
                    return Some(Err("a number that no plan gives".into()));
                }
                said_from(from, name, row, args)
            },
        ),
    );
}

/// A contract that a plan's numbers are too large for, or that says another thing by them, is told
/// with its name; and one that nothing was asked of has no answer counted.
#[test]
fn a_contract_that_says_another_thing_to_a_plan_is_told() {
    let text = contracts::ALL
        .iter()
        .find(|t| name_of(t) == "H100/kv_write");
    let own = said(text.expect("the H100 has it")).expect("each row has an answer");
    let good = held_to_a_plan(&own, said_from);
    assert!(
        good.asked >= 8 && good.past_most == 0 && good.wrong.is_empty(),
        "two sizes of each of 4 rows at the least: {good:?}"
    );
    let faults: [(Says, &str); 4] = [
        (
            |f, n, r, a| edited((f, n, r, a), |_| Err("a number that no plan gives".into())),
            "refuses it: a number that no plan gives",
        ),
        (
            |f, n, r, a| {
                edited((f, n, r, a), |t| {
                    Ok(t.replacen("Param(ParamIxWire(0))", "Param(ParamIxWire(1))", 1))
                })
            },
            "says something else",
        ),
        (
            |f, n, r, a| edited((f, n, r, a), |t| Ok(t.replacen("Store(1)", "Compute", 1))),
            "says something else",
        ),
        (
            |f, n, r, a| (f == 0).then(|| said_from(f, n, r, a)).flatten(),
            "says nothing",
        ),
    ];
    for (says, why) in faults {
        let v = held_to_a_plan(&own, says);
        assert!(
            v.asked == good.asked && v.past_most == 0 && v.wrong.len() == v.asked,
            "{why}: {v:?}"
        );
        assert!(
            v.wrong
                .iter()
                .all(|w| w.starts_with("H100/kv_write row ") && w.contains(why)),
            "{v:?}"
        );
        println!("red, {} of {}: {}", v.wrong.len(), v.asked, v.wrong[0]);
    }
    let none = SaidContract {
        asked: vec![],
        ..own
    };
    assert_eq!(held_to_a_plan(&none, said_from), ToAPlan::default());
}

/// A size over the most that a plan may ask may be refused, by the numbers of a declaration and by
/// a plan's; one at the most may not, and none may be refused by a plan's numbers alone.
#[test]
fn only_a_refusal_over_the_most_by_both_numbers_is_no_fault() {
    let text = contracts::ALL
        .iter()
        .find(|t| name_of(t) == "H100/kv_write");
    let own = said(text.expect("the H100 has it")).expect("each row has an answer");
    let most = own.most.clone().expect("the H100's table has the contract");
    let good = held_to_a_plan(&own, said_from);
    // A bound of the text: `least` rows of a step and more are refused, by the numbers from `by`
    // on.
    let refusing = |own: &SaidContract, least: i64, by: u64| {
        held_to_a_plan(own, |from, name, row, args| {
            let refuses = args.first().is_some_and(|n| *n >= least);
            if refuses && from >= by {
                return Some(Err("too many rows".into()));
            }
            said_from(from, name, row, args)
        })
    };
    let v = refusing(&own, most[0] + 1, 0);
    assert!(v.wrong.is_empty() && v.past_most > 0, "{v:?}");
    assert_eq!(v.asked + v.past_most, good.asked, "each is counted once");
    println!("over the most by both: {} apart, no fault", v.past_most);
    let v = refusing(&own, most[0], 0);
    assert!(v.past_most > 0 && !v.wrong.is_empty(), "{v:?}");
    println!("at the most: {}", v.wrong[0]);
    let v = refusing(&own, most[0] + 1, OWN);
    assert!(v.past_most == 0 && !v.wrong.is_empty(), "{v:?}");
    println!("by a plan's numbers alone: {}", v.wrong[0]);
    // Without a table nothing is over the most.
    let v = refusing(&SaidContract { most: None, ..own }, most[0] + 1, 0);
    assert!(v.past_most == 0 && !v.wrong.is_empty(), "{v:?}");
}

/// Does one thing to all that a contract says.
type Edit = fn(&mut SaidContract);

fn answer(s: &mut SaidContract) -> &mut ContractAnswer {
    let mut answers = s.asked.iter_mut().filter_map(|a| a.answer.as_mut());
    answers.next().expect("an answer")
}

/// The digest moves with each kind of thing that a contract says, and not with the order in which
/// its facts were written or the digests of its launches.
#[test]
fn a_digest_moves_with_all_that_is_said() {
    let text = contracts::ALL
        .iter()
        .find(|t| name_of(t) == "H100/kv_write");
    let own = said(text.expect("the H100 has it")).expect("each row has an answer");
    let pinned = digest_of(&own);
    assert_eq!(moved(&pinned, Ok(&own)), None);
    let new = moved("", Ok(&own)).expect("a contract without a digest");
    assert!(new.contains("has no digest"), "{new}");
    assert!(moved(&pinned, Err("a row takes no size".into())).is_some());
    let edits: [(&str, bool, Edit); 9] = [
        ("a row more", true, |s| s.rows += 1),
        ("a row taken away", true, |s| {
            s.rows -= 1;
            s.asked.retain(|a| a.row != s.rows);
        }),
        ("another build", true, |s| {
            s.text = s.text.replacen("vllm", "other", 1);
        }),
        ("a size not asked", true, |s| drop(s.asked.pop())),
        ("an answer that is refused", true, |s| {
            let mut answered = s.asked.iter_mut().filter(|a| a.answer.is_some());
            answered.next().expect("an answer").answer = None;
        }),
        ("another operation", true, |s| {
            let a = answer(s);
            a.whole = a.whole.replacen("coral/rotate", "coral/concat", 1);
        }),
        ("how it is done", true, |s| {
            let a = answer(s);
            a.beside = a.beside.replacen("Store(1)", "Compute", 1);
        }),
        ("the order as written", false, |s| answer(s).written.clear()),
        ("the digests of its launches", false, |s| {
            let data = answer(s).data.as_mut();
            data.expect("a start takes it").0.clear();
        }),
    ];
    for (what, moves, edit) in edits {
        let mut new = own.clone();
        edit(&mut new);
        assert_ne!(new, own, "{what}: nothing was changed");
        assert_eq!(moved(&pinned, Ok(&new)).is_some(), moves, "{what}");
        println!(
            "{what}: {} digest",
            if moves { "another" } else { "the same" }
        );
    }
}

/// A size in the middle that is offered no more, or can be built no more, or one that was not
/// there, gives other sizes than the list has; and so does a contract that the list has no line of.
#[test]
fn a_size_lost_in_the_middle_is_told() {
    let text = contracts::ALL
        .iter()
        .find(|t| name_of(t) == "H100/kv_write");
    let text = text.expect("the H100 has it");
    let asked = asked(text, SearchStart::default()).expect("each row has an answer");
    let own = asked.said;
    let all = offers(text, own.most.as_deref(), &own.asked, &asked.known, PINNED);
    // What the search knows of a size is what the contract says there.
    let alone = offers(
        text,
        own.most.as_deref(),
        &own.asked,
        &Offers::new(),
        PINNED,
    );
    assert!(!asked.known.is_empty() && all == alone);
    let now = in_short(&all);
    let list = [(
        own.name.as_str(),
        now.offered,
        now.built,
        now.digest.as_str(),
    )];
    assert_eq!(sizes_moved(&list, &own.name, &now), None);
    let none = sizes_moved(&[], &own.name, &now).expect("no line");
    assert!(none.contains("has no line of it"), "{none}");
    // 96 rows are no end of a size, so the digest of what the contract says has no answer there.
    let at = all.keys().find(|(_, args)| args[0] == 96);
    let at = at.expect("the grid has 96 rows").clone();
    assert!(own.asked.iter().all(|a| (a.row, &a.args) != (at.0, &at.1)));
    let (mut less, mut late, mut more) = (all.clone(), all.clone(), all.clone());
    less.remove(&at);
    late.insert(at.clone(), false);
    let mut new = at.1.clone();
    new[0] = own.most.as_ref().expect("the card has it")[0] + 1;
    more.insert((at.0, new), true);
    for (what, other) in [("lost", less), ("not to be built", late), ("new", more)] {
        let told = sizes_moved(&list, &own.name, &in_short(&other)).expect(what);
        println!("a size {what}: {told}");
        assert!(told.starts_with("H100/kv_write offers "), "{told}");
    }
}

/// The list has the contracts of each card's crates, each once, and beside them those of the
/// simulated device alone.
#[test]
fn the_list_has_every_contract() {
    let names: Vec<String> = contracts::ALL.iter().map(name_of).collect();
    let once: BTreeSet<&String> = names.iter().collect();
    assert_eq!(once.len(), names.len(), "a contract twice");
    let cards: BTreeSet<String> = ["H100", "MI210", "TPU"]
        .into_iter()
        .flat_map(listed)
        .collect();
    let on_cards = names.iter().filter(|n| !n.starts_with("CPU/")).cloned();
    let on_cards: BTreeSet<String> = on_cards.collect();
    let missing: Vec<&String> = cards.symmetric_difference(&on_cards).collect();
    assert!(!cards.is_empty() && missing.is_empty(), "{missing:?}");
}

/// The builds of `named` that no answer launches.
fn never_launched(
    named: &BTreeSet<&'static str>,
    launched: &BTreeSet<&'static str>,
) -> Vec<&'static str> {
    named.difference(launched).copied().collect()
}

/// The builds that a card's contracts name, and those that none of them launches: a contract
/// launches what it names, but for the builds that `never` has of it.
fn of_card(card: &str, never: impl Fn(&str) -> Vec<&'static str>) -> [BTreeSet<&'static str>; 2] {
    let (mut launched, mut named) = (BTreeSet::new(), BTreeSet::new());
    for t in contracts::ALL.iter().filter(|t| t.0 == card) {
        let own = named_by(t);
        let never = never(&name_of(t)).into_iter().collect();
        launched.extend(own.difference(&never).copied());
        named.extend(own);
    }
    let missing = never_launched(&named, &launched).into_iter().collect();
    [named, missing]
}

/// Every build that a card's contracts name is launched by some answer: one that is not would be
/// pinned by nothing. Which builds a contract never launches stands in the list, and the test of
/// its own part holds that ([`hold`]). Planted: a build that no contract launches by the list.
#[test]
fn every_build_is_asked() {
    for card in ["H100", "MI210", "TPU"] {
        let [named, never] = of_card(card, |name| start_of(name).never.to_vec());
        println!(
            "{card}: {} of {} builds are launched",
            named.len() - never.len(),
            named.len()
        );
        assert!(
            !named.is_empty() && never.is_empty(),
            "{card}: no answer launches {never:?}"
        );
        let lost = named.iter().next().copied().expect("a build");
        let [_, never] = of_card(card, |name| [start_of(name).never, &[lost]].concat());
        assert_eq!(never, BTreeSet::from([lost]));
    }
}

/// **A build for rows and requests of its own is asked, and one that is left out is told by name**:
/// the attention of the mesh has a build for 64 rows of 64 requests and one for 128 of 128, and no
/// line along one of the two numbers leads from one to the other. Planted: each of its builds left
/// out of what the answers launch.
#[test]
fn a_build_that_is_left_out_is_told() {
    let attend = contracts::ALL
        .iter()
        .find(|t| name_of(t) == "TPU/all_attend");
    let asked = asked(attend.expect("the mesh has it"), SearchStart::default());
    let SearchedContract {
        launched, named, ..
    } = asked.expect("each row has an answer");
    assert!(named.len() > 2, "{named:?}");
    assert_eq!(never_launched(&named, &launched), Vec::<&str>::new());
    for build in &named {
        let mut less = launched.clone();
        assert!(less.remove(build), "{build}");
        assert_eq!(never_launched(&named, &less), vec![*build]);
    }
    println!(
        "left out and told by name: {} of {}",
        named.len(),
        named.len()
    );
}

/// `list` with other first sizes.
fn beginning<'a>(firsts: &'a [&'a [i64]], list: SearchStart<'a>) -> SearchStart<'a> {
    SearchStart { firsts, ..list }
}

/// The search finds the beginnings that the list has, and what a contract says does not hang on
/// where it began; a first size that the row refuses is told, and looked for again.
#[test]
fn a_first_size_that_a_row_refuses_is_told() {
    let text = kv_write();
    let list = start_of("H100/kv_write");
    let whole = || asked(text, SearchStart::default()).expect("each row has an answer");
    let searched = whole();
    assert!(list.firsts.len() == 4 && list.firsts.iter().eq(searched.firsts.values()));
    let listed = asked(text, list).expect("each row has an answer");
    assert_eq!(listed.said, searched.said);
    assert_eq!(
        (&listed.launched, &listed.never),
        (&searched.launched, &searched.never)
    );
    assert_eq!(start_moved(list, &listed), None);
    let refused = vec![0; list.firsts[1].len()];
    let mut old = list.firsts.to_vec();
    old[1] = &refused;
    let now = asked(text, beginning(&old, list)).expect("each row has an answer");
    assert_eq!(now.said, searched.said);
    let why = start_moved(beginning(&old, list), &now).expect("another first size");
    println!("red: {why}");
    assert!(why.starts_with("H100/kv_write: the first sizes"), "{why}");
    // A contract without a line is searched, and told by its name.
    let why = start_moved(SearchStart::default(), &searched).expect("no line");
    assert!(why.starts_with("H100/kv_write: "), "{why}");
    // A listed size that the row takes and that is not its first: the tests that begin there are
    // content with it, and the search is not.
    let later = searched
        .said
        .asked
        .iter()
        .filter(|a| a.row == 1 && a.answer.is_some());
    let later = later.map(|a| &a.args).find(|args| **args != list.firsts[1]);
    old[1] = later.expect("row 1 takes more than one size");
    let now = asked(text, beginning(&old, list)).expect("each row has an answer");
    assert_eq!(start_moved(beginning(&old, list), &now), None);
    let why = start_moved(beginning(&old, list), &searched).expect("a smaller first size");
    println!("red by the search alone: {why}");
    // A build that the contract launches and the list says it never does.
    let never = [*searched.launched.first().expect("a build")];
    let wrong = SearchStart {
        never: &never,
        ..list
    };
    let now = asked(text, wrong).expect("each row has an answer");
    let why = start_moved(wrong, &now).expect("it launches that build");
    println!("red: {why}");
    assert!(why.contains(never[0]), "{why}");
}

/// **The search from the smallest size on finds the first sizes that the list has**, and every
/// contract then says what its digest was made of. So a row that comes to take a smaller size is
/// told here, where the other tests begin at the list. It builds some contracts a hundred thousand
/// times.
#[test]
fn the_search_finds_every_first_size() {
    let wrong = each(contracts::ALL, |t| {
        let now = match asked(t, SearchStart::default()) {
            Ok(now) => now,
            Err(why) => return vec![why],
        };
        let wrong = [
            start_moved(start_of(&now.said.name), &now),
            moved(t.4, Ok(&now.said)),
        ];
        println!("SEARCHED {}: {} rows", now.said.name, now.firsts.len());
        wrong.into_iter().flatten().collect()
    });
    let wrong: Vec<String> = wrong.into_iter().flatten().collect();
    assert!(wrong.is_empty(), "{}\n{PIN}", wrong.join("\n"));
}
