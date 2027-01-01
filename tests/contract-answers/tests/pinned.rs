//! **Every contract says what it said when its digest was written into the list**
//! (`src/contracts.rs`), and offers a catalog the sizes that it did (`src/offered.rs`), so an edit
//! of a text, a part, a form or a builder that changes what some contract says is seen, with the
//! contract's name. A digest is a sign that something changed and no proof that either was right.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "a test: a broken setup must stop it"
)]
use coral_test_contract_answers::offers::{in_short, offers, OfferedSizes, PINNED};
use coral_test_contract_answers::*;
use std::collections::BTreeSet;

/// What is wrong with a contract whose digest in the list is `pinned` and which says `now`. None:
/// nothing.
fn moved(pinned: &str, now: Result<SaidContract, String>) -> Option<String> {
    let now = match now {
        Ok(now) => now,
        Err(why) => return Some(why),
    };
    let new = digest_of(&now);
    let why = if pinned.is_empty() {
        "is new and has no digest"
    } else {
        "says something else than before"
    };
    (new != pinned).then(|| format!("{} {why}: {new}, the list has `{pinned}`", now.name))
}

/// What is wrong with the sizes `now` that the contract `name` offers, where `list` has the lines
/// of all contracts. None: nothing.
fn sizes_moved(
    list: &[(&str, usize, usize, &str)],
    name: &str,
    now: &OfferedSizes,
) -> Option<String> {
    let OfferedSizes {
        offered,
        built,
        digest,
    } = now;
    let says = format!("{offered} sizes, {built} of them to be built ({digest})");
    match list.iter().find(|l| l.0 == name) {
        None => Some(format!(
            "{name} offers {says}, and the list of sizes has no line of it"
        )),
        Some(old) if (old.1, old.2, old.3) == (*offered, *built, digest) => None,
        Some(old) => Some(format!(
            "{name} offers {says}, the list has {}, {} of them to be built ({})",
            old.1, old.2, old.3
        )),
    }
}

/// The contracts with a fact that is asked for the value alone (`requires_for_value!`). Of each it
/// is believed that its launches stay inside their bytes where the fact does not hold: limit (10)
/// of `trust/assumptions/kernel-declarations.md`, which names them.
const MARKED: [&str; 1] = ["H100/sorted_fp4_experts"];

/// Whether some answer of the contract has such a fact.
fn is_marked(now: &SaidContract) -> bool {
    let has = |a: &ContractAnswer| {
        assert!(
            a.whole.contains("for_value: ["),
            "{}: no such list",
            now.name
        );
        !a.whole.contains("for_value: []")
    };
    now.asked.iter().filter_map(|x| x.answer.as_ref()).any(has)
}

#[test]
fn every_contract_says_what_its_digest_was_made_of() {
    let all = each(contracts::ALL, |t| {
        let now = said(t);
        // Asked here too, for the answers are at hand: whether a plan's proposal, which has numbers
        // of its own, is told the same.
        let plans = now.as_ref().map(|now| held_to_a_plan(now, said_from));
        let plans = plans.unwrap_or_default();
        let sizes = now.as_ref().ok().map(|now| {
            let sizes = in_short(&offers(t, now.most.as_deref(), &now.asked, PINNED));
            (sizes_moved(offered::ALL, &now.name, &sizes), sizes)
        });
        let marked = now.as_ref().is_ok_and(is_marked).then(|| name_of(t));
        ((moved(t.4, now), sizes), (plans, marked))
    });
    let (moves, plans): (Vec<_>, Vec<_>) = all.into_iter().unzip();
    let (plans, marked): (Vec<_>, Vec<_>) = plans.into_iter().unzip();
    let marked: Vec<String> = marked.into_iter().flatten().collect();
    println!(
        "{} contracts ask a fact for the value alone: {marked:?}",
        marked.len()
    );
    assert_eq!(
        marked, MARKED,
        "a mark is a new belief: say it in limit (10) of trust/assumptions/kernel-declarations.md, then here"
    );
    let (moves, sizes): (Vec<_>, Vec<_>) = moves.into_iter().unzip();
    let asked: usize = plans.iter().map(|p| p.asked).sum();
    let other: Vec<&String> = plans.iter().flat_map(|p| &p.wrong).collect();
    println!(
        "{} of {asked} answers said to a plan's own numbers as declared",
        asked - other.len()
    );
    assert!(
        other.is_empty() && asked > 0,
        "no server with these starts: {other:#?}"
    );
    let mut wrong: Vec<String> = moves.into_iter().flatten().collect();
    let all = contracts::ALL.len();
    println!("{} of {all} contracts as pinned", all - wrong.len());
    let sizes: Vec<_> = sizes.into_iter().flatten().collect();
    let asked: usize = sizes.iter().map(|(_, now)| now.offered).sum();
    let other = sizes.into_iter().filter_map(|(why, _)| why);
    let other: Vec<String> = other.collect();
    println!(
        "{} of {all} contracts offer the sizes as pinned, {asked} sizes",
        offered::ALL.len().min(all).saturating_sub(other.len())
    );
    wrong.extend(other);
    let gone = offered::ALL.iter().map(|l| l.0);
    let gone = gone.filter(|name| !contracts::ALL.iter().any(|t| name_of(t) == *name));
    wrong.extend(gone.map(|name| format!("{name} is in the list of sizes and is no contract")));
    assert!(
        wrong.is_empty() && all > 0 && asked > 0,
        "{}\nIf that is meant, `cargo run -p coral-test-contract-answers --bin contract-judge -- pin` writes the new digests, and the request says which contracts changed and why. If it is not, `contract-judge write` on main and `hold` here show the places.",
        wrong.join("\n")
    );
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
    assert_eq!(moved(&pinned, Ok(own.clone())), None);
    let new = moved("", Ok(own.clone())).expect("a contract without a digest");
    assert!(new.contains("has no digest"), "{new}");
    assert!(moved(&pinned, Err("a row takes no size".into())).is_some());
    let edits: [(&str, bool, Edit); 8] = [
        ("a row more", true, |s| s.rows += 1),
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
        assert_eq!(moved(&pinned, Ok(new)).is_some(), moves, "{what}");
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
    let own = said(text).expect("each row has an answer");
    let all = offers(text, own.most.as_deref(), &own.asked, PINNED);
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

/// The list has the contracts of both kernel crates, each once, and beside them those of the
/// simulated device alone.
#[test]
fn the_list_has_every_contract() {
    let names: Vec<String> = contracts::ALL.iter().map(name_of).collect();
    let once: BTreeSet<&String> = names.iter().collect();
    assert_eq!(once.len(), names.len(), "a contract twice");
    let cards: BTreeSet<String> = ["H100", "MI210"].into_iter().flat_map(listed).collect();
    let on_cards = names.iter().filter(|n| !n.starts_with("CPU/")).cloned();
    let on_cards: BTreeSet<String> = on_cards.collect();
    let missing: Vec<&String> = cards.symmetric_difference(&on_cards).collect();
    assert!(!cards.is_empty() && missing.is_empty(), "{missing:?}");
}

/// Every build that a card's contracts name is launched by some answer: one that is not would be
/// pinned by nothing. That every row has an answer, `said` asks itself.
#[test]
fn every_build_is_asked() {
    for card in ["H100", "MI210"] {
        let own: Vec<&ContractText> = contracts::ALL.iter().filter(|t| t.0 == card).collect();
        let (mut launched, mut named) = (BTreeSet::new(), BTreeSet::new());
        for [l, n] in each(&own, |t| builds_of(t)) {
            launched.extend(l);
            named.extend(n);
        }
        let never: Vec<&&str> = named.difference(&launched).collect();
        let asked = named.len() - never.len();
        println!("{card}: {asked} of {} builds are launched", named.len());
        assert!(
            !named.is_empty() && never.is_empty(),
            "{card}: no answer launches {never:?}"
        );
    }
}
