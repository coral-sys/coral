//! **Each list that asks the checks of `verify_plan` one by one has every one of them**, by name.
//! The names are those of the verifier's own test, which takes them from its source
//! (`plan/verifier/tests/checks_named.rs`). A check that a list leaves out says nothing there, and
//! a plan that it refuses would look accepted.
//!
//! Not seen here: a check that a list asks with other arguments than `verify_plan` gives it.
use std::collections::BTreeSet;

/// The checks that `verify_plan` makes.
const MADE: &str = include_str!("../../../plan/verifier/tests/checks_named.txt");

/// The checks that read the model, its graph or its policies and no plan: a list of what is asked
/// of plans says so and leaves them out.
const OF_NO_PLAN: [&str; 4] = [
    "check_admissible",
    "check_exact_lens",
    "check_model",
    "check_pad_slices",
];

/// A list: its name, its functions as text, and the checks that it leaves out.
struct List {
    name: &'static str,
    text: String,
    left_out: &'static [&'static str],
}

/// The functions of `text` that begin with one of `heads`, without their comments.
fn functions(text: &str, heads: &[&str]) -> Result<String, String> {
    let mut all = String::new();
    for head in heads {
        let (_, from) = text.split_once(head).ok_or(format!("no {head}"))?;
        let (body, _) = from.split_once("\n}\n").ok_or(format!("{head}: no end"))?;
        let code = body.lines().filter(|l| !l.trim_start().starts_with("//"));
        code.for_each(|l| all.extend([l, "\n"]));
    }
    Ok(all)
}

fn lists() -> Result<[List; 2], String> {
    Ok([
        List {
            name: "support/copy_plans.rs",
            text: functions(
                include_str!("support/copy_plans.rs"),
                &["\nfn checks_before(", "\nfn checks_behind<"],
            )?,
            left_out: &OF_NO_PLAN,
        },
        List {
            name: "gemma3_picture_plan/sweep.rs",
            text: functions(
                include_str!("gemma3_picture_plan/sweep.rs"),
                &["\npub fn refusals<"],
            )?,
            left_out: &[],
        },
    ])
}

/// The words of `text` that name a check and are called: `check_x(` and `check_x::<`.
fn called(text: &str) -> BTreeSet<&str> {
    let of_name = |c: char| c.is_alphanumeric() || c == '_';
    let words = text.match_indices("check_").filter_map(|(at, _)| {
        let (before, from) = text.split_at(at);
        let end = from.find(|c| !of_name(c)).unwrap_or(from.len());
        let (word, behind) = from.split_at(end);
        let whole = !before.ends_with(of_name);
        (whole && (behind.starts_with('(') || behind.starts_with("::<"))).then_some(word)
    });
    words.collect()
}

/// Where `list` is not what `verify_plan` makes: a check that it lacks, or one that is none.
fn wrong(list: &List) -> Vec<String> {
    let asked = called(&list.text);
    let mut due: BTreeSet<&str> = MADE.lines().collect();
    due.retain(|name| !list.left_out.contains(name));
    let lacks = due.difference(&asked).map(|n| format!("lacks {n}"));
    let more = asked.difference(&due).map(|n| format!("asks {n} beside"));
    lacks.chain(more).collect()
}

#[test]
fn each_list_asks_every_check() -> Result<(), String> {
    for list in lists()? {
        assert_eq!(wrong(&list), Vec::<String>::new(), "{}", list.name);
    }
    Ok(())
}

/// Where a list says a check's name beside its call, they are one.
#[test]
fn a_check_is_called_by_its_name() -> Result<(), String> {
    let [copy_plans, _] = lists()?;
    let mut named = 0;
    for piece in copy_plans.text.split("ask(\"").skip(1) {
        let (name, call) = piece.split_once('"').ok_or("a name without an end")?;
        // Where the keys are refused, their refusal stands for the checks that read them.
        if name == "check_key_forms" && !call.contains("check_") {
            continue;
        }
        named += 1;
        assert!(called(call).contains(name), "{name}: another is called");
    }
    let due = MADE.lines().count() - OF_NO_PLAN.len();
    assert_eq!(named, due);
    Ok(())
}

/// **Planted**: each check taken out of each list, one at a time, is missed by its name alone; so
/// is each that a list asks and `verify_plan` does not make.
#[test]
fn a_check_taken_out_of_a_list_is_missed_by_its_name() -> Result<(), String> {
    let mut planted = 0;
    for mut list in lists()? {
        let whole = list.text.clone();
        for name in MADE.lines().filter(|n| !list.left_out.contains(n)) {
            for call in ["(", "::<"] {
                list.text = list.text.replace(&format!("{name}{call}"), "gone(");
            }
            assert_eq!(wrong(&list), [format!("lacks {name}")], "{}", list.name);
            planted += 1;
            list.text.clone_from(&whole);
        }
        list.text += "check_of_nobody(d, s)";
        assert_eq!(wrong(&list), ["asks check_of_nobody beside"]);
    }
    assert_eq!(planted, 2 * MADE.lines().count() - OF_NO_PLAN.len());
    Ok(())
}
