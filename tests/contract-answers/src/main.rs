//! `contract-judge write FILE [NAME..]` writes what the contracts of this tree say.
//! `contract-judge hold FILE [NAME..]` holds what they say against such a file of another tree. A
//! name is `H100/kv_write` or `kv_write`, for each card that has one; without a name it is every
//! contract. `contract-judge pin` writes the digest of each contract into the list of this tree,
//! `src/contracts.rs`, that of the sizes that it offers into `src/offered.rs`, and the first size
//! that each of its rows takes into `src/firsts.rs`, which it looks for from the beginning: that
//! takes minutes, and everything else begins at these. Exit code 0: equal; 1: something is red; 2:
//! nothing was judged, and why.
#![forbid(unsafe_code)]
use coral_test_contract_answers::{
    ask, asked, contracts, digest_of, each, file, held_to_a_plan, judge, name_of, said_from,
    start_of, text_of, SearchedContract, ContractText, SaidContract, SearchStart, ToAPlan,
};
use coral_test_contract_answers::offered;
use coral_test_contract_answers::offers::{
    held, in_short, is_built, is_offered, offers, GoneSize, OfferedSizes, PINNED, WHOLE,
};
use std::process::ExitCode;

/// The names of `names` that are the name of none of `all`; and whether `name` is asked for.
fn asked_for(name: &str, names: &[String]) -> bool {
    let bare = name.split_once('/').map_or(name, |(_, bare)| bare);
    names.is_empty() || names.iter().any(|n| n == name || n == bare)
}

fn check_names(names: &[String], all: &[String]) -> Result<(), String> {
    let missing: Vec<&String> = names
        .iter()
        .filter(|n| !all.iter().any(|a| asked_for(a, std::slice::from_ref(n))))
        .collect();
    if missing.is_empty() {
        Ok(())
    } else {
        Err(format!("no contract has the name {missing:?}"))
    }
}

fn write(path: &str, names: &[String]) -> Result<bool, String> {
    let all: Vec<String> = contracts::ALL.iter().map(name_of).collect();
    check_names(names, &all)?;
    let texts: Vec<&ContractText> = contracts::ALL
        .iter()
        .filter(|t| asked_for(&name_of(t), names))
        .collect();
    let answers = each(&texts, |t| -> Result<SaidContract, String> {
        let SearchedContract {
            mut said, known, ..
        } = asked(t, start_of(&name_of(t)))?;
        said.offers = offers(t, said.most.as_deref(), &said.asked, &known, WHOLE);
        Ok(said)
    })
    .into_iter()
    .collect::<Result<Vec<_>, _>>()?;
    let text = file::written(&answers);
    if file::read(&text)? != answers {
        return Err("the file does not read as what was written".into());
    }
    std::fs::write(path, &text).map_err(|e| format!("{path}: {e}"))?;
    let count = |has: bool| {
        let asked = answers.iter().flat_map(|s| &s.asked);
        asked.filter(|a| a.answer.is_some() == has).count()
    };
    println!(
        "WRITTEN {} contracts, {} rows, {} answers, {} refusals, {} bytes",
        answers.len(),
        answers.iter().map(|s| s.rows).sum::<u64>(),
        count(true),
        count(false),
        text.len()
    );
    Ok(true)
}

fn hold(path: &str, names: &[String]) -> Result<bool, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?;
    let old = file::read(&text)?;
    let all: Vec<String> = old.iter().map(|s| s.name.clone()).collect();
    check_names(names, &all)?;
    let old: Vec<_> = old
        .into_iter()
        .filter(|s| asked_for(&s.name, names))
        .collect();
    let verdicts = each(&old, |s| {
        let text = contracts::ALL.iter().find(|t| name_of(t) == s.name);
        (
            text.is_some(),
            judge(s, &text_of(&s.name), |row, args| {
                text.map_or(Ok(None), |t| ask(t, row, args))
            }),
            held_to_a_plan(s, said_from),
            held(
                &s.offers,
                |row, args| is_offered(&s.name, row, args),
                |row, args| text.is_some_and(|t| is_built(t, row, args)),
            ),
        )
    });
    let (mut red, mut sums) = (0, [0; 9]);
    let (mut offered_sizes, mut never_built, mut gone) = (0, 0, 0);
    let (mut said_to_plans, mut to_plans) = (0, ToAPlan::default());
    for (there, v, to_plan, offered) in &verdicts {
        if !there {
            println!("GONE {}: this tree has no such contract", v.name);
        }
        if !names.is_empty() || !v.green() {
            print!("{}", v.told(3));
        }
        for w in &to_plan.wrong {
            println!("RED {w}");
        }
        for GoneSize { row, args } in &offered.gone {
            println!("RED {} row {row} at {args:?}: the old tree offers it to a catalog and can be built there, and this one does not offer it or cannot be built there", v.name);
        }
        if let Some(GoneSize { row, args }) = offered.never_built.first() {
            println!("NOT OFFERED {}: {} sizes, the first row {row} at {args:?}; the old tree offers them and nothing could be built of it there", v.name, offered.never_built.len());
        }
        offered_sizes += offered.asked;
        never_built += offered.never_built.len();
        gone += offered.gone.len();
        said_to_plans += to_plan.asked - to_plan.wrong.len();
        to_plans.asked += to_plan.asked;
        to_plans.past_most += to_plan.past_most;
        red += usize::from(!v.green() || !to_plan.wrong.is_empty() || !offered.gone.is_empty());
        let of = [
            v.rows.0,
            v.rows.1,
            v.whole,
            v.answers,
            v.data.0,
            v.data.1,
            v.as_written,
            v.both_refuse,
            v.past_most,
        ];
        sums.iter_mut().zip(of).for_each(|(sum, n)| *sum += n);
    }
    for t in contracts::ALL {
        let name = name_of(t);
        if asked_for(&name, names) && !all.contains(&name) {
            println!("NOT COMPARED {name}: the other tree has no such contract");
        }
    }
    let [rows, all_rows, whole, answers, data, all_data, written, refused, past] = sums;
    println!(
        "contracts equal {} of {}",
        verdicts.len() - red,
        verdicts.len()
    );
    println!("rows equal {rows} of {all_rows}");
    println!(
        "ContractData byte for byte equal {data} of {all_data}, digests changed {}",
        all_data - data
    );
    println!("whole declarations equal {whole} of {answers}");
    println!("equal with the facts in the order as written {written} of {answers}");
    println!("sizes refused by both sides {refused}");
    println!("sizes over the most that a plan may ask, refused by this tree alone {past}");
    println!(
        "said to a plan's own numbers as declared {said_to_plans} of {}",
        to_plans.asked
    );
    println!(
        "sizes over the most that a plan may ask, refused by its own numbers and a declaration's {}",
        to_plans.past_most
    );
    println!(
        "sizes offered as before {} of {}, beside those of the next line",
        offered_sizes - never_built - gone,
        offered_sizes - never_built
    );
    println!("sizes that the old tree alone offers and nothing could be built of {never_built}");
    if verdicts.is_empty() || offered_sizes == 0 || answers == 0 || to_plans.asked == 0 {
        return Err("nothing was compared".into());
    }
    println!("VERDICT {}", if red == 0 { "GREEN" } else { "RED" });
    Ok(red == 0)
}

/// The list of the contracts with their digests.
const LIST: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/src/contracts.rs");

/// The list of the sizes that they offer.
const SIZES: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/src/offered.rs");

/// The list of the first size that each of their rows takes.
const FIRSTS: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/src/firsts.rs");

/// Writes `lines` into the list `path`, for the lines that it has.
fn pin_lines(path: &str, lines: &str) -> Result<(), String> {
    let list = std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?;
    let (head, _) = list
        .split_once("= &[\n")
        .ok_or_else(|| format!("{path} has no list"))?;
    std::fs::write(path, format!("{head}= &[\n{lines}];\n")).map_err(|e| format!("{path}: {e}"))
}

fn pin() -> Result<bool, String> {
    let made = each(contracts::ALL, |t| {
        let SearchedContract {
            said,
            known,
            firsts,
            never,
            ..
        } = asked(t, SearchStart::default())?;
        let sizes = in_short(&offers(
            t,
            said.most.as_deref(),
            &said.asked,
            &known,
            PINNED,
        ));
        Ok((digest_of(&said), sizes, firsts, never))
    });
    let made = made.into_iter().collect::<Result<Vec<_>, String>>()?;
    let mut list = std::fs::read_to_string(LIST).map_err(|e| format!("{LIST}: {e}"))?;
    let (mut changed, mut sizes, mut others) = (0, String::new(), 0);
    let (mut begins, mut moved) = (String::new(), 0);
    for (text, (new, now, first, never)) in contracts::ALL.iter().zip(made) {
        let (card, name, _, _, old) = text;
        // The line of a contract begins with its card and its name, and ends with its digest.
        let start = format!("    ({card:?}, {name:?}, ");
        let missing = || format!("{LIST} has no line of {card}/{name}");
        let at = list.find(&start).ok_or_else(missing)?;
        let end = list[at..].find('\n').map_or(list.len(), |n| at + n);
        let line = list[at..end].replacen(&format!(", {old:?}),"), &format!(", {new:?}),"), 1);
        list.replace_range(at..end, &line);
        if *old != new {
            println!("PINNED {card}/{name}: {new}, before `{old}`");
            changed += 1;
        }
        let name = name_of(text);
        let OfferedSizes {
            offered,
            built,
            digest,
        } = now;
        let line = (name.as_str(), offered, built, digest.as_str());
        if !offered::ALL.contains(&line) {
            println!("PINNED {name}: offers {offered} sizes, {built} of them to be built");
            others += 1;
        }
        sizes += &format!("    {line:?},\n");
        let old = start_of(&name);
        if !(old.firsts.iter().eq(first.values()) && old.never.iter().eq(never.iter())) {
            moved += 1;
        }
        let rows: Vec<_> = first.values().map(|args| format!("&{args:?}")).collect();
        let never: Vec<_> = never.iter().collect();
        begins += &format!("    ({name:?}, &[{}], &{never:?}),\n", rows.join(", "));
    }
    std::fs::write(LIST, list).map_err(|e| format!("{LIST}: {e}"))?;
    pin_lines(SIZES, &sizes)?;
    pin_lines(FIRSTS, &begins)?;
    let all = contracts::ALL.len();
    println!("{changed} of {all} digests are new, the sizes of {others} of {all}, and the search's beginnings of {moved} of {all}");
    Ok(true)
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let done = match &args[..] {
        [what, path, names @ ..] if what == "write" => write(path, names),
        [what, path, names @ ..] if what == "hold" => hold(path, names),
        [what] if what == "pin" => pin(),
        _ => Err("contract-judge write FILE [NAME..] | hold FILE [NAME..] | pin".into()),
    };
    match done {
        Ok(true) => ExitCode::SUCCESS,
        Ok(false) => ExitCode::from(1),
        Err(why) => {
            println!("NOT JUDGED: {why}");
            ExitCode::from(2)
        }
    }
}
