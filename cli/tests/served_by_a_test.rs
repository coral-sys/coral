//! **Each served target is started and asked by a test of main**:
//! `tests/fake-driver/served-targets.tsv` names it. Else a change of the engine that refuses the
//! start of one, or a step of it, is found on a card. A withdrawn target keeps its test, so that
//! nothing else breaks while it is off the list.
//!
//! Asked of a row: its target is listed, or its test still owed, its file has the named test, and
//! that file or one that it takes in by its path, through any number of files, asks for tokens and
//! reads them. A row may say `owed`, by whom and until which day, and is red once that day is over.
//! What it does not see: that the named test starts that very target, which is the reader's.
#![allow(clippy::print_stdout, reason = "a test that says what is owed")]
use coral_cli::{SERVED, WITHDRAWN};
use std::io::Error;
use std::path::Path;
use std::time::{SystemTime, UNIX_EPOCH};

const TABLE: &str = "served-targets.tsv";
const DRIVER: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../tests/fake-driver");

/// The number of days from 1 January 1970 to `day`, `YYYY-MM-DD`. `None`: it is no such day.
fn days(day: &str) -> Option<i64> {
    let [year, month, day] = day
        .splitn(3, '-')
        .map(|x| x.parse::<i64>().ok())
        .collect::<Option<Vec<_>>>()?[..]
    else {
        return None;
    };
    if !(1..=12).contains(&month) || !(1..=31).contains(&day) {
        return None;
    }
    // The years begin with March here, so a leap day is the last one of its year.
    let (year, month) = if month > 2 {
        (year, month - 3)
    } else {
        (year - 1, month + 9)
    };
    Some(
        365 * year + year / 4 - year / 100 + year / 400 + (153 * month + 2) / 5 + day - 1 - 719_468,
    )
}

/// The text of `file` and of every file that it takes in by its path, through any number of them. A
/// path is said from the folder of the file that names it.
fn with_taken_in(file: &str, source: &impl Fn(&str) -> Option<String>) -> Option<String> {
    let mut all = source(file)?;
    let mut seen = vec![file.to_string()];
    let mut next = vec![(file.to_string(), all.clone())];
    while let Some((at, text)) = next.pop() {
        for path in text
            .split("#[path = \"")
            .skip(1)
            .filter_map(|t| t.split('"').next())
        {
            let mut parts: Vec<&str> = at.split('/').collect();
            parts.pop();
            for part in path.split('/') {
                if part == ".." && parts.last().is_some_and(|p| *p != "..") {
                    parts.pop();
                } else {
                    parts.push(part);
                }
            }
            let name = parts.join("/");
            if seen.contains(&name) {
                continue;
            }
            seen.push(name.clone());
            if let Some(t) = source(&name) {
                all += &t;
                next.push((name, t));
            }
        }
    }
    Some(all)
}

/// What is wrong with `table` for the targets `served` on day `today`. `source`: the text of a file
/// under `tests/`.
fn wrong(
    served: &[&str],
    table: &str,
    today: i64,
    source: impl Fn(&str) -> Option<String>,
) -> Vec<String> {
    let mut found = vec![];
    let rows: Vec<Vec<&str>> = table
        .lines()
        .filter(|l| !l.starts_with('#'))
        .map(|l| l.split('\t').collect::<Vec<_>>())
        .collect();
    for name in served {
        if !rows.iter().any(|r| r[0] == *name) {
            found.push(format!(
                "{name}: served, and no row says which test starts and asks it"
            ));
        }
    }
    for row in &rows {
        let [name, gpus, file, test] = row[..] else {
            found.push(format!("not a row of four: {row:?}"));
            continue;
        };
        // Its test may be owed before it is listed: two changes, one that lists it and one with the
        // test, land in either order.
        if !served.contains(&name) && file != "owed" {
            found.push(format!("{name}: a row of a target that is not served"));
        }
        if file == "owed" {
            match test
                .split_once(' ')
                .filter(|(who, _)| !who.is_empty())
                .and_then(|(_, day)| days(day))
            {
                None => found.push(format!(
                    "{name} on {gpus} GPUs: owed by whom and until when: {test}"
                )),
                Some(day) if day < today => {
                    found.push(format!(
                        "{name} on {gpus} GPUs: its test was owed until then: {test}"
                    ));
                }
                Some(_) => {}
            }
            continue;
        }
        let Some(text) = source(file) else {
            found.push(format!("{name}: no file {file}"));
            continue;
        };
        if !text.contains(&format!("fn {test}(")) && !text.contains(&format!("\"{test}\"")) {
            found.push(format!("{name}: {file} has no test {test}"));
        }
        let all = with_taken_in(file, &source).unwrap_or_default();
        let reads = ["token_ids", "completion_tokens"]
            .iter()
            .any(|w| all.contains(w));
        if !(all.contains("max_tokens") && reads) {
            found.push(format!(
                "{name}: {file} asks its server for no words, or does not read them"
            ));
        }
    }
    found
}

fn source(file: &str) -> Option<String> {
    std::fs::read_to_string(Path::new(DRIVER).join("tests").join(file)).ok()
}

fn today() -> Result<i64, Error> {
    let since = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_err(Error::other)?;
    i64::try_from(since.as_secs() / 86_400).map_err(Error::other)
}

fn read() -> Result<(Vec<&'static str>, String), Error> {
    Ok((
        SERVED.iter().chain(WITHDRAWN).map(|t| t.name()).collect(),
        std::fs::read_to_string(Path::new(DRIVER).join(TABLE))?,
    ))
}

#[test]
fn each_served_target_is_started_and_asked_by_a_test() -> Result<(), Error> {
    let (served, table) = read()?;
    for row in table
        .lines()
        .filter(|l| !l.starts_with('#') && l.contains("\towed\t"))
    {
        let listed = served
            .iter()
            .any(|name| row.starts_with(&format!("{name}\t")));
        println!(
            "owed: {row}{}",
            if listed { "" } else { "\t(not listed yet)" }
        );
    }
    assert_eq!(
        wrong(&served, &table, today()?, source),
        Vec::<String>::new()
    );
    Ok(())
}

/// Planted, each found by its own words: a served target without a row, a test that is not there, a
/// file that is not there, one that asks for nothing, a row of a target that is not served, one
/// owed until yesterday, and one owed by nobody.
#[test]
fn a_target_without_a_test_is_named() -> Result<(), Error> {
    let (served, table) = read()?;
    let day = days("2026-12-26").ok_or(Error::other("a day"))?;
    let finds = |served: &[&str], table: &str, words: &str| {
        let found = wrong(served, table, day, source);
        assert!(
            found.len() == 1 && found[0].contains(words),
            "{words}: {found:?}"
        );
    };
    finds(
        &[&served[..], &["new"]].concat(),
        &table,
        "new: served, and no row",
    );
    let row = |r: &str| format!("{table}{r}\n");
    finds(
        &served,
        &row("h100\t1\tfake_serve_h100.rs\tnobody"),
        "has no test nobody",
    );
    finds(
        &served,
        &row("h100\t1\tnowhere.rs\tnobody"),
        "no file nowhere.rs",
    );
    finds(
        &served,
        &row("other\t1\tfake_serve_h100.rs\tstarted_with"),
        "other: a row of a target that is not served",
    );
    assert!(wrong(
        &served,
        &row("other\t1\towed\tsomebody 2026-12-26"),
        day,
        source
    )
    .is_empty());
    finds(
        &served,
        &row("h100\t2\towed\tsomebody 2026-12-25"),
        "was owed until then: somebody 2026-12-25",
    );
    finds(
        &served,
        &row("h100\t2\towed\tsomebody"),
        "owed by whom and until when",
    );
    finds(
        &served,
        &row("h100\t2\towed\t 2026-12-28"),
        "owed by whom and until when",
    );
    let opens = |file: &str| (file == "opens.rs").then(|| "fn opens() {}".to_string());
    let found = wrong(&["one"], "one\t1\topens.rs\topens\n", day, opens);
    assert_eq!(
        found,
        ["one: opens.rs asks its server for no words, or does not read them"]
    );
    // The words stand two files further in, each path said from its own folder; one of them takes
    // in the first again.
    let deep = |last: &'static str| {
        move |file: &str| {
            let text = match file {
                "opens.rs" => "#[path = \"deep/served.rs\"] mod served; fn opens() {}",
                "deep/served.rs" => {
                    "#[path = \"asks.rs\"] mod asks; #[path = \"../opens.rs\"] mod opens;"
                }
                "deep/asks.rs" => last,
                _ => return None,
            };
            Some(text.to_string())
        }
    };
    assert_eq!(
        wrong(
            &["one"],
            "one\t1\topens.rs\topens\n",
            day,
            deep("max_tokens token_ids")
        ),
        Vec::<String>::new()
    );
    let found = wrong(&["one"], "one\t1\topens.rs\topens\n", day, deep("nothing"));
    assert_eq!(
        found,
        ["one: opens.rs asks its server for no words, or does not read them"]
    );
    assert_eq!(
        (days("1970-01-01"), days("2024-03-01"), days("2024-13-01")),
        (Some(0), Some(19_783), None)
    );
    Ok(())
}
