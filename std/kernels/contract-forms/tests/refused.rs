//! A text that no form reads is an error at its token, and says what could stand there. Each fault
//! is one edit of a text that is read; `@` stands before the token of the error. rustc gets all of
//! them in one file, so a refusal that is missing, or one too many, shows.
#![forbid(unsafe_code)]

mod library;

use std::path::Path;
use std::process::Command;

const CONTRACT: &str = "#[kernel_contract({ binary: COPY, W: 8, on: HERE },)] pub fn copy<const W: usize, n: Live<ROWS>>(io: moved::Buffers<W, n>) \
    { let l = launch([ROWS], binary { x: &io.x, y: &mut io.y + W, w: W }); moved(l, io); }";
const PART: &str = "#[part] pub fn moved<const W: usize, n: Live<ROWS>>(l: Launch, x: In![f32; n, W], y: Pool![f32; n]) \
    { requires![at l: forall |t < n| 0 <= x[t] && x[t] < W ==> x[t] == t]; writes![at l: y[W * t][t < n] where t < n]; }";
const FACTS: &str = "#[part] pub fn sorted<const W: usize, n: Live<ROWS>>(x: In![i32; n]) { let at = |t| x[t] - 1; facts![forall |t < n| at(t) <= W, x[0] == 0]; }";

/// What is changed, by what, and one of the forms that could stand at `@`.
#[rustfmt::skip]
const FAULTS: &[(&str, &str, &str, &str)] = &[
    // The attribute and the header.
    (CONTRACT, "#[kernel_contract({ binary: COPY, W: 8, on: HERE },)]", "@#[kernel_contract()]", "`{}`"),
    (CONTRACT, "on: HERE", "on: @|HERE|", "a name"),
    (CONTRACT, "W: 8", "W: 8 @& 1", "the end"),
    (CONTRACT, "binary: COPY", "binary: every @COPIES", "the end"),
    (CONTRACT, "copy<", "copy<F: @Format, ", "`Live`"),
    (CONTRACT, "pub fn", "@fn", "`pub`"),
    (CONTRACT, "Live<ROWS>", "@Life<ROWS>", "`Live`"),
    (PART, "#[part]", "#[part(@W)]", "the end"),
    (PART, "x: In![", "x: @Inn![", "`In`"),
    (PART, "f32; n, W]", "f32; n, W; @by W]", "`stride`"),
    (PART, "f32; n, W]", "f32; n, left@: W]", "the end"),
    (PART, "y: Pool![f32; n]", "y: @&[f32]", "`Launch`"),
    (PART, "#[part]", "#[part(builders = @sdk::builders)]", "`:`"),
    (CONTRACT, "({ binary", "(builders = ::sdk::builders @{ binary", "`,`"),
    // Statements.
    (CONTRACT, "moved(l, io);", "fence@![io.x];", "`=`"),
    (CONTRACT, "moved(l, io);", "moved(l, io)@.done();", "`;`"),
    (CONTRACT, "moved(l, io);", "while @q { moved(l, io); }", "`()`"),
    (CONTRACT, "launch([ROWS], binary {", "launch(binary @{", "`()`"),
    (CONTRACT, "&mut io.y", "&mut @*io.y", "a name"),
    (PART, "at l: forall", "at l@, forall", "`:`"),
    (PART, "writes![at l: ", "writes![@", "`at`"),
    (PART, "where t < n", "@unless x[0] == 0", "`where`"),
    (PART, "y[W * t][t < n] where t < n", "y.over(n)@", "`[]`"),
    (FACTS, "facts![", "let y: @i32 = 1; facts![", "`[]`"),
    (FACTS, "x[0] == 0]; }", "x[0] == 0]; @x(y); }", "the end"),
    // Numbers, conditions and facts.
    (PART, "x[t] == t", "x[t] @>= t", "the end"),
    (PART, "x[t] == t", "x[t] @!= t", "the end"),
    (PART, "x[t] == t", "x[t] @= = t", "`+`"),
    (PART, "x[t] == t", "x[t] == t @|| t == 0", "the end"),
    (PART, "0 <= x[t] && x[t] < W", "0 <= x[t] @< W", "`&`"),
    (PART, "x[t] == t", "x[t] == t @==> t == t", "the end"),
    (PART, "x[t] == t", "x[t][0]@[1] == t", "the end"),
    (PART, "x[t] == t", "@!x[t] == t", "a name"),
    (PART, "|t < n| 0", "|t@| 0", "`<`"),
    (PART, "|t < n| 0", "(t < n) @0", "the end"),
];

/// What rustc says of `code`, a library in the file `name`.
fn rustc(name: &str, code: &str) -> Result<String, String> {
    let case =
        Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("{name}-{}.rs", std::process::id()));
    std::fs::write(&case, code).map_err(|e| e.to_string())?;
    let mut run = Command::new("rustc");
    run.args([
        "--edition",
        "2021",
        "--crate-type",
        "lib",
        "--emit",
        "metadata",
        "--error-format",
        "short",
        "-o",
    ]);
    run.arg(case.with_extension("rmeta")).arg("--extern");
    run.arg(format!(
        "coral_kernel_contract_forms={}",
        library::library()?
    ))
    .arg(&case);
    let out = run
        .current_dir(env!("CARGO_MANIFEST_DIR"))
        .output()
        .map_err(|e| e.to_string())?;
    std::fs::remove_file(&case).map_err(|e| e.to_string())?;
    Ok(String::from_utf8_lossy(&out.stderr).into_owned())
}

/// The errors of the macro in `code`: line, column and text of each.
fn refusals(code: &str) -> Result<Vec<(usize, usize, String)>, String> {
    let errors = rustc("refused", code)?;
    let place = |l: &str| {
        let mut numbers = l.split_once(".rs:")?.1.split(':');
        Some((
            numbers.next()?.parse().ok()?,
            numbers.next()?.parse().ok()?,
            l.to_string(),
        ))
    };
    let ours = errors
        .lines()
        .filter(|l| l.contains("no form of a contract reads this"));
    ours.map(|l| place(l).ok_or(format!("no place: {l}")))
        .collect()
}

/// A part over the builders of `said`, each `let` of its text used.
const NAMES: &str = "#[coral_kernel_contract_forms::part] pub fn names<n: Live<ROWS>>(l: Launch, x: In![i32; n], kv: Pool![bf16; n]) \
    { let cell = view![kv[2 * t][t < n]]; let twice = |t| x[t] + x[t]; let port = port![rows(x, n)]; reads![at l: cell]; \
      requires![at l: forall |t < n| twice(t) == 0]; output![cell] = store(\"f\", [1], port); }";

#[test]
fn a_part_can_reach_builders_only_through_a_renamed_sdk() -> Result<(), String> {
    let said = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/said/mod.rs");
    let part = FACTS.replace(
        "#[part]",
        "#[renamed_sdk::part(builders = ::renamed_sdk::builders)]",
    );
    let code = format!("#![allow(warnings)]\nextern crate self as renamed_sdk;\npub use coral_kernel_contract_forms::part;\n#[path = {said:?}]\npub mod builders;\n{part}");
    let errors = rustc("renamed_part", &code)?;
    assert!(errors.is_empty(), "{errors}");
    Ok(())
}

#[test]
fn what_rustc_refuses_of_a_part() -> Result<(), String> {
    let said = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/said/mod.rs");
    let whole = |text: &str| {
        format!("#![allow(warnings)]\nextern crate self as coral_plan_contract_builders;\n#[path = {said:?}]\nmod said;\npub use said::*;\n{text}\n")
    };
    let errors = |code: &str| {
        Ok::<_, String>(
            rustc("names", &whole(code))?
                .lines()
                .filter(|l| l.contains(": error"))
                .map(String::from)
                .collect::<Vec<_>>(),
        )
    };
    assert_eq!(errors(NAMES)?, Vec::<String>::new(), "each name is used");
    // What a build masks and what is asked for the value alone is no part's to say. Of a number
    // with a name rustc does not get to say so: nothing tells it the type of `t`.
    for (name, old, new, why) in [
        (
            "masked",
            "{ let cell",
            "{ masked![none]; let cell",
            "cannot find value `only_a_contract_says_this_`",
        ),
        (
            "for the value",
            "requires![at l",
            "requires_for_value![at l",
            "cannot find value `only_a_contract_says_this_`",
        ),
        (
            "cell",
            "reads![at l: cell]; ",
            "",
            "unused variable: `cell`",
        ),
        (
            "twice",
            "twice(t) == 0",
            "x[t] == 0",
            "type annotations needed",
        ),
        (
            "port",
            ", port); }",
            ", other); }",
            "unused variable: `port`",
        ),
    ] {
        assert_eq!(NAMES.matches(old).count(), 1, "`{old}` stands once");
        let mut text = NAMES.replace(old, new);
        if name == "cell" {
            text = text.replace("output![cell] = store", "output![rows(x, n)] = store");
        }
        if name == "port" {
            text = text.replace("let cell", "let other = port![rows(x, 1)]; let cell");
        }
        let got = errors(&text)?;
        assert!(
            matches!(&got[..], [one] if one.contains(why)),
            "{name}: {got:?}"
        );
    }
    Ok(())
}

#[test]
fn a_form_that_the_table_has_not_is_an_error_at_its_token() {
    // The texts themselves are read: their lines come first, and no error may stand there.
    let mut code = format!("use coral_kernel_contract_forms::*;\n{CONTRACT}\n{PART}\n{FACTS}\n");
    let mut wanted = vec![];
    for (n, (text, old, new, stands)) in FAULTS.iter().enumerate() {
        assert_eq!(
            text.matches(old).count(),
            1,
            "fault {n}: `{old}` stands once"
        );
        let line = text.replace(old, new);
        wanted.push((n + 5, line.find('@').map(|at| at + 1), *stands));
        code += &(line.replace('@', "") + "\n");
    }
    let found = refusals(&code).unwrap_or_else(|why| panic!("{why}"));
    let mut wrong = vec![];
    for (line, column, stands) in &wanted {
        let here: Vec<_> = found.iter().filter(|f| f.0 == *line).collect();
        let good = matches!(here[..], [(_, at, why)] if column.is_none_or(|c| c == *at) && why.contains(stands));
        if !good {
            wrong.push(format!(
                "{:?} wants {column:?} {stands}: {here:?}",
                FAULTS[line - 5].2
            ));
        }
    }
    assert!(
        wrong.is_empty() && found.iter().all(|f| f.0 > 4),
        "{}\n{found:#?}",
        wrong.join("\n")
    );
    println!(
        "{} of {} faults refused, each at its token",
        found.len(),
        FAULTS.len()
    );
}
