//! Tests of how our decode rules are read from their sources (`build/rules.rs`), and of what
//! happens to a rule that this misses.
use super::rules::{read_laws, read_ops, read_rules};
use super::{calls, coral_with_premises, cpu, dir, ours, pinned, Cpu, BLOCKS, FLAG, TOKENS};
use crate::{OpenPremise, PREMISES};

/// A raw string, so that no tool takes this crate for one with a proof.
const VERUS: &str = r"verus!";
const RULE: &str = "impl<O> StepRule<O> for New<O> {}\n";

/// An `impl` of `Named` for `of` with the id `id`, as our rules write it.
fn named(of: &str, id: &str) -> String {
    format!("impl<O> a::Named for {of}<O> {{\n    fn id_exec() -> (s: &'static str) {{\n        \"{id}\"\n    }}\n}}\n")
}

/// What is read from a folder with these files.
fn read(name: &str, files: &[(&str, &str)]) -> Result<Vec<String>, String> {
    let d = dir(&format!("rules-{name}"));
    for (file, text) in files {
        let path = d.join(file);
        std::fs::create_dir_all(path.parent().expect("a folder")).expect("made");
        std::fs::write(path, text).expect("written");
    }
    read_rules(&d)
}

/// **The build knows the decode rules that the sources of `std/decode` declare.**
#[test]
fn the_rules_are_those_that_the_sources_declare() {
    assert_eq!(PREMISES.rules, ours());
    assert!(
        [BLOCKS, TOKENS]
            .iter()
            .all(|id| PREMISES.rules.contains(id)),
        "{:?}",
        PREMISES.rules
    );
}

/// **A rule is read with its own id**, wherever its file is and whatever other strings and comments
/// are around it. A trait bound, a rule in a comment or a string, and a rule for tests are not
/// counted.
#[test]
fn a_rule_is_read_with_its_own_id() {
    let new = named("New", "coral/new");
    let toy = format!(
        "impl<O> StepRule<O> for Toy<O> {{}}\n{}",
        named("Toy", "coral/toy")
    );
    let with = |before: &str| {
        format!(
            "{RULE}impl<O> Named for New<O> {{\n{before}\nfn id_exec() -> (s: &'static str) {{ \"coral/new\" }}\n}}\n"
        )
    };
    for (at, text) in [
        format!("{RULE}{new}"),
        format!("impl<O: OpList>\n    a::b::StepRule<Ops<O>>\n    for New<O>\nwhere O: X {{}}\n{new}"),
        format!("{VERUS} {{ mod deep {{ {RULE}{new} }} }}"),
        with("#[allow(unused, reason = \"not/the-id\")]"),
        with("const X: &'static str = \"not/the-id\"; fn id() -> &'static str { \"nor/this\" }"),
        format!("const Q: (char, char, &str) = ('\"', '\\'', \"}} /* \\\" impl\");\n{RULE}{new}"),
        format!("/* {toy} /* nested */ still */\n// impl<O> StepRule<O> for B<O> {{}}\n{RULE}{new}"),
        format!("const R: &str = r#\"\" impl StepRule for D {{}} // \"#;\n{RULE}{new}"),
        format!(
            "impl<R: StepRule<O>> Other for Old<R> {{}}\nfn f(r: impl StepRule<O>) {{ for x in y {{}} }}\n{RULE}{new}"
        ),
        format!(
            "impl<O> MyStepRule<O> for Old<O> {{}}\n{RULE}{new}\n#[cfg(test)]\nmod tests {{ mod deep {{ {toy} }} }}\n"
        ),
    ]
    .iter()
    .enumerate()
    {
        assert_eq!(
            read(&format!("own-{at}"), &[("a/b/src/deep/er.rs", text)]),
            Ok(vec!["coral/new".to_string()]),
            "{text}"
        );
    }
    let rule = format!("{RULE}{}", named("New", "coral//new"));
    let files = [
        ("a.rs", rule.as_str()),
        ("b/tests.rs", &toy),
        ("b/more_tests.rs", &toy),
        ("c.txt", &toy),
    ];
    assert_eq!(read("files", &files), Ok(vec!["coral//new".to_string()]));
    assert_eq!(
        read("both", &[("a.rs", &rule), ("b.rs", &toy)]),
        Ok(vec!["coral//new".to_string(), "coral/toy".to_string()])
    );
}

/// **No rule is listed under an id that may belong to another**: such a source stops the build, and
/// the error names the file.
#[test]
fn a_rule_whose_id_cannot_be_told_stops_the_build() {
    let (new, wrong) = (named("New", "coral/new"), named("b::New", "coral/wrong"));
    let body = |inner: &str| {
        format!("{RULE}impl<O> Named for New<O> {{ fn id_exec() -> (s: &'static str) {{ {inner} }} }}\n")
    };
    let (path, other) = (
        "is not written by its name alone",
        "may be of another type of that name",
    );
    let (beside, text) = (
        "no `impl` of Named beside it",
        "is not written as `fn id_exec()",
    );
    for (at, (code, why)) in [
        (format!("impl<O> StepRule<O> for a::New<O> {{}}\n{wrong}"), path),
        (format!("{RULE}{wrong}"), path),
        (format!("{RULE}{new}{wrong}"), beside),
        (format!("mod a {{ {RULE} }}\nmod b {{ {new} }}"), other),
        (format!("mod a {{ {RULE} }}\n{new}"), other),
        (format!("impl<O> StepRule<O> for $t<O> {{}}\n{new}"), path),
        (RULE.to_string(), beside),
        (format!("{RULE}impl<O> Named for New<O> {{}}\n"), text),
        (body("ID"), text),
        (body("\"coral/\\x61\""), text),
        (
            format!("{RULE}impl<O> Named for New<O> {{ fn id_exec() -> (s: &'static str) ensures s@ == ({{ \"coral/ok\" }})@ {{ \"acme/new\" }} }}"),
            text,
        ),
        (
            format!("{RULE}impl<O> Named for New<O> {{ fn id_exec() -> &'static str where [(); {{ \"coral/ok\" }}.len()]: {{ \"acme/new\" }} }}"),
            text,
        ),
        (body("concat!(\"coral/\", \"new\")"), text),
        (body("if X { \"coral/a\" } else { \"coral/b\" }"), text),
        (format!("{RULE}impl<O> Named for New<O> {{ #[cfg(x)] fn id_exec() {{ \"coral/a\" }} fn id_exec() {{ \"coral/b\" }} }}"), text),
        (format!("{RULE}{}", named("New", "acme/new")), "does not begin with coral/"),
        (format!("{RULE}{}", named("New", "")), "does not begin with coral/"),
    ]
    .into_iter()
    .enumerate()
    {
        let got = read(&format!("other-{at}"), &[("a.rs", &code)]).expect_err(&code);
        assert!(got.contains("a.rs: ") && got.contains(why), "{code}: {got}");
    }
    let rule = format!("{RULE}{new}");
    assert!(read("twice", &[("a.rs", &rule), ("b.rs", &rule)])
        .expect_err("two")
        .contains("two decode rules register the id coral/new"));
    assert!(read("empty", &[("a.rs", "")])
        .expect_err("none")
        .contains("no decode rule"));
}

/// **A rule of ours that the build missed cannot be served**: its id begins with `coral/` and is
/// not on the list, so a target that names it is refused by that id before anything opens, also for
/// tests, and whether a premise is open or not. A rule whose id does not begin with `coral/` is one
/// from outside, and is served.
#[test]
fn a_rule_that_the_build_missed_is_refused_by_its_id() {
    let (d, _) = pinned("missed");
    let line = format!("serve cpu {} 127.0.0.1:8000", d.display());
    let serve = |rules, open, line: &str| {
        coral_with_premises(
            &Cpu {
                stand_ins: &[],
                rules,
                ..cpu()
            },
            open,
            || Ok(None),
            line,
        )
    };
    let missed: [(&[&str], &str); 3] = [
        (&["coral/new"], "coral/new"),
        (&[TOKENS, "coral/new"], "coral/new"),
        (&["coral/block-refin"], "coral/block-refin"),
    ];
    for (rules, id) in missed {
        for (open, line) in [
            (&[][..], line.clone()),
            (PREMISES.open, line.clone()),
            (PREMISES.open, format!("{line} {FLAG}")),
        ] {
            let (code, out) = serve(rules, open, &line);
            let why = format!("(0 stand-ins, 0 open proof items); no decode rule of this repository has the id {id}");
            assert!(
                code == 2 && out.len() == 1 && out[0].ends_with(&why),
                "{rules:?}: {out:?}"
            );
        }
    }
    let (code, out) = serve(&["acme/new"], PREMISES.open, &line);
    assert!(
        code == 0 && out[1].starts_with("decode rule acme/new: not of this repository"),
        "{out:?}"
    );
}

/// **What a rule from outside is refused for**, in the two halves that the guarantee
/// (`docs/guarantee/05-what-is-claimed.md`) names: an open premise about every run, and an open
/// item that its own target lists. Each refuses it before a device is looked for, and does more
/// than print a line. Controls: with neither, it is served beside this build's premises about rules
/// of ours; and with the flag the target's item is a line of the banner.
#[test]
fn a_rule_from_outside_is_refused_for_premises_about_every_run_and_for_its_targets_own_list() {
    let (d, _) = pinned("outside-held");
    let line = format!("serve cpu {} 127.0.0.1:8000", d.display());
    let about_all = [OpenPremise {
        name: "all.runs",
        rule: None,
    }];
    let own: &[&str] = &["acme.step: its proof is open"];
    let target = |stand_ins| Cpu {
        stand_ins,
        rules: &["acme/new"],
        ..cpu()
    };
    for (stand_ins, open, held) in [
        (&[][..], &about_all[..], "(0 stand-ins, 1 open proof items)"),
        (own, &[], "(1 stand-ins, 0 open proof items)"),
        (own, PREMISES.open, "(1 stand-ins, 0 open proof items)"),
        (own, &about_all, "(1 stand-ins, 1 open proof items)"),
    ] {
        let cpu = target(stand_ins);
        let (code, out) = coral_with_premises(&cpu, open, || Ok(None), &line);
        assert!(
            code == 2
                && out.len() == 1
                && out[0].contains(&format!("refused: this build is not verified {held}")),
            "{out:?}"
        );
        assert!(calls(&cpu).is_empty(), "{held}");
    }
    let (code, out) = coral_with_premises(&target(&[]), PREMISES.open, || Ok(None), &line);
    assert_eq!(code, 0, "{out:?}");
    let (code, out) = coral_with_premises(
        &target(own),
        PREMISES.open,
        || Ok(None),
        &format!("{line} {FLAG}"),
    );
    assert!(
        code == 0 && out[1] == format!("stand-in: {}", own[0]),
        "{out:?}"
    );
}

/// **The build knows this repository's built-in operators and rewrite laws** from `std/ops`,
/// `std/decode` (`OpSpec`, `Meaning`, `MxPart`) and `std/rewrites` (`LawSpec`), and rejects
/// non-`coral/` or duplicate ids at build time.
#[test]
fn built_in_ops_and_laws_are_read_from_sources() {
    for op in [
        "coral/matmul",
        "coral/rms-scale",
        "coral/mx-codes",
        "coral/mx-scales",
        "coral/unmask",
    ] {
        assert!(PREMISES.ops.contains(&op), "missing built-in op {op}");
    }
    for law in [
        "coral/partition",
        "coral/partition-quant",
        "coral/partition-rounded-experts",
    ] {
        assert!(PREMISES.laws.contains(&law), "missing built-in law {law}");
    }
    assert!(!PREMISES.ops.contains(&"coral/spoofed-op"));
    assert!(!PREMISES.laws.contains(&"coral/spoofed-law"));

    let d = dir("ops-and-laws-unit");
    std::fs::write(
        d.join("op.rs"),
        "impl OpSpec for A {}\nimpl Named for A { fn id_exec() -> (s: &'static str) { \"coral/a\" } }\n\
         impl Meaning for B { fn name_exec() -> (s: &'static str) { \"coral/b\" } }\n\
         impl MxPart for C { fn name_exec() -> (s: &'static str) { \"coral/c\" } }\n\
         impl<M: Meaning> OpSpec for ShapedOp<M> {}\n\
         impl<P: MxPart> OpSpec for PartOp<P> {}\n",
    )
    .expect("written");
    assert_eq!(
        read_ops(&[&d]),
        Ok(vec![
            "coral/a".to_string(),
            "coral/b".to_string(),
            "coral/c".to_string()
        ])
    );

    let l = dir("laws-unit");
    std::fs::write(
        l.join("law.rs"),
        "impl<O> LawSpec<O> for L {}\nimpl<O> Named for L { fn id_exec() -> (s: &'static str) { \"coral/l\" } }\n",
    )
    .expect("written");
    assert_eq!(read_laws(&l), Ok(vec!["coral/l".to_string()]));

    let bad = dir("ops-non-coral");
    std::fs::write(
        bad.join("bad.rs"),
        "impl Meaning for Bad { fn name_exec() -> (s: &'static str) { \"acme/bad\" } }\n",
    )
    .expect("written");
    assert!(read_ops(&[&bad]).is_err());
}
