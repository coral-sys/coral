//! Tests of the `serve` and `pin` commands over a stand-in target: the refusals, the banner, the
//! startup order, the exit codes and the pins file, each with input that must be refused.
#![allow(clippy::expect_used, clippy::panic, reason = "tests")]
use crate::command::{
    run_with_process, run_with_premises, KeepInMemory, LookAtFiles, ServeTarget, Options, Process,
    OpenedServer, Say,
};
use crate::{
    run, NotServed, OpenPremise, Output, OutsidePlugin, Pinned, PluginKind, Premises, TableFile,
    PINS, PREMISES,
};
use coral_frontend_traits::{Listen, StopSignal, Stopped};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{mpsc, Arc, Mutex};

/// A stand-in for the target's hash, which changes with the bytes. The real one is the serving
/// root's.
fn toy(bytes: &[u8]) -> [u8; 32] {
    let mut h = [bytes.len() as u8; 32];
    bytes
        .iter()
        .enumerate()
        .for_each(|(i, b)| h[i % 32] = h[i % 32].wrapping_mul(31).wrapping_add(*b));
    h
}

#[path = "../build/flags.rs"]
mod flags;
#[path = "../build/ledger.rs"]
mod ledger;
#[path = "../build/rules.rs"]
mod rules;
#[path = "rules_tests.rs"]
mod rules_tests;
#[path = "plugin_tests.rs"]
mod plugin_tests;
#[path = "lost_line_tests.rs"]
mod lost_line_tests;

/// The stand-in target: a CPU that may be missing, and a server that ends as told.
struct Cpu {
    stand_ins: &'static [&'static str],
    rules: &'static [&'static str],
    /// The rules in its session's table, if they are not just the first of `rules`.
    holds: Option<&'static [&'static str]>,
    /// Outside operator and law plugins declared by the target.
    outside_plugins: &'static [OutsidePlugin<'static>],
    /// Outside plugins present in the opened session's plans, if different from `outside_plugins`.
    holds_plugins: Option<&'static [(PluginKind, &'static str)]>,
    /// What the environment switched on.
    switches: &'static [&'static str],
    device: bool,
    opens: bool,
    ends: Result<(), &'static str>,
    /// What was called, in order.
    calls: Mutex<Vec<String>>,
}

const STAND_INS: &[&str] = &["weights: copied, not checked", "tokens: minted by the test"];
const PROOFS: [&str; 2] = ["first.item", "second.item"];
const FLAG: &str = "--unverified-test-build";

/// The decode rules of `std/decode`.
const TOKENS: &str = "coral/sample-one";
const BLOCKS: &str = "coral/block-refine";

fn cpu() -> Cpu {
    Cpu {
        stand_ins: STAND_INS,
        rules: &[TOKENS],
        holds: None,
        outside_plugins: &[],
        holds_plugins: None,
        switches: &[],
        device: true,
        opens: true,
        ends: Ok(()),
        calls: Mutex::new(vec![]),
    }
}

struct Served {
    ends: Result<(), &'static str>,
    rules: &'static [&'static str],
    outside_plugins: Vec<(PluginKind, &'static str)>,
}
impl OpenedServer for Served {
    fn rules(&self) -> Vec<&str> {
        self.rules.to_vec()
    }
    fn outside_plugins(&self) -> Vec<(PluginKind, &str)> {
        self.outside_plugins.clone()
    }
    fn refuse(self: Box<Self>, why: String) -> NotServed {
        match self.ends.err().and_then(|ends| ends.strip_prefix("held: ")) {
            Some(held) => NotServed::NotAtRest(format!("{why}; then {held}")),
            None => NotServed::Refused(format!("{why}; then it closed")),
        }
    }
    fn serve(self: Box<Self>, at: Listen, say: &mut Say<'_>) -> Result<Stopped, NotServed> {
        assert_eq!((at.host, at.port), ([127, 0, 0, 1], 8000));
        say("cpu: listening");
        let refused = |why: &str| match why.strip_prefix("never: ") {
            Some(why) => NotServed::Refused(why.to_string()),
            None => match why.strip_prefix("held: ") {
                Some(why) => NotServed::NotAtRest(why.to_string()),
                None => NotServed::Stopped(why.to_string()),
            },
        };
        self.ends
            .map(|()| Stopped::Signal(StopSignal::Terminate))
            .map_err(refused)
    }
}

impl Cpu {
    fn call(&self, what: String) {
        self.calls.lock().expect("the calls").push(what);
    }
}

impl ServeTarget for Cpu {
    fn name(&self) -> &'static str {
        "cpu"
    }
    fn stand_ins(&self) -> &'static [&'static str] {
        self.stand_ins
    }
    fn rules(&self) -> Vec<&'static str> {
        self.rules.to_vec()
    }
    fn outside_plugins(&self) -> Vec<OutsidePlugin<'_>> {
        self.outside_plugins.to_vec()
    }
    fn options(&self) -> Vec<&'static str> {
        vec!["--pages", "--objects"]
    }
    fn switches(&self) -> Vec<String> {
        self.switches.iter().map(|s| s.to_string()).collect()
    }
    fn find_device(&self, options: &Options<'_>, say: &mut Say<'_>) -> Result<(), String> {
        say("cpu: looking");
        self.call(format!(
            "find {:?} {:?}",
            options.get("--pages"),
            options.get("--objects")
        ));
        if self.device {
            Ok(())
        } else {
            Err("no CPU device: planted".to_string())
        }
    }
    fn sha256(&self) -> crate::HashOf {
        toy
    }
    fn file_digest(&self) -> crate::HashOf {
        toy
    }
    fn tables(&self, _: &Path) -> Result<Vec<TableFile>, String> {
        Ok(vec![TableFile {
            name: "table.bin".to_string(),
            bytes: vec![7],
        }])
    }
    fn open(
        &self,
        checkpoint: &Pinned,
        _: &Options<'_>,
        say: &mut Say<'_>,
    ) -> Result<Box<dyn OpenedServer>, NotServed> {
        say("cpu: opening");
        self.call(format!("open {}", checkpoint.pins.len()));
        (checkpoint.drop_page_cache)(
            &std::fs::File::open(checkpoint.dir.join(crate::PINS)).expect("the pins file"),
        );
        if self.opens {
            let rules = self.holds.or(self.rules.get(..1)).unwrap_or(&[TOKENS]);
            let outside_plugins = match self.holds_plugins {
                Some(plugins) => plugins.to_vec(),
                None => self
                    .outside_plugins
                    .iter()
                    .map(|p| (p.kind, p.id))
                    .collect(),
            };
            Ok(Box::new(Served {
                ends: self.ends,
                rules,
                outside_plugins,
            }))
        } else {
            Err("weights: planted".into())
        }
    }
}

/// An empty directory for one test.
fn dir(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("coral-server-{}-{name}", std::process::id()));
    if d.exists() {
        std::fs::remove_dir_all(&d).expect("removed");
    }
    std::fs::create_dir_all(&d).expect("a directory");
    d
}

/// The exit code and the printed lines of `coral <line>` with the premises `proofs` open.
fn coral(cpu: &Cpu, proofs: &[&str], line: &str) -> (i32, Vec<String>) {
    coral_with(cpu, proofs, || Ok(None), line)
}

/// [`coral`] with a given answer about the limit on open files.
fn coral_with(cpu: &Cpu, proofs: &[&str], files: LookAtFiles, line: &str) -> (i32, Vec<String>) {
    let open: Vec<OpenPremise<'_>> = proofs
        .iter()
        .map(|name| OpenPremise { name, rule: None })
        .collect();
    coral_with_premises(cpu, &open, files, line)
}

/// [`coral_with`] with premises that may be about one rule.
fn coral_with_premises(
    cpu: &Cpu,
    open: &[OpenPremise<'_>],
    files: LookAtFiles,
    line: &str,
) -> (i32, Vec<String>) {
    let args: Vec<String> = line.split(' ').map(str::to_string).collect();
    let mut out = Vec::new();
    let premises = Premises {
        open,
        trusted: 3,
        rules: PREMISES.rules,
        ops: PREMISES.ops,
        laws: PREMISES.laws,
        test_build: &[],
        flag: Some(FLAG),
        plugin_stamps: &[],
    };
    let code = run_with_premises(&args, &[cpu], premises, files, &mut out).expect("written");
    (
        code,
        String::from_utf8(out)
            .expect("text")
            .lines()
            .map(str::to_string)
            .collect(),
    )
}

/// The calls that the target got.
fn calls(cpu: &Cpu) -> Vec<String> {
    cpu.calls.lock().expect("the calls").clone()
}

/// A pinned directory, and the line that `serve` prints for it.
fn pinned(name: &str) -> (PathBuf, String) {
    let d = dir(name);
    std::fs::write(d.join("config.json"), "{}").expect("written");
    assert_eq!(
        coral(&cpu(), &PROOFS, &format!("pin cpu {}", d.display())).0,
        0
    );
    let digest = crate::hex(&Pinned::read(&d, toy, toy).expect("pinned").digest);
    let line = format!(
        "serving {} (coral.pins sha256 {digest}): the weights are the files it lists",
        d.display()
    );
    (d, line)
}

/// What a run prints after the banner until it stops cleanly, the target's own lines included.
fn served(serving: &str) -> Vec<String> {
    let closing = "coral-server: received SIGTERM, closing";
    [
        "cpu: looking",
        serving,
        "cpu: opening",
        "cpu: listening",
        closing,
    ]
    .map(str::to_string)
    .to_vec()
}

fn banner(stand_ins: &[&str], proofs: &[&str]) -> Vec<String> {
    let mut b = vec!["UNVERIFIED TEST BUILD: nothing served is verified".to_string()];
    b.extend(stand_ins.iter().map(|r| format!("stand-in: {r}")));
    b.extend(proofs.iter().map(|r| format!("open proof: {r}")));
    b
}

#[test]
fn without_the_flag_an_open_build_refuses_and_touches_nothing() {
    for (stand_ins, proofs) in [
        (STAND_INS, &PROOFS[..]),
        (STAND_INS, &[]),
        (&[][..], &PROOFS),
    ] {
        let cpu = Cpu { stand_ins, ..cpu() };
        let (code, out) = coral(&cpu, proofs, "serve cpu /nowhere 127.0.0.1:8000");
        let want = format!(
            "coral serve cpu: refused: this build is not verified ({} stand-ins, {} open proof items){}; \
             --unverified-test-build serves with it for tests and lists them",
            stand_ins.len(),
            proofs.len(),
            // Each stand-in in its own words, so that an operator reads the reason and not only a
            // number.
            stand_ins.iter().map(|r| format!("; stand-in: {r}")).collect::<String>()
        );
        assert_eq!((code, out), (2, vec![want]));
        assert!(calls(&cpu).is_empty());
    }
}

/// The command that the binary runs uses this build's premises. A target is refused if one of them
/// holds it back, and otherwise goes on to its device. A build with the flag is one for tests, and
/// is refused in any case.
#[test]
fn the_shipped_command_is_given_this_builds_premises() {
    for rule in [TOKENS, BLOCKS] {
        let held = PREMISES
            .open
            .iter()
            .filter(|premise| premise.rule.is_none_or(|r| r == rule))
            .count();
        let done = Cpu {
            stand_ins: &[],
            rules: if rule == TOKENS { &[TOKENS] } else { &[BLOCKS] },
            ..cpu()
        };
        let args: Vec<String> = "serve cpu /nowhere 127.0.0.1:8000"
            .split(' ')
            .map(str::to_string)
            .collect();
        let mut out = Vec::new();
        assert_eq!(
            run(&args, &[&done], &mut out).expect("written"),
            crate::REFUSED
        );
        let said = String::from_utf8(out).expect("text");
        let refused = held > 0 || crate::FLAG.is_some();
        assert_eq!(
            said.contains(&format!("(0 stand-ins, {held} open proof items")),
            refused,
            "{rule}: {said}"
        );
        assert_eq!(
            said.contains("--cfg feature="),
            crate::FLAG.is_some(),
            "{rule}: {said}"
        );
        assert_eq!(calls(&done).len(), usize::from(!refused), "{rule}: {said}");
    }
}

#[test]
fn with_the_flag_the_banner_is_the_table_line_by_line_and_comes_first() {
    let (d, serving) = pinned("banner");
    let line = format!("serve cpu {} 127.0.0.1:8000 {FLAG}", d.display());
    let more: &[&str] = &["first.item", "added.item", "second.item"];
    for proofs in [&PROOFS[..], more] {
        let mut want = banner(STAND_INS, proofs);
        want.extend(served(&serving));
        assert_eq!(coral(&cpu(), proofs, &line), (0, want));
    }
    let longer = Cpu {
        stand_ins: &["one", "two", "three"],
        ..cpu()
    };
    let want = banner(&["one", "two", "three"], &PROOFS);
    assert_eq!(coral(&longer, &PROOFS, &line).1[..want.len()], want);
}

/// **What the environment switched on is printed after the banner**, before the device is looked
/// for, also in a verified build.
#[test]
fn a_switch_is_named_with_the_banner() {
    let (d, serving) = pinned("switch");
    let line = format!("serve cpu {} 127.0.0.1:8000", d.display());
    let limits =
        "what is proved, trusted and tested: coral/docs/guarantee/README.md; 3 trusted premises"
            .to_string();
    for (stand_ins, proofs, flag, first) in [
        (
            STAND_INS,
            &PROOFS[..],
            format!(" {FLAG}"),
            banner(STAND_INS, &PROOFS),
        ),
        (&[][..], &[][..], String::new(), vec![limits]),
    ] {
        let on = Cpu {
            stand_ins,
            switches: &["LOG=1: a line for each request"],
            ..cpu()
        };
        let mut want = first;
        want.push("LOG=1: a line for each request".to_string());
        want.extend(served(&serving));
        assert_eq!(coral(&on, proofs, &format!("{line}{flag}")), (0, want));
    }
}

/// A target that no premise holds back serves without the flag.
#[test]
fn with_nothing_open_the_build_names_its_limits_and_with_the_flag_it_serves_for_tests() {
    let (d, serving) = pinned("closed");
    let line = format!("serve cpu {} 127.0.0.1:8000", d.display());
    let done = Cpu {
        stand_ins: &[],
        ..cpu()
    };
    let mut want = vec![
        "what is proved, trusted and tested: coral/docs/guarantee/README.md; 3 trusted premises"
            .to_string(),
    ];
    want.extend(served(&serving));
    assert_eq!(coral(&done, &[], &line), (0, want));
    let looked = "find None None";
    assert_eq!(
        calls(&done),
        [looked, "open 2"],
        "the target is not told of tests"
    );
    // The flag is no error then: a test may pass it whether or not anything is open. With it
    // nothing is claimed about what is served.
    let tested = Cpu {
        stand_ins: &[],
        ..cpu()
    };
    let mut want = vec!["UNVERIFIED TEST BUILD: nothing served is verified".to_string()];
    want.extend(served(&serving));
    assert_eq!(coral(&tested, &[], &format!("{line} {FLAG}")), (0, want));
    assert_eq!(calls(&tested), [looked, "open 2"]);
}

/// **A session may only have rules that its target names**, since those names decided which
/// premises hold the target back. A session with another rule in its table, alone or beside a named
/// one, is refused after it has opened, and closed. So is a session without a rule. This also holds
/// for a start for tests, where a mistake in the list is found first. Controls: a session with the
/// second of two named rules serves, and so does one with both.
#[test]
fn a_session_with_a_rule_that_its_target_does_not_name_is_refused() {
    let (d, serving) = pinned("unnamed");
    let line = format!("serve cpu {} 127.0.0.1:8000", d.display());
    let of_blocks = [OpenPremise {
        name: "block.run",
        rule: Some(BLOCKS),
    }];
    let serve = |rules, holds, line: &str| {
        coral_with_premises(
            &Cpu {
                stand_ins: &[],
                rules,
                holds: Some(holds),
                ..cpu()
            },
            &of_blocks,
            || Ok(None),
            line,
        )
    };
    let refused: [(&[&str], &str); 7] = [
        (&[BLOCKS], BLOCKS),
        (&["acme/spec-decode"], "acme/spec-decode"),
        (&["coral/sample-on"], "coral/sample-on"),
        (&[TOKENS, BLOCKS], BLOCKS),
        (&[BLOCKS, TOKENS], BLOCKS),
        (
            &[TOKENS, "acme/tree", TOKENS, BLOCKS],
            "acme/tree, coral/block-refine",
        ),
        (&[], ""),
    ];
    for line in [line.clone(), format!("{line} {FLAG}")] {
        for (holds, other) in refused {
            let (code, out) = serve(&[TOKENS], holds, &line);
            let why = match other {
                "" => "no decode rule".to_string(),
                _ => format!("the decode rule {other}, and the target names [{TOKENS}]"),
            };
            let why =
                format!("coral serve cpu: refused: the opened session has {why}; then it closed");
            assert_eq!((code, out.last()), (2, Some(&why)), "{out:?}");
            assert!(!out.contains(&"cpu: listening".to_string()), "{out:?}");
        }
        let (code, out) = serve(&[TOKENS], &[TOKENS], &line);
        assert!(code == 0 && out.ends_with(&served(&serving)), "{out:?}");
    }
    for holds in [&[BLOCKS][..], &[TOKENS, BLOCKS]] {
        assert_eq!(
            serve(&[TOKENS, BLOCKS], holds, &format!("{line} {FLAG}")).0,
            0,
            "{holds:?}"
        );
    }
}

/// **If an opened server is refused and its devices do not come to rest when it is closed, the
/// command says so**, with that exit code and line and not those of a refusal.
#[test]
fn a_refused_rule_over_devices_not_at_rest_is_told_as_that() {
    let (d, _) = pinned("unnamed-held");
    let held = Cpu {
        stand_ins: &[],
        holds: Some(&[BLOCKS]),
        ends: Err("held: a drain failed"),
        ..cpu()
    };
    let (code, out) = coral_with_premises(
        &held,
        &[],
        || Ok(None),
        &format!("serve cpu {} 127.0.0.1:8000", d.display()),
    );
    let why = format!("the devices did not come to rest: the opened session has the decode rule {BLOCKS}, and the target names [{TOKENS}]; then a drain failed");
    assert_eq!(
        (code, out.last()),
        (crate::NOT_AT_REST, Some(&why)),
        "{out:?}"
    );
}

/// **A target brings a decode rule of its own by naming its id**, which this crate has never seen.
/// It is served without the flag, and nothing here changes for it: alone, beside a rule that the
/// ledger knows, and with an id that only resembles one of ours. No premise about a rule of ours
/// holds it back, not even this build's own. For each such rule the server prints that no premise
/// speaks of it. A premise about every deployment holds it back like any other target.
#[test]
fn a_rule_from_outside_is_served_beside_a_premise_about_another_rule() {
    let (d, serving) = pinned("outside");
    let line = format!("serve cpu {} 127.0.0.1:8000", d.display());
    let of_blocks = [OpenPremise {
        name: "block.run",
        rule: Some(BLOCKS),
    }];
    let serve = |rules, open: &[OpenPremise<'_>], line: &str| {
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
    let limits =
        "what is proved, trusted and tested: coral/docs/guarantee/README.md; 3 trusted premises";
    let outside: [(&[&str], &[&str]); 3] = [
        (&["acme/spec-decode"], &["acme/spec-decode"]),
        (
            &[TOKENS, "acme/spec-decode", "acme/tree"],
            &["acme/spec-decode", "acme/tree"],
        ),
        (&["acme/block-refine"], &["acme/block-refine"]),
    ];
    for (rules, named) in outside {
        for open in [&[][..], &of_blocks, PREMISES.open] {
            let of_rule = |r| {
                format!("decode rule {r}: not of this repository. What it promises a client is its own word, and no premise speaks of it")
            };
            let of_premise = |r: &OpenPremise<'_>| {
                format!(
                    "open proof, of {} alone, not served here: {}",
                    r.rule.expect("a premise about one rule"),
                    r.name
                )
            };
            let mut want = vec![limits.to_string()];
            want.extend(named.iter().map(of_rule));
            want.extend(open.iter().map(of_premise));
            want.extend(served(&serving));
            assert_eq!(serve(rules, open, &line), (0, want), "{rules:?}");
        }
        let (code, out) = serve(
            rules,
            &[OpenPremise {
                name: "all.runs",
                rule: None,
            }],
            &line,
        );
        assert!(
            code == 2 && out[0].contains(&format!("(0 stand-ins, 1 open proof items); {FLAG} ")),
            "{out:?}"
        );
    }
    assert_eq!(serve(&[TOKENS], &of_blocks, &line).0, 0);
    // A target that names no rule is never served, not even for tests, whether a premise is open or
    // not. Nothing is opened for it, and its refusal does not mention the flag.
    for (open, held, line) in [
        (&of_blocks[..], 1, line.clone()),
        (&[], 0, line.clone()),
        (&of_blocks, 1, format!("{line} {FLAG}")),
        (&[], 0, format!("{line} {FLAG}")),
    ] {
        let (code, out) = serve(&[], open, &line);
        let why = format!(
            "{held} open proof items); the target names no decode rule, and a target without one is not served"
        );
        assert!(
            code == 2 && out.len() == 1 && out[0].ends_with(&why),
            "{out:?}"
        );
    }
    // A premise about every rule holds back a target with a known rule too, but not because of that
    // rule, so the refusal says nothing about the rule.
    let (_, out) = serve(
        &[TOKENS],
        &[OpenPremise {
            name: "all.runs",
            rule: None,
        }],
        &line,
    );
    assert!(
        out[0].contains(&format!("(0 stand-ins, 1 open proof items); {FLAG} ")),
        "{out:?}"
    );
}

/// **An open premise about one rule holds back the targets that serve that rule**, and those that
/// name no rule. A target with another rule is served without the flag, and prints the premise all
/// the same.
#[test]
fn a_premise_about_one_rule_holds_the_targets_of_that_rule() {
    let (d, serving) = pinned("rule");
    let line = format!("serve cpu {} 127.0.0.1:8000", d.display());
    let of_blocks = [OpenPremise {
        name: "block.run",
        rule: Some(BLOCKS),
    }];
    let serve = |rules, open: &[OpenPremise<'_>], line: &str| {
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
    let mut want = vec![
        "what is proved, trusted and tested: coral/docs/guarantee/README.md; 3 trusted premises"
            .to_string(),
        format!("open proof, of {BLOCKS} alone, not served here: block.run"),
    ];
    want.extend(served(&serving));
    assert_eq!(serve(&[TOKENS], &of_blocks, &line), (0, want));
    let refused = |rules, open: &[OpenPremise<'_>], held: usize| {
        let (code, out) = serve(rules, open, &line);
        assert_eq!((code, out.len()), (2, 1), "{rules:?}: {out:?}");
        assert!(
            out[0].contains(&format!("(0 stand-ins, {held} open proof items)")),
            "{rules:?}: {out:?}"
        );
    };
    for rules in [&[BLOCKS][..], &[TOKENS, BLOCKS], &[]] {
        refused(rules, &of_blocks, 1);
    }
    // A premise about no particular rule holds back every target. The count is of the premises that
    // hold this target back.
    let both = [
        of_blocks[0],
        OpenPremise {
            name: "all.runs",
            rule: None,
        },
    ];
    refused(&[TOKENS], &both, 1);
    refused(&[BLOCKS], &both, 2);
    let (code, out) = serve(&[TOKENS], &both, &format!("{line} {FLAG}"));
    let premises = [
        format!("open proof, of {BLOCKS} alone, not served here: block.run"),
        "open proof: all.runs".into(),
    ];
    assert_eq!((code, &out[1..3]), (0, &premises[..]));
}

/// **A build for tests always needs the flag**, whatever else is closed, and its banner names the
/// cfgs.
#[test]
fn a_build_for_tests_needs_the_flag_and_names_its_cfgs() {
    let (d, serving) = pinned("cfgs");
    let line = format!("serve cpu {} 127.0.0.1:8000", d.display());
    let serve = |flag, line: &str| {
        let args: Vec<String> = line.split(' ').map(str::to_string).collect();
        let premises = Premises {
            open: &[],
            trusted: 3,
            rules: PREMISES.rules,
            ops: PREMISES.ops,
            laws: PREMISES.laws,
            test_build: &["coral_a", "coral_b"],
            flag,
            plugin_stamps: &[],
        };
        let mut out = Vec::new();
        let done = Cpu {
            stand_ins: &[],
            ..cpu()
        };
        let code =
            run_with_premises(&args, &[&done], premises, || Ok(None), &mut out).expect("written");
        (
            code,
            String::from_utf8(out)
                .expect("text")
                .lines()
                .map(str::to_string)
                .collect::<Vec<_>>(),
        )
    };
    let (code, out) = serve(Some(FLAG), &line);
    let why =
        "(0 stand-ins, 0 open proof items, built for tests with --cfg coral_a, built for tests with --cfg coral_b)";
    assert_eq!((code, out.len()), (2, 1), "{out:?}");
    assert!(out[0].contains(why), "{out:?}");
    let mut want: Vec<String> = [
        "UNVERIFIED TEST BUILD: nothing served is verified",
        "a test build: --cfg coral_a",
        "a test build: --cfg coral_b",
    ]
    .map(str::to_string)
    .to_vec();
    want.extend(served(&serving));
    assert_eq!(serve(Some(FLAG), &format!("{line} {FLAG}")), (0, want));
    // A test build without the feature of the flag cannot be started at all, and its refusal does
    // not mention the flag.
    let (code, out) = serve(None, &line);
    assert!(
        code == 2 && out.len() == 1 && out[0].ends_with(why),
        "{out:?}"
    );
    assert_eq!(serve(None, &format!("{line} {FLAG}")).0, 2);
}

/// **A build without the flag refuses it like any unknown option**, before a device is looked for,
/// and neither its usage nor any refusal mentions it. Control: the same lines in a build with the
/// flag, which do mention it.
#[test]
fn a_build_without_the_flag_does_not_know_it() {
    let (d, serving) = pinned("no-flag");
    let line = format!("serve cpu {} 127.0.0.1:8000", d.display());
    let run = |flag, open: &[&str], line: &str| {
        let cpu = Cpu {
            stand_ins: &[],
            ..cpu()
        };
        let args: Vec<String> = line.split(' ').map(str::to_string).collect();
        let open: Vec<OpenPremise<'_>> = open
            .iter()
            .map(|name| OpenPremise { name, rule: None })
            .collect();
        let premises = Premises {
            open: &open,
            trusted: 3,
            rules: PREMISES.rules,
            ops: PREMISES.ops,
            laws: PREMISES.laws,
            test_build: &[],
            flag,
            plugin_stamps: &[],
        };
        let mut out = Vec::new();
        let code =
            run_with_premises(&args, &[&cpu], premises, || Ok(None), &mut out).expect("written");
        (
            code,
            String::from_utf8(out).expect("text"),
            calls(&cpu).len(),
        )
    };
    // With every premise closed it serves, and it treats the flag as an unknown word.
    let (code, said, _) = run(None, &[], &line);
    assert!(
        code == 0 && said.contains(&serving) && !said.contains("UNVERIFIED"),
        "{said}"
    );
    let unknown = format!(
        "coral serve cpu: refused: unknown option `{FLAG}`; options: [--pages, --objects]\n"
    );
    assert_eq!(run(None, &[], &format!("{line} {FLAG}")), (2, unknown, 0));
    // A wrong command line, an unknown option and an open premise.
    let wrong = format!("{line} --other");
    for (open, line) in [(&[][..], "serve cpu"), (&[], &wrong), (&PROOFS, &line)] {
        let (code, said, _) = run(None, open, line);
        assert!(
            code == 2 && !said.contains("unverified") && !said.contains("for tests"),
            "{said}"
        );
        let (code, said, _) = run(Some(FLAG), open, line);
        assert!(code == 2 && said.contains(FLAG), "{said}");
    }
}

/// **The build has the flag exactly when it has the feature**, and then it is a build for tests,
/// even without another cfg.
#[test]
fn the_flag_comes_with_its_feature_which_makes_a_build_for_tests() {
    #[cfg(feature = "unverified-test-build")]
    let has = true;
    #[cfg(not(feature = "unverified-test-build"))]
    let has = false;
    assert_eq!(
        (crate::FLAG, PREMISES.flag),
        (has.then_some(FLAG), has.then_some(FLAG))
    );
    let told = if has {
        "; --unverified-test-build does it"
    } else {
        ""
    };
    assert_eq!(crate::flag_suffix_hint("does it"), told);
    // The build script and the compiler see the same feature, and it is listed once.
    let feature: &[&str] = if has {
        &["feature=\"unverified-test-build\""]
    } else {
        &[]
    };
    assert_eq!(
        (
            PREMISES.test_build,
            crate::unverified::test_build().as_slice()
        ),
        (feature, feature)
    );
}

/// Which variables of a build script make the build one for tests: any cfg or feature that is not
/// rustc's own, also one that nobody here knows.
#[test]
fn every_cfg_that_is_not_rustcs_own_makes_a_build_for_tests() {
    let found = |given: &[(&str, &str)]| {
        flags::test_cfgs(given.iter().map(|(n, v)| (n.to_string(), v.to_string())))
    };
    // What cargo gives this target in a plain build, a release build included, beside variables
    // that are no cfg.
    let plain = [
        ("CARGO_CFG_DEBUG_ASSERTIONS", ""),
        ("CARGO_CFG_FEATURE", ""),
        ("CARGO_CFG_PANIC", "unwind"),
        ("CARGO_CFG_TARGET_ABI", ""),
        ("CARGO_CFG_TARGET_ARCH", "x86_64"),
        ("CARGO_CFG_TARGET_ENDIAN", "little"),
        ("CARGO_CFG_TARGET_ENV", "gnu"),
        ("CARGO_CFG_TARGET_FAMILY", "unix"),
        ("CARGO_CFG_TARGET_FEATURE", "fxsr,sse,sse2"),
        ("CARGO_CFG_TARGET_HAS_ATOMIC", "16,32,64,8,ptr"),
        (
            "CARGO_CFG_TARGET_HAS_ATOMIC_PRIMITIVE_ALIGNMENT",
            "16,32,64,8,ptr",
        ),
        ("CARGO_CFG_TARGET_OS", "linux"),
        ("CARGO_CFG_TARGET_POINTER_WIDTH", "64"),
        ("CARGO_CFG_TARGET_VENDOR", "unknown"),
        ("CARGO_CFG_UNIX", ""),
        ("CARGO_FEATURE_DEFAULT", "1"),
        ("CORAL_ROOT", "coral_x"),
    ];
    assert_eq!(found(&plain), [""; 0]);
    let with = |variable, value| found(&[&plain[..], &[(variable, value)]].concat());
    for (variable, cfg) in [
        ("CARGO_CFG_CORAL_RECORD_CALLS", "coral_record_calls"),
        ("CARGO_CFG_CORAL_FAKE_DRIVER", "coral_fake_driver"),
        ("CARGO_CFG_CORAL_MUT", "coral_mut"),
        ("CARGO_CFG_VERUS_KEEP_GHOST", "verus_keep_ghost"),
        ("CARGO_CFG_TOKIO_UNSTABLE", "tokio_unstable"),
        ("CARGO_CFG_OF_TOMORROW", "of_tomorrow"),
        ("CARGO_CFG_TARGET_OS_TOO", "target_os_too"),
    ] {
        assert_eq!(with(variable, "a"), [cfg]);
    }
    // One of rustc's own cfgs with another value, or with one more, selects code too. The
    // processor's features do not count.
    for (variable, value, cfg) in [
        (
            "CARGO_CFG_TARGET_OS",
            "fake,linux",
            "target_os=\"fake,linux\"",
        ),
        ("CARGO_CFG_TARGET_ENV", "musl", "target_env=\"musl\""),
        ("CARGO_CFG_UNIX", "fake", "unix=\"fake\""),
        ("CARGO_CFG_PANIC", "fake,unwind", "panic=\"fake,unwind\""),
        (
            "CARGO_CFG_DEBUG_ASSERTIONS",
            "fake",
            "debug_assertions=\"fake\"",
        ),
        (
            "CARGO_CFG_TARGET_HAS_ATOMIC_PRIMITIVE_ALIGNMENT",
            "16,32,64,8,fake,ptr",
            "target_has_atomic_primitive_alignment=\"16,32,64,8,fake,ptr\"",
        ),
    ] {
        assert_eq!(with(variable, value), [cfg]);
    }
    assert_eq!(with("CARGO_CFG_PANIC", "abort"), [""; 0]);
    assert_eq!(
        with("CARGO_CFG_TARGET_FEATURE", "avx2,fxsr,sse,sse2"),
        [""; 0]
    );
    // A feature, by either of cargo's two variables. One from RUSTFLAGS is only in the first, and a
    // bare `--cfg feature` empties that one.
    let flag = "feature=\"unverified-test-build\"";
    assert_eq!(with("CARGO_CFG_FEATURE", "default"), [""; 0]);
    assert_eq!(
        with("CARGO_CFG_FEATURE", "default,unverified-test-build"),
        [flag]
    );
    assert_eq!(with("CARGO_FEATURE_UNVERIFIED_TEST_BUILD", "1"), [flag]);
    let both = [
        ("CARGO_CFG_FEATURE", "unverified-test-build,of-tomorrow"),
        ("CARGO_FEATURE_UNVERIFIED_TEST_BUILD", "1"),
    ];
    assert_eq!(found(&both), ["feature=\"of-tomorrow\"", flag]);
    assert_eq!(
        with("CARGO_CFG_FEATURE", "unverified-test-build,"),
        ["feature=\"\"", flag],
        "an empty one beside it"
    );
}

#[test]
fn a_wrong_command_line_is_refused_before_the_banner() {
    let refused = |line: &str, why: &str| {
        let cpu = cpu();
        let (code, out) = coral(&cpu, &PROOFS, line);
        assert_eq!(code, 2, "{line}");
        assert_eq!(out.len(), 1, "{line}: {out:?}");
        assert!(out[0].contains(why), "{line}: {out:?}");
        assert!(calls(&cpu).is_empty());
    };
    let serve = "serve cpu /nowhere 127.0.0.1:8000";
    for wrong in [
        "--unverified-test-builds",
        "--unverified",
        "--Unverified-test-build",
        "unverified-test-build",
    ] {
        refused(
            &format!("{serve} {wrong}"),
            &format!("unknown option `{wrong}`"),
        );
    }
    refused(
        &format!("{serve} {FLAG} {FLAG}"),
        "--unverified-test-build: given twice",
    );
    refused(&format!("{serve} {FLAG} --pages"), "--pages: no value");
    refused(&format!("{serve} --pages {FLAG}"), "--pages: no value");
    refused(
        &format!("{serve} {FLAG} --pages 1 --pages 2"),
        "--pages: given twice",
    );
    for address in [
        "127.0.0.1",
        "127.0.0.1:",
        "127.0.0:80",
        "+1.0.0.1:80",
        "127.0.0.1:65536",
        "localhost:80",
    ] {
        refused(
            &format!("serve cpu /nowhere {address} {FLAG}"),
            "is not <IPv4>:<port>",
        );
    }
    refused(
        "serve gpu /nowhere 127.0.0.1:8000",
        "unknown target `gpu`; targets: [cpu]",
    );
    refused("serve cpu /nowhere", "usage: coral serve");
    refused("pin cpu", "usage: coral serve");
}

#[test]
fn the_device_is_looked_for_before_the_directory_is_read() {
    let line = format!("serve cpu /nowhere 127.0.0.1:8000 --pages 9 {FLAG}");
    let none = Cpu {
        device: false,
        ..cpu()
    };
    let (code, out) = coral(&none, &PROOFS, &line);
    let mut want = banner(STAND_INS, &PROOFS);
    want.extend(
        [
            "cpu: looking",
            "coral serve cpu: refused: no CPU device: planted",
        ]
        .map(str::to_string),
    );
    assert_eq!((code, out), (2, want));
    assert_eq!(calls(&none), ["find Some(\"9\") None"]);
    let there = cpu();
    let (code, out) = coral(&there, &PROOFS, &line);
    assert_eq!(code, 2);
    assert!(
        out[banner(STAND_INS, &PROOFS).len() + 1]
            .starts_with("coral serve cpu: refused: /nowhere/coral.pins: "),
        "{out:?}"
    );
    assert_eq!(calls(&there).len(), 1);
}

/// **A server asks once that its process stays in host memory, when it is open and before it
/// serves.** It prints that it does, or why not, and serves either way. A start that opens nothing
/// does not ask.
#[test]
fn a_ready_server_asks_to_stay_in_memory() {
    static ASKED: AtomicUsize = AtomicUsize::new(0);
    fn asked(done: Result<(), String>) -> Result<(), String> {
        ASKED.fetch_add(1, Ordering::SeqCst);
        done
    }
    let (d, _) = pinned("stays-in-memory");
    let args = format!("serve cpu {} 127.0.0.1:8000 {FLAG}", d.display());
    let args: Vec<String> = args.split(' ').map(str::to_string).collect();
    let start = |keep: KeepInMemory, opens| {
        let premises = Premises {
            open: &[],
            trusted: 3,
            rules: PREMISES.rules,
            ops: PREMISES.ops,
            laws: PREMISES.laws,
            test_build: &[],
            flag: Some(FLAG),
            plugin_stamps: &[],
        };
        let mut out = Vec::new();
        let process = Process {
            files: || Ok(None),
            keep_resident: Some(keep),
            drop_page_cache: |_| (),
        };
        let code = run_with_process(
            &args,
            &[&Cpu { opens, ..cpu() }],
            premises,
            process,
            &mut out,
        )
        .expect("written");
        (
            code,
            String::from_utf8(out).expect("text"),
            ASKED.swap(0, Ordering::SeqCst),
        )
    };
    let (code, out, times) = start(|| asked(Ok(())), true);
    assert_eq!((code, times), (crate::CLEAN, 1));
    // A thread asks beside the first requests, so its line may stand on either side of this one.
    let line = "\nthe process stays in the host's memory: none of it is swapped out\n";
    assert!(
        out.contains(line) && out.contains("\ncpu: listening\n"),
        "{out}"
    );
    let (code, out, times) = start(|| asked(Err("planted".into())), true);
    assert_eq!((code, times), (crate::CLEAN, 1), "it serves all the same");
    assert!(
        out.contains("stands until it is back: planted\n") && out.contains("\ncpu: listening\n"),
        "{out}"
    );
    let (code, out, times) = start(|| asked(Ok(())), false);
    assert_eq!((code, times), (crate::REFUSED, 0), "{out}");
}

/// **The target receives with its checkpoint what the program wants done with each file that was
/// read.** A start that was given nothing for this does nothing.
#[test]
fn a_target_finds_what_is_done_with_a_file() {
    static FILES: AtomicUsize = AtomicUsize::new(0);
    fn counted(_: &std::fs::File) {
        FILES.fetch_add(1, Ordering::SeqCst);
    }
    let (d, _) = pinned("file-read");
    let args = format!("serve cpu {} 127.0.0.1:8000 {FLAG}", d.display());
    let args: Vec<String> = args.split(' ').map(str::to_string).collect();
    let premises = Premises {
        open: &[],
        trusted: 3,
        rules: PREMISES.rules,
        ops: PREMISES.ops,
        laws: PREMISES.laws,
        test_build: &[],
        flag: Some(FLAG),
        plugin_stamps: &[],
    };
    let process = Process {
        files: || Ok(None),
        keep_resident: None,
        drop_page_cache: counted,
    };
    let code =
        run_with_process(&args, &[&cpu()], premises, process, &mut Vec::new()).expect("written");
    assert_eq!((code, FILES.load(Ordering::SeqCst)), (crate::CLEAN, 1));
}

/// If there are too few open files for every connection, a line says so after the banner and before
/// the device. If there are too few for any, the start is refused.
#[test]
fn the_limit_on_open_files_is_looked_at_before_the_device() {
    let (d, _) = pinned("files");
    let line = format!("serve cpu {} 127.0.0.1:8000 {FLAG}", d.display());
    let (code, plain) = coral(&cpu(), &PROOFS, &line);
    let few = coral_with(&cpu(), &PROOFS, || Ok(Some("few files".to_string())), &line);
    let at = banner(STAND_INS, &PROOFS).len();
    assert_eq!((code, few.0, few.1[at].as_str()), (0, 0, "few files"));
    assert_eq!([&few.1[..at], &few.1[at + 1..]].concat(), plain);
    let none = cpu();
    let (code, out) = coral_with(&none, &PROOFS, || Err("no files".to_string()), &line);
    assert_eq!(
        (code, out.last().map(String::as_str)),
        (2, Some("coral serve cpu: refused: no files"))
    );
    assert!(calls(&none).is_empty());
}

#[test]
fn a_refused_startup_and_a_stopped_session_have_their_own_exit_codes() {
    let (d, _) = pinned("codes");
    let line = format!("serve cpu {} 127.0.0.1:8000 {FLAG}", d.display());
    let last = |cpu: &Cpu| {
        let (code, out) = coral(cpu, &PROOFS, &line);
        (code, out.last().cloned().unwrap_or_default())
    };
    let refused = "coral serve cpu: refused: weights: planted".to_string();
    assert_eq!(
        last(&Cpu {
            opens: false,
            ..cpu()
        }),
        (2, refused)
    );
    let stopped = Cpu {
        ends: Err("a batch was refused"),
        ..cpu()
    };
    assert_eq!(
        last(&stopped),
        (3, "the session stopped: a batch was refused".to_string())
    );
    let never = Cpu {
        ends: Err("never: the port is taken"),
        ..cpu()
    };
    assert_eq!(
        last(&never),
        (2, "coral serve cpu: refused: the port is taken".to_string())
    );
    assert_eq!(calls(&stopped), ["find None None", "open 2"]);
    let held = Cpu {
        ends: Err("held: a drain failed"),
        ..cpu()
    };
    assert_eq!(
        last(&held),
        (
            4,
            "the devices did not come to rest: a drain failed".to_string()
        )
    );
}

/// **The exit code says that devices did not come to rest even when no line can be written**, since
/// how the process ends depends on it. With the same output, a server whose devices are at rest
/// ends with the error of the line.
#[test]
fn devices_not_at_rest_are_told_without_an_output() {
    /// Accepts the lines before `cpu: listening`, and no others.
    struct Until(bool);
    impl std::io::Write for Until {
        fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
            self.0 &= !bytes.starts_with(b"cpu: listening");
            if self.0 {
                Ok(bytes.len())
            } else {
                Err(std::io::ErrorKind::BrokenPipe.into())
            }
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }
    impl Output for Until {
        fn own(&self) -> Option<Box<dyn std::io::Write + Send>> {
            None
        }
    }
    let (d, _) = pinned("not-at-rest");
    let line = format!("serve cpu {} 127.0.0.1:8000 {FLAG}", d.display());
    let args: Vec<String> = line.split(' ').map(str::to_string).collect();
    let code = |ends| {
        let premises = Premises {
            open: &[],
            trusted: 3,
            rules: PREMISES.rules,
            ops: PREMISES.ops,
            laws: PREMISES.laws,
            test_build: &[],
            flag: Some(FLAG),
            plugin_stamps: &[],
        };
        run_with_premises(
            &args,
            &[&Cpu { ends, ..cpu() }],
            premises,
            || Ok(None),
            &mut Until(true),
        )
        .map_err(|e| e.kind())
    };
    assert_eq!(code(Err("held: a drain failed")), Ok(crate::NOT_AT_REST));
    assert_eq!(
        code(Err("a batch was refused")),
        Err(std::io::ErrorKind::BrokenPipe)
    );
    assert_eq!(code(Ok(())), Err(std::io::ErrorKind::BrokenPipe));
}

#[test]
fn only_pinned_files_are_read_and_a_changed_one_is_refused() {
    let (d, _) = pinned("pins");
    let p = Pinned::read(&d, toy, toy).expect("pinned");
    assert_eq!(
        p.pins.iter().map(|(n, _)| n.as_str()).collect::<Vec<_>>(),
        ["config.json", "table.bin"]
    );
    assert_eq!(p.read_listed("config.json"), Ok(Some(b"{}".to_vec())));
    assert_eq!(
        p.listed(".bin"),
        [(d.join("table.bin"), p.pin("table.bin").expect("listed"))]
    );
    std::fs::write(d.join("later.json"), "{}").expect("written");
    assert_eq!(p.read_listed("later.json"), Ok(None));
    std::fs::write(d.join("config.json"), "{ }").expect("written");
    assert!(p
        .read_listed("config.json")
        .expect_err("changed")
        .contains("is not the pinned"));
    let good = std::fs::read_to_string(d.join(PINS)).expect("the pins");
    let (first, rest) = good.split_once('\n').expect("a first line");
    let lines: Vec<&str> = rest.lines().collect();
    for wrong in [
        format!("{first}\n{}\n{}\n", lines[1], lines[0]),
        format!("{first}\n{}\n{}\n", lines[0], lines[0]),
        good.replace("config.json", "../config.json"),
        good.replace("  ", " "),
        format!("{first}\n{}", rest.to_uppercase()),
        format!("{first}\n{}", &rest[1..]),
        rest.to_string(),
    ] {
        std::fs::write(d.join(PINS), &wrong).expect("written");
        assert!(Pinned::read(&d, toy, toy).is_err(), "{wrong}");
    }
}

#[test]
fn a_table_file_is_made_once() {
    let d = dir("table");
    std::fs::write(d.join("table.bin"), [1, 2]).expect("written");
    assert_eq!(
        coral(&cpu(), &PROOFS, &format!("pin cpu {}", d.display())).0,
        0
    );
    assert_eq!(std::fs::read(d.join("table.bin")).expect("read"), [1, 2]);
}

#[test]
fn another_command_prints_the_usage_and_is_refused() {
    for line in ["list", "verify cpu", "deploy cpu /nowhere", ""] {
        let cpu = cpu();
        let (code, out) = coral(&cpu, &PROOFS, line);
        assert_eq!((code, out.len()), (crate::REFUSED, 1), "{line}: {out:?}");
        assert!(out[0].starts_with("usage: coral serve"), "{line}: {out:?}");
        assert!(calls(&cpu).is_empty(), "{line}");
    }
}

/// Standard output that its reader closes after this many bytes.
struct Closed(usize);
impl std::io::Write for Closed {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        self.0 = self
            .0
            .checked_sub(bytes.len())
            .ok_or(std::io::ErrorKind::BrokenPipe)?;
        Ok(bytes.len())
    }
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

impl Output for Closed {
    fn own(&self) -> Option<Box<dyn std::io::Write + Send>> {
        None
    }
}

/// Standard output through a pipe. What is written while the server opens goes to `startup`. Later
/// lines wait until `read` makes room for them.
struct Pipe {
    startup: Vec<u8>,
    read: Arc<Mutex<mpsc::Receiver<()>>>,
    got: mpsc::Sender<String>,
}

impl std::io::Write for Pipe {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        self.startup.write(bytes)
    }
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

impl Output for Pipe {
    fn own(&self) -> Option<Box<dyn std::io::Write + Send>> {
        Some(Box::new(Full {
            read: Arc::clone(&self.read),
            got: self.got.clone(),
            held: Vec::new(),
        }))
    }
}

/// The pipe while the server serves: a line gets through once somebody reads.
struct Full {
    read: Arc<Mutex<mpsc::Receiver<()>>>,
    got: mpsc::Sender<String>,
    held: Vec<u8>,
}

impl std::io::Write for Full {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        self.held.write(bytes)
    }
    fn flush(&mut self) -> std::io::Result<()> {
        let closed = |_| std::io::Error::from(std::io::ErrorKind::BrokenPipe);
        self.read
            .lock()
            .expect("the reader")
            .recv()
            .map_err(closed)?;
        let line = String::from_utf8(std::mem::take(&mut self.held)).expect("text");
        self.got
            .send(line)
            .map_err(|_| std::io::ErrorKind::BrokenPipe.into())
    }
}

/// **An output that is full and that nobody reads does not hold up a running server**: it serves,
/// stops and ends with its own exit code, and everything it said before that is there. An output
/// that is read gets each line in order. One that is closed ends the command with an error, after
/// it has served.
#[test]
fn an_output_that_nobody_reads_does_not_hold_the_server() {
    let (d, serving) = pinned("full");
    let line = format!("serve cpu {} 127.0.0.1:8000 {FLAG}", d.display());
    let args: Vec<String> = line.split(' ').map(str::to_string).collect();
    let open = PROOFS.map(|name| OpenPremise { name, rule: None });
    let coral = |out: &mut Pipe| {
        let premises = Premises {
            open: &open,
            trusted: 3,
            rules: PREMISES.rules,
            ops: PREMISES.ops,
            laws: PREMISES.laws,
            test_build: &[],
            flag: Some(FLAG),
            plugin_stamps: &[],
        };
        run_with_premises(&args, &[&cpu()], premises, || Ok(None), out)
    };
    let pipe = || {
        let ((reads, read), (got, lines)) = (mpsc::channel(), mpsc::channel());
        (
            reads,
            Pipe {
                startup: Vec::new(),
                read: Arc::new(Mutex::new(read)),
                got,
            },
            lines,
        )
    };

    let (reads, mut out, lines) = pipe();
    assert_eq!(coral(&mut out).expect("nobody reads"), crate::CLEAN);
    let said = String::from_utf8(out.startup.clone()).expect("text");
    assert!(
        said.contains(&serving) && said.ends_with("cpu: opening\n"),
        "{said}"
    );
    assert_eq!(lines.try_recv(), Err(mpsc::TryRecvError::Empty));
    drop(reads);

    let (reads, mut out, lines) = pipe();
    (0..2).for_each(|_| reads.send(()).expect("room"));
    assert_eq!(coral(&mut out).expect("read"), crate::CLEAN);
    assert_eq!(
        lines.try_iter().collect::<Vec<_>>(),
        [
            "cpu: listening\n",
            "coral-server: received SIGTERM, closing\n"
        ]
    );

    let (reads, mut out, _lines) = pipe();
    drop(reads);
    assert_eq!(
        coral(&mut out).expect_err("closed").kind(),
        std::io::ErrorKind::BrokenPipe
    );
}

/// A line that cannot be written ends the command: before the device is looked for if it is one of
/// the banner, and before the directory is read if it is one of the target's.
#[test]
fn an_unwritten_line_ends_the_command() {
    let args = format!("serve cpu /nowhere 127.0.0.1:8000 {FLAG}");
    let args: Vec<String> = args.split(' ').map(str::to_string).collect();
    let whole: usize = banner(STAND_INS, &PROOFS).iter().map(|l| l.len() + 1).sum();
    for (room, called) in [(whole - 1, 0), (whole, 1)] {
        let cpu = cpu();
        let ended = run_with_premises(
            &args,
            &[&cpu],
            Premises {
                open: &PROOFS.map(|name| OpenPremise { name, rule: None }),
                trusted: 3,
                rules: PREMISES.rules,
                ops: PREMISES.ops,
                laws: PREMISES.laws,
                test_build: &[],
                flag: Some(FLAG),
                plugin_stamps: &[],
            },
            || Ok(None),
            &mut Closed(room),
        );
        assert_eq!(
            ended.expect_err("closed").kind(),
            std::io::ErrorKind::BrokenPipe
        );
        assert_eq!(calls(&cpu).len(), called);
    }
}

/// The premises that the banner prints are the ledger's: the list in the binary is the one that the
/// directory gives now, and it is also counted in a second way.
#[test]
fn the_open_proof_items_are_the_ledgers_unresolved_premises() {
    let dir = Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/premises"));
    let (open, trusted) = ledger::read_ledger(dir, &ours()).expect("read");
    let premises: Vec<ledger::LedgerPremise> = PREMISES
        .open
        .iter()
        .map(|r| (r.name.to_string(), r.rule.map(str::to_string)))
        .collect();
    assert_eq!(open, premises);
    assert_eq!(trusted, PREMISES.trusted);
    let count = |status: &str| {
        let line = format!("\nstatus = \"{status}\"\n");
        let premises = std::fs::read_dir(dir)
            .expect("read")
            .map(|e| e.expect("an entry").path());
        premises
            .filter(|p| p.extension().is_some_and(|x| x == "toml"))
            .filter(|p| std::fs::read_to_string(p).expect("read").contains(&line))
            .count()
    };
    assert_eq!(
        (count("Unresolved"), count("Trusted")),
        (open.len(), trusted)
    );
}

/// The ids of our decode rules, read again from their sources.
fn ours() -> Vec<String> {
    rules::read_rules(Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/decode"))).expect("the rules")
}

#[test]
fn a_premise_added_to_the_ledger_shows_up_and_an_unknown_status_is_refused() {
    let d = dir("ledger");
    let premise = |name: &str, text: &str| std::fs::write(d.join(name), text).expect("written");
    let read = |d: &Path| ledger::read_ledger(d, &ours());
    let open = |name: &str| (name.to_string(), None);
    assert!(read(&d).expect_err("empty").contains("no premise"));
    premise("README.md", "status = \"Unresolved\"\n");
    premise("b.toml", "names = [\"b\"]\nstatus = \"Unresolved\"\n");
    premise("t.toml", "status = \"Trusted\"\n");
    assert_eq!(read(&d).expect("read"), (vec![open("b")], 1));
    premise("a.x.toml", "# a comment\n\nstatus = \"Unresolved\"\n");
    assert_eq!(read(&d).expect("read"), (vec![open("a.x"), open("b")], 1));
    // A premise may be about one rule, named by its registered id. Text that only looks like the
    // field does not count.
    let gap = "kind = \"gap\"\nnames = [\"reachable\"]\n";
    premise(
        "a.x.toml",
        &format!("{gap}rule = \"{BLOCKS}\"\nstatus = \"Unresolved\"\n"),
    );
    let of_blocks = ("a.x".to_string(), Some(BLOCKS.to_string()));
    assert_eq!(read(&d).expect("read"), (vec![of_blocks, open("b")], 1));
    premise("a.x.toml", "note = \"\\\\ rule = \\\"coral/block-refine\\\", said in a note\"\nstatus = \"Unresolved\"\n");
    assert_eq!(read(&d).expect("read"), (vec![open("a.x"), open("b")], 1));
    // Anything that cannot be read stops the build, so no premise is dropped, and no target is
    // freed by a mistake.
    let unresolved = "status = \"Unresolved\"\n";
    let blocks = format!("rule = \"{BLOCKS}\"\n");
    let no_rule = "is no decode rule of std/decode";
    let elsewhere = "only a gap of `reachable` is about one rule";
    for (wrong, why) in [
        ("status = \"Closed\"\n".to_string(), "status "),
        ("names = []\n".to_string(), "status None"),
        (
            format!("status = \"Trusted\"\n{unresolved}"),
            "status is given twice",
        ),
        (
            format!("{unresolved}rule = \"coral/block-refin\"\n"),
            no_rule,
        ),
        (format!("{unresolved}rule = \"coral/unmask\"\n"), no_rule),
        (format!("{unresolved}rule = \"\"\n"), no_rule),
        (format!("{unresolved}rule = [\"{BLOCKS}\"]\n"), no_rule),
        (
            format!("{unresolved}rule = {BLOCKS}\n"),
            "the value of rule",
        ),
        (
            format!("{unresolved}{blocks}{blocks}"),
            "rule is given twice",
        ),
        (
            format!("{gap}status = \"Trusted\"\n{blocks}"),
            "a premise that is not open says a rule",
        ),
        (format!("{unresolved}{blocks}"), elsewhere),
        (
            format!("kind = \"gap\"\nnames = [\"Run\"]\n{unresolved}{blocks}"),
            elsewhere,
        ),
        (
            format!("kind = \"gap\"\nnames = [\"reachable\", \"Run\"]\n{unresolved}{blocks}"),
            elsewhere,
        ),
        (
            format!("kind = \"predicate\"\nnames = [\"reachable\"]\n{unresolved}{blocks}"),
            elsewhere,
        ),
        (
            format!("{unresolved}rules = \"{BLOCKS}\"\n"),
            "`rules` is no key",
        ),
        (
            format!("{unresolved}theorem = \"theorem_e2e\"\n"),
            "`theorem` is no key",
        ),
        (
            format!("{unresolved}path = \"weights_ok\"\n"),
            "`path` is no key",
        ),
        (
            format!("{unresolved}Rule = \"{BLOCKS}\"\n"),
            "`Rule` is no key",
        ),
        (format!("{unresolved} {blocks}"), "` rule` is no key"),
        (
            format!("{unresolved}[more]\n{blocks}"),
            "is not `<key> = <value>`",
        ),
        (
            format!("{unresolved}note = \"\"\"\n{blocks}\"\"\"\n"),
            "the value of note",
        ),
        (
            format!("{unresolved}note = \"one\" # {blocks}"),
            "the value of note",
        ),
        (
            format!("{unresolved}note = \"no end\n"),
            "the value of note",
        ),
    ] {
        premise("a.x.toml", &wrong);
        let got = read(&d).expect_err(&wrong);
        assert!(
            got.contains("a.x.toml: ") && got.contains(why),
            "{wrong}: {got}"
        );
    }
}
