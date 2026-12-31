//! The frame of the tests that ask the plans of a card's served targets for the card's tables;
//! `card_tables.rs` asks it for the MI210. The plans are built as a start builds them, and the
//! files are those that the target's own server opens. No device is opened and no digest is made
//! up: a plan of made-up kernels reaches no build of the card, and the check would say nothing of
//! it.
use super::served_plans::{served, ServedPlans};
use coral_backend_gpu::files::builds::{builds_of, BuildFacts};
use coral_backend_gpu_init::card::KernelCard;
use coral_backend_gpu_init::tables::{check_plan, TableField, TableRefused};
use coral_plan_ir::data::DeploymentData;
use coral_plan_schema::binary::{Binary, BinaryCall, NamedBuilds};
use coral_server_startup::{Application, Files};
use std::collections::BTreeSet;
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

type Named = Vec<(String, Vec<u8>)>;

/// A card, the folder of its kernels, and what its matrix library takes each word of a launch for a
/// multiple of.
pub struct Card {
    pub card: KernelCard,
    pub kernels: &'static str,
    pub takes: [u64; 6],
}

/// The files that `from` names below the kernels of the card.
fn opened(of: &Card, from: &Files) -> Named {
    let root = Path::new(of.kernels);
    let paths: Vec<_> = match from {
        Files::Folder(dir) => std::fs::read_dir(root.join(dir))
            .expect("the folder")
            .map(|e| e.expect("an entry").path())
            .filter(|p| p.extension().is_some_and(|x| x == "manifest"))
            .collect(),
        Files::CommittedList(list) => {
            let lines = list.lines().filter(|l| !l.starts_with('#'));
            let path = |l: &str| {
                let path = l.split_whitespace().nth(1).expect("a path");
                root.join(path.strip_prefix("kernels/").expect("one of the kernels"))
            };
            lines.map(path).collect()
        }
        Files::Listed { .. } => vec![],
    };
    let read = |p: &std::path::PathBuf| {
        let name = p
            .file_name()
            .expect("a name")
            .to_string_lossy()
            .into_owned();
        (name, std::fs::read(p).expect("the file"))
    };
    paths.iter().map(read).collect()
}

/// What the manifests say that a server of `t` opens.
fn facts(of: &Card, t: &Application) -> Vec<BuildFacts> {
    let group = |name: &str| {
        let g = t.card.groups.iter().find(|g| g.name == name);
        g.map_or(vec![], |g| opened(of, &g.files))
    };
    let tables = group("struct tables");
    let mut out = builds_of(&opened(of, &t.card.kernels.manifests), &tables, &of.takes);
    out.extend(builds_of(&group("pick manifests"), &tables, &of.takes));
    out
}

/// The builds that the contracts of the card name, each with the entry that names it.
fn named(card: &KernelCard) -> impl Iterator<Item = (&'static NamedBuilds, &'static Binary)> {
    let rows = card.builds.iter().copied().flatten();
    rows.flat_map(|g| g.all.iter().map(move |b| (g, *b)))
}

/// The builds of the card that a launch of `d` stands for, by their digests.
fn reached(card: &KernelCard, d: &DeploymentData) -> BTreeSet<&'static str> {
    let events = d.contracts.iter().flat_map(|c| &c.events);
    let launches = events.flat_map(|e| &e.launches);
    let digests: BTreeSet<&[u8]> = launches.map(|l| l.digest.as_slice()).collect();
    let of = card.codes.iter().filter(|c| digests.contains(&c.1[..]));
    let codes: BTreeSet<&str> = of.map(|c| c.0).collect();
    named(card)
        .map(|(_, b)| b.entry)
        .filter(|e| codes.contains(e))
        .collect()
}

fn leak<T>(all: Vec<T>) -> &'static [T] {
    Box::leak(all.into_boxed_slice())
}

/// The card with what `of` gives in place of each entry of a contract.
fn planted(card: &KernelCard, of: &dyn Fn(&NamedBuilds) -> NamedBuilds) -> KernelCard {
    let kernel = |k: &&'static [NamedBuilds]| leak(k.iter().map(of).collect());
    KernelCard {
        builds: leak(card.builds.iter().map(kernel).collect()),
        ..*card
    }
}

/// `g` with what `of` gives in place of each build that it gives another for.
fn with_builds(g: &NamedBuilds, of: impl Fn(&'static Binary) -> Option<Binary>) -> NamedBuilds {
    let other = |b: &&'static Binary| of(b).map_or(*b, |x| Box::leak(Box::new(x)));
    NamedBuilds {
        all: leak(g.all.iter().map(other).collect()),
        ..*g
    }
}

fn plans(target: &str) -> Vec<Arc<ServedPlans>> {
    let all = served(|t| t.name == target).expect("the plans");
    assert!(!all.is_empty(), "{target}: no such target");
    all
}

/// **Every plan of `target` passes, on each number of its GPUs, and reaches builds of its card.**
pub fn passes(of: &Card, target: &str) {
    for s in plans(target) {
        let began = Instant::now();
        let facts = facts(of, s.target);
        let read = began.elapsed();
        let began = Instant::now();
        let got = check_plan(&of.card, &facts, &s.deployment);
        let held = began.elapsed();
        let n = reached(&of.card, &s.deployment).len();
        let (name, files) = (s.name(), facts.len());
        println!("{name}: {files} manifests say their builds ({read:?}), {n} builds reached, held in {held:?}: {got:?}");
        assert!(
            n > 5,
            "{name}: the plan reaches {n} builds, so nothing was asked"
        );
        if let Err(TableRefused { build, field }) = got {
            panic!("{name}: its start refuses {build}: {field:?}");
        }
    }
}

/// The targets of the card, whose names begin with `card`, are those of `asked`: one that is listed
/// or withdrawn, and that no test asks, is named.
pub fn every_listed_target_is_asked(card: &str, asked: &[&str]) {
    let all = coral_cli::SERVED.iter().chain(coral_cli::WITHDRAWN);
    let all: BTreeSet<&str> = all
        .map(|t| t.name())
        .filter(|t| t.starts_with(card))
        .collect();
    assert_eq!(all, asked.iter().copied().collect());
}

/// **A word of a build's row that its manifest says otherwise is refused**, on the first plan of
/// `target` that reaches such a build: the row says `another`, or leaves the word out. The same row
/// under a build that the plan does not reach changes nothing.
pub fn a_wrong_word_is_refused(of: &Card, target: &str) {
    let s = &plans(target)[0];
    let (card, facts, d) = (&of.card, facts(of, s.target), &s.deployment);
    let there = reached(card, d);
    let refused = |c: &KernelCard| check_plan(c, &facts, d).err().map(|e| (e.build, e.field));
    let (near, far): (Vec<&Binary>, Vec<&Binary>) = named(card)
        .map(|(_, b)| b)
        .filter(|b| !b.texts.is_empty())
        .partition(|b| there.contains(b.entry));
    let with = |entry: &str, texts: &'static [(&'static str, &'static str)]| {
        planted(card, &|g| {
            with_builds(g, |b| (b.entry == entry).then_some(Binary { texts, ..*b }))
        })
    };
    let other = |b: &Binary| {
        let mut texts = b.texts.to_vec();
        texts[0].1 = "another";
        leak(texts)
    };
    let one = near.first().expect("a build with a word that is reached");
    let by = |field| Some((one.entry.to_string(), Some(field)));
    assert_eq!(
        refused(&with(one.entry, other(one))),
        by(TableField::Word(0))
    );
    let without = leak(one.texts[1..].to_vec());
    assert_eq!(refused(&with(one.entry, without)), by(TableField::LeftOut));
    let far = far.first().expect("one that is not");
    assert_eq!(refused(&with(far.entry, other(far))), None, "{}", far.entry);
}

/// The build with its rows picked by other constants: of two names the one for the other, of one
/// name none.
fn other_rows(b: &Binary) -> Binary {
    let mut picks = b.picks.to_vec();
    picks.reverse();
    picks.truncate(if picks.len() == 1 { 0 } else { 2 });
    Binary {
        picks: leak(picks),
        ..*b
    }
}

/// On the first plan of `target`: a wrong row that the plan reaches is refused by its build, and
/// the same fault in one that it does not reach changes nothing; a build whose manifest is not
/// opened is refused; and so is each way in which a contract's list of builds is not its own.
pub fn refuses_what_is_wrong(of: &Card, target: &str) {
    let s = &plans(target)[0];
    let (card, facts, d) = (&of.card, facts(of, s.target), &s.deployment);
    let there = reached(card, d);
    let refused =
        |c: &KernelCard, f: &[BuildFacts]| check_plan(c, f, d).err().map(|e| (e.build, e.field));
    let rows = |entry: &str| {
        planted(card, &|g| {
            with_builds(g, |b| (g.each && b.entry == entry).then(|| other_rows(b)))
        })
    };
    let members: Vec<&str> = named(card)
        .filter(|(g, _)| g.each)
        .map(|(_, b)| b.entry)
        .collect();
    let one = members
        .iter()
        .find(|b| there.contains(*b))
        .expect("a member of a list that is reached");
    let by = |field| Some(((*one).to_string(), field));
    assert_eq!(refused(&rows(one), &facts), by(Some(TableField::Rows)));
    let far = members
        .iter()
        .find(|b| !there.contains(*b))
        .expect("one that is not");
    assert_eq!(refused(&rows(far), &facts), None, "{far} is not reached");
    // Its manifest is not opened: with a row that is right, and with one that claims more.
    let is_one = |f: &&BuildFacts| f.said.entry != one.as_bytes();
    let without: Vec<BuildFacts> = facts.iter().filter(is_one).cloned().collect();
    assert_eq!(without.len() + 1, facts.len());
    assert_eq!(refused(card, &without), by(None));
    assert_eq!(refused(&rows(one), &without), by(None));
    // A list that a contract puts together by hand, and that the trusted list does not have.
    if !card.listed.is_empty() {
        let unlisted = KernelCard {
            listed: &[],
            ..*card
        };
        let (build, field) = refused(&unlisted, &facts).expect("a list of an own name");
        assert_eq!(field, Some(TableField::Name), "{build}");
        let of = card.listed.iter().any(|(_, b)| *b == build);
        assert!(of, "{build} stands in a list of an own name");
    }
    // A build that is reached too, whole, in the place of another one: right in every field but for
    // which one it is.
    let alone: Vec<(&NamedBuilds, &Binary)> = named(card)
        .filter(|(g, b)| !g.each && !matches!(b.call, BinaryCall::Collective(_)))
        .filter(|(_, b)| there.contains(b.entry))
        .collect();
    // One that shares its code with another build, if the plan reaches one: the other must not
    // stand for it.
    let digest = |b: &str| card.codes.iter().find(|c| c.0 == b).map(|c| c.1);
    let shared = |b: &str| named(card).any(|(_, x)| x.entry != b && digest(x.entry) == digest(b));
    let (at, first) = *alone
        .iter()
        .find(|(_, b)| shared(b.entry))
        .unwrap_or(&alone[0]);
    let other = alone.iter().find(|(g, _)| g.said != at.said);
    let (path, other) = *other.expect("another build");
    let turned = planted(card, &|g| {
        with_builds(g, |_| (g.said == at.said).then_some(*other))
    });
    let named_so = Some(TableField::Name);
    assert!(
        matches!(refused(&turned, &facts), Some((b, f)) if [other.entry, first.entry].contains(&b.as_str()) && [&named_so, &Some(TableField::Contract)].contains(&&f)),
        "{:?}",
        refused(&turned, &facts)
    );
    // The build of a contract under the path of another one, and under a name that a text gave it
    // by `use .. as X`.
    for said in [path.said, "X", "code :: X"] {
        let moved = planted(card, &|g| NamedBuilds {
            said: if g.said == at.said { said } else { g.said },
            ..*g
        });
        assert_eq!(
            refused(&moved, &facts),
            Some((first.entry.to_string(), named_so)),
            "{said}"
        );
    }
    // A card that leaves out each contract that names a build, and one that has another contract's
    // builds there.
    let names = |k: &&[NamedBuilds]| k.iter().any(|g| g.said == at.said);
    let left_out: Vec<_> = card.builds.iter().copied().filter(|k| !names(k)).collect();
    assert!(left_out.len() < card.builds.len());
    let builds = leak(left_out.clone());
    let of_no_contract = Some(TableField::Contract);
    let got = refused(&KernelCard { builds, ..*card }, &facts);
    assert!(
        matches!(&got, Some((_, f)) if *f == of_no_contract),
        "{got:?}"
    );
    let others = card.builds.iter().copied();
    let builds = leak(
        others
            .map(|k| if names(&k) { left_out[0] } else { k })
            .collect(),
    );
    let got = refused(&KernelCard { builds, ..*card }, &facts);
    assert!(
        matches!(&got, Some((_, f)) if *f == of_no_contract),
        "{got:?}"
    );
    println!("{}: refused {one} by its rows and without its manifest, {} under the name `{}`, {} under another's, and a card without its contract; {far} is let pass", s.name(), other.entry, at.said, first.entry);
}

/// A plan with a launch of the collective `named` passes, though `twin`, which no contract names,
/// has the same code: nothing is judged of a collective's row. The same launch with a code of
/// nobody is refused, so the launch is one that the check asks.
pub fn takes_a_collective_that_shares_its_code(
    of: &Card,
    target: &str,
    named_one: &str,
    twin: &str,
) {
    let s = &plans(target)[0];
    let (card, facts) = (&of.card, facts(of, s.target));
    let code = |b: &str| {
        let row = card.codes.iter().find(|c| c.0 == b);
        row.unwrap_or_else(|| panic!("{b}: no code")).1
    };
    let is_named = |b: &str| named(card).any(|(_, x)| x.entry == b);
    assert_eq!(code(named_one), code(twin), "{named_one} and {twin}");
    assert!(
        is_named(named_one) && !is_named(twin),
        "{named_one}, {twin}"
    );
    let with = |digest: [u8; 32]| {
        let mut d = s.deployment.clone();
        let launches = d
            .contracts
            .iter_mut()
            .flat_map(|c| &mut c.events)
            .flat_map(|e| &mut e.launches);
        let mut calls = launches.filter(|l| l.comm.is_some());
        calls.next().expect("a collective").digest = digest.to_vec();
        check_plan(card, &facts, &d)
            .err()
            .map(|e| (e.build, e.field))
    };
    assert_eq!(with(code(named_one)), None);
    let of_nobody = Some(("of no name".to_string(), Some(TableField::Contract)));
    assert_eq!(with([0xAB; 32]), of_nobody);
}
