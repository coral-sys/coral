//! **How many kernels each list of `calls/believed.rs` and its folder has**, by role and target, as
//! numbers, and that no statement that a unit rests on (`calls_keep`) speaks of an empty list.
//!
//! A list that a join of two branches empties, doubles or cuts leaves every proof green: a
//! statement about the kernels of an empty list is true of anything and says nothing. So the
//! numbers stand here, one line for each list, with the reason beside it. **A join sets the line of
//! a list that it changes, and says why.** The test reads the source text itself, so it stands in a
//! tree that has a list and in one that has not: there the number is 0. A list or a statement that
//! it does not know is refused by its name.
use std::collections::BTreeSet;
use std::path::Path;

/// How many kernels each list has, for v5e and for v6e, by what the tree has of them.
const COUNTS: [(&str, (usize, usize)); 7] = [
    // Llama's nine.
    ("READINGS", (2, 7)),
    // Llama's three.
    ("STORINGS", (0, 3)),
    // Gemma's. Where its statements about a window are not in the tree: (0, 0).
    // The six that read 6,144 pages, for the target with pictures, wait for a chip's answer.
    ("WINDOWED_READINGS", (0, 4)),
    ("WINDOWED_STORINGS", (0, 8)),
    // Gemma's for the steps that hold a picture. No unit rests on their statement yet.
    ("GROUPED_READINGS", (0, 4)),
    // For the recurrent layers' step (`kernel_does_the_step`): the tree has no text of one.
    ("BELIEVED", (0, 0)),
    // DeepSeek's. Nothing is believed yet of a kernel that attends over a latent pool.
    ("LATENT_PARTS", (0, 0)),
];

/// The role that the kernels of a list have, and the statements about them.
const LISTS: [(&str, &str, &[&str]); 7] = [
    ("READINGS", "AttendPagedRead", &["kernel_attends"]),
    (
        "STORINGS",
        "AttendPaged",
        &["kernel_stores", "kernel_attends_behind"],
    ),
    (
        "WINDOWED_READINGS",
        "AttendPagedRead",
        &["kernel_attends_windowed"],
    ),
    (
        "WINDOWED_STORINGS",
        "AttendPaged",
        &["kernel_stores_windowed", "kernel_attends_windowed_behind"],
    ),
    (
        "GROUPED_READINGS",
        "AttendRunsRead",
        &["kernel_attends_grouped"],
    ),
    ("BELIEVED", "RecurrentStep", &["kernel_does_the_step"]),
    ("LATENT_PARTS", "AttendLatentPart", &["kernel_hands"]),
];

/// The statements that stand before any kernel is listed of which they speak, each with the role
/// that such a kernel has. **Each says nothing until then**, and is here by its name alone: when
/// the code lists a kernel of the role, the statement goes from here to [`LISTS`] and its list is
/// counted. No other statement may be without a list.
const WITHOUT_A_LIST: [(&str, &str); 1] = [
    // DeepSeek-V4's experts. Their texts are listed when a chip has judged them.
    ("kernel_adds_the_experts", "ExpertsTiled"),
];

/// The statement that stands though its list is empty. It is true of every unit and says nothing of
/// one: the check refuses each unit that calls such a kernel (`no_recurrent_kernel_is_believed`).
const OF_NO_KERNEL: &str = "kernel_does_the_step";

/// A list as the source has it: the number in its type, and each digest with its target.
struct Found<'a> {
    list: &'a str,
    said: usize,
    kernels: Vec<(String, Option<&'static str>)>,
}

/// The digests of a list's text, each with the target that the comment before it names.
fn kernels(body: &str) -> Vec<(String, Option<&'static str>)> {
    let (mut all, mut digest, mut target) = (vec![], vec![], None);
    for line in body.lines().map(str::trim) {
        if line.starts_with("//") {
            let named = ["v5e", "v6e"].into_iter().find(|t| line.contains(t));
            target = target.or(named);
            continue;
        }
        for byte in line.split(',').map(str::trim) {
            if byte.starts_with("0x") {
                digest.push(byte.trim_start_matches("0x").to_owned());
            }
            if digest.len() == 32 {
                all.push((std::mem::take(&mut digest).concat(), target.take()));
            }
        }
    }
    assert!(digest.is_empty(), "a digest of {} bytes", digest.len());
    all
}

/// The list whose text begins here, behind `pub const `; none, where that is no list.
fn list_at(text: &str) -> Option<Found<'_>> {
    let (list, rest) = text.split_once(": [")?;
    if !list.chars().all(|c| c == '_' || c.is_alphanumeric()) {
        return None;
    }
    let (ty, body) = rest.split_once("] = [")?;
    let said = ty.rsplit("; ").next()?.parse().ok()?;
    let kernels = kernels(body.split("\n];").next()?);
    Some(Found {
        list,
        said,
        kernels,
    })
}

/// The lists of the source text.
fn lists(source: &str) -> Vec<Found<'_>> {
    let all = source.split("\npub const ").skip(1);
    all.filter_map(list_at).collect()
}

/// The roles under which the code asks a list: of each `CallRole::x => .. list ..`.
fn roles<'a>(source: &'a str, list: &str) -> BTreeSet<&'a str> {
    let uses = [format!("{list}@"), format!("{list}.as_slice()")];
    let whole = |at: usize| !source[..at].ends_with(|c: char| c == '_' || c.is_alphanumeric());
    let arm = |at: usize| {
        let (before, body) = source[..at].rsplit_once("=>")?;
        let (_, role) = before.rsplit_once("CallRole::")?;
        // An arm, and not one of a function before this one.
        let role = role.trim();
        let is_arm = role.chars().all(char::is_alphanumeric) && !body.contains("fn ");
        is_arm.then_some(role)
    };
    let own = |used: &String| -> Vec<&'a str> {
        let at = source.match_indices(used.as_str()).map(|(at, _)| at);
        at.filter(|at| whole(*at)).filter_map(arm).collect()
    };
    uses.iter().flat_map(own).collect()
}

/// What the code answers for a role, arm by arm: of each `CallRole::role => answer`, also where
/// other roles stand beside it.
fn answers<'a>(source: &'a str, role: &str) -> Vec<&'a str> {
    let named = format!("CallRole::{role}");
    let arm = |(at, _): (usize, &str)| {
        let rest = &source[at + named.len()..];
        let (beside, answer) = rest.split_once("=>")?;
        let is_arm = beside
            .chars()
            .all(|c| c.is_whitespace() || c == '|' || c == ':' || c.is_alphanumeric());
        let end = answer.find([',', '\n']).unwrap_or(answer.len());
        is_arm.then_some(answer[..end].trim())
    };
    source.match_indices(&named).filter_map(arm).collect()
}

/// The statements about kernels that `calls_keep` has.
fn statements(unit: &str) -> BTreeSet<&str> {
    let (_, rest) = (unit.split_once("spec fn calls_keep(")).expect("what a unit rests on");
    let body = rest.split("\n}").next().unwrap_or(rest);
    let asked = body.match_indices("kernel_").map(|(at, _)| &body[at..]);
    asked.filter_map(|text| text.split('(').next()).collect()
}

/// What is wrong of the lists of `source` and of the statements of `unit`.
fn faults(source: &str, unit: &str) -> Vec<String> {
    let (found, asked) = (lists(source), statements(unit));
    let mut wrong = vec![];
    for f in &found {
        if COUNTS.iter().all(|(list, _)| *list != f.list) {
            wrong.push(format!("{}: a list that no number here counts", f.list));
        }
        let has_target = f.kernels.iter().all(|(_, target)| target.is_some());
        if f.said != f.kernels.len() || !has_target {
            wrong.push(format!("{}: a kernel without its target", f.list));
        }
    }
    for s in &asked {
        let waits = WITHOUT_A_LIST.iter().any(|(own, _)| own == s);
        if !waits && LISTS.iter().all(|(_, _, own)| !own.contains(s)) {
            wrong.push(format!("{s}: a statement whose list nobody named here"));
        }
    }
    for (s, role) in WITHOUT_A_LIST {
        let listed = answers(source, role);
        if listed.iter().any(|own| !["false", "None"].contains(own)) {
            wrong.push(format!(
                "{s}: a kernel of {role} is listed now, and no number here counts it"
            ));
        }
    }
    for (list, number) in COUNTS {
        let own = found.iter().filter(|f| f.list == list);
        let own: Vec<_> = own.flat_map(|f| &f.kernels).collect();
        let of = |target| own.iter().filter(|(_, t)| *t == Some(target)).count();
        let has = (of("v5e"), of("v6e"));
        if has != number {
            wrong.push(format!(
                "{list}: {has:?} kernels for v5e and v6e, not {number:?}"
            ));
        }
    }
    for (list, role, own) in LISTS {
        let empty = found.iter().all(|f| f.list != list || f.kernels.is_empty());
        let speaks = |s: &&&str| asked.contains(**s) && **s != OF_NO_KERNEL;
        for s in own.iter().filter(|s| empty && speaks(s)) {
            wrong.push(format!("{s}: it says nothing, {list} is empty"));
        }
        let mut others = roles(source, list);
        others.remove(role);
        if !others.is_empty() {
            wrong.push(format!("{list}: asked as {others:?}, not {role}"));
        }
    }
    let mut seen = BTreeSet::new();
    for (digest, _) in found.iter().flat_map(|f| &f.kernels) {
        if !seen.insert(digest) {
            wrong.push(format!("{}..: a digest that is listed twice", &digest[..8]));
        }
    }
    wrong
}

/// The text of the lists' files, one behind the other, and that of the units' statement.
fn tree() -> (String, String) {
    let src = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let read = |p: &Path| std::fs::read_to_string(p).expect("a source file");
    let mut all = read(&src.join("calls/believed.rs"));
    if let Ok(more) = std::fs::read_dir(src.join("calls/believed")) {
        let mut files: Vec<_> = more.map(|f| f.expect("a file").path()).collect();
        files.sort();
        for f in files {
            all += &read(&f);
        }
    }
    (all, read(&src.join("checked/unit/text.rs")))
}

#[test]
fn each_list_has_the_kernels_that_are_counted_here() {
    let (source, unit) = tree();
    assert_eq!(faults(&source, &unit), Vec::<String>::new());
    assert!(lists(&source).len() >= 2 && statements(&unit).len() >= 3);
}

/// `source` with the text of `list` changed.
fn changed(source: &str, list: &str, change: impl Fn(&str) -> String) -> String {
    let from = source.find(&format!("\npub const {list}: [")).expect(list);
    let begin = from + source[from..].find("] = [").expect("a list") + "] = [".len();
    let end = begin + source[begin..].find("\n];").expect("its end");
    let body = change(&source[begin..end]);
    let count = kernels(&body).len();
    let head = &source[from..begin];
    let (ty, _) = head.rsplit_once("; ").expect("a number");
    [
        &source[..from],
        ty,
        &format!("; {count}] = ["),
        &body,
        &source[end..],
    ]
    .concat()
}

/// The planted joins, in the tree's own text, for each list that it has: emptied, doubled, and ONE
/// kernel taken out. The proofs see none of them.
#[test]
fn a_list_that_a_join_empties_doubles_or_cuts_is_named() {
    let (source, unit) = tree();
    let asked = statements(&unit);
    for f in lists(&source).iter().filter(|f| !f.kernels.is_empty()) {
        let empty = changed(&source, f.list, |_| String::new());
        let twice = changed(&source, f.list, |body| format!("{body}{body}"));
        // A kernel begins at the comment with its target.
        let cut = changed(&source, f.list, |body| {
            let last = body.rfind("\n    //").expect("a kernel's comment");
            body[..last].to_owned()
        });
        for (how, text, now) in [
            ("emptied", &empty, 0),
            ("doubled", &twice, 2 * f.said),
            ("cut", &cut, f.said - 1),
        ] {
            let own = lists(text);
            let own = own.iter().find(|x| x.list == f.list).expect(f.list);
            assert_eq!(own.kernels.len(), now, "{} {how}", f.list);
            let said = faults(text, &unit);
            let named = said
                .iter()
                .any(|w| w.starts_with(&format!("{}: (", f.list)));
            assert!(named, "{} {how}: {said:?}", f.list);
        }
        let said = faults(&empty, &unit);
        for (list, _, own) in LISTS.iter().filter(|(list, ..)| *list == f.list) {
            for s in own.iter().filter(|s| asked.contains(*s)) {
                let why = format!("{s}: it says nothing, {list} is empty");
                assert!(said.contains(&why), "{list}: {said:?}");
            }
        }
    }
}

/// The other planted cases: a statement and a list that nobody counts, a list asked under another
/// role, a kernel for another target, and a digest on two lists.
#[test]
fn what_is_not_counted_here_is_named() {
    let (source, unit) = tree();
    let named = |source: &str, unit: &str, why: &str| {
        let said = faults(source, unit);
        assert!(said.iter().any(|w| w.contains(why)), "{why}: {said:?}");
    };
    let more = unit.replace("kernel_attends(w", "kernel_guesses(w");
    named(&source, &more, "kernel_guesses: a statement whose list");
    let other = source.replace("pub const STORINGS:", "pub const HEARSAY:");
    named(&other, &unit, "HEARSAY: a list that no number here counts");
    named(
        &other,
        &unit,
        "kernel_stores: it says nothing, STORINGS is empty",
    );
    let role = source.replace("CallRole::AttendPagedRead =>", "CallRole::AttendPaged =>");
    named(
        &role,
        &unit,
        "READINGS: asked as {\"AttendPaged\"}, not AttendPagedRead",
    );
    let target = changed(&source, "STORINGS", |body| body.replacen("v6e", "v5e", 1));
    named(&target, &unit, "STORINGS: (1, 2) kernels");
    let bare = changed(&source, "STORINGS", |body| body.replacen("v6e", "", 1));
    named(&bare, &unit, "STORINGS: a kernel without its target");
    let (first, own) = (lists(&source), "STORINGS");
    let one = first.iter().find(|f| f.list == own).expect(own);
    let both = changed(&source, "READINGS", |body| {
        let bytes: Vec<String> = (0..32)
            .map(|k| format!("0x{},", &one.kernels[0].0[2 * k..2 * k + 2]))
            .collect();
        format!("{body}\n    // v6e\n    [\n{}\n    ],", bytes.join("\n"))
    });
    named(&both, &unit, "a digest that is listed twice");
}

/// The one statement that stands without a list: it is taken while no kernel of its role is listed,
/// and named as soon as the code lists one, by a list of its own or by another's. A second
/// statement without a list is named, whatever it says.
#[test]
fn a_statement_may_wait_for_its_list_by_its_name_alone() {
    let (source, unit) = tree();
    let (own, role) = WITHOUT_A_LIST[0];
    if !statements(&unit).contains(own) {
        return;
    }
    let arms = answers(&source, role);
    assert!(arms.len() >= 2 && arms.contains(&"false"), "{arms:?}");
    let named = |source: &str, unit: &str, why: &str| {
        let said = faults(source, unit);
        assert!(said.iter().any(|w| w.contains(why)), "{why}: {said:?}");
    };
    let why = format!("{own}: a kernel of {role} is listed now");
    for answer in [
        "is_believed(k.sha256)",
        "{\n            is_among(k.sha256, TILED@)\n        }",
        "true",
    ] {
        let listed = source.replacen(
            &format!("CallRole::{role} => false"),
            &format!("CallRole::{role} => {answer}"),
            1,
        );
        assert_ne!(listed, source);
        named(&listed, &unit, &why);
    }
    // The list alone, which no code asks yet.
    let digest = "0x07, ".repeat(32);
    let list = format!(
        "{source}\npub const TILED: [[u8; 32]; 1] = [\n    // v6e\n    [\n{digest}\n    ],\n];\n"
    );
    named(&list, &unit, "TILED: a list that no number here counts");
    let second = unit.replace(&format!("{own}(w"), "kernel_adds_others(w");
    named(
        &source,
        &second,
        "kernel_adds_others: a statement whose list nobody named here",
    );
}
