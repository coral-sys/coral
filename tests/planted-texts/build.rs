//! Writes `planted.rs`: for each planted fault the changed text as a module of its own, and the
//! list of all of them. So one compiler run holds every fault, and the contract that it makes is
//! asked in a test. The faults stand in
//! `std/kernels/contract-parts/tests/planted/<card>/<folder>/<file>.faults.txt`, beside no text but
//! named as its file; `faults.rs` reads them.
use std::fmt::Write as _;
use std::path::{Path, PathBuf};

#[path = "src/faults.rs"]
mod faults;
use faults::{faults_in, TextFault};

const KERNELS: &str = "../../std/kernels";

/// The crate of the parts, and where its sources stand.
const PARTS: (&str, &str) = ("coral_kernel_contract_parts", "contract-parts/src");

/// A crate with contracts: its name, its folder, and the crate that has its tables of builds.
type Holder = (&'static str, &'static str, &'static str);

/// The crates that hold the contracts of each card.
const CARDS: [(&str, &[Holder]); 3] = [
    (
        "h100",
        &[
            (
                "coral_kernel_h100_attention",
                "h100-attention/src",
                "coral_kernel_h100_builds",
            ),
            (
                "coral_kernel_h100_entries",
                "h100-entries/src",
                "coral_kernel_h100_builds",
            ),
            (
                "coral_kernel_h100_experts",
                "h100-experts/src",
                "coral_kernel_h100_builds",
            ),
            (
                "coral_kernel_h100_experts_fp8",
                "h100-experts-fp8/src",
                "coral_kernel_h100_builds",
            ),
            (
                "coral_kernel_h100_products",
                "h100-products/src",
                "coral_kernel_h100_builds",
            ),
            (
                "coral_kernel_h100_recurrent",
                "h100-recurrent/src",
                "coral_kernel_h100_builds",
            ),
            (
                "coral_kernel_h100_rows",
                "h100-rows/src",
                "coral_kernel_h100_builds",
            ),
        ],
    ),
    (
        "mi210",
        &[("coral_kernel_mi210", "mi210/src", "coral_kernel_mi210")],
    ),
    (
        "cpu",
        &[(
            "coral_cpu_kernels",
            "../../tests/cpu-kernels/src",
            "coral_cpu_kernels",
        )],
    ),
];

fn read(path: &Path) -> Result<String, String> {
    println!("cargo::rerun-if-changed={}", path.display());
    std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))
}

/// Every file below `dir`, in order.
fn files(dir: &Path, out: &mut Vec<PathBuf>) -> Result<(), String> {
    println!("cargo::rerun-if-changed={}", dir.display());
    let all = std::fs::read_dir(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    let mut all: Vec<PathBuf> = all.flatten().map(|e| e.path()).collect();
    all.sort();
    for path in all {
        if path.is_dir() {
            files(&path, out)?;
        } else {
            out.push(path);
        }
    }
    Ok(())
}

/// `text` as it stands outside its crate `own`: what `crate::` names there, by the crate's name and
/// without a first `::`, which no row of a contract reads. A table of builds is of the crate
/// `tables`.
fn outside(text: &str, own: &str, tables: &str) -> String {
    let mut out = text.to_string();
    for table in ["binaries", "picks", "pools"] {
        out = out.replace(&format!("crate::{table}"), &format!("{tables}::{table}"));
    }
    // Inner notes of a file stand at the head of a file alone.
    let out = out.replace("crate::", &format!("{own}::"));
    let kept = out
        .lines()
        .filter(|l| !l.starts_with("//!") && !l.starts_with("#!["));
    kept.collect::<Vec<_>>().join("\n")
}

/// The files of the folder that `text` names, by `super::file::` or in `super::{..}`.
fn beside(text: &str) -> Vec<String> {
    let mut out = vec![];
    let code = text.lines().filter(|l| !l.trim_start().starts_with("//"));
    let code = code.collect::<Vec<_>>().join("\n");
    for rest in code.split("super::").skip(1) {
        let names = match rest.strip_prefix('{') {
            Some(all) => all.split('}').next().unwrap_or_default().to_string(),
            None => rest.split("::").next().unwrap_or_default().to_string(),
        };
        for name in names.split(',') {
            let name = name.split("::").next().unwrap_or_default().trim();
            if !name.is_empty() && name.chars().all(|c| c.is_alphanumeric() || c == '_') {
                out.push(name.to_string());
            }
        }
    }
    out
}

/// The changed part `text` of the file `of` with the types of the part itself: a table of pools is
/// written in them, so a second type of the same name would fit nowhere.
fn own_types(text: &str, of: &str) -> String {
    let (mut out, mut skipping) = (Vec::<String>::new(), false);
    for line in text.lines() {
        if skipping {
            skipping = line != "}";
            continue;
        }
        let name = |start: &str| {
            let rest = line.strip_prefix(start)?;
            Some(
                rest.split(|c: char| !(c.is_alphanumeric() || c == '_'))
                    .next()?
                    .to_string(),
            )
        };
        if let Some(name) = name("pub struct ") {
            while out
                .last()
                .is_some_and(|l| l.starts_with("#[") || l.starts_with("///"))
            {
                out.pop();
            }
            out.push(format!("pub use ::{}::{of}::{name};", PARTS.0));
            skipping = !line.ends_with(';');
        } else if line.starts_with("impl ") {
            skipping = true;
        } else {
            out.push(line.into());
        }
    }
    out.join("\n")
}

/// `text` with the one place that `fault` changes.
fn changed(file: &Path, text: &str, fault: &TextFault) -> Result<String, String> {
    match text.matches(&fault.old).count() {
        1 => Ok(format!(
            "{}\n{}\n",
            text.replacen(&fault.old, &fault.new, 1),
            fault.with
        )),
        n => Err(format!(
            "{}: holds the text to change {n} times: {}",
            file.display(),
            fault.old
        )),
    }
}

/// The captured sizes of the contract `name` in `text`, in the order of its header, each once:
/// those that `said` is asked with.
fn sizes_of(text: &str, name: &str) -> Vec<String> {
    let start = format!("pub fn {name}<");
    let head = text
        .split(&start)
        .nth(1)
        .and_then(|t| t.split("\n>(").next());
    let mut out = vec![];
    for line in head.unwrap_or_default().lines() {
        let line = line.trim().trim_end_matches(',');
        let size = match line.split_once(": ") {
            Some((_, ty)) if ty.starts_with("Live<") => {
                let of = ty.trim_start_matches("Live<").trim_end_matches('>');
                of.split(',').next().unwrap_or_default().trim().to_string()
            }
            Some((own, "Size")) => own.to_string(),
            _ => continue,
        };
        if !out.contains(&size) {
            out.push(size);
        }
    }
    out
}

/// The module of fault number `n`, and its line of the list.
fn written(
    n: usize,
    card: &str,
    folder: &str,
    file: &str,
    fault: &TextFault,
) -> Result<(String, String), String> {
    let (_, crates) = CARDS
        .iter()
        .find(|c| c.0 == card)
        .ok_or(format!("no card has the folder `{card}`"))?;
    let at = |src: &str| {
        Path::new(KERNELS)
            .join(src)
            .join("contracts")
            .join(folder)
            .join(format!("{file}.rs"))
    };
    let there: Vec<_> = crates.iter().filter(|c| at(c.1).is_file()).collect();
    let [(own, src, tables)] = there[..] else {
        return Err(format!(
            "{card}/{folder}/{file}: {} crates have this file, not one",
            there.len()
        ));
    };
    let (path, mut text, mut part) = (at(src), read(&at(src))?, String::new());
    if let Some(of) = &fault.part {
        let path = Path::new(KERNELS).join(PARTS.1).join(format!("{of}.rs"));
        let from = format!("{}::{of}::", PARTS.0);
        if !text.contains(&from) {
            return Err(format!(
                "{card}/{folder}/{file} names nothing of `{from}`: the fault would change nothing"
            ));
        }
        text = text.replace(&from, "super::part_::");
        let changed = own_types(&changed(&path, &read(&path)?, fault)?, of);
        part = format!(
            "pub mod part_ {{\n{}\n}}\n",
            outside(&changed, PARTS.0, PARTS.0)
        );
    } else {
        text = changed(&path, &text, fault)?;
    }
    // The files of its folder that it names stand beside it, unchanged: some of what they have is
    // for their folder alone.
    let (mut more, mut done) = (beside(&text), vec![file.to_string(), "part_".to_string()]);
    while let Some(name) = more.pop() {
        if done.contains(&name) {
            continue;
        }
        let path = Path::new(KERNELS)
            .join(src)
            .join("contracts")
            .join(folder)
            .join(format!("{name}.rs"));
        let text = read(&path)?;
        more.extend(beside(&text));
        part += &format!("pub mod {name} {{\n{}\n}}\n", outside(&text, own, tables));
        done.push(name);
    }
    let text = outside(&text, own, tables);
    let module = format!("mod f{n} {{\n{part}pub mod {file} {{\n{text}\n}}\n}}\n");
    let mut line = String::new();
    for name in &fault.names {
        let none_at = match &fault.none_at {
            None => None,
            Some(size) => {
                let all = sizes_of(&text, name);
                let at = all.iter().position(|s| s == size);
                Some(at.ok_or(format!("{name} has no size `{size}`, but {all:?}"))?)
            }
        };
        writeln!(
            line,
            "    FaultyText {{ card: {:?}, name: {name:?}, at: {:?}, says: {:?}, none_at: {none_at:?}, said: f{n}::{file}::{name}::said }},",
            card.to_uppercase(),
            format!("{card}/{folder}/{file}.faults.txt:{}", fault.line),
            fault.says,
        )
        .map_err(|e| e.to_string())?;
    }
    Ok((module, line))
}

fn all() -> Result<String, String> {
    let from = Path::new(KERNELS).join("contract-parts/tests/planted");
    let mut found = vec![];
    if from.is_dir() {
        files(&from, &mut found)?;
    }
    println!("cargo::rerun-if-changed={}", from.display());
    let (mut modules, mut list, mut n) = (String::new(), String::new(), 0);
    for path in &found {
        let shown = path
            .strip_prefix(&from)
            .map_err(|e| e.to_string())?
            .to_string_lossy()
            .into_owned();
        let steps: Vec<&str> = shown.split('/').collect();
        let [card, folder, file] = steps[..] else {
            return Err(format!(
                "{shown}: a file of faults is <card>/<folder>/<file>.faults.txt"
            ));
        };
        let file = file
            .strip_suffix(".faults.txt")
            .ok_or(format!("{shown}: no file of faults"))?;
        for fault in faults_in(&read(path)?).map_err(|e| format!("{shown}: {e}"))? {
            let (module, line) = written(n, card, folder, file, &fault)
                .map_err(|e| format!("{shown}:{}: {e}", fault.line))?;
            modules += &module;
            list += &line;
            n += 1;
        }
    }
    Ok(format!("{modules}/// Every planted fault, once for each contract that has to refuse it.\npub const PLANTED: &[FaultyText] = &[\n{list}];\n"))
}

fn main() -> Result<(), String> {
    let out = std::env::var("OUT_DIR").map_err(|e| e.to_string())?;
    std::fs::write(Path::new(&out).join("planted.rs"), all()?).map_err(|e| e.to_string())
}
