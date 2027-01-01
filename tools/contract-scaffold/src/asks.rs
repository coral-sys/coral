//! **The calls by which a contract is asked for what it says beside its declaration**
//! ([`written`]): one for each contract of the list, of its `variant(..)`. How `variant` is called
//! follows from the header of the contract's own source, so whatever macro stands there is asked in
//! the same way. This file uses nothing of the crate, so a tree without it can be given these calls
//! too.
use std::path::{Path, PathBuf};

/// Where the sources of each crate of the list stand: the crate, the folder from `std`, and how the
/// names of its folders begin.
const SOURCES: [(&str, &str, &str); 4] = [
    ("coral_kernel_h100", "kernels", "h100"),
    ("coral_kernel_mi210", "kernels", "mi210"),
    ("coral_kernel_tpu", "kernels", "tpu"),
    ("coral_cpu_kernels", "../tests", "cpu-kernels"),
];

/// Every Rust file below `dir`.
fn files(dir: &Path, out: &mut Vec<PathBuf>) -> Result<(), String> {
    let all = std::fs::read_dir(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    for entry in all {
        let path = entry.map_err(|e| e.to_string())?.path();
        if path.is_dir() {
            files(&path, out)?;
        } else if path.extension().is_some_and(|x| x == "rs") {
            out.push(path);
        }
    }
    Ok(())
}

/// The generic parameters of `pub fn name` in `text`, each on its own.
fn header(text: &str, name: &str) -> Option<Vec<String>> {
    let start = format!("pub fn {name}");
    let after = text.match_indices(&start).find_map(|(at, _)| {
        let rest = text[at + start.len()..].trim_start();
        rest.starts_with(['<', '(']).then_some(rest)
    })?;
    let Some(inner) = after.strip_prefix('<') else {
        return Some(vec![]);
    };
    let (mut depth, mut one, mut out) = (0, String::new(), vec![]);
    for line in inner.lines() {
        for c in line.split("//").next().unwrap_or_default().chars() {
            match c {
                '>' if depth == 0 => {
                    out.push(one);
                    out.retain(|p| !p.trim().is_empty());
                    return Some(out);
                }
                ',' if depth == 0 => out.push(std::mem::take(&mut one)),
                _ => {
                    depth += i32::from(matches!(c, '<' | '(' | '[' | '{'));
                    depth -= i32::from(matches!(c, '>' | ')' | ']' | '}'));
                    one.push(c);
                }
            }
        }
        one.push(' ');
    }
    None
}

/// The function that asks the contract at `path`, whose header has `params`.
fn asks(name: &str, path: &str, params: &[String]) -> String {
    let (mut sizes, mut call, mut counts): (Vec<String>, String, usize) =
        (vec![], String::new(), 0);
    let size = |of: String, sizes: &mut Vec<String>| {
        if sizes.contains(&of) {
            return String::new();
        }
        sizes.push(of);
        format!("size(args, {})?, ", sizes.len() - 1)
    };
    for p in params {
        let head = p
            .split_once(':')
            .filter(|_| !p.trim().starts_with("const "));
        let Some((own, ty)) = head else {
            continue;
        };
        let (own, ty) = (own.trim(), ty.trim());
        if ty == "Size" {
            call += &size(own.into(), &mut sizes);
        } else if ["Param", "Live<", "Also<"]
            .iter()
            .any(|t| ty.starts_with(t))
        {
            call += &match counts {
                0 => "ParamIxWire(from), ".to_string(),
                n => format!("ParamIxWire(from + {n}), "),
            };
            counts += 1;
            // `Also<N>` is a second count of at most the size N, which the caller says once.
            if let Some(of) = ty.strip_prefix("Live<") {
                let of = of.trim_end_matches('>').split(',').next().unwrap_or(of);
                call += &size(of.trim().into(), &mut sizes);
            }
        }
    }
    let args = if sizes.is_empty() { "_" } else { "args" };
    // A contract without a count of the plan goes by no number.
    let from = if counts == 0 { "_" } else { "from" };
    let variant = format!("{path}::variant(usize::try_from(row).ok()?, {call})");
    let plain = variant.replace("(from)", "(0)").replace("(from + ", "(");
    format!(
        "    ({name:?}, |row, args| {{\n        if {} {{\n            return None;\n        }}\n        said!({plain})\n    }}, |{from}, row, {args}| proposed!({variant}), || text!({path})),\n",
        match sizes.len() {
            0 => "!args.is_empty()".into(),
            n => format!("args.len() != {n}"),
        }
    )
}

/// The file of the calls for the contracts of `list`, whose sources stand below `std`.
///
/// # Errors
/// A line of the list that is none, or a contract without one source that has its header.
pub fn written(std: &Path, list: &str) -> Result<String, String> {
    let mut sources = vec![];
    for (name, dir, start) in SOURCES {
        let (dir, mut all) = (std.join(dir), vec![]);
        // A tree of a test has not every card.
        let entries = std::fs::read_dir(&dir).into_iter().flatten();
        for entry in entries {
            let entry = entry.map_err(|e| format!("{}: {e}", dir.display()))?;
            let source = entry.path().join("src");
            if entry.file_name().to_string_lossy().starts_with(start) && source.is_dir() {
                files(&source, &mut all)?;
            }
        }
        sources.push((name, all));
    }
    let mut out = String::from(
        "//! Generated from the headers of the contracts' sources, never edited by hand: `contract-scaffold sync` writes it.\n\
         use super::{size, Beside};\nuse coral_plan_schema::ids::ParamIxWire;\n\n\
         /// Each contract of the list with the calls that ask it.\n#[rustfmt::skip]\npub const BESIDE: &[Beside] = &[\n",
    );
    for line in list.lines().filter(|l| l.starts_with("    (\"")) {
        let bare = line.trim().trim_matches(['(', ')', ',']);
        let words: Vec<&str> = bare.split(", ").collect();
        let [card, _, path, ..] = words[..] else {
            return Err(format!("no line of the list: {line}"));
        };
        let path = path.strip_suffix("::declared").ok_or(line)?;
        let steps: Vec<&str> = path.split("::").collect();
        let [of, modules @ .., name] = &steps[..] else {
            return Err(format!("no path of a contract: {path}"));
        };
        let own = sources.iter().find(|s| s.0 == *of).ok_or(line)?;
        let file = format!("src/{}.rs", modules.join("/"));
        let folder = format!("src/{}/mod.rs", modules.join("/"));
        let own = own.1.iter();
        let headers: Vec<Vec<String>> = own
            .filter(|f| f.ends_with(&file) || f.ends_with(&folder))
            .filter_map(|f| header(&std::fs::read_to_string(f).ok()?, name))
            .collect();
        let [params] = &headers[..] else {
            let found = headers.len();
            return Err(format!("{path}: {found} sources have its header, not one"));
        };
        out += &asks(&format!("{}/{name}", card.trim_matches('"')), path, params);
    }
    Ok(out + "];\n")
}
