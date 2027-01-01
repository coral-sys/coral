//! Writes the copy of `std/lowerings/stablehlo` that this crate is: its sources and the texts of
//! its kernels as they stand, but for the one line by which its list of believed kernels says no to
//! each kernel of DeepSeek-V4's experts. In the copy it says yes to the two of V4's two step sizes,
//! by their digests, and to no other.
use std::path::{Path, PathBuf};

const LOWERING: &str = "../../std/lowerings/stablehlo";
/// The function that says which kernel is believed, in its file, and its line for the experts'.
const LISTED: (&str, &str) = (
    "src/calls/believed.rs",
    "\npub fn listed(call: &PinnedCall)",
);
const NONE_IS: &str = "        CallRole::ExpertsTiled => false,\n";
/// The kernels of V4's steps of 32 and of 1,024 rows, by the SHA-256 of their texts.
const KERNELS: [&str; 2] = [
    "a1f248a156b10d700ab7a72cb340393ccabac84f4624b242e68d82aacc7a3245",
    "44ccdf97cce1ac1217073205210441064095c22138b18469cedd25c51911f740",
];

/// Every file below `dir`, in order.
fn files(dir: &Path, out: &mut Vec<PathBuf>) -> Result<(), String> {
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

/// A digest as the bytes of an array's text.
fn bytes(digest: &str) -> String {
    let all: Vec<String> = (0..digest.len() / 2)
        .map(|at| format!("0x{}", &digest[2 * at..2 * at + 2]))
        .collect();
    format!("[{}]", all.join(", "))
}

/// The file of the list, with the line changed in that function alone.
fn with_the_two(text: &str) -> Result<String, String> {
    let (before, own) = text
        .split_once(LISTED.1)
        .ok_or("the list has no function `listed` of this form")?;
    let (own, behind) = own
        .split_once("\n}\n")
        .ok_or("the function `listed` has no end")?;
    if own.matches(NONE_IS).count() != 1 {
        return Err(
            "the list does not say no to every kernel of V4's experts any more: if a chip has run \
             their texts, this crate has done its work and goes, with the test that asks it"
                .into(),
        );
    }
    let two = KERNELS.map(bytes).join(", ");
    let says =
        format!("        CallRole::ExpertsTiled => among(&call.sha256, [{two}].as_slice()),\n");
    let own = own.replace(NONE_IS, &says);
    Ok(format!("{before}{}{own}\n}}\n{behind}", LISTED.1))
}

/// The text without what it has for its own tests: they run where it stands, and need crates that
/// the copy has not. Cargo builds them here too where it is asked for all targets.
fn without_tests(text: &str) -> String {
    text.replace("#[cfg(test)]", "#[cfg(any())]")
}

/// The root file without its notes and attributes, which an included file may not have.
fn as_included(text: &str) -> String {
    let (mut out, mut open) = (String::new(), 0);
    for line in text.lines() {
        let deep = |l: &str| l.matches('[').count() as i64 - l.matches(']').count() as i64;
        if open > 0 || line.starts_with("#![") {
            open += deep(line);
        } else if !line.starts_with("//!") {
            out += line;
            out += "\n";
        }
    }
    out
}

fn main() -> Result<(), String> {
    let out = std::env::var("OUT_DIR").map_err(|e| e.to_string())?;
    let out = Path::new(&out).join("emitter");
    if out.exists() {
        std::fs::remove_dir_all(&out).map_err(|e| e.to_string())?;
    }
    let mut all = vec![];
    for part in ["src", "calls"] {
        let dir = Path::new(LOWERING).join(part);
        println!("cargo::rerun-if-changed={}", dir.display());
        files(&dir, &mut all)?;
    }
    for path in &all {
        let own = path.strip_prefix(LOWERING).map_err(|e| e.to_string())?;
        let to = out.join(own);
        let of = |e: std::io::Error| format!("{}: {e}", path.display());
        std::fs::create_dir_all(to.parent().ok_or("a file without a folder")?).map_err(of)?;
        if path.extension().is_some_and(|e| e == "rs") {
            let text = without_tests(&std::fs::read_to_string(path).map_err(of)?);
            let text = match own.to_str() {
                Some("src/lib.rs") => as_included(&text),
                Some(own) if own == LISTED.0 => with_the_two(&text)?,
                _ => text,
            };
            std::fs::write(to, text).map_err(of)?;
        } else {
            std::fs::copy(path, to).map_err(of)?;
        }
    }
    Ok(())
}
