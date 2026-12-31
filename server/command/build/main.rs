//! Writes `ledger.rs`, which `src/unverified.rs` includes: the path of the crate's folder, the open
//! premises of the ledger and the number of trusted ones, the ids of the decode rules, the cfgs
//! that make this build a test build, and the flag that it takes.
mod flags;
mod ledger;
mod rules;

use std::path::Path;

/// The premises, as a link in this crate's folder to `core/spec/premises`. Cargo packages what a
/// link leads to, so a published archive has the premises of its own release at the same path.
const PREMISES: &str = "premises";
/// The sources of the decode rules: a folder of this crate with a link to the `src` of each crate
/// of `std/decode`, packaged in the same way.
const DECODE: &str = "decode";

/// Refuses an entry of `decode` that is not a folder, such as a broken link: the reader only looks
/// into folders and would miss its rules in silence.
fn all_lead_somewhere(decode: &Path) -> Result<(), String> {
    let at = |e: std::io::Error| format!("{}: {e}", decode.display());
    for entry in std::fs::read_dir(decode).map_err(at)? {
        let path = entry.map_err(at)?.path();
        if !path.is_dir() {
            return Err(format!(
                "{}: not the folder of a crate's sources",
                path.display()
            ));
        }
    }
    Ok(())
}

fn main() -> Result<(), String> {
    let var = |name| std::env::var(name).map_err(|e| format!("{name}: {e}"));
    println!("cargo:rerun-if-changed={PREMISES}");
    println!("cargo:rerun-if-changed={DECODE}");
    println!("cargo:rerun-if-changed=build");
    // A copied target directory brings along the compiled script and what it wrote. So the crate's
    // folder is asked for when the script runs: `env!` would give the tree in which the script was
    // compiled. It is also written into the output, where the crate compares it (`WRITTEN`), since
    // cargo decides only by file times whether to run the script again.
    let (krate, out) = (var("CARGO_MANIFEST_DIR")?, var("OUT_DIR")?);
    let decode = Path::new(&krate).join(DECODE);
    all_lead_somewhere(&decode)?;
    let rules = rules::read_rules(&decode)?;
    let (open, trusted) = ledger::read_ledger(&Path::new(&krate).join(PREMISES), &rules)?;
    let cfgs = flags::test_cfgs(std::env::vars_os().map(|(name, value)| {
        (
            name.to_string_lossy().into_owned(),
            value.to_string_lossy().into_owned(),
        )
    }));
    let premise = |(name, rule): &ledger::LedgerPremise| {
        format!("OpenPremise {{ name: {name:?}, rule: {rule:?} }}")
    };
    let open = open.iter().map(premise).collect::<Vec<_>>().join(", ");
    let text = format!(
        "({krate:?}, Premises {{ open: &[{open}], trusted: {trusted}, rules: &{rules:?}, test_build: &{cfgs:?}, flag: FLAG }})"
    );
    std::fs::write(Path::new(&out).join("ledger.rs"), text).map_err(|e| format!("{out}: {e}"))
}
