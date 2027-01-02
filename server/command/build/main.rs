//! Writes `ledger.rs`, which `src/unverified.rs` includes: the path of the crate's folder, the open
//! premises of the ledger and the number of trusted ones, the ids of this repository's decode
//! rules, operators and rewrite laws, the cfgs that make this build a test build, and the flag that
//! it takes.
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
/// The sources of the operators: a folder of this crate with a link to the `src` of each crate of
/// `std/ops`, packaged in the same way.
const OPS: &str = "ops";
/// The sources of the rewrite laws: a folder of this crate with a link to the `src` of each crate
/// of `std/rewrites`, packaged in the same way.
const REWRITES: &str = "rewrites";

/// Refuses an entry of `folder` that is not a folder, such as a broken link: the reader only looks
/// into folders and would miss its ids in silence.
fn all_lead_somewhere(folder: &Path) -> Result<(), String> {
    let at = |e: std::io::Error| format!("{}: {e}", folder.display());
    for entry in std::fs::read_dir(folder).map_err(at)? {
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

/// Optional environment variable pointing to a builder-declared plugin stamp manifest for outside
/// operator and law plugins.
const VERUS_STAMPS_ENV: &str = "CORAL_VERUS_STAMPS";

fn main() -> Result<(), String> {
    let var = |name| std::env::var(name).map_err(|e| format!("{name}: {e}"));
    println!("cargo:rerun-if-changed={PREMISES}");
    println!("cargo:rerun-if-changed={DECODE}");
    println!("cargo:rerun-if-changed={OPS}");
    println!("cargo:rerun-if-changed={REWRITES}");
    println!("cargo:rerun-if-changed=build");
    println!("cargo:rerun-if-env-changed={VERUS_STAMPS_ENV}");
    // A copied target directory brings along the compiled script and what it wrote. So the crate's
    // folder is asked for when the script runs: `env!` would give the tree in which the script was
    // compiled. It is also written into the output, where the crate compares it (`WRITTEN`), since
    // cargo decides only by file times whether to run the script again.
    let (krate, out) = (var("CARGO_MANIFEST_DIR")?, var("OUT_DIR")?);
    let decode = Path::new(&krate).join(DECODE);
    let ops_dir = Path::new(&krate).join(OPS);
    let rewrites_dir = Path::new(&krate).join(REWRITES);
    all_lead_somewhere(&decode)?;
    all_lead_somewhere(&ops_dir)?;
    all_lead_somewhere(&rewrites_dir)?;
    let rules = rules::read_rules(&decode)?;
    let ops = rules::read_ops(&[&ops_dir, &decode])?;
    let laws = rules::read_laws(&rewrites_dir)?;
    let (open, trusted) = ledger::read_ledger(&Path::new(&krate).join(PREMISES), &rules)?;
    let stamps = match std::env::var(VERUS_STAMPS_ENV) {
        Ok(path) if !path.is_empty() => {
            println!("cargo:rerun-if-changed={path}");
            ledger::read_plugin_stamps(Path::new(&path))?
        }
        Ok(_) | Err(std::env::VarError::NotPresent) => Vec::new(),
        Err(std::env::VarError::NotUnicode(_)) => {
            return Err(format!("{VERUS_STAMPS_ENV}: path is not valid UTF-8"));
        }
    };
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
    let stamp = |s: &ledger::PluginStampEntry| {
        let kind = match s.kind.as_str() {
            "operator" => "PluginKind::Operator",
            _ => "PluginKind::Law",
        };
        format!(
            "PluginStamp {{ kind: {kind}, id: {:?}, crate_name: {:?}, source_sha256: {:?}, verus_version: {:?} }}",
            s.id, s.crate_name, s.source_sha256, s.verus_version
        )
    };
    let stamps = stamps.iter().map(stamp).collect::<Vec<_>>().join(", ");
    let text = format!(
        "({krate:?}, Premises {{ open: &[{open}], trusted: {trusted}, rules: &{rules:?}, ops: &{ops:?}, laws: &{laws:?}, test_build: &{cfgs:?}, flag: FLAG, plugin_stamps: &[{stamps}] }})"
    );
    std::fs::write(Path::new(&out).join("ledger.rs"), text).map_err(|e| format!("{out}: {e}"))
}
