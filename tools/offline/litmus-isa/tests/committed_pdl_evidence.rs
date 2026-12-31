//! Every committed `pdl` evidence file backs its manifest's `pdl` line:
//! `tools/pdl_wait_first_evidence.toml` lists each manifest with a `pdl` line beside its evidence
//! file (`tools/hygiene.py` checks that the list is complete), and each listed file must parse,
//! name the manifest's object digest, symbol and `pdl` line, and say the line holds.

use std::path::Path;

use coral_offline_litmus_isa::sass::pdl::{evidence_errors, manifest_pdl, parse};

/// Where every listed file lives (relative to `coral/`): the crate's declared `reads`.
const KERNELS: &str = "std/kernels/h100/kernels/";

/// The `"manifest" = "evidence"` lines of the list, both relative to `coral/`.
fn entries(list: &str) -> Vec<(String, String)> {
    list.lines()
        .filter(|l| l.starts_with('"'))
        .filter_map(|l| l.split_once(" = "))
        .map(|(k, v)| {
            (
                k.trim_matches('"').to_string(),
                v.trim_matches('"').to_string(),
            )
        })
        .collect()
}

#[test]
fn every_committed_pdl_evidence_backs_its_manifest() {
    let list = std::fs::read_to_string(
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../tools/pdl_wait_first_evidence.toml"),
    )
    .unwrap();
    let kernels = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../std/kernels/h100/kernels");
    let all = entries(&list);
    assert!(!all.is_empty(), "the list names no evidence file");
    let mut errs = Vec::new();
    let read = |rel: &str| -> Result<String, String> {
        let under = rel
            .strip_prefix(KERNELS)
            .ok_or_else(|| format!("{rel} is not under {KERNELS}"))?;
        std::fs::read_to_string(kernels.join(under)).map_err(|e| format!("{rel}: {e}"))
    };
    for (manifest, file) in &all {
        let checked = read(manifest).and_then(|m| Ok((manifest_pdl(&m), parse(&read(file)?)?)));
        match checked {
            Ok((m, e)) => errs.extend(
                evidence_errors(&e, &m)
                    .into_iter()
                    .map(|x| format!("{file}: {x}")),
            ),
            Err(x) => errs.push(format!("{file}: {x}")),
        }
    }
    assert!(errs.is_empty(), "{errs:#?}");
}

#[test]
fn negctl_a_list_line_is_read_and_a_comment_is_not() {
    let e = entries("# \"a\" = \"b\"\n[evidence]\n\"k/a.manifest\" = \"k/a.pdl\"\n");
    assert_eq!(e, vec![("k/a.manifest".to_string(), "k/a.pdl".to_string())]);
}
