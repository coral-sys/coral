//! Tests of `cargo coral tcb` ([`super`]): a planted workspace run through real `cargo metadata`,
//! with the counts `cap_delta.py --tcb-crates` would print planted.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use super::*;
use crate::host::{Host, RunOutput};

/// Runs `cargo` for real and answers the counts invocation with `counts`.
struct Planted {
    counts: String,
}

impl Host for Planted {
    fn run(&mut self, inv: &Invocation, _capture: bool) -> Result<RunOutput, String> {
        if inv.program == "python3" {
            assert!(inv.args.iter().any(|a| a == "--tcb-crates"), "{inv:?}");
            return Ok(RunOutput {
                code: 0,
                stdout: self.counts.clone(),
                stderr: String::new(),
            });
        }
        assert_eq!(inv.program, "cargo");
        let cargo = std::env::var("CARGO").unwrap_or_else(|_| "cargo".to_string());
        let out = std::process::Command::new(cargo)
            .args(&inv.args)
            .arg("--offline")
            .output()
            .map_err(|e| e.to_string())?;
        Ok(RunOutput {
            code: out.status.code().unwrap_or(-1),
            stdout: String::from_utf8_lossy(&out.stdout).into_owned(),
            stderr: String::from_utf8_lossy(&out.stderr).into_owned(),
        })
    }
}

fn write(root: &Path, path: &str, text: &str) {
    let p = root.join(path);
    std::fs::create_dir_all(p.parent().unwrap()).unwrap();
    std::fs::write(p, text).unwrap();
}

fn manifest(name: &str, extra: &str) -> String {
    format!("[package]\nname = \"{name}\"\nversion = \"0.1.0\"\nedition = \"2021\"\n{extra}")
}

/// A workspace with binary `planted` (package app: a normal dependency on the counted crate
/// `core/tcb/t` and a dev dependency on the counted crate `core/tcb/d`) and binary `plain` (package
/// plain: a normal dependency on `std/u`, which no instance counts but trust assumption `u-io`
/// names). Trust assumptions: `core/tcb/t` (t's crate assumption) and `t-calls` (a file assumption
/// on t's `lib.rs`).
fn planted_ws(tag: &str) -> PathBuf {
    let root = std::env::temp_dir().join(format!("coral-tcb-{}-{tag}", std::process::id()));
    if root.exists() {
        std::fs::remove_dir_all(&root).unwrap();
    }
    write(
        &root,
        "Cargo.toml",
        "[workspace]\nresolver = \"2\"\nmembers = [\"app\", \"plain\", \"core/tcb/t\", \"core/tcb/d\", \"std/u\"]\n",
    );
    let app = "[[bin]]\nname = \"planted\"\npath = \"src/main.rs\"\n[dependencies]\nt = { path = \"../core/tcb/t\" }\n\
               [dev-dependencies]\nd = { path = \"../core/tcb/d\" }\n";
    write(&root, "app/Cargo.toml", &manifest("app", app));
    write(&root, "app/src/main.rs", "fn main() {}\n");
    let plain = "[[bin]]\nname = \"plain\"\npath = \"src/main.rs\"\n[dependencies]\nu = { path = \"../std/u\" }\n";
    write(&root, "plain/Cargo.toml", &manifest("plain", plain));
    write(&root, "plain/src/main.rs", "fn main() {}\n");
    for (dir, name) in [("core/tcb/t", "t"), ("core/tcb/d", "d"), ("std/u", "u")] {
        write(&root, &format!("{dir}/Cargo.toml"), &manifest(name, ""));
        write(&root, &format!("{dir}/src/lib.rs"), "\n");
    }
    let ledger = "trust/assumptions";
    write(
        &root,
        &format!("{ledger}/core/tcb/t.md"),
        "| Crate | Assumption | Scope |\n| --- | --- | --- |\n| `core/tcb/t` | x | y |\n",
    );
    write(
        &root,
        &format!("{ledger}/t-calls.md"),
        "| Name | File | Premise |\n| --- | --- | --- |\n| `t-calls` | `core/tcb/t/src/lib.rs` | names `std/u/src/lib.rs` outside a File cell |\n",
    );
    write(
        &root,
        &format!("{ledger}/u-io.md"),
        "| Name | File | Premise |\n| --- | --- | --- |\n| `u-io` | `std/u/src/lib.rs` | z |\n",
    );
    root
}

const COUNTS: &str = r#"{"ledger": "trust/assumptions", "non_test": 25, "total": 40,
    "crates": {"core/tcb/t": {"non_test": 20, "total": 30}, "core/tcb/d": {"non_test": 5, "total": 10}}}"#;

fn opts(root: &Path, bin: &str) -> TcbOpts {
    TcbOpts {
        ws: root.display().to_string(),
        bin: bin.to_string(),
        features: None,
        json: false,
    }
}

/// A binary whose closure holds one counted crate: that crate, with its lines and both assumptions
/// that name it; the counted crate it reaches only as a dev dependency is not linked.
#[test]
fn a_binary_linking_one_counted_crate() {
    let root = planted_ws("one");
    let r = run(
        &opts(&root, "planted"),
        &mut Planted {
            counts: COUNTS.to_string(),
        },
        "vla",
    )
    .unwrap();
    std::fs::remove_dir_all(&root).unwrap();
    let t = TcbCrate {
        name: "t".to_string(),
        path: "core/tcb/t".to_string(),
        lines: Lines {
            non_test: 20,
            total: 30,
        },
        rows: vec!["core/tcb/t".to_string(), "t-calls".to_string()],
    };
    assert_eq!(r.package, "app");
    assert_eq!(r.linked, 2, "app and t; not d (dev only)");
    assert_eq!(r.crates, vec![t]);
    assert_eq!(
        r.total,
        Lines {
            non_test: 20,
            total: 30
        }
    );
    assert!(r.uncounted_with_rows.is_empty(), "{r:?}");
    assert_eq!(r.counted_not_linked, vec!["core/tcb/d".to_string()]);
    let text = render(&r);
    assert!(
        text.contains("core/tcb/t        20        30  core/tcb/t, t-calls"),
        "{text}"
    );
    assert!(text.contains("total             20        30"), "{text}");
    let json = serde_json::to_value(&r).unwrap();
    assert_eq!(json["crates"][0]["non_test"], 20);
    assert_eq!(json["total"]["total"], 30);
}

/// A binary that links no counted crate: an empty table with a zero total, and the linked crate a
/// trust assumption names listed as not counted.
#[test]
fn a_binary_linking_no_counted_crate() {
    let root = planted_ws("none");
    let r = run(
        &opts(&root, "plain"),
        &mut Planted {
            counts: COUNTS.to_string(),
        },
        "vla",
    )
    .unwrap();
    std::fs::remove_dir_all(&root).unwrap();
    assert!(r.crates.is_empty(), "{r:?}");
    assert_eq!(r.total, Lines::default());
    assert_eq!(r.uncounted_with_rows.len(), 1);
    assert_eq!(
        (
            r.uncounted_with_rows[0].path.as_str(),
            &r.uncounted_with_rows[0].rows
        ),
        ("std/u", &vec!["u-io".to_string()])
    );
    assert_eq!(
        r.counted_not_linked,
        vec!["core/tcb/d".to_string(), "core/tcb/t".to_string()]
    );
    let text = render(&r);
    assert!(
        text.contains("links no crate the tcb-inventory instance counts"),
        "{text}"
    );
    assert!(
        text.contains("linked, named by a trust assumption, not counted: std/u (u-io)"),
        "{text}"
    );
}

/// **Negative control**: an unknown binary is refused, never reported as linking nothing.
#[test]
fn an_unknown_binary_is_refused() {
    let root = planted_ws("unknown");
    let e = run(
        &opts(&root, "nope"),
        &mut Planted {
            counts: COUNTS.to_string(),
        },
        "vla",
    )
    .unwrap_err();
    std::fs::remove_dir_all(&root).unwrap();
    assert!(
        e.contains("no workspace member has a binary target named `nope`"),
        "{e}"
    );
}

fn meta(packages: &[(&str, &str, &[&str])], members: &[&str]) -> String {
    let pkgs: Vec<serde_json::Value> = packages
        .iter()
        .map(|(id, dir, bins)| {
            let targets: Vec<_> = bins.iter().map(|b| serde_json::json!({"name": b, "kind": ["bin"]})).collect();
            serde_json::json!({"id": id, "name": id, "version": "0.1.0", "manifest_path": format!("/ws/{dir}/Cargo.toml"),
                               "targets": targets})
        })
        .collect();
    let nodes: Vec<_> = packages
        .iter()
        .map(|(id, _, _)| serde_json::json!({"id": id, "deps": []}))
        .collect();
    serde_json::json!({"packages": pkgs, "workspace_members": members, "workspace_root": "/ws",
                       "resolve": {"nodes": nodes}})
    .to_string()
}

/// **Negative control**: two members with one binary name are refused, not merged; `--no-deps`
/// output (no resolve) is refused.
#[test]
fn an_ambiguous_binary_and_a_missing_resolve_are_refused() {
    let m = meta(&[("a", "a", &["x"]), ("b", "b", &["x"])], &["a", "b"]);
    assert!(closure(&m, "x")
        .unwrap_err()
        .contains("several workspace members have a binary named `x`: a, b"));
    let mut v: serde_json::Value =
        serde_json::from_str(&meta(&[("a", "a", &["x"])], &["a"])).unwrap();
    v["resolve"] = serde_json::Value::Null;
    assert!(closure(&v.to_string(), "x")
        .unwrap_err()
        .contains("no resolve"));
    assert!(counts("{}").is_err());
}

/// A path belongs to the innermost crate directory holding it: `support/sha256/t/src/x.rs` is t's,
/// not the facade `support/sha256`'s; a sibling whose name only extends a crate's
/// (`support/sha256/tt`) is not that crate's.
#[test]
fn a_row_names_the_innermost_crate() {
    let dirs = ["support/sha256".to_string(), "support/sha256/t".to_string()];
    let rows = [
        ("r1".to_string(), "| Name | File |\n| --- | --- |\n| `r1` | `support/sha256/t/src/x.rs` |\n".to_string()),
        (
            "r2".to_string(),
            "| Name | File |\n| --- | --- |\n| `r2` | `support/sha256/src/real.rs`; `support/sha256/tt/a.rs` |\n"
                .to_string(),
        ),
        ("support/sha256".to_string(), "no table\n".to_string()),
    ];
    let got = rows_by_crate(&rows, &dirs);
    let set = |v: &[&str]| v.iter().map(|s| (*s).to_string()).collect::<BTreeSet<_>>();
    let want: BTreeMap<String, BTreeSet<String>> = [
        ("support/sha256".to_string(), set(&["support/sha256", "r2"])),
        ("support/sha256/t".to_string(), set(&["r1"])),
    ]
    .into();
    assert_eq!(got, want);
}

/// A row over several lines names what it names in one, and the row behind it is still a row.
/// **Control**: a line at the row's own indentation ends the table.
#[test]
fn a_row_goes_on_over_indented_lines() {
    let dirs = ["a".to_string(), "b".to_string(), "c".to_string()];
    let of = |indent: &str| {
        let text = format!(
            "| Name | Premise | File |\n| --- | --- | --- |\n| `r` | One.\n{indent}Two. | `a/x.rs`,\n{indent}`b/y.rs` |\n| `s` | - | `c/z.rs` |\n"
        );
        rows_by_crate(&[("r".to_string(), text)], &dirs)
            .into_keys()
            .collect::<Vec<_>>()
    };
    assert_eq!(of("  "), dirs);
    assert_eq!(of(""), Vec::<String>::new());
}

#[test]
fn the_command_line_and_its_invocations() {
    let args: Vec<String> = [
        "coral",
        "--workspace",
        "w",
        "tcb",
        "--bin",
        "srv",
        "--features",
        "f",
        "--json",
    ]
    .map(String::from)
    .into();
    let want = TcbOpts {
        ws: "w".to_string(),
        bin: "srv".to_string(),
        features: Some("f".to_string()),
        json: true,
    };
    assert_eq!(
        crate::plan(&args).unwrap(),
        crate::CargoAction::Tcb(want.clone())
    );
    assert_eq!(
        metadata_invocation(&want).args,
        [
            "metadata",
            "--format-version",
            "1",
            "--manifest-path",
            "w/Cargo.toml",
            "--features",
            "f"
        ]
    );
    assert_eq!(
        counts_invocation(&want, "V").args,
        [
            "w/tools/cap_delta.py",
            "--vla",
            "V",
            "--workspace",
            "w",
            "--tcb-crates"
        ]
    );
    assert!(
        crate::plan(&["tcb".to_string()]).is_err(),
        "--bin is required"
    );
}
