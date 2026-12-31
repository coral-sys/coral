//! `coral-sass-pdl`: check each sm_90 object's `pdl` manifest line against its SASS (assumption
//! `pdl-wait-first`, `coral_offline_litmus_isa::sass::pdl`), and write the evidence file of each
//! line that holds.
//!
//! ```text
//! coral-sass-pdl --image IMAGE [--receipt DIR] OBJECT=MANIFEST ...          # runs cuobjdump -sass in IMAGE (docker)
//! coral-sass-pdl --image IMAGE --sass [--receipt DIR] LISTING=MANIFEST ...  # already dumped in IMAGE
//! ```
//! IMAGE is the pinned nvcc image (`std/kernels/h100/kernels/sm90/toolchains.json`, `nvcc.image`).
//! One line per object (`ok` or `REFUSED`); exit 1 if any is refused. A manifest without a `pdl`
//! line passes. Without `--sass` the object's SHA-256 must equal its manifest's `code-sha256`. With
//! `--receipt DIR`, each line that holds gets `DIR/<manifest stem>.pdl`, the file
//! `tools/pdl_wait_first_evidence.toml` lists (both modes write the same bytes).
use std::path::Path;
use std::process::{Command, ExitCode};

use coral_offline_litmus_isa::sass::pdl::{evidence, evidence_errors, manifest_pdl, parse};

const USAGE: &str =
    "usage: coral-sass-pdl --image IMAGE [--sass] [--receipt DIR] OBJECT=MANIFEST ...";

/// The stdout of a command, or why it failed.
fn run(cmd: &mut Command) -> Result<String, String> {
    let out = cmd.output().map_err(|e| format!("{cmd:?}: {e}"))?;
    if !out.status.success() {
        let err = String::from_utf8_lossy(&out.stderr);
        return Err(format!(
            "{cmd:?} failed: {}",
            err.trim().chars().take(300).collect::<String>()
        ));
    }
    String::from_utf8(out.stdout).map_err(|e| format!("{cmd:?}: {e}"))
}

/// The `cuobjdump -sass` text of object `obj`, dumped in `image` with the object's directory
/// mounted read-only, after checking its SHA-256 is `code`.
fn dump(image: &str, obj: &str, code: &str) -> Result<String, String> {
    let got = run(Command::new("sha256sum").arg(obj))?;
    if got.split_whitespace().next() != Some(code) {
        return Err(format!(
            "the object's sha256 is not the manifest's code-sha256 {code}"
        ));
    }
    let path = Path::new(obj)
        .canonicalize()
        .map_err(|e| format!("{obj}: {e}"))?;
    let (Some(dir), Some(name)) = (path.parent(), path.file_name().and_then(|n| n.to_str())) else {
        return Err(format!("{obj}: no directory or file name"));
    };
    run(Command::new("docker")
        .args([
            "run",
            "--rm",
            "--network",
            "none",
            "--entrypoint",
            "cuobjdump",
            "-v",
        ])
        .arg(format!("{}:/o:ro", dir.display()))
        .args([image, "-sass", &format!("/o/{name}")]))
}

/// The evidence text of one object (`Ok(None)`: its manifest has no `pdl` line), checked against
/// the manifest.
fn judge(image: &str, listing: bool, obj: &str, manifest: &str) -> Result<Option<String>, String> {
    let m =
        manifest_pdl(&std::fs::read_to_string(manifest).map_err(|e| format!("{manifest}: {e}"))?);
    let Some(pdl) = m.pdl.clone() else {
        return Ok(None);
    };
    let symbol = m.symbol.clone().ok_or("a pdl line but no symbol line")?;
    let code = m
        .code_sha256
        .clone()
        .ok_or("a pdl line but no code-sha256 line")?;
    let sass = if listing {
        std::fs::read_to_string(obj).map_err(|e| format!("{obj}: {e}"))?
    } else {
        dump(image, obj, &code)?
    };
    let text = evidence(&sass, &symbol, &pdl, &code, image)?;
    let errs = evidence_errors(&parse(&text)?, &m);
    if errs.is_empty() {
        Ok(Some(text))
    } else {
        Err(format!("`pdl {pdl}`: {}", errs.join("; ")))
    }
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let (mut image, mut listing, mut receipts, mut pairs) = (None, false, None, Vec::new());
    let mut it = args.iter();
    while let Some(a) = it.next() {
        match a.as_str() {
            "--image" => image = it.next().cloned(),
            "--sass" => listing = true,
            "--receipt" => receipts = it.next().cloned(),
            _ => match a.split_once('=') {
                Some(p) => pairs.push(p),
                None => {
                    eprintln!("{USAGE}");
                    return ExitCode::from(2);
                }
            },
        }
    }
    let Some(image) = image.filter(|_| !pairs.is_empty()) else {
        eprintln!("{USAGE}");
        return ExitCode::from(2);
    };
    let mut bad = false;
    for (obj, manifest) in pairs {
        match judge(&image, listing, obj, manifest) {
            Ok(None) => println!("ok       {obj}: no pdl line"),
            Ok(Some(text)) => {
                println!("ok       {obj}: {}", text.lines().nth(5).unwrap_or(""));
                if let Some(dir) = &receipts {
                    let stem = Path::new(manifest)
                        .file_stem()
                        .and_then(|s| s.to_str())
                        .unwrap_or("receipt");
                    let out = Path::new(dir).join(format!("{stem}.pdl"));
                    if let Err(e) =
                        std::fs::create_dir_all(dir).and_then(|()| std::fs::write(&out, text))
                    {
                        println!("ERROR    {obj}: {}: {e}", out.display());
                        bad = true;
                    }
                }
            }
            Err(why) => {
                println!("REFUSED  {obj}: {why}");
                bad = true;
            }
        }
    }
    if bad {
        ExitCode::from(1)
    } else {
        ExitCode::SUCCESS
    }
}
