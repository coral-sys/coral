//! `coral-sass-listing`: write an entry's SASS listing (`coral_offline_litmus_isa::sass::listing`)
//! from a `cuobjdump -sass` text of its pinned object, the file
//! `std/kernels/h100/kernels/<set>/sass/<entry>.sass` holds.
//!
//! ```text
//! coral-sass-listing --dump SASS_TEXT --tool TOOL_LINE MANIFEST=OUT ...
//! ```
//! SASS_TEXT is `cuobjdump -sass` of the object, dumped in the pinned nvcc image (the set's
//! `toolchains.json`), whose SHA-256 is every listed manifest's `code-sha256` (an object holding
//! several entries is dumped once). TOOL_LINE is that `cuobjdump --version`'s last line. Each
//! MANIFEST names its entry's `symbol` and `code-sha256`; OUT gets the listing, the object named
//! `<entry>.cubin` as the set's build writes it. One line per entry (`ok` or `REFUSED`); exit 1 if
//! any is refused.
use std::path::Path;
use std::process::ExitCode;

use coral_offline_litmus_isa::sass::listing;

const USAGE: &str = "usage: coral-sass-listing --dump SASS_TEXT --tool TOOL_LINE MANIFEST=OUT ...";

/// The value of manifest line `key` (`<key> <value>`), or why it has none.
fn manifest_value(text: &str, key: &str) -> Result<String, String> {
    text.lines()
        .find_map(|l| {
            l.strip_prefix(key)
                .and_then(|r| r.strip_prefix(' '))
                .map(|v| v.trim().to_string())
        })
        .ok_or_else(|| format!("no {key} line"))
}

/// Writes the listing of the entry manifest `man` describes to `out`, from `sass` (dumped with
/// `tool`).
fn write_one(sass: &str, tool: &str, man: &str, out: &str) -> Result<(), String> {
    let text = std::fs::read_to_string(man).map_err(|e| format!("{man}: {e}"))?;
    let (symbol, code) = (
        manifest_value(&text, "symbol")?,
        manifest_value(&text, "code-sha256")?,
    );
    let entry = Path::new(man)
        .file_stem()
        .and_then(|s| s.to_str())
        .ok_or_else(|| format!("{man}: no file stem"))?;
    let body = listing(sass, &symbol, &code, tool, &format!("{entry}.cubin"))?;
    std::fs::write(out, body).map_err(|e| format!("{out}: {e}"))
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let (mut dump, mut tool, mut pairs) = (None, None, Vec::new());
    let mut it = args.iter();
    while let Some(a) = it.next() {
        match a.as_str() {
            "--dump" => dump = it.next().cloned(),
            "--tool" => tool = it.next().cloned(),
            p => match p.split_once('=') {
                Some((m, o)) => pairs.push((m.to_string(), o.to_string())),
                None => {
                    eprintln!("{USAGE}");
                    return ExitCode::from(2);
                }
            },
        }
    }
    let (Some(dump), Some(tool)) = (dump, tool) else {
        eprintln!("{USAGE}");
        return ExitCode::from(2);
    };
    let sass = match std::fs::read_to_string(&dump) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("{dump}: {e}");
            return ExitCode::from(1);
        }
    };
    let mut refused = false;
    for (man, out) in &pairs {
        match write_one(&sass, &tool, man, out) {
            Ok(()) => println!("ok {out}"),
            Err(why) => {
                refused = true;
                println!("REFUSED {man}: {why}");
            }
        }
    }
    if refused {
        ExitCode::from(1)
    } else {
        ExitCode::SUCCESS
    }
}
