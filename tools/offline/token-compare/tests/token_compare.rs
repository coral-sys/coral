//! The `token-compare` binary on small files: a run equal to the reference passes (exit 0), a
//! forced run with a far pick fails (exit 1), and a missing file is bad input (exit 2).
use std::path::Path;
use std::process::Command;

fn write(dir: &Path, name: &str, json: &str) -> Result<String, String> {
    let p = dir.join(name);
    std::fs::write(&p, json).map_err(|e| e.to_string())?;
    p.to_str()
        .map(str::to_string)
        .ok_or_else(|| "path is not UTF-8".to_string())
}

fn code(args: &[&str]) -> Result<i32, String> {
    let out = Command::new(env!("CARGO_BIN_EXE_token-compare"))
        .args(args)
        .output()
        .map_err(|e| e.to_string())?;
    out.status
        .code()
        .ok_or_else(|| "killed by a signal".to_string())
}

#[test]
fn exit_codes_follow_the_gate() -> Result<(), String> {
    let dir = std::env::temp_dir().join(format!("token-compare-{}", std::process::id()));
    std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
    let top = r#"[[[10, 5.0], [20, 4.5], [30, 2.0]], [[11, 5.0], [20, 4.5], [30, 2.0]]]"#;
    let r = write(
        &dir,
        "ref.json",
        &format!(r#"{{"cases": [{{"prompt": [1, 2], "tokens": [10, 11], "top": {top}}}]}}"#),
    )?;
    let run = write(
        &dir,
        "run.json",
        r#"{"cases": [{"prompt": [1, 2], "tokens": [10, 11]}]}"#,
    )?;
    let far = write(
        &dir,
        "far.json",
        r#"{"cases": [{"prompt": [1, 2], "tokens": [10, 11], "picks": [10, 30]}]}"#,
    )?;
    assert_eq!(code(&["free", &r, &run])?, 0);
    assert_eq!(code(&["forced", &r, &far])?, 1);
    assert_eq!(code(&["forced", &r, "/nonexistent/forced.json"])?, 2);
    assert_eq!(code(&["bogus"])?, 2);
    std::fs::remove_dir_all(&dir).map_err(|e| e.to_string())
}
