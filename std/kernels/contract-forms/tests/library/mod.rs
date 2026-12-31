//! The attributes as a file that rustc can be given.
use std::process::Command;

/// The attributes as cargo built them for this test, or the file that `FORMS` names.
pub fn library() -> Result<String, String> {
    if let Ok(file) = std::env::var("FORMS") {
        return Ok(file);
    }
    let cargo = std::env::var_os("CARGO").unwrap_or_else(|| "cargo".into());
    let mut built = Command::new(cargo);
    built.args([
        "build",
        "--offline",
        "--profile",
        "test",
        "--lib",
        "--message-format",
        "json",
    ]);
    let built = built
        .current_dir(env!("CARGO_MANIFEST_DIR"))
        .output()
        .map_err(|e| e.to_string())?;
    let said = String::from_utf8_lossy(&built.stdout).into_owned();
    let line = said.lines().rfind(|l| l.contains("contract_forms"));
    let file = line.and_then(|l| l.split('"').find(|f| f.ends_with(".so")));
    file.map(String::from)
        .ok_or("cargo names no library of the attributes".into())
}
