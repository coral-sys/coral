//! Each form of the table, once: what the attributes write of `each_form.rs.txt`, as rustc prints
//! it, is `each_form.expanded.txt`, which a person has read. A form that changes shows there; the
//! texts of `rewrites.rs` say what the forms of kv_write mean.
#![forbid(unsafe_code)]

mod library;

use std::path::Path;
use std::process::Command;

#[test]
fn each_form_becomes_what_was_read() -> Result<(), String> {
    let home = Path::new(env!("CARGO_MANIFEST_DIR"));
    let source = home.join("tests/each_form.rs.txt");
    let expected = std::fs::read_to_string(home.join("tests/each_form.expanded.txt"))
        .map_err(|e| e.to_string())?;
    check(&source, &expected)?;

    let renamed = Path::new(env!("CARGO_TARGET_TMPDIR")).join("renamed.rs");
    let code = std::fs::read_to_string(source)
        .map_err(|e| e.to_string())?
        .replace("#[part]", "#[part(builders = ::renamed_sdk::builders)]")
        .replace(
            "#[kernel_contract(",
            "#[kernel_contract(builders = ::renamed_sdk::builders, ",
        );
    std::fs::write(&renamed, code).map_err(|e| e.to_string())?;
    check(
        &renamed,
        &expected.replace("::coral_plan_contract_builders", "::renamed_sdk::builders"),
    )
}

fn check(source: &Path, read: &str) -> Result<(), String> {
    let mut run = Command::new("rustc");
    // A stable rustc prints an expansion for whoever says that he knows it for unstable.
    run.env("RUSTC_BOOTSTRAP", "1").args([
        "--edition",
        "2021",
        "--crate-type",
        "lib",
        "--crate-name",
        "each_form",
        "-Zunpretty=expanded",
    ]);
    run.arg("--extern")
        .arg(format!(
            "coral_kernel_contract_forms={}",
            library::library()?
        ))
        .arg(source);
    let out = run.output().map_err(|e| e.to_string())?;
    let (said, errors) = (
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr),
    );
    let refused: Vec<_> = errors
        .lines()
        .filter(|l| l.contains("no form of a contract reads this"))
        .collect();
    assert!(refused.is_empty(), "{errors}");
    assert!(
        said.contains("fn say_("),
        "rustc printed no expansion: {errors}"
    );
    // `vec![..]` is printed as what this rustc makes of it, and where a line ends is his to say.
    let vec = "::alloc::boxed::box_assume_init_into_vec_unsafe( ::alloc::intrinsics::write_box_via_move( ::alloc::boxed::Box::new_uninit( ),";
    let words = |s: &str| {
        s.replace('(', "( ")
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" ")
            .replace(vec, "vec( (")
    };
    assert!(words(&said) == words(read), "SAID\n{said}DIAS");
    Ok(())
}
