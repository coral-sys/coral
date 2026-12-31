//! Which crates of a build of the `coral` binary have the feature `unverified-test-build`, with
//! which `coral serve` takes the flag of that name: the binary and the server, and no crate that
//! opens a device.
use std::collections::BTreeSet;

const FEATURE: &str = "unverified-test-build";
/// The crates between the binary and a session.
const CRATES: [&str; 15] = [
    "coral-cli",
    "coral-server-command",
    "coral-server-startup",
    "coral-server-device-mi210",
    "coral-server-device-h100",
    "coral-llama31-mi210",
    "coral-gemma3-mi210",
    "coral-llama31-h100",
    "coral-qwen36-h100",
    "coral-deepseek2-h100",
    "coral-shared-mi210",
    "coral-gemma3-mi210-session",
    "coral-shared-h100",
    "coral-qwen36-h100-fp8",
    "coral-qwen36-h100-fp8-session",
];

/// Those of [`CRATES`] that have the feature in what `cargo build <more>` builds of this workspace,
/// as cargo itself chooses.
fn made_for_tests(more: &[&str]) -> Result<BTreeSet<&'static str>, std::io::Error> {
    let tree = std::process::Command::new(env!("CARGO"))
        .args([
            "tree",
            "--offline",
            "-e",
            "normal,build",
            "--prefix",
            "none",
            "--format",
            "{p}|{f}|",
            "--manifest-path",
        ])
        .arg(concat!(env!("CARGO_MANIFEST_DIR"), "/../Cargo.toml"))
        .args(more)
        .output()?;
    assert!(
        tree.status.success(),
        "{}",
        String::from_utf8_lossy(&tree.stderr)
    );
    let said = String::from_utf8_lossy(&tree.stdout);
    let of = |name: &str| {
        let builds: Vec<&str> = said
            .lines()
            .filter(|l| l.starts_with(&format!("{name} v")))
            .collect();
        assert!(!builds.is_empty(), "it builds {name}: {said}");
        let has = |l: &&str| {
            l.split('|')
                .nth(1)
                .is_some_and(|on| on.split(',').any(|f| f == FEATURE))
        };
        let on = builds.iter().filter(|l| has(l)).count();
        assert!(
            on == 0 || on == builds.len(),
            "one build of {name} for all: {said}"
        );
        on > 0
    };
    Ok(CRATES.into_iter().filter(|name| of(name)).collect())
}

/// **A plain build has it in no crate**, by itself and beside every other crate. The binary's own
/// feature turns it on in the server too, and no build turns one on in an application, a card's
/// crate, the boot or a serving root: they have none.
#[test]
fn the_binarys_feature_changes_the_server_alone() -> Result<(), std::io::Error> {
    let none = BTreeSet::new();
    assert_eq!(made_for_tests(&["-p", "coral-cli"])?, none);
    assert_eq!(made_for_tests(&["--workspace"])?, none);
    let on = BTreeSet::from(["coral-cli", "coral-server-command"]);
    assert_eq!(
        made_for_tests(&["-p", "coral-cli", "--features", FEATURE])?,
        on
    );
    let server = format!("coral-server-command/{FEATURE}");
    assert_eq!(
        made_for_tests(&["-p", "coral-cli", "--features", &server])?,
        BTreeSet::from(["coral-server-command"])
    );
    Ok(())
}
