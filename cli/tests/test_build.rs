//! Which crates of a build of the `coral` binary have the feature `unverified-test-build`, with
//! which `coral serve` takes the flag of that name: the binary and the server, and no crate that
//! opens a device.
use std::collections::BTreeSet;

const FEATURE: &str = "unverified-test-build";
/// Those of a build without which it is no build of the server: the binary, the boot, and an
/// application of each kind of card.
const BUILT: [&str; 5] = [
    "coral-cli",
    "coral-server-startup",
    "coral-llama31-mi210",
    "coral-llama31-h100",
    "coral-llama31-tpu",
];

/// **Every crate that has the feature** in what `cargo build <more>` builds of this workspace, as
/// cargo itself chooses. All that it builds are asked, so a new application is in no list here.
fn made_for_tests(more: &[&str]) -> Result<BTreeSet<String>, std::io::Error> {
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
    let (mut with, mut without) = (BTreeSet::new(), BTreeSet::new());
    for line in said.lines().filter(|l| !l.is_empty()) {
        let of = line.split(' ').next().zip(line.split('|').nth(1));
        let (name, on) = of.ok_or_else(|| {
            std::io::Error::other(format!("not a crate and its features: {line}"))
        })?;
        let of = if on.split(',').any(|f| f == FEATURE) {
            &mut with
        } else {
            &mut without
        };
        of.insert(name.to_string());
    }
    for name in BUILT {
        let builds = with.contains(name) || without.contains(name);
        assert!(builds, "it builds {name}: {said}");
    }
    let both: Vec<&String> = with.intersection(&without).collect();
    assert!(both.is_empty(), "one build of {both:?} for all: {said}");
    Ok(with)
}

/// **A plain build has it in no crate**, by itself and beside every other crate. The binary's own
/// feature turns it on in the server too, and no build turns one on in an application, a card's
/// crate, the boot or a serving root: they have none.
#[test]
fn the_binarys_feature_changes_the_server_alone() -> Result<(), std::io::Error> {
    let none = BTreeSet::new();
    assert_eq!(made_for_tests(&["-p", "coral-cli"])?, none);
    assert_eq!(made_for_tests(&["--workspace"])?, none);
    let on = ["coral-cli", "coral-server-command"].map(str::to_string);
    assert_eq!(
        made_for_tests(&["-p", "coral-cli", "--features", FEATURE])?,
        BTreeSet::from(on)
    );
    let server = format!("coral-server-command/{FEATURE}");
    assert_eq!(
        made_for_tests(&["-p", "coral-cli", "--features", &server])?,
        BTreeSet::from(["coral-server-command".to_string()])
    );
    Ok(())
}
