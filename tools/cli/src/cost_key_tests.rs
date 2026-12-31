use super::*;
use crate::host::RunOutput;
use crate::cost_gate;

const ROOT: &str = r#"[workspace]
resolver = "2"
members = [
    "crates/*",
]
exclude = ["crates/skip"]

[workspace.metadata.verus]
release = "r1"

[workspace.dependencies]
vstd = { git = "https://example.invalid/verus.git", rev = "abc" }
app = { path = "crates/app" }
lib = { path = "crates/lib" }
leaf = { path = "crates/leaf" }
other = { path = "crates/other" }
"#;

fn manifest(name: &str, deps: &str) -> String {
    format!("[package]\nname = \"{name}\"\nversion.workspace = true\n\n[lib]\npath = \"src/lib.rs\"\n\n{deps}")
}

/// app -> lib (workspace dep) -> leaf (dev dependency, by path); other stands alone.
fn tree() -> BaseTree {
    let mut t = BaseTree::default();
    t.manifests.insert(String::new(), ROOT.to_string());
    t.manifests.insert(
        "crates/app".into(),
        manifest(
            "app",
            "[dependencies]\nlib.workspace = true\nvstd.workspace = true\n",
        ),
    );
    t.manifests.insert(
        "crates/lib".into(),
        manifest("lib", "[dev-dependencies]\nleaf = { path = \"../leaf\" }\n"),
    );
    t.manifests
        .insert("crates/leaf".into(), manifest("leaf", ""));
    t.manifests
        .insert("crates/other".into(), manifest("other", ""));
    for (p, id) in [
        ("crates/app", "a1"),
        ("crates/lib", "b1"),
        ("crates/leaf", "c1"),
        ("crates/other", "d1"),
    ] {
        t.ids.insert(p.into(), id.into());
    }
    t.ids.insert("rust-toolchain.toml".into(), "e1".into());
    t
}

fn key(t: &BaseTree) -> String {
    material(t, "app", "v1").unwrap()
}

/// A change to a dependency's sources, direct or transitive (through a dev dependency named by
/// path), invalidates the entry; so does the package's own change and a toolchain change.
#[test]
fn a_dependency_source_change_invalidates_the_entry() {
    let base = key(&tree());
    for (path, id) in [
        ("crates/lib", "b2"),
        ("crates/leaf", "c2"),
        ("crates/app", "a2"),
        ("rust-toolchain.toml", "e2"),
    ] {
        let mut t = tree();
        t.ids.insert(path.into(), id.into());
        assert_ne!(key(&t), base, "{path} changed but the key did not");
    }
    assert_ne!(
        material(&tree(), "app", "v2").unwrap(),
        base,
        "a Verus release change must invalidate"
    );
    let m = key(&tree());
    assert!(
        m.contains("crate crates/leaf c1\n") && !m.contains("crates/other d1"),
        "{m}"
    );
}

/// Negative control: a key over the package's own directory only (ignoring dependencies) passes the
/// reuse test below but cannot tell a dependency change, which the test above catches. The control
/// shows that test discriminates.
#[test]
fn a_key_ignoring_dependencies_is_caught() {
    let own_only = |t: &BaseTree| format!("{} {}", t.manifests["crates/app"], t.ids["crates/app"]);
    let mut changed = tree();
    changed.ids.insert("crates/leaf".into(), "c2".into());
    assert_eq!(
        own_only(&tree()),
        own_only(&changed),
        "the control key must miss the dependency change"
    );
    assert_ne!(key(&tree()), key(&changed));
}

/// A main commit that touches neither the package nor its closure leaves the key unchanged: another
/// crate's edit, a new crate (its directory, its `[workspace.dependencies]` line, a `members`
/// entry), unrelated files.
#[test]
fn an_unrelated_main_commit_keeps_the_key() {
    let base = key(&tree());
    let mut t = tree();
    t.ids.insert("crates/other".into(), "d2".into());
    t.ids.insert("crates/new".into(), "f1".into());
    t.ids.insert("README.md".into(), "g1".into());
    t.manifests.insert(
        "crates/new".into(),
        manifest("new", "[dependencies]\nlib.workspace = true\n"),
    );
    let root = ROOT
        .replace(
            "    \"crates/*\",\n",
            "    \"crates/*\",\n    \"more/*\",\n",
        )
        .replace(
            "other = { path",
            "new = { path = \"crates/new\" }\nother = { path",
        );
    t.manifests.insert(String::new(), root);
    assert_eq!(key(&t), base);
    // A change to a workspace-wide setting still invalidates.
    let mut t = tree();
    t.manifests.insert(
        String::new(),
        ROOT.replace("release = \"r1\"", "release = \"r2\""),
    );
    assert_ne!(key(&t), base);
}

/// An alias (`x = { package = "lib" }`) and a `[dependencies.NAME]` table are followed; declared
/// reads enter the key.
#[test]
fn aliases_tables_and_declared_reads_are_followed() {
    let mut t = tree();
    t.manifests.insert(
        "crates/app".into(),
        manifest(
            "app",
            "[dependencies.renamed]\npackage = \"lib\"\n\n[package.metadata.coral]\nreads = [\"../../data\"]\n",
        ),
    );
    t.ids.insert("data".into(), "h1".into());
    let m = key(&t);
    assert!(
        m.contains("crate crates/lib b1\n") && m.contains("read data h1\n"),
        "{m}"
    );
    t.ids.insert("data".into(), "h2".into());
    assert_ne!(key(&t), m);
}

/// A package no manifest names is keyed as absent (its base is "absent" at every such commit).
#[test]
fn an_absent_package_is_keyed_absent() {
    let m = material(&tree(), "newcrate", "v1").unwrap();
    assert!(m.ends_with("package newcrate\nabsent\n"), "{m}");
    assert!(absent(&m));
    // Negative control: a package the tree has is not absent.
    assert!(!absent(&material(&tree(), "app", "v1").unwrap()));
}

/// Fail closed: a manifest whose name or reads cannot be read, a dependency path with no tree entry
/// or leaving the workspace, and malformed git output are errors (the caller then looks up the
/// commit key only).
#[test]
fn unreadable_inputs_are_errors() {
    let mut t = tree();
    t.manifests
        .insert("crates/lib".into(), "[package]\nversion = \"1\"\n".into());
    assert!(material(&t, "app", "v1").is_err());
    let mut t = tree();
    t.manifests.insert(
        "crates/app".into(),
        manifest("app", "[package.metadata.coral]\nreads = [\n  \"../x\",\n"),
    );
    assert!(material(&t, "app", "v1").is_err());
    let mut t = tree();
    t.manifests.insert(
        "crates/app".into(),
        manifest("app", "[dependencies]\ngone = { path = \"../gone\" }\n"),
    );
    assert!(material(&t, "app", "v1")
        .unwrap_err()
        .contains("no Cargo.toml in crates/gone"));
    let mut t = tree();
    t.manifests.insert(
        "crates/app".into(),
        manifest("app", "[dependencies]\nup = { path = \"../../../up\" }\n"),
    );
    assert!(material(&t, "app", "v1")
        .unwrap_err()
        .contains("leaves the workspace"));
    assert!(parse_ls_tree("100644 blob zz\tcoral/x\0", "coral/").is_err());
    assert!(parse_ls_tree("100644 blob ab\tother/x\0", "coral/").is_err());
    assert!(parse_batch(b"ab blob 5\nabc\n", 1).is_err());
    assert_eq!(
        parse_batch(b"ab blob 3\nabc\ncd blob 0\n\n", 2),
        Ok(vec!["abc".to_string(), String::new()])
    );
}

/// The cache file stores the whole material: a file found by a colliding hash, or written under
/// another material, is refused.
#[test]
fn a_content_entry_of_other_material_is_refused() {
    let costs = Some([("app::f".to_string(), 7)].into_iter().collect());
    let text = cost_gate::encode_content("app", "rev1", "v1", "m1", &costs);
    assert_eq!(
        cost_gate::decode_content(&text, "app", "v1", "m1"),
        Ok((costs, "rev1".to_string()))
    );
    assert!(cost_gate::decode_content(&text, "app", "v1", "m2").is_err());
    assert!(cost_gate::decode_content(&text, "app", "v2", "m1").is_err());
    assert_ne!(
        cost_gate::content_file("/c", "v1", "app", "m1"),
        cost_gate::content_file("/c", "v1", "app", "m2")
    );
}

struct Real;
impl Host for Real {
    fn run(&mut self, inv: &Invocation, _capture: bool) -> Result<RunOutput, String> {
        let out = std::process::Command::new(&inv.program)
            .args(&inv.args)
            .output()
            .map_err(|e| e.to_string())?;
        Ok(RunOutput {
            code: out.status.code().unwrap_or(-1),
            stdout: String::from_utf8_lossy(&out.stdout).into_owned(),
            stderr: String::from_utf8_lossy(&out.stderr).into_owned(),
        })
    }
}

/// End to end on a real repository (the workspace in a subdirectory, as Coral's is): the key read
/// from git at a later main commit that edits another crate and adds one equals the first commit's,
/// so its cache entry is reused; a commit editing a dependency's source changes the key, so the
/// entry is not found.
#[test]
fn reuse_across_main_commits_read_from_git() {
    let d = std::env::temp_dir().join(format!("cost-key-{}", std::process::id()));
    std::fs::remove_dir_all(&d).unwrap_or(());
    let ws = d.join("coral");
    let write = |p: &str, s: &str| {
        let p = ws.join(p);
        std::fs::create_dir_all(p.parent().unwrap()).unwrap();
        std::fs::write(p, s).unwrap();
    };
    let git = |args: &[&str]| {
        let ok = std::process::Command::new("git")
            .arg("-C")
            .arg(&d)
            .args([
                "-c",
                "user.name=t",
                "-c",
                "user.email=t@t",
                "-c",
                "commit.gpgsign=false",
            ])
            .args(args)
            .output()
            .unwrap();
        assert!(
            ok.status.success(),
            "git {args:?}: {}",
            String::from_utf8_lossy(&ok.stderr)
        );
        String::from_utf8_lossy(&ok.stdout).trim().to_string()
    };
    write("Cargo.toml", ROOT);
    write(
        "crates/app/Cargo.toml",
        &manifest("app", "[dependencies]\nlib.workspace = true\n"),
    );
    write("crates/lib/Cargo.toml", &manifest("lib", ""));
    write("crates/other/Cargo.toml", &manifest("other", ""));
    for c in ["app", "lib", "other"] {
        write(&format!("crates/{c}/src/lib.rs"), "// v1\n");
    }
    write("crates/app/src/weird name.rs", "// a path with a blank\n");
    git(&["init", "-q"]);
    git(&["add", "-A"]);
    git(&["commit", "-qm", "c1"]);
    let c1 = git(&["rev-parse", "HEAD"]);
    let wsdir = ws.display().to_string();
    let at =
        |rev: &str| material(&read_tree(&mut Real, &wsdir, rev).unwrap(), "app", "v1").unwrap();
    let cache = d.join("cache").display().to_string();
    let m1 = at(&c1);
    let file = cost_gate::content_file(&cache, "v1", "app", &m1);
    std::fs::create_dir_all(std::path::Path::new(&file).parent().unwrap()).unwrap();
    let costs = Some([("app::f".to_string(), 9)].into_iter().collect());
    std::fs::write(
        &file,
        cost_gate::encode_content("app", &c1, "v1", &m1, &costs),
    )
    .unwrap();

    write("crates/other/src/lib.rs", "// v2\n");
    write("crates/new/Cargo.toml", &manifest("new", ""));
    write("crates/new/src/lib.rs", "\n");
    write(
        "Cargo.toml",
        &ROOT.replace(
            "other = { path",
            "new = { path = \"crates/new\" }\nother = { path",
        ),
    );
    git(&["add", "-A"]);
    git(&["commit", "-qm", "c2"]);
    let m2 = at("HEAD");
    assert_eq!(
        cost_gate::content_file(&cache, "v1", "app", &m2),
        file,
        "an unrelated commit moved the key"
    );
    let text = std::fs::read_to_string(&file).unwrap();
    assert_eq!(
        cost_gate::decode_content(&text, "app", "v1", &m2),
        Ok((costs, c1.clone()))
    );

    write("crates/lib/src/lib.rs", "// v2\n");
    git(&["add", "-A"]);
    git(&["commit", "-qm", "c3"]);
    let m3 = at("HEAD");
    assert_ne!(
        cost_gate::content_file(&cache, "v1", "app", &m3),
        file,
        "a dependency's edit kept the key"
    );
    assert!(cost_gate::decode_content(&text, "app", "v1", &m3).is_err());
    // Fail closed: an unknown revision is an error, not an empty tree.
    assert!(read_tree(&mut Real, &wsdir, "no-such-rev").is_err());
    std::fs::remove_dir_all(&d).unwrap_or(());
}
