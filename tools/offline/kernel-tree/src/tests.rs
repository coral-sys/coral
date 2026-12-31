use super::*;

/// A fresh scratch directory for one test.
fn scratch(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!(
        "kernel-tree-{tag}-{}-{:?}",
        std::process::id(),
        std::thread::current().id()
    ));
    std::fs::remove_dir_all(&d).ok();
    std::fs::create_dir_all(&d).expect("scratch dir");
    d
}

fn write(p: &Path, text: &str) {
    std::fs::create_dir_all(p.parent().expect("a parent")).expect("dirs");
    std::fs::write(p, text).expect("write");
}

/// Manifests at every depth are read, sorted by path, each with its entry and text; other files are
/// skipped.
#[test]
fn manifests_are_read_at_every_depth_in_path_order() {
    let t = scratch("depth");
    write(
        &t.join("gfx90a/own/norm/b.manifest"),
        "coral-code-object 1\nentry b\n",
    );
    write(
        &t.join("gfx90a/manifests/a.manifest"),
        "coral-code-object 1\nentry a\n",
    );
    write(
        &t.join("hipblaslt/manifests/lt_x.manifest"),
        "coral-code-object 1\nentry lt_x\nvendor-lib libhipblaslt.so\n",
    );
    write(&t.join("gfx90a/decl/a.json"), "{}");
    let m = manifests(&t).expect("reads");
    let got: Vec<(&str, String)> = m
        .iter()
        .map(|(e, p, _)| {
            (
                e.as_str(),
                p.strip_prefix(&t).expect("under").display().to_string(),
            )
        })
        .collect();
    assert_eq!(
        got,
        [
            ("a", "gfx90a/manifests/a.manifest".to_string()),
            ("b", "gfx90a/own/norm/b.manifest".to_string()),
            ("lt_x", "hipblaslt/manifests/lt_x.manifest".to_string()),
        ]
    );
    assert!(m[2].2.contains("vendor-lib"));
    std::fs::remove_dir_all(&t).ok();
}

/// Negative controls: a manifest with no entry line and a missing tree are refused by name.
#[test]
fn a_manifest_without_an_entry_and_a_missing_tree_are_refused() {
    let t = scratch("noentry");
    write(&t.join("m/x.manifest"), "coral-code-object 1\n");
    assert!(manifests(&t)
        .expect_err("refused")
        .contains("no entry line"));
    assert!(manifests(&t.join("absent")).is_err());
    std::fs::remove_dir_all(&t).ok();
}

/// The hipBLASLt record files read by name; a path, `..` or an absent file is refused.
#[test]
fn hipblaslt_files_read_by_plain_name_only() {
    let t = scratch("hiplt");
    write(&t.join("hipblaslt/products.txt"), "p\n");
    assert_eq!(hipblaslt_file(&t, "products.txt").expect("reads"), "p\n");
    for bad in ["../products.txt", "a/b", "..", ""] {
        assert!(hipblaslt_file(&t, bad).is_err(), "{bad:?}");
    }
    assert!(hipblaslt_file(&t, "library-files").is_err());
    std::fs::remove_dir_all(&t).ok();
}
