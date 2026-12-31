//! The verified parser on the committed manifests of the model kernel images
//! (`std/kernels/h100/images/manifests/`): each one reads as an image, with its entry, code digest
//! and typed target, and its `kernel` lines in order with their block width and shared bytes as the
//! text states them. The test reads every manifest in the folder, so a new image needs no edit
//! here. `lt_lines.rs` reads the library calls' manifests.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "test helpers fail the test loudly"
)]

use std::path::{Path, PathBuf};

use coral_kernel_manifest::{parse_manifest, CodeForm, ManifestSpan};

fn text(bytes: &[u8], s: ManifestSpan) -> &str {
    std::str::from_utf8(&bytes[s.start..s.end]).expect("manifest bytes are UTF-8")
}

/// The value of the first line whose key is `key`, without the white space around it, as the
/// verified parser records it.
fn rest_of_line<'t>(src: &'t str, key: &str) -> Option<&'t str> {
    src.lines().find_map(|l| {
        let t = l.trim_start();
        let (k, rest) = t.split_once(char::is_whitespace)?;
        (k == key).then(|| rest.trim())
    })
}

/// The model kernel images' manifests, `std/kernels/h100/images/manifests/*.manifest`.
fn image_manifests() -> Vec<PathBuf> {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../kernels/h100/images/manifests");
    let mut out: Vec<PathBuf> = std::fs::read_dir(&dir)
        .unwrap_or_else(|e| panic!("{}: {e}", dir.display()))
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| p.extension().is_some_and(|x| x == "manifest"))
        .collect();
    out.sort();
    out
}

#[test]
fn verified_parser_reads_every_model_image_manifest() {
    let paths = image_manifests();
    assert!(!paths.is_empty(), "a model image manifest in the folder");
    for path in &paths {
        let at = path.display();
        let src = std::fs::read_to_string(path).expect("read manifest");
        let bytes = src.as_bytes();
        let m = parse_manifest(bytes)
            .unwrap_or_else(|e| panic!("{at}: verified parser refused: {e:?}"));
        assert_eq!(m.code, CodeForm::Image, "{at}: an image");
        assert_eq!(
            Some(text(bytes, m.entry)),
            rest_of_line(&src, "entry"),
            "{at}: entry"
        );
        assert_eq!(
            Some(text(bytes, m.code_sha256)),
            rest_of_line(&src, "code-sha256"),
            "{at}: code-sha256"
        );
        assert!(m.target.is_some(), "{at}: a typed target");
        let want: Vec<(&str, u32, u32)> = src
            .lines()
            .map(|l| l.split_whitespace().collect::<Vec<_>>())
            .filter(|f| f.first() == Some(&"kernel"))
            .map(|f| {
                (
                    f[1],
                    f[2].parse().expect("block"),
                    f[3].parse().expect("shared"),
                )
            })
            .collect();
        assert!(!want.is_empty(), "{at}: kernel lines");
        let got: Vec<(&str, u32, u32)> = m
            .kernels
            .iter()
            .map(|k| {
                assert_eq!(
                    (k.block.y, k.block.z),
                    (1, 1),
                    "{at}: one-dimensional blocks"
                );
                (text(bytes, k.symbol), k.block.x, k.shared)
            })
            .collect();
        assert_eq!(got, want, "{at}: kernel lines");
    }
}
