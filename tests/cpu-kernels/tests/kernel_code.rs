//! A kernel's digest follows its source. A digest that is not the one of the sources, a kernel that
//! uses a file it does not declare, and a kernel file without an entry are errors.
#![allow(
    clippy::expect_used,
    reason = "integration test target: helpers fail the test loudly"
)]
use coral_cpu_kernels::aux_inputs::encoder;
use coral_cpu_kernels::code::Code;
use coral_cpu_kernels::{
    apart_catalog, blocks_catalog, codes, sliding_window_catalog, table, with_first_rows,
};
use std::io::Write;
use std::path::PathBuf;
use std::process::{Command, Stdio};

/// SHA-256 by the system's tool, so the check shares no code with the catalog.
fn sha256(bytes: &[u8]) -> String {
    let mut tool = Command::new("sha256sum")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .expect("sha256sum runs");
    tool.stdin
        .take()
        .expect("its input")
        .write_all(bytes)
        .expect("written");
    let out = tool.wait_with_output().expect("its output").stdout;
    String::from_utf8(out).expect("text")[..64].to_string()
}

fn dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("src")
}

fn read(module: &str) -> String {
    std::fs::read_to_string(dir().join(format!("{module}.rs"))).expect("a source file")
}

/// The digest written down for `code` is not the one of `source`, the kernel's own file, after its
/// helpers.
fn stale(code: &Code, source: &str) -> Option<String> {
    let image: String = code
        .helpers
        .iter()
        .map(|h| read(h))
        .chain([source.to_string()])
        .collect();
    let now = sha256(image.as_bytes());
    (now != code.sha256).then_some(now)
}

/// The crate that has the operators' values, whose source is a helper too.
const VALUES: &str = "../../../tools/operator-values/src/lib";

/// The modules of this crate that `source` names, and [`VALUES`] where it names that crate, apart
/// from the device's types: the first name after each `super::` and `crate::`.
fn used(source: &str) -> Vec<String> {
    let name = |s: &str| {
        s.chars()
            .take_while(|c| c.is_alphanumeric() || *c == '_')
            .collect::<String>()
    };
    let mut all: Vec<String> = ["super::", "crate::"]
        .iter()
        .flat_map(|p| source.split(p).skip(1).map(name))
        .filter(|m| m != "device")
        .collect();
    if source.contains("coral_operator_values") {
        all.push(VALUES.to_string());
    }
    all.sort();
    all.dedup();
    all
}

/// `source` names a module that is not among `helpers`.
fn undeclared(helpers: &[&str], source: &str) -> Vec<String> {
    used(source)
        .into_iter()
        .filter(|m| !helpers.contains(&m.as_str()))
        .collect()
}

#[test]
fn every_digest_is_of_its_sources() {
    let wrong: Vec<_> = codes()
        .filter_map(|c| stale(c, &read(c.name)).map(|now| (c.name, now)))
        .collect();
    assert!(
        wrong.is_empty(),
        "write these digests in src/code.rs: {wrong:#?}"
    );
    for c in codes() {
        assert_eq!(
            sha256(&c.image()),
            c.sha256,
            "{}: the image is not the sources",
            c.name
        );
    }
}

#[test]
fn an_edited_kernel_with_its_old_digest_is_caught() {
    for c in codes() {
        assert!(
            stale(c, &read(c.name).replacen("Grid: ", "Grid:  ", 1)).is_some(),
            "{}",
            c.name
        );
    }
}

#[test]
fn a_kernel_uses_only_the_helpers_it_declares() {
    for c in codes() {
        for m in c.helpers.iter().chain([&c.name]) {
            assert_eq!(undeclared(c.helpers, &read(m)), Vec::<String>::new(), "{m}");
        }
    }
    assert_eq!(undeclared(&["words"], "use super::more::x;"), ["more"]);
    assert_eq!(undeclared(&["words"], "use crate::more::x;"), ["more"]);
    assert_eq!(
        undeclared(&["words"], "use crate::arena::Arena;"),
        ["arena"]
    );
    assert_eq!(
        undeclared(&["words"], "use coral_operator_values::value;"),
        [VALUES]
    );
    assert_eq!(
        undeclared(&["words"], "use super::words::x;\nuse crate::device::Mem;"),
        Vec::<String>::new()
    );
}

#[test]
fn the_catalog_and_the_device_have_the_same_kernels() {
    let (c, t) = (blocks_catalog(), table().expect("distinct digests"));
    let of_pictures = |c: &&Code| c.name.starts_with("aux_inputs/");
    let own = codes().filter(|c| !of_pictures(c)).count();
    // The kernels of two stores cover what others cover, so they are in a catalog of their own.
    let (apart, slid) = (apart_catalog(), sliding_window_catalog());
    // The attention with a sliding window is there too, by the code of the attention over pages.
    let more = apart
        .entries
        .iter()
        .filter(|e| c.by_id(&e.id).is_none() && slid.by_id(&e.id).is_none())
        .count();
    assert_eq!(more, 3);
    // The attention from a request's first row on takes the place of the attention over pages, in
    // the catalog of a proposing network alone.
    let from = with_first_rows(blocks_catalog());
    let new: Vec<_> = from
        .entries
        .iter()
        .filter(|e| c.by_id(&e.id).is_none())
        .map(|e| e.id.as_str())
        .collect();
    assert_eq!(new, ["coral.cpu/paged-attention-from-f32"]);
    // One code is of a launch that stands in front of another kernel, and has no entry; nor have
    // the two by which cards compare their lists.
    assert_eq!(c.entries.len() + more + new.len() + 3, own);
    assert_eq!(c.images.len(), c.entries.len() + 1);
    assert!(c
        .images
        .iter()
        .chain(&apart.images)
        .chain(&from.images)
        .all(|i| t.get(&i.digest).is_some()));
    // Those of a model with pictures have catalogs of their own. Several entries may have one code.
    let pictures = encoder().expect("a catalog");
    for code in codes().filter(of_pictures) {
        assert!(
            pictures.images.iter().any(|i| i.digest == code.digest()),
            "{} has no image",
            code.name
        );
        assert!(
            t.get(&code.digest()).is_some(),
            "{} is not on the device",
            code.name
        );
    }
}
