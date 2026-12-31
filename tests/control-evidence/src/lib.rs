//! **Executed evidence for refusal controls.** A negative control proves a refusal site live only
//! by running: its baseline is accepted, one planted change is refused, and the refusal is exactly
//! the variant the site returns. [`control`] checks all three and, when `CORAL_CONTROL_EVIDENCE`
//! names a directory, appends one evidence row for it:
//!
//! `<site> <type-qualified variant> <test>`, tab-separated. The variant is `std::any::type_name` of
//! the error type and the variant's name, so two enums of one name in two modules stay apart. The
//! site is the check function the control means to reach, written as a path (`crate::module::fn`),
//! so the rows can be read against a list of refusal sites. No dependencies, so the trusted crates'
//! own tests may name it ([dev-dependencies] only, strata.toml `deny_reach`).
//!
//! What records nothing, so its site stays a gap: an ignored test, a test compiled out by a
//! feature, a module left out of the harness, a body that returns before [`control`], a baseline
//! that is refused (an earlier check fires first), and a planted change refused with another
//! variant. Each of those panics or never runs.
#![forbid(unsafe_code)]
#![allow(
    clippy::panic,
    reason = "a test helper: a control that does not hold fails its test by panicking"
)]
use std::fmt::Debug;
use std::io::Write;

/// The environment variable naming the evidence directory (unset: [`control`] checks and records
/// nothing).
pub const EVIDENCE_ENV: &str = "CORAL_CONTROL_EVIDENCE";

/// The variant name of a refusal: its `Debug` rendering up to the first character that is not part
/// of an identifier (`Late { at: 3 }` -> `Late`).
pub fn variant_name<E: Debug>(e: &E) -> String {
    format!("{e:?}")
        .chars()
        .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
        .collect()
}

/// The type-qualified variant of a refusal: `type_name::<E>()` then `::` and [`variant_name`].
pub fn variant_key<E: Debug>(e: &E) -> String {
    format!("{}::{}", std::any::type_name::<E>(), variant_name(e))
}

/// One evidence row (no trailing newline): site, type-qualified variant, test.
pub fn evidence_row<E: Debug>(site: &str, e: &E, test: &str) -> String {
    format!("{site}\t{}\t{test}", variant_key(e))
}

/// **A negative control of refusal site `site`.** `baseline` must be accepted; `planted` (the
/// baseline with one change) must be refused with variant `want` (its name, as in the enum:
/// `"Gap"`). Panics naming what went wrong otherwise. Returns the refusal, for assertions on its
/// fields. Records one evidence row when [`EVIDENCE_ENV`] is set.
#[track_caller]
pub fn control<T: Debug, E: Debug>(
    site: &str,
    want: &str,
    baseline: impl FnOnce() -> Result<T, E>,
    planted: impl FnOnce() -> Result<T, E>,
) -> E {
    if let Err(e) = baseline() {
        panic!("control of {site}: the baseline is refused ({e:?}), so the planted change never reaches the site");
    }
    let e = match planted() {
        Ok(v) => panic!("control of {site}: the planted change is accepted ({v:?}); want {want}"),
        Err(e) => e,
    };
    assert_eq!(
        variant_name(&e),
        want,
        "control of {site}: refused with {e:?}, want variant {want}"
    );
    if let Some(dir) = std::env::var_os(EVIDENCE_ENV) {
        record(
            std::path::Path::new(&dir),
            &evidence_row(site, &e, &test_name()),
        );
    }
    e
}

/// The running test's name: libtest names each test's thread after it (`unknown` outside a test
/// thread).
fn test_name() -> String {
    std::thread::current()
        .name()
        .unwrap_or("unknown")
        .to_string()
}

/// Appends `row` to `<dir>/<pid>.tsv` (one write of one line, so rows of tests running side by side
/// never interleave).
fn record(dir: &std::path::Path, row: &str) {
    std::fs::create_dir_all(dir).unwrap_or_else(|e| panic!("{}: {e}", dir.display()));
    let path = dir.join(format!("{}.tsv", std::process::id()));
    let mut f = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&path)
        .unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    f.write_all(format!("{row}\n").as_bytes())
        .unwrap_or_else(|e| panic!("{}: {e}", path.display()));
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A refusal enum of this test module.
    #[derive(Debug, PartialEq)]
    enum TestErr {
        /// A unit variant.
        Early,
        /// A struct variant.
        Late { at: u32 },
    }

    fn check(x: u32) -> Result<u32, TestErr> {
        match x {
            0 => Err(TestErr::Early),
            7 => Err(TestErr::Late { at: 7 }),
            _ => Ok(x),
        }
    }

    #[test]
    fn a_control_returns_the_refusal_and_keys_it_by_type() {
        let e = control("site::check", "Late", || check(1), || check(7));
        assert_eq!(e, TestErr::Late { at: 7 });
        assert_eq!(
            variant_key(&e),
            format!("{}::Late", std::any::type_name::<TestErr>())
        );
        assert!(
            variant_key(&e).contains("coral_control_evidence::tests::TestErr::Late"),
            "{}",
            variant_key(&e)
        );
    }

    #[test]
    #[should_panic(expected = "the baseline is refused")]
    fn negative_control_a_preceding_refusal_records_nothing() {
        // The baseline already fails an earlier check, so the planted change proves nothing about
        // the site.
        control("site::check", "Late", || check(0), || check(7));
    }

    #[test]
    #[should_panic(expected = "want variant Late")]
    fn negative_control_another_variant_records_nothing() {
        control("site::check", "Late", || check(1), || check(0));
    }

    #[test]
    #[should_panic(expected = "is accepted")]
    fn negative_control_an_accepted_plant_records_nothing() {
        control("site::check", "Late", || check(1), || check(2));
    }

    #[test]
    fn evidence_rows_land_in_the_directory_one_line_each() {
        let dir = std::env::temp_dir().join(format!("control-evidence-{}", std::process::id()));
        let row = evidence_row("site::check", &TestErr::Early, "t");
        record(&dir, &row);
        record(&dir, &row);
        let text = std::fs::read_to_string(dir.join(format!("{}.tsv", std::process::id())))
            .expect("evidence");
        std::fs::remove_dir_all(&dir).expect("cleanup");
        assert_eq!(text.lines().count(), 2);
        assert!(text.lines().all(|l| l.split('\t').count() == 3), "{text}");
    }
}
