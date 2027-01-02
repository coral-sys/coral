//! **The plugin's file opens only as the one that was asked for**: its digest, its version, a whole
//! table. The plugins are shared libraries in C that these tests make.
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    reason = "a test: it fails loudly"
)]
mod alone;

use coral_driver_pjrt::client::Plugin;
use coral_driver_pjrt::PjrtError;
use std::path::{Path, PathBuf};

/// A plugin with the functions for errors and the one that initializes it, by the places of the
/// table.
const STUB: &str = r#"
#include <stddef.h>
typedef struct { size_t size; void *ext; size_t vsize; void *vext; int major, minor; void *f[138]; } Api;
typedef struct { size_t size; void *ext; void *error; const char *text; size_t length; } Message;
typedef struct { size_t size; void *ext; void *error; int code; } Code;
static int the_error;
static void destroy(void *args) { (void)args; }
static void message(Message *m) { m->text = "no chip here"; m->length = 12; }
static void *code(Code *c) { c->code = 14; return NULL; }
static void *initialize(void *args) { (void)args; return FAILS ? &the_error : NULL; }
static Api api = { SIZE, NULL, 24, NULL, MAJOR, 120, { destroy, message, code, initialize } };
#ifndef NO_PLUGIN
const Api *GetPjrtApi(void) { return &api; }
#endif
"#;

/// A folder of one test, which goes with it.
struct Folder(PathBuf);
impl Folder {
    fn new(name: &str) -> Folder {
        let folder = std::env::temp_dir().join(format!("pjrt-{name}-{}", std::process::id()));
        std::fs::create_dir_all(&folder).unwrap();
        Folder(folder)
    }

    /// Compiles the stub with `defines`.
    fn library(&self, name: &str, defines: &[&str]) -> PathBuf {
        let source = self.0.join(format!("{name}.c"));
        let library = self.0.join(format!("{name}.so"));
        std::fs::write(&source, STUB).unwrap();
        let mut cc = std::process::Command::new("cc");
        cc.args(["-shared", "-fPIC", "-o"])
            .arg(&library)
            .arg(&source);
        for (define, or) in [("FAILS", "0"), ("SIZE", "1144"), ("MAJOR", "0")] {
            if !defines.iter().any(|d| d.starts_with(define)) {
                cc.arg(format!("-D{define}={or}"));
            }
        }
        let made = cc
            .args(defines.iter().map(|d| format!("-D{d}")))
            .output()
            .expect("the C compiler that links this test");
        assert!(
            made.status.success(),
            "{}",
            String::from_utf8_lossy(&made.stderr)
        );
        library
    }
}
impl Drop for Folder {
    fn drop(&mut self) {
        let _gone = std::fs::remove_dir_all(&self.0);
    }
}

/// Opens the bytes of the file, under their own digest.
fn opened(path: &Path) -> Result<Plugin, PjrtError> {
    let library = std::fs::read(path).unwrap();
    Plugin::open_plugin(&library, &coral_tcb::digest::sha256(&library), "tpu:v5e")
}

fn not_opened(path: &Path) -> PjrtError {
    opened(path).err().expect("a refusal")
}

fn the_plugins_file_opens_only_with_its_digest_its_version_and_a_whole_table() {
    let folder = Folder::new("open");
    let good = std::fs::read(folder.library("good", &[])).unwrap();
    let digest = coral_tcb::digest::sha256(&good);
    let mut other = digest;
    other[31] ^= 1;
    let refused = Plugin::open_plugin(&good, &other, "tpu:v5e")
        .err()
        .expect("a refusal");
    assert_eq!(refused.code, 0);
    assert!(refused.message.contains("not the pin"), "{refused}");
    let plugin = Plugin::open_plugin(&good, &digest, "tpu:v5e").expect("the right digest");
    assert_eq!(plugin.api_version(), (0, 120));

    let major = not_opened(&folder.library("major", &["MAJOR=1"]));
    assert!(major.message.contains("version 1.120"), "{major}");
    let small = not_opened(&folder.library("small", &["SIZE=1136"]));
    assert!(small.message.contains("table has 1136 bytes"), "{small}");
    let none = not_opened(&folder.library("none", &["NO_PLUGIN"]));
    assert!(none.message.contains("GetPjrtApi"), "{none}");
    // The plugin's own error, with its code and its words.
    let fails = not_opened(&folder.library("fails", &["FAILS=1"]));
    let said = PjrtError {
        code: 14,
        message: "no chip here".into(),
    };
    assert_eq!(fails, said);
    let words = Plugin::open_plugin(
        b"no library",
        &coral_tcb::digest::sha256(b"no library"),
        "tpu:v5e",
    );
    let words = words.err().expect("a refusal");
    assert!(words.message.contains("failed to dlopen"), "{words}");
}

/// The file is another plugin by the time of the opening, and the one that was digested is loaded.
fn a_file_that_is_exchanged_after_the_digest_is_not_what_opens() {
    let folder = Folder::new("exchanged");
    let (file, other) = (
        folder.library("good", &[]),
        folder.library("bad", &["MAJOR=1"]),
    );
    let library = std::fs::read(&file).unwrap();
    let digest = coral_tcb::digest::sha256(&library);
    std::fs::copy(&other, &file).unwrap();
    let plugin = Plugin::open_plugin(&library, &digest, "tpu:v5e").expect("the digested one");
    assert_eq!(plugin.api_version(), (0, 120));
    assert!(
        not_opened(&file).message.contains("version 1.120"),
        "the file is another"
    );
}

fn main() {
    alone::run(&[
        (
            "the_plugins_file_opens_only_with_its_digest_its_version_and_a_whole_table",
            the_plugins_file_opens_only_with_its_digest_its_version_and_a_whole_table,
        ),
        (
            "a_file_that_is_exchanged_after_the_digest_is_not_what_opens",
            a_file_that_is_exchanged_after_the_digest_is_not_what_opens,
        ),
    ]);
}
