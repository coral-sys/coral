//! The pins file of a checkpoint directory: which files are served, each with its digest. It does
//! not say that they are the published model: the operator or the target's reviewer has to check
//! that.
use crate::read_files::read_files;
use std::path::{Path, PathBuf};

/// The name of the pins file in a checkpoint directory. Its first line is `FORM`; then it has one
/// line `<digest in hex>  <file name>` per file, sorted by name. The digest is the SHA-256 of the
/// SHA-256s of the file's pieces, so that several threads sum one file. The README says how to
/// check it by hand.
pub const PINS: &str = "coral.pins";

/// The first line of the pins file, which says what its digests are. A file without it was written
/// by a `coral pin` that summed each file whole, and is refused.
const FORM: &str = "# each digest: the SHA-256 of the SHA-256s of the file's pieces of 16 MiB";

/// The name of the pins file while it is being written. It is hidden, so that one left behind by an
/// interrupted `coral pin` is never pinned.
const NEW_PINS: &str = ".coral.pins.new";

/// A file that a target writes into the checkpoint directory before it is pinned.
pub struct TableFile {
    /// Its file name.
    pub name: String,
    /// Its bytes.
    pub bytes: Vec<u8>,
}

/// A digest function from checked code: the target gives its root's (`ServeTarget::sha256`,
/// `ServeTarget::file_digest`).
pub type HashOf = fn(&[u8]) -> [u8; 32];

/// What is done with a file once it was read whole.
pub type FileRead = fn(&std::fs::File);

/// A checkpoint directory and its pins. Only the files that the pins file lists are served.
/// [`Pinned::read_listed`] checks a file as it reads it; whoever takes paths from
/// [`Pinned::listed`] checks them itself.
pub struct Pinned {
    /// The directory.
    pub dir: PathBuf,
    /// Each listed file's name and pinned digest, sorted by name.
    pub pins: Vec<(String, [u8; 32])>,
    /// The SHA-256 of the pins file itself, which names the checkpoint served.
    pub digest: [u8; 32],
    file_digest: HashOf,
    /// What the target must call with each of its largest files once it was read whole.
    /// [`Pinned::read`] sets it to do nothing.
    pub drop_page_cache: FileRead,
}

impl Pinned {
    /// Reads `dir`'s pins file, whose own digest `sha256` makes; `file_digest` makes those of the
    /// files. Refused: a missing pins file, one of the older form, a line that is not
    /// `<64 hex digits> <plain file name>`, and names that are out of order or repeated.
    pub fn read(dir: &Path, sha256: HashOf, file_digest: HashOf) -> Result<Pinned, String> {
        let bytes = std::fs::read(dir.join(PINS))
            .map_err(|e| format!("{}: {e} (run `coral pin`)", dir.join(PINS).display()))?;
        let digest = sha256(&bytes);
        let text = String::from_utf8(bytes).map_err(|_| format!("{PINS}: not UTF-8"))?;
        let mut pins: Vec<(String, [u8; 32])> = Vec::new();
        let mut lines = text.lines().enumerate();
        if lines.next().is_none_or(|(_, first)| first != FORM) {
            return Err(format!(
                "{PINS}: its first line does not say that its digests are by pieces, so an older `coral pin` made it: run `coral pin` again"
            ));
        }
        for (n, line) in lines {
            let bad = || format!("{PINS} line {}: not `<digest>  <file name>`", n + 1);
            let (hex, name) = line.split_once("  ").ok_or_else(bad)?;
            let digest = unhex(hex).ok_or_else(bad)?;
            if !plain(name) || pins.last().is_some_and(|(last, _)| last.as_str() >= name) {
                return Err(format!(
                    "{PINS} line {}: `{name}` is not a plain file name in order",
                    n + 1
                ));
            }
            pins.push((name.to_string(), digest));
        }
        Ok(Pinned {
            dir: dir.to_path_buf(),
            pins,
            digest,
            file_digest,
            drop_page_cache: |_| (),
        })
    }

    /// The pinned digest of file `name`, if the pins list it.
    pub fn pin(&self, name: &str) -> Option<[u8; 32]> {
        self.pins.iter().find(|(n, _)| n == name).map(|(_, d)| *d)
    }

    /// The bytes of the listed file `name`, checked against its pin; `None` if the pins do not list
    /// it. Refused: a file that cannot be read or whose digest differs.
    pub fn read_listed(&self, name: &str) -> Result<Option<Vec<u8>>, String> {
        let Some(pin) = self.pin(name) else {
            return Ok(None);
        };
        let bytes = std::fs::read(self.dir.join(name)).map_err(|e| format!("{name}: {e}"))?;
        let found = (self.file_digest)(&bytes);
        if found != pin {
            return Err(format!(
                "{name}: its digest {} is not the pinned {}",
                hex(&found),
                hex(&pin)
            ));
        }
        Ok(Some(bytes))
    }

    /// The listed files whose names end with `suffix`, with their paths and pins, in name order.
    /// They are not read here: the caller checks each against its pin.
    pub fn listed(&self, suffix: &str) -> Vec<(PathBuf, [u8; 32])> {
        self.pins
            .iter()
            .filter(|(n, _)| n.ends_with(suffix))
            .map(|(n, d)| (self.dir.join(n), *d))
            .collect()
    }
}

/// Writes `tables` into `dir`, then a pins file of every regular file there except itself and
/// hidden ones, each by its `file_digest`, and returns its lines. A table file that already exists
/// is left as it is: it is made once, and its digest is pinned. The files are read and hashed
/// several at a time ([`read_files`]), so that many are whole in memory together. An existing pins
/// file is replaced only once the new one is whole: if a file cannot be read, or the command is
/// stopped, the old one stays.
pub fn pin(tables: Vec<TableFile>, dir: &Path, file_digest: HashOf) -> Result<String, String> {
    for TableFile { name, bytes } in tables {
        let path = dir.join(&name);
        if !path.exists() {
            std::fs::write(&path, bytes).map_err(|e| format!("{name}: {e}"))?;
        }
    }
    let listed = std::fs::read_dir(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    let mut entries = listed
        .collect::<Result<Vec<_>, _>>()
        .map_err(|e| e.to_string())?;
    entries.sort_by_key(std::fs::DirEntry::file_name);
    let mut names = Vec::new();
    for e in entries {
        let name = e.file_name().to_string_lossy().into_owned();
        // A symlink to a file counts as the file: a checkpoint directory may hold links to a
        // snapshot's blobs.
        if std::fs::metadata(e.path())
            .map_err(|e| format!("{name}: {e}"))?
            .is_file()
            && name != PINS
            && plain(&name)
        {
            names.push(name);
        }
    }
    let digests = read_files(&names, |name| {
        let bytes = std::fs::read(dir.join(name)).map_err(|e| format!("{name}: {e}"))?;
        Ok::<_, String>(file_digest(&bytes))
    })?;
    let text = pins_text(names.into_iter().zip(digests));
    let new = dir.join(NEW_PINS);
    std::fs::write(&new, &text).map_err(|e| format!("{NEW_PINS}: {e}"))?;
    std::fs::rename(&new, dir.join(PINS)).map_err(|e| format!("{PINS}: {e}"))?;
    Ok(text)
}

/// The text of a pins file that lists `files`, each name with its digest, in the order given.
pub fn pins_text<N: std::fmt::Display>(files: impl IntoIterator<Item = (N, [u8; 32])>) -> String {
    let lines = files
        .into_iter()
        .map(|(name, d)| format!("{}  {name}\n", hex(&d)));
    std::iter::once(format!("{FORM}\n")).chain(lines).collect()
}

/// Whether `name` is a file name in the directory itself, and not hidden.
fn plain(name: &str) -> bool {
    !name.is_empty() && !name.starts_with('.') && !name.contains(['/', '\\', '\n'])
}

/// Lower-case hex.
pub fn hex(d: &[u8]) -> String {
    d.iter().map(|b| format!("{b:02x}")).collect()
}

fn unhex(s: &str) -> Option<[u8; 32]> {
    let mut d = [0u8; 32];
    if s.len() != 64
        || !s
            .bytes()
            .all(|c| c.is_ascii_digit() || (b'a'..=b'f').contains(&c))
    {
        return None;
    }
    for (i, b) in d.iter_mut().enumerate() {
        *b = u8::from_str_radix(s.get(2 * i..2 * i + 2)?, 16).ok()?;
    }
    Some(d)
}

#[cfg(test)]
mod tests {
    use super::{hex, pin, Pinned, FORM, NEW_PINS, PINS};
    use std::path::PathBuf;
    use std::sync::{Condvar, Mutex};
    use std::time::Duration;

    /// The files of a test's directory, in the order of the pins. Each file's content is its name.
    const FILES: [&str; 4] = ["a.bin", "b.bin", "c.bin", "d.bin"];

    /// A directory of the test's own with `FILES`.
    fn dir(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("coral-pins-{name}-{}", std::process::id()));
        std::fs::create_dir_all(&d).expect("made");
        for f in FILES {
            std::fs::write(d.join(f), f).expect("written");
        }
        d
    }

    /// A digest that starts with the file's bytes.
    fn toy(bytes: &[u8]) -> [u8; 32] {
        let mut d = [0; 32];
        d[..bytes.len()].copy_from_slice(bytes);
        d
    }

    /// How many files [`together`] has begun. Only one test may use it.
    static BEGUN: (Mutex<usize>, Condvar) = (Mutex::new(0), Condvar::new());

    /// `toy`, but it returns only once all of `FILES` are begun, and for the first of them well
    /// after the others.
    fn together(bytes: &[u8]) -> [u8; 32] {
        let (begun, another) = &BEGUN;
        let mut n = begun.lock().expect("no hash panicked");
        *n += 1;
        another.notify_all();
        let few = |n: &mut usize| *n < FILES.len();
        let (n, waited) = another
            .wait_timeout_while(n, Duration::from_secs(10), few)
            .expect("no hash panicked");
        drop(n);
        assert!(
            !waited.timed_out(),
            "the files are hashed one after the other"
        );
        if bytes == FILES[0].as_bytes() {
            std::thread::sleep(Duration::from_millis(100));
        }
        toy(bytes)
    }

    /// Files are hashed side by side. Each line has its own file's digest, and the lines are in the
    /// order of the names, though the first file is the slowest.
    #[test]
    fn the_files_are_hashed_side_by_side_and_listed_in_order() {
        let d = dir("order");
        let each = FILES
            .iter()
            .map(|f| format!("{}  {f}\n", hex(&toy(f.as_bytes()))));
        let lines = format!("{FORM}\n{}", each.collect::<String>());
        assert_eq!(pin(vec![], &d, together), Ok(lines.clone()));
        assert_eq!(
            std::fs::read_to_string(d.join(PINS)).expect("the pins"),
            lines
        );
        std::fs::remove_dir_all(&d).expect("removed");
    }

    /// A file in the middle that cannot be read, or that is a link to nothing, is refused by its
    /// name, and the old pins file stays as it was. It also stays when the new one cannot be
    /// written.
    #[test]
    fn a_bad_file_in_the_middle_is_still_named_and_the_old_pins_stay() {
        let d = dir("bad");
        std::fs::write(d.join(PINS), "as it was").expect("written");
        // Linux calls a process's memory a regular file, and refuses a read at address 0, to root
        // too.
        for bad in ["/proc/self/mem", "/nowhere/at-all"] {
            std::fs::remove_file(d.join("b.bin")).expect("removed");
            std::os::unix::fs::symlink(bad, d.join("b.bin")).expect("linked");
            let why = pin(vec![], &d, toy).expect_err(bad);
            assert!(why.starts_with("b.bin: "), "{why}");
            assert_eq!(
                std::fs::read_to_string(d.join(PINS)).expect("the pins"),
                "as it was"
            );
        }
        std::fs::remove_file(d.join("b.bin")).expect("removed");
        std::fs::create_dir(d.join(NEW_PINS)).expect("made");
        assert!(pin(vec![], &d, toy)
            .expect_err("a folder in its place")
            .starts_with(NEW_PINS));
        assert_eq!(
            std::fs::read_to_string(d.join(PINS)).expect("the pins"),
            "as it was"
        );
        std::fs::remove_dir_all(&d).expect("removed");
    }

    /// Pins of the older form, each file summed whole, are refused by a word that says what to do,
    /// before any file is read.
    #[test]
    fn pins_of_the_older_form_are_refused_by_name() {
        let d = dir("older");
        let new = pin(vec![], &d, toy).expect("pinned");
        assert_eq!(
            Pinned::read(&d, toy32, toy).map(|p| p.pins.len()),
            Ok(FILES.len())
        );
        let (_, old) = new.split_once('\n').expect("a first line");
        for old in [old, ""] {
            std::fs::write(d.join(PINS), old).expect("written");
            let why = Pinned::read(&d, toy32, toy).err().unwrap_or_default();
            assert!(why.contains("run `coral pin` again"), "{why}");
        }
        std::fs::remove_dir_all(&d).expect("removed");
    }

    /// A digest of a text of any length.
    fn toy32(bytes: &[u8]) -> [u8; 32] {
        [bytes.len() as u8; 32]
    }
}
