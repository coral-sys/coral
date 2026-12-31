//! **The list of a pretend checkpoint's digests, made once for each build folder**
//! ([`pinned_once`]). `coral pin` reads and hashes every weight, and so does the server behind it.
//! The pretend weights are the same in each start of a model, so the first of the two is saved from
//! the second start on.
//!
//! A kept list cannot let a wrong file by: the server hashes the files itself and refuses what the
//! list does not say. What says which list is a checkpoint's is what its files hold (`key_of`).
use coral_server_command::{hex, PINS};
use coral_tcb::digest::sha256;
use std::fs::File;
use std::io::Read;
use std::os::unix::fs::MetadataExt;
use std::path::Path;

/// The bytes at a sparse file's beginning that are read. A made tensor's header stands in the first
/// few hundred, and all behind it is a hole ([`crate::ckpt::MadeTensor::written`]).
const HEAD: u64 = 1 << 16;

/// What `coral pin` would find in the directory `at`, without its reading the holes: of each file
/// its name, its length, and its bytes, of one with holes the first [`HEAD`] alone.
///
/// # Errors
/// A file cannot be read.
fn key_of(at: &Path) -> std::io::Result<[u8; 32]> {
    let mut files = std::fs::read_dir(at)?.collect::<Result<Vec<_>, _>>()?;
    files.sort_by_key(std::fs::DirEntry::file_name);
    let mut all = Vec::new();
    for f in files {
        let (name, meta) = (f.file_name(), f.metadata()?);
        let mut bytes = Vec::new();
        let holes = meta.blocks() * 512 < meta.len();
        File::open(f.path())?
            .take(if holes { HEAD } else { u64::MAX })
            .read_to_end(&mut bytes)?;
        all.extend_from_slice(&sha256(name.as_encoded_bytes()));
        all.extend_from_slice(&meta.len().to_le_bytes());
        all.push(u8::from(holes));
        all.extend_from_slice(&sha256(&bytes));
    }
    Ok(sha256(&all))
}

/// **Puts the list of digests into the checkpoint's directory `at`**: the one that a start of this
/// build folder made for the same files, or the one that `pin` makes there now, which is then kept.
/// Of several starts at once one makes it and the others wait for it. The lists lie beside the test
/// programs, so they go with the build folder.
///
/// # Errors
/// A file cannot be read or written, or what `pin` says.
pub fn pinned_once(at: &Path, pin: impl FnOnce() -> Result<(), String>) -> Result<(), String> {
    let said = |e: std::io::Error| format!("the kept pins of {}: {e}", at.display());
    let kept = std::env::current_exe()
        .map_err(said)?
        .with_file_name("kept-pins-by-piece");
    std::fs::create_dir_all(&kept).map_err(said)?;
    let key = hex(&key_of(at).map_err(said)?);
    let (list, here) = (kept.join(&key), at.join(PINS));
    // Held until this function ends.
    let one = File::create(kept.join(format!("{key}.lock"))).map_err(said)?;
    one.lock().map_err(said)?;
    if list.exists() {
        return std::fs::copy(&list, &here).map(|_| ()).map_err(said);
    }
    pin()?;
    // Whole or not there: a start that is stopped here leaves no half list.
    let new = kept.join(format!("{key}.new"));
    std::fs::copy(&here, &new)
        .and_then(|_| std::fs::rename(&new, &list))
        .map_err(said)
}

#[cfg(test)]
mod tests {
    use super::{key_of, pinned_once};
    use coral_server_command::PINS;
    use std::cell::Cell;
    use std::path::PathBuf;

    /// A checkpoint of one file with a hole behind `head`, `len` bytes long.
    fn made(name: &str, head: &str, len: u64) -> PathBuf {
        let at =
            std::env::temp_dir().join(format!("coral-kept-pins-{}-{name}", std::process::id()));
        std::fs::create_dir_all(&at).unwrap();
        std::fs::write(at.join("000.safetensors"), head).unwrap();
        std::fs::OpenOptions::new()
            .write(true)
            .open(at.join("000.safetensors"))
            .unwrap()
            .set_len(len)
            .unwrap();
        at
    }

    /// The second start of the same files takes the list of the first and pins nothing. Planted:
    /// another header, another length, one byte more in a file without a hole, and another name are
    /// each a checkpoint of their own; and a list that was refused is not kept.
    ///
    /// The key has the time in it: the kept lists outlive a run, and in a container the next run
    /// can have the same process number.
    #[test]
    fn the_same_files_are_pinned_once_and_others_are_not() {
        let own = format!(
            "{} {}",
            std::process::id(),
            std::time::SystemTime::UNIX_EPOCH
                .elapsed()
                .unwrap()
                .as_nanos()
        );
        let (head, len) = (format!("head {own}"), 1 << 20);
        let one = made("one", &head, len);
        assert!(pinned_once(&one, || Err("no".into())).is_err());
        let times = Cell::new(0);
        let pin = |at: &PathBuf| {
            times.set(times.get() + 1);
            std::fs::write(at.join(PINS), format!("list {}", times.get()))
                .map_err(|e| e.to_string())
        };
        pinned_once(&one, || pin(&one)).unwrap();
        let again = made("again", &head, len);
        pinned_once(&again, || pin(&again)).unwrap();
        assert_eq!(
            (
                times.get(),
                std::fs::read_to_string(again.join(PINS)).unwrap()
            ),
            (1, "list 1".to_string())
        );
        std::fs::remove_file(again.join(PINS)).unwrap();
        let key = key_of(&again).unwrap();
        for other in [
            made("header", &format!("head {own}!"), len),
            made("length", &head, len + 1),
        ] {
            assert_ne!(key_of(&other).unwrap(), key);
            std::fs::remove_dir_all(other).unwrap();
        }
        std::fs::write(again.join("config.json"), "{}").unwrap();
        let with = key_of(&again).unwrap();
        std::fs::write(again.join("config.json"), "{ }").unwrap();
        assert!(with != key && key_of(&again).unwrap() != with);
        std::fs::remove_file(again.join("config.json")).unwrap();
        std::fs::rename(again.join("000.safetensors"), again.join("001.safetensors")).unwrap();
        assert_ne!(key_of(&again).unwrap(), key);
        std::fs::remove_dir_all(one).unwrap();
        std::fs::remove_dir_all(again).unwrap();
    }
}
