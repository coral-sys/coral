//! **A folder of compiled programs** ([`ServersFolder`]), so that not every start of a program that
//! uses this crate compiles. Trusted: what it reads is said to be what the library gave
//! (`PluginCalls::kept`).
//!
//! An entry is two files: the program's bytes, and their SHA-256. Its name is made of what the
//! program was made from and of the SHA-256 of the running program's own file, so another
//! build finds none of these and a fault of an old build ends with it. That nobody else has
//! written to the folder is believed (`pjrt-kept-program`). What stands behind it: the folder is
//! refused if another user owns it or may write to it.
//!
//! The digest beside an entry finds one that is damaged or cut short. It says nothing of another
//! compile: the library gives other bytes for the same text from time to time.
use crate::library::PluginCalls;
use coral_tcb::digest::sha256;
#[cfg(verus_keep_ghost)]
use coral_tpu_words::ChipKind;
use coral_tpu_words::Made;
use std::fs;
use std::io;
use std::marker::PhantomData;
use std::os::unix::fs::{DirBuilderExt, MetadataExt};
use std::path::{Path, PathBuf};
use vstd::prelude::*;

verus! {

/// What a program was made from, as running code has it: [`Made`] as data.
pub struct MadeFrom {
    /// The SHA-256 of the text.
    pub text: [u8; 32],
    /// The SHA-256 of the bytes of the compile options.
    pub options: [u8; 32],
    /// The SHA-256 of the library.
    pub library: [u8; 32],
    /// The kind of each chip, in the client's order.
    pub chips: Vec<String>,
}

impl View for MadeFrom {
    type V = Made;

    open spec fn view(&self) -> Made {
        Made {
            text: self.text@,
            options: self.options@,
            library: self.library@,
            chips: self.chips@.map_values(|w: String| ChipKind { name: w@ }),
        }
    }
}

/// What lies in the folder for a program.
pub enum KeptEntry {
    /// Nothing of this build.
    None,
    /// Something that is not what was written, and why. It is not used.
    Spoiled(String),
    /// The library's bytes of such a program.
    There(Vec<u8>),
}

/// The folder, looked at and found to be this user's own. Its entries are programs of the library
/// `L`.
#[verifier::external_body]
#[verifier::reject_recursive_types(L)]
pub struct ServersFolder<L> {
    path: PathBuf,
    /// The SHA-256 of the file that this process runs.
    build: [u8; 32],
    of: PhantomData<fn () -> L>,
}

impl<L: PluginCalls> ServersFolder<L> {
    /// The name of a program's entry.
    #[verifier::external_body]
    fn name(&self, m: &MadeFrom) -> String {
        let mut all = Vec::new();
        for part in [&m.text, &m.options, &m.library, &self.build] {
            all.extend_from_slice(part);
        }
        for chip in &m.chips {
            all.extend_from_slice(&chip.len().to_le_bytes());
            all.extend_from_slice(chip.as_bytes());
        }
        hex(&sha256(&all))
    }

    /// What this build wrote for a program made from `m`. It promises nothing: that
    /// these are the library's bytes is a word of the library that they are for
    /// (`PluginCalls::kept`).
    #[verifier::external_body]
    pub fn read(&self, m: &MadeFrom) -> KeptEntry {
        let name = self.path.join(self.name(m));
        let bytes = match fs::read(name.with_extension("program")) {
            Ok(bytes) => bytes,
            Err(e) if e.kind() == io::ErrorKind::NotFound => return KeptEntry::None,
            Err(e) => return KeptEntry::Spoiled(format!("it cannot be read: {e}")),
        };
        match fs::read(name.with_extension("sha256")) {
            Ok(digest) if digest == hex(&sha256(&bytes)).as_bytes() => KeptEntry::There(bytes),
            Ok(_) => KeptEntry::Spoiled(
                "its bytes have another digest than the one beside it".into(),
            ),
            Err(e) => KeptEntry::Spoiled(format!("its digest cannot be read: {e}")),
        }
    }

    /// Writes what the library gave of a program made from `m`. The bytes come first and the digest
    /// behind them, each under another name until it is whole, so half an entry is never taken for
    /// one.
    #[verifier::external_body]
    pub fn write(&self, m: &MadeFrom, bytes: &[u8]) -> Result<(), String>
        requires
            L::gave(m@, bytes@),
    {
        let name = self.path.join(self.name(m));
        // A digest of an entry before it would speak of other bytes for a moment.
        match fs::remove_file(name.with_extension("sha256")) {
            Ok(()) => {},
            Err(e) if e.kind() == io::ErrorKind::NotFound => {},
            Err(e) => return Err(format!("writing it: {e}")),
        }
        let lay = |ending: &str, what: &[u8]|
            {
                let unfinished = name.with_extension(format!("{ending}-unfinished"));
                let file = fs::File::create(&unfinished)?;
                io::Write::write_all(&mut &file, what)?;
                file.sync_all()?;
                fs::rename(&unfinished, name.with_extension(ending))
            };
        lay("program", bytes).and_then(|()| lay("sha256", hex(&sha256(bytes)).as_bytes())).map_err(
            |e| format!("writing it: {e}"),
        )
    }
}

} // verus!
impl<L> ServersFolder<L> {
    /// Opens the folder at `path`, and makes it if it is not there, for this user alone.
    /// **Refused**: one that another user owns, or that anybody else may write to.
    pub fn open(path: &Path) -> Result<ServersFolder<L>, String> {
        let said = |what: &str, e: io::Error| format!("{what} {}: {e}", path.display());
        if let Err(e) = fs::DirBuilder::new()
            .recursive(true)
            .mode(0o700)
            .create(path)
        {
            return Err(said("making the folder of programs", e));
        }
        // The folder itself, and no other that a link names.

        let of = fs::symlink_metadata(path).map_err(|e| said("the folder of programs", e))?;
        let refused = |why: &str| Err(format!("the folder of programs {} {why}", path.display()));
        if !of.is_dir() {
            return refused("is no folder, or a link to one");
        }
        // The file that runs, by the process's own name for it: a path could name a newer one.

        let own =
            fs::read("/proc/self/exe").map_err(|e| said("the running program's file, for", e))?;
        // The process's own folder in /proc belongs to the user that it runs as.
        let user = fs::metadata("/proc/self")
            .map_err(|e| said("the running program's user, for", e))?
            .uid();
        if of.uid() != user {
            return refused("belongs to another user");
        }
        if of.mode() & 0o022 != 0 {
            return refused("may be written to by other users");
        }
        Ok(ServersFolder {
            path: path.to_owned(),
            build: sha256(&own),
            of: PhantomData,
        })
    }

    /// An empty folder for the plan that the compiler writes as it compiles the text of this
    /// digest: each text has one of its own, so two compiles at once never read each other's.
    pub fn for_plan(&self, text: &[u8; 32]) -> Result<PathBuf, String> {
        let path = self.path.join("plan").join(hex(text));
        let said = |e: io::Error| format!("the folder for the compiler's plan: {e}");
        match fs::remove_dir_all(&path) {
            Ok(()) => {}
            Err(e) if e.kind() == io::ErrorKind::NotFound => {}
            Err(e) => return Err(said(e)),
        }
        fs::DirBuilder::new()
            .recursive(true)
            .mode(0o700)
            .create(&path)
            .map_err(said)?;
        Ok(path)
    }
}
/// A digest as it is written.
fn hex(digest: &[u8; 32]) -> String {
    digest.iter().map(|b| format!("{b:02x}")).collect()
}

#[cfg(test)]
mod tests;
