//! **What the opening of a vendor's pinned libraries asks of the process, the same for both
//! vendors**: that nobody but the opening set a variable that changes how the libraries work
//! ([`OpeningEnv`]), that the system's loader would find none of the libraries they look for by a
//! bare name ([`refuse_found`]), and that nothing from outside the pinned files was loaded since
//! ([`outside`]). Each vendor crate has its own lists of these names.
use std::ffi::OsStr;
use std::os::unix::ffi::OsStrExt;
use std::sync::{Mutex, MutexGuard};

use crate::checks::env::{prefix, AllowRow, EnvFault, EnvVar, HeldEnv};
use crate::coll_env::text;
use crate::checks::loaded::{first_outside, FileId, LoadedObject, MayLoad};
use crate::{
    check_single_thread, override_refusal, process_vars, FfiErr, LATER_LOAD_ALLOWED, PINNED_FD_DIR,
};

/// **The variables of one vendor's opening**: which names nobody but the opening may set, and what
/// the opening set itself.
pub struct OpeningEnv {
    /// The variables, each with its value, that the opening always sets: a caller may have set one
    /// to the same value.
    always: &'static [(&'static str, &'static str)],
    /// The names, the variables of `always` as allowed ones, and what the opening set, each with
    /// its value.
    held: Mutex<HeldEnv>,
}

impl OpeningEnv {
    /// The variables of an opening that sets `always`, and in which nobody else may set a name that
    /// one of `beginnings` begins, but for those of `free`, each with its reason.
    pub fn new(
        beginnings: &[&[&str]],
        free: &[(&str, &str)],
        always: &'static [(&'static str, &'static str)],
    ) -> OpeningEnv {
        let words = beginnings.iter().flat_map(|l| l.iter()).map(|p| prefix(p));
        let any = free.iter().map(|(name, _)| AllowRow::any(name));
        let own = always.iter().map(|(n, v)| AllowRow::only(n, v));
        let held = HeldEnv::new(words.collect(), any.chain(own).collect());
        OpeningEnv {
            always,
            held: Mutex::new(held),
        }
    }

    fn held(&self) -> Result<MutexGuard<'_, HeldEnv>, FfiErr> {
        self.held.lock().map_err(|_| {
            FfiErr::Io(std::io::Error::other(
                "the opening's variables: lock poisoned",
            ))
        })
    }

    /// Whether nobody but the opening may set `name`.
    pub fn covers(&self, name: &str) -> bool {
        let v = EnvVar::of(name.as_bytes(), &[]);
        self.held().map_or(true, |held| held.refuses(&v))
    }

    /// Notes that the opening set `name` to `value`.
    pub fn note(&self, name: &str, value: &OsStr) -> Result<(), FfiErr> {
        let line = EnvVar::of(name.as_bytes(), value.as_bytes());
        self.held()?.note(line);
        Ok(())
    }

    /// Sets `name` to `value`, as the opening's own.
    pub fn set(&self, name: &str, value: impl AsRef<OsStr>) -> Result<(), FfiErr> {
        std::env::set_var(name, value.as_ref());
        self.note(name, value.as_ref())
    }

    /// Sets each variable that the opening always sets, as the opening's own. One that is set
    /// already is not written again: [`OpeningEnv::refuse`], asked before, let it pass with that
    /// value alone.
    pub fn set_always(&self) -> Result<(), FfiErr> {
        self.always
            .iter()
            .try_for_each(|(name, value)| match std::env::var_os(name) {
                Some(same) => self.note(name, &same),
                None => self.set(name, value),
            })
    }

    /// **What an opening that loads a real library does first**: [`OpeningEnv::refuse`], then, in a
    /// process with one thread ([`check_single_thread`]), [`OpeningEnv::set_always`]. What the
    /// opening sets after it, it sets while that thread is still alone.
    pub fn prepare_alone(&self) -> Result<(), FfiErr> {
        self.refuse()?;
        check_single_thread()?;
        self.set_always()
    }

    /// **Refuse this process, by the variable's name, when a variable is set that nobody but the
    /// opening may set** ([`HeldEnv::clash`]), now or when the process began (a library loaded
    /// since may have read it then). An empty value counts as set. What the opening set itself
    /// passes with its own value, and so do the variables that it always sets, even before it sets
    /// them.
    pub fn refuse(&self) -> Result<(), FfiErr> {
        let (now, start) = process_vars()?;
        self.held()?.clash(&now, &start).map_err(by_name)
    }

    /// **The environment is still as the opening left it** ([`HeldEnv::judge`]):
    /// [`OpeningEnv::refuse`], and each variable the opening set holds its value.
    pub fn check(&self) -> Result<(), FfiErr> {
        let (now, start) = process_vars()?;
        self.held()?.judge(&now, &start).map_err(by_name)
    }
}

/// A refusal by the variable's name.
fn by_name(fault: EnvFault) -> FfiErr {
    let (EnvFault::NotAllowed(v) | EnvFault::Unset(v)) = fault;
    FfiErr::EnvRefused(text(&v.name.0))
}

/// **Refuse `env` set** (`override_refusal` on the process environment): called first by every open
/// that takes a library from the closure, and by the runtime open, closure or not. Unlike
/// `refuse_override` it does not judge loader variables: the closure open does that itself.
pub fn refuse_closure_override(env: &str) -> Result<(), FfiErr> {
    match override_refusal(env, std::env::var_os(env).as_deref()) {
        Some(e) => Err(e),
        None => Ok(()),
    }
}

/// **The first object of `now` from outside the pinned files** ([`first_outside`]): neither one of
/// `at_open`, path and file, nor a file of `trees` at its path that is still one of the `sealed`,
/// nor a sealed file under its [`PINNED_FD_DIR`] name, nor one of [`LATER_LOAD_ALLOWED`]. So a path
/// alone admits nothing, and a tree that is gone admits nothing.
pub fn outside(
    at_open: &[LoadedObject],
    trees: &[(String, FileId)],
    now: &[LoadedObject],
    sealed: &[FileId],
) -> Option<String> {
    let may = MayLoad {
        at_open,
        trees,
        sealed,
        fds: PINNED_FD_DIR,
        system: LATER_LOAD_ALLOWED,
    };
    first_outside(now, &may).map(|i| now[i].0.clone())
}

/// **Where the dynamic loader looks for a bare name** while no loader variable is set: its cache,
/// and the folders it knows by itself.
pub struct LoaderPlaces<'a> {
    /// The cache's path.
    pub cache: &'a str,
    /// The folders.
    pub dirs: &'a [&'a str],
}

/// The system's own (the folders are Red Hat's and Debian's): what every opening looks at. Only a
/// test names others.
pub const SYSTEM_PLACES: LoaderPlaces<'_> = LoaderPlaces {
    cache: "/etc/ld.so.cache",
    dirs: &[
        "/lib64",
        "/usr/lib64",
        "/lib/x86_64-linux-gnu",
        "/usr/lib/x86_64-linux-gnu",
        "/lib",
        "/usr/lib",
    ],
};

/// The first sign that the loader would find one of `names`: a string of the cache's bytes `cache`
/// that ends with the name (the cache keeps the name of each entry as a string or as the end of its
/// path's, so an entry is seen by its name whatever file it names, and bytes in front of a string
/// hide nothing), or a file of that name in a folder of `dirs`. It finds a little more than the
/// loader would: a longer name that ends with one of these.
pub(crate) fn found(names: &[&str], cache: &[u8], dirs: &[&str]) -> Option<String> {
    names.iter().find_map(|n| {
        let listed = cache.split(|b| *b == 0).find(|s| s.ends_with(n.as_bytes()));
        let mut there = dirs.iter().map(|d| format!("{d}/{n}"));
        let listed = listed.map(|s| String::from_utf8_lossy(s).into_owned());
        listed.or_else(|| there.find(|p| std::path::Path::new(p).is_file()))
    })
}

/// The file that the loader's cache `cache` names for `name`, for a refusal's words alone: read
/// from the entries of glibc's form (`cache_file_new`: a count at 20, entries of 24 bytes from 48
/// on, each with the places of its name and its file).
pub(crate) fn listed_file(cache: &[u8], name: &str) -> Option<String> {
    const MAGIC: &[u8] = b"glibc-ld.so.cache1.1";
    let cache = &cache[cache.windows(MAGIC.len()).position(|w| w == MAGIC)?..];
    let word =
        |at: usize| Some(u32::from_le_bytes(cache.get(at..at + 4)?.try_into().ok()?) as usize);
    let text = |at: usize| cache.get(at..)?.split(|b| *b == 0).next();
    let entry = |i: usize| Some((text(word(48 + 24 * i + 4)?)?, text(word(48 + 24 * i + 8)?)?));
    let file = (0..word(20)?)
        .map_while(entry)
        .find(|(key, _)| *key == name.as_bytes())?
        .1;
    Some(String::from_utf8_lossy(file).into_owned())
}

/// **Refuse this machine while the loader would find one of `names`** at `at`, before the library
/// that looks for it runs: once loaded, a library's start code has run. `who` names the library
/// that looks for them and `then` says what to do; both only word the refusal. A cache that exists
/// and cannot be read refuses too.
pub fn refuse_found(
    names: &[&str],
    at: &LoaderPlaces<'_>,
    who: &str,
    then: &str,
) -> Result<(), FfiErr> {
    let cache = match std::fs::read(at.cache) {
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Vec::new(),
        r => r.map_err(FfiErr::Io)?,
    };
    let entry = || names.iter().find_map(|n| listed_file(&cache, n));
    match found(names, &cache, at.dirs).map(|sign| entry().unwrap_or(sign)) {
        Some(file) => Err(FfiErr::ClosureOutside(format!(
            "{who} would find and load {file}, which no pin covers: {then}"
        ))),
        None => Ok(()),
    }
}
