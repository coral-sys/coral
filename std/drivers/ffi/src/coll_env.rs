//! **The environment a collective library runs under** ([`CollEnv`]). NCCL and RCCL take the
//! algorithm, the protocol, the channel count and the tuner plugin from the process environment,
//! read when the library first runs and when a communicator is made, so one variable changes which
//! code a collective runs. A binding therefore opens the library only under a list of names and
//! values its caller states, and refuses, by name, every other variable of the library's scope
//! ([`CollEnvScope`]): a list of what is allowed, not of what is known to be bad, so a library
//! version with a new variable adds no unchecked one.
//!
//! What judges is verified ([`HeldEnv`]); here are the names, the reading of the process and the
//! words of a refusal. Two environments are judged: the process's current one, and the one it was
//! started with (`/proc/self/environ`), since a GPU runtime opened earlier read its own variables
//! then. The bindings ask before the load, and again with every later-load check (after a
//! communicator is made, and after its first collective): the libraries read a configuration file
//! at their first call and put its settings into the environment.
use std::ffi::{OsStr, OsString};
use std::os::unix::ffi::OsStrExt;

use crate::checks::env::{prefix, whole_name, AllowRow, EnvFault, EnvVar, HeldEnv};

use crate::checks::loaded::env_lines;
use crate::{check_single_thread, FfiErr};

/// **The variables a collective library's environment covers**: every name with one of `prefixes`,
/// and each name of `runtime` (the GPU runtime's variables that change how the library's data moves
/// or its kernels run).
#[derive(Clone, Copy, Debug)]
pub struct CollEnvScope {
    /// The library's name prefixes (`NCCL_`, ...).
    pub prefixes: &'static [&'static str],
    /// The runtime's variables, by name.
    pub runtime: &'static [&'static str],
}

/// The names of a scope that only change logging: any value is allowed.
pub const COLL_DIAGNOSTICS: [&str; 3] = ["NCCL_DEBUG", "NCCL_DEBUG_SUBSYS", "NCCL_DEBUG_FILE"];

/// **The one environment a collective library may run under**: its scope, and every variable of the
/// scope that is set, with its value. [`CollEnv::new`], the only way to make one, ensures that each
/// name is in the scope and listed once, so what [`CollEnv::set_alone`] writes into the process is
/// what [`CollEnv::check_process`] looks at.
#[derive(Debug)]
pub struct CollEnv(HeldEnv);

impl CollEnv {
    /// **The environment with exactly `applied` set in `scope`.**
    ///
    /// # Errors
    /// Refused, by its name, is a variable that the checks could not hold the process to
    /// ([`HeldEnv::hold`]): one outside the scope, which no check looks at (`LD_PRELOAD` would be
    /// set unseen); one of [`COLL_DIAGNOSTICS`], which may have any value; one listed twice,
    /// whatever its values; and a name that no environment can hold.
    pub fn new(scope: CollEnvScope, applied: &[(&str, &str)]) -> Result<CollEnv, FfiErr> {
        let begun = scope.prefixes.iter().map(|p| prefix(p));
        let words = begun.chain(scope.runtime.iter().map(|n| whole_name(n)));
        let any = COLL_DIAGNOSTICS.iter().map(|n| AllowRow::any(n));
        let mut env = HeldEnv::new(words.collect(), any.collect());
        for (name, value) in applied {
            env.hold(EnvVar::of(name.as_bytes(), value.as_bytes()))
                .map_err(|why| {
                    FfiErr::EnvRefused(format!("{name:?} cannot be on the list: {why:?}"))
                })?;
        }
        Ok(CollEnv(env))
    }

    /// **The list as a launch digest names it**, in its order. The variable `tuner` holds the path
    /// of the tuner plug-in's sealed copy, which differs from process to process, so its value is
    /// replaced by the file's SHA-256 in lowercase hex.
    pub fn said(&self, tuner: &str, sha256: &[u8; 32]) -> Vec<(String, String)> {
        let value = |v: &EnvVar| {
            if v.name.0 == tuner.as_bytes() {
                sha256.iter().map(|b| format!("{b:02x}")).collect()
            } else {
                text(&v.value.0)
            }
        };
        let lines = self.0.lines().iter();
        lines.map(|v| (text(&v.name.0), value(v))).collect()
    }

    /// **Refuses a list whose variable `tuner` names another file than `path`**: the library loads
    /// the plug-in that the list names, so the digest recorded for it would be another file's.
    pub fn check_tuner_path(&self, tuner: &str, path: &str) -> Result<(), FfiErr> {
        let named = self.value(tuner);
        if named == Some(OsStr::new(path)) {
            return Ok(());
        }
        Err(FfiErr::EnvRefused(format!(
            "{tuner} is {named:?} on the library's list, and its tuner is {path:?}"
        )))
    }

    /// The value it gives `name`.
    pub fn value(&self, name: &str) -> Option<&OsStr> {
        let mut lines = self.0.lines().iter();
        let line = lines.find(|v| v.name.0 == name.as_bytes())?;
        Some(OsStr::from_bytes(&line.value.0))
    }

    /// `fault` as a refusal that says what the list wants.
    fn refusal(&self, fault: EnvFault) -> FfiErr {
        let (EnvFault::NotAllowed(v) | EnvFault::Unset(v)) = &fault;
        let (n, v) = (text(&v.name.0), text(&v.value.0));
        FfiErr::EnvRefused(match (&fault, self.value(&n)) {
            (EnvFault::Unset(_), _) => {
                format!("{n}={v} is not set, and the collective library needs it")
            }
            (_, Some(want)) => format!(
                "{n}={v} is set; the collective library runs only with {n}={}",
                want.to_string_lossy()
            ),
            (_, None) => format!(
                "{n} is set: it can change what the collective library runs and is not on its list"
            ),
        })
    }

    /// **The refusal of a library running while `now` is the environment and `start` the one the
    /// process began with** ([`HeldEnv::judge`]): a name of the scope that is not on the list, or
    /// is there with another value, or a variable of the list that `now` does not set.
    pub fn refused(&self, now: &[EnvVar], start: &[EnvVar]) -> Option<FfiErr> {
        self.0.judge(now, start).err().map(|f| self.refusal(f))
    }

    /// The refusal of both environments before the list is applied ([`HeldEnv::clash`]): as
    /// [`CollEnv::refused`], but a variable of the list may be unset.
    pub fn clash(&self, now: &[EnvVar], start: &[EnvVar]) -> Option<FfiErr> {
        self.0.clash(now, start).err().map(|f| self.refusal(f))
    }

    /// **Refuse this process before the list is applied** ([`CollEnv::clash`]): a variable it does
    /// not allow is set already, or was when the process began. The caller sets the list only after
    /// this, so a value somebody else chose is refused, not replaced.
    pub fn check_before_set(&self) -> Result<(), FfiErr> {
        let (now, start) = process_vars()?;
        self.clash(&now, &start).map_or(Ok(()), Err)
    }

    /// **Sets the list, in a process with one thread** ([`check_single_thread`]), before a vendor's
    /// runtime is loaded: the runtime's own threads read the environment too.
    /// [`CollEnv::check_before_set`] comes first, so a variable that somebody else set to another
    /// value is refused by its name. After a refusal nothing is set. A value with a zero byte,
    /// which no variable can have, is refused too.
    pub fn set_alone(&self) -> Result<(), FfiErr> {
        let lines = self.0.lines();
        if let Some(v) = lines.iter().find(|v| v.value.0.contains(&0)) {
            return Err(FfiErr::EnvRefused(format!(
                "{} cannot be set: its value has a zero byte",
                text(&v.name.0)
            )));
        }
        self.check_before_set()?;
        check_single_thread()?;
        for v in lines {
            std::env::set_var(OsStr::from_bytes(&v.name.0), OsStr::from_bytes(&v.value.0));
        }
        Ok(())
    }

    /// **Refuse this process unless it runs under exactly this environment**
    /// ([`CollEnv::refused`]).
    pub fn check_process(&self) -> Result<(), FfiErr> {
        let (now, start) = process_vars()?;
        self.refused(&now, &start).map_or(Ok(()), Err)
    }
}

/// `bytes` as text, for a refusal or a digest's words.
pub(crate) fn text(bytes: &[u8]) -> String {
    String::from_utf8_lossy(bytes).into_owned()
}

/// **The process's current variables and the ones it was started with**; an unreadable start
/// environment is refused.
pub fn process_vars() -> Result<(Vec<EnvVar>, Vec<EnvVar>), FfiErr> {
    let start = std::fs::read("/proc/self/environ")
        .map_err(|e| FfiErr::EnvRefused(format!("/proc/self/environ cannot be read: {e}")))?;
    let var = |(n, v): (OsString, OsString)| EnvVar::of(n.as_bytes(), v.as_bytes());
    Ok((std::env::vars_os().map(var).collect(), env_lines(&start)))
}
