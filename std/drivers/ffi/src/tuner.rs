//! **The reviewed tuner plug-in of a collective library, pinned** ([`PinnedTuner`]). A collective
//! library loads its tuner by path. The only one that may enter the process is the vendor's
//! reviewed `coral_tuner`, at the digest that the vendor's driver crate names ([`ReviewedTuner`]):
//! its bytes are checked against that pin before anything is loaded, loaded from a sealed memory
//! file ([`PinnedLibrary`]), and the library is given that file's own `/proc/self/fd/N`, so the
//! plug-in it runs is exactly the reviewed bytes (assumption `code-pin`). No caller supplies a
//! digest. Of every reviewed plug-in trusted code calls one symbol, by the typed
//! [`PinnedTuner::live_communicators`]. Of the plug-ins that make small sums themselves, for four
//! H100s and for two MI210s, it also calls the functions of those sums, whose addresses it gets
//! from [`PinnedTuner::plugin_function`].
use crate::{pinned, FfiErr, PinnedBytes, PinnedLibrary};
use std::ffi::c_void;
use std::marker::PhantomData;

/// **The tuner's live-communicator counter**: `unsigned long coral_tuner_live(void)`, the number of
/// communicators that the library initialized the plug-in for and has not destroyed.
const TUNER_LIVE: &str = "coral_tuner_live";

/// **A vendor's reviewed tuner plug-in, by its pin.**
///
/// # Safety
/// The file with this SHA-256 defines `coral_tuner_live` as `unsigned long coral_tuner_live(void)`,
/// which only reads an atomic counter: the pin's author read its source and built it (assumption
/// `code-pin`). The C type of any other function that is called through
/// [`PinnedTuner::plugin_function`] is stated and justified by its caller.
pub unsafe trait ReviewedTuner {
    /// The SHA-256 of the plug-in.
    const SHA256: [u8; 32];
}

/// **The reviewed tuner plug-in `T`, loaded**: the bytes at [`ReviewedTuner::SHA256`], from their
/// sealed memory file, and the path that the collective library loads it from.
pub struct PinnedTuner<T> {
    lib: PinnedLibrary,
    path: String,
    of: PhantomData<T>,
}

impl<T: ReviewedTuner> PinnedTuner<T> {
    /// **Seal and load the reviewed plug-in `code`.** The only public constructor: no caller can
    /// put another object, even with its own correct digest, behind
    /// [`PinnedTuner::live_communicators`]'s signature.
    ///
    /// # Errors
    /// Before anything is loaded: a SHA-256 that is not `T`'s, or a loader variable that is set.
    /// Otherwise the error of [`PinnedLibrary::open`] from sealing or loading the file.
    pub fn open(code: &[u8]) -> Result<PinnedTuner<T>, FfiErr> {
        PinnedTuner::load(code, &T::SHA256, PinnedLibrary::open)
    }

    /// `code` checked against `sha256`, then loaded by `open` (the crate's tests load files they
    /// build, by their own digest).
    pub(crate) fn load(
        code: &[u8],
        sha256: &[u8; 32],
        open: impl FnOnce(&PinnedBytes<'_>) -> Result<PinnedLibrary, FfiErr>,
    ) -> Result<PinnedTuner<T>, FfiErr> {
        let lib = open(&pinned(code, sha256)?)?;
        let path = lib.sealed_path()?;
        Ok(PinnedTuner {
            lib,
            path,
            of: PhantomData,
        })
    }

    /// The path that the collective library loads the plug-in from (`/proc/self/fd/N` of its sealed
    /// memory file).
    pub fn path(&self) -> &str {
        &self.path
    }

    /// The SHA-256 of the loaded bytes.
    pub fn digest(&self) -> [u8; 32] {
        self.lib.digest()
    }

    /// The address of the plug-in's own function `name`, as [`PinnedLibrary::function_address`]
    /// admits it. This calls nothing: whoever calls the function states its C type.
    ///
    /// # Errors
    /// A plug-in without that symbol, or in which the name is no function of its own object.
    pub fn plugin_function(&self, name: &str) -> Result<*mut c_void, FfiErr> {
        self.lib.function_address(name)
    }

    /// **The plug-in's count of live communicators**: the host's evidence of how many communicators
    /// the library initialized it for. It calls the plug-in's `coral_tuner_live`, at the address
    /// that [`PinnedLibrary::function_address`] admits.
    ///
    /// # Errors
    /// A plug-in without that symbol, or in which the name is no function of its own object:
    /// refused before any call.
    pub fn live_communicators(&self) -> Result<u64, FfiErr> {
        // `unsigned long` is 64 bits on the LP64 Linux targets this crate builds for.
        const _: () = assert!(std::mem::size_of::<std::ffi::c_ulong>() == 8);
        type Counter = unsafe extern "C" fn() -> u64;
        let addr = self.lib.function_address(TUNER_LIVE)?;
        // SAFETY: `addr` is the start of a function symbol in an executable segment of the plug-in's own object (checked by
        // `function_address`), and the file at `T`'s pin defines it with this C type (`ReviewedTuner`'s contract).
        let f = unsafe { std::mem::transmute::<*mut c_void, Counter>(addr) };
        // SAFETY: a call with no arguments that only reads an atomic counter of the plug-in (the same contract).
        Ok(unsafe { f() })
    }
}
