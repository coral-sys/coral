//! Opening the plugin's library, from the very bytes that were digested.
use crate::api::{Api, PjrtApi};
use crate::client::args::PluginInitialize;
use crate::client::signals::EndSignals;
use crate::client::surroundings;
use crate::PjrtError;
use coral_driver_ffi::{pinned, FfiErr, PinnedBytes, PinnedLibrary};
use std::ffi::c_void;
use std::mem::ManuallyDrop;

fn refused(why: FfiErr) -> PjrtError {
    PjrtError::refused(format!("the plugin: {why}"))
}

/// Opens the library of the bytes `library` and initializes the plugin in it. **The loader maps the
/// bytes whose digest was compared**: they are written into a sealed file in memory, which nobody
/// can change, and the library is opened from that file, as the GPUs' libraries are (common-ffi's
/// `PinnedLibrary`). The signals that ask the process to end have the actions from before when this
/// returns.
pub(crate) fn open(
    library: &[u8],
    sha256: &[u8; 32],
    target: &str,
    threads: usize,
) -> Result<Api, PjrtError> {
    let library = pinned(library, sha256).map_err(refused)?;
    // Before anything of the library is mapped.
    surroundings::clear_variables(target, threads)?;
    // The library may set handlers when it is loaded and when it is initialized, also when that
    // fails.
    let before = EndSignals::read()?;
    let api = load(&library);
    let kept = before.put_back();
    let api = api?;
    kept?;
    Ok(api)
}

/// Loads the library, finds its table, and initializes the plugin.
fn load(library: &PinnedBytes<'_>) -> Result<Api, PjrtError> {
    // It is never closed, also when it is refused below: its start has run, and may have left
    // threads.
    let library = ManuallyDrop::new(PinnedLibrary::open(library).map_err(refused)?);
    let found = library.function_address("GetPjrtApi").map_err(refused)?;
    // SAFETY: the header's type of this name, and the address is the start of the library's own function.
    let get = unsafe {
        std::mem::transmute::<*mut c_void, unsafe extern "C" fn() -> *const PjrtApi>(found)
    };
    // SAFETY: takes nothing, and gives the table that stays as long as the library.
    let api = unsafe { Api::new(get()) }?;
    // SAFETY: the first call of the plugin, whose struct has nothing to fill.
    unsafe { api.call(&mut PluginInitialize::new()) }?;
    Ok(api)
}
