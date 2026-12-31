//! **The pinned vendor libraries that a device opens from.** On a HIP GPU the runtime and its
//! libraries come only from the pinned ROCm closure (`rocm/closure-files` in the kernel tree: each
//! file's path under the ROCm root and its SHA-256), opened before the device so that the runtime,
//! hipBLASLt and RCCL all bind its one `libamdhip64`. On a CUDA GPU the runtime comes only from its
//! pinned files, and the driver's own library, which no package can pin, must be one of a list of
//! builds (assumption `std/drivers/cuda`). Neither opens by name. A tool that has such a set in a
//! directory reads it with [`read_pinned`]; the check is that of [`pinned_files`], on the bytes
//! alone.
use std::path::Path;

use coral_tcb::digest::sha256;

use coral_runtime_plugin::plugin::pinned::{pinned_files, NamedBytes, PinnedFile};

/// **The pinned files that `list` names, read under `root`**, each checked against its pin. `list`
/// has a line `<path> <sha256 in hex>` for each file, as `rocm/closure-files` has. Loads nothing.
/// Refused: a line of another form or a file that cannot be read, by its line, and every file that
/// is off its pin, by name.
pub fn read_pinned(list: &str, root: &Path) -> Result<Vec<PinnedFile>, String> {
    let mut files: Vec<NamedBytes> = Vec::new();
    let mut pins = Vec::new();
    for (n, line) in list.lines().enumerate() {
        let (path, pin) = line
            .split_once(' ')
            .ok_or_else(|| format!("line {}: not '<path> <sha256>'", n + 1))?;
        let bytes =
            std::fs::read(root.join(path)).map_err(|e| format!("line {}: {path}: {e}", n + 1))?;
        files.push((path.to_string(), bytes));
        pins.push(pin);
    }
    pinned_files(files, &sha256(list.as_bytes())).map_err(|found| {
        let hex = |d: &[u8; 32]| d.iter().map(|b| format!("{b:02x}")).collect::<String>();
        let off: Vec<&str> = found
            .iter()
            .zip(&pins)
            .filter(|(f, pin)| hex(&f.2) != **pin)
            .map(|(f, _)| f.0.as_str())
            .collect();
        if off.is_empty() {
            "the list is not of the form '<path> <sha256>', a line each".into()
        } else {
            format!("files off their pin: {off:?}")
        }
    })
}

/// `files` in the borrowed form that the vendor's open takes.
pub fn refs(files: &[PinnedFile]) -> Vec<(&str, &[u8], [u8; 32])> {
    files
        .iter()
        .map(|(r, b, p)| (r.as_str(), b.as_slice(), *p))
        .collect()
}
