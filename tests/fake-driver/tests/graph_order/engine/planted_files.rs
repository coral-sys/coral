//! **The files of a kernel that is broken on purpose**: its manifest, its object, and
//! `<entry>.fields` beside the manifest, the table of its struct, for a kernel that takes one.
//! Without that table nothing says where a launch's arguments go, so each launch of the kernel
//! would be refused, which is no answer of a check.
use coral_backend_gpu::files::{kernel_files, KernelFile, ObjectKind};
use std::path::Path;

/// The kernel of the files `manifest` and `object`.
///
/// # Errors
/// A file that is not there or is not the manifest's object, and a struct without its table.
pub fn read(kind: ObjectKind, manifest: &str, object: &str) -> Result<KernelFile, String> {
    let read = |path: &Path| {
        let name = path
            .file_name()
            .unwrap_or_default()
            .to_string_lossy()
            .into_owned();
        std::fs::read(path)
            .map(|bytes| (name, bytes))
            .map_err(|e| format!("PLANTED {}: {e}", path.display()))
    };
    let table = Path::new(manifest).with_extension("fields");
    let tables = if table.exists() {
        vec![read(&table)?]
    } else {
        vec![]
    };
    let files = kernel_files(
        kind,
        &[read(Path::new(manifest))?],
        &tables,
        vec![read(Path::new(object))?],
    );
    let mut files = files.map_err(|e| format!("PLANTED {}: {:?}", e.manifest, e.why))?;
    match files.kernels.pop() {
        None => Err(format!("PLANTED: {object} is not the object of {manifest}")),
        Some(k) if k.unread.is_some() => Err(format!(
            "PLANTED: the kernel of {manifest} takes a struct, and there is no {}",
            table.display()
        )),
        Some(k) => Ok(k),
    }
}
