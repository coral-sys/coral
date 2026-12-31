//! What a launch passes, against its manifest and against what its event says that it reads and
//! writes.
use coral_plan_schema::data::{ArgWire, EventWire};
use coral_plan_schema::ids::BufferIxWire;

/// The build manifest of `entry`.
pub fn manifest(entry: &str) -> String {
    let path = format!(
        "{}/kernels/gfx90a/manifests/{entry}.manifest",
        env!("CARGO_MANIFEST_DIR")
    );
    std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{path}: {e}"))
}

/// The slot kinds a manifest declares, in order: `"ptr"`, `"null"`, or a scalar type (`"i32"`,
/// `"i64"`, `"f32"`).
pub fn manifest_slots(manifest: &str) -> Vec<&str> {
    manifest
        .lines()
        .filter_map(|l| l.strip_prefix("param "))
        .filter_map(|l| l.split_whitespace().nth(1))
        .collect()
}

/// `args` agree with a manifest's slots: one slot each, a pointer or `Null` for a pointer, `Null`
/// where it declares `null`, a 4-byte scalar for `i32` and `f32`, an 8-byte one for `i64`. The
/// first slot that disagrees.
pub fn check_slots(args: &[ArgWire], slots: &[&str]) -> Result<(), usize> {
    if args.len() != slots.len() {
        return Err(args.len().min(slots.len()));
    }
    for (i, (a, s)) in args.iter().zip(slots).enumerate() {
        let ok = matches!(
            (a, *s),
            (ArgWire::Ptr { .. } | ArgWire::Null, "ptr")
                | (ArgWire::Null, "null")
                | (ArgWire::Scalar { width: 4, .. }, "i32" | "f32")
                | (ArgWire::Scalar { width: 8, .. }, "i64")
        );
        if !ok {
            return Err(i);
        }
    }
    Ok(())
}

/// The buffers some launch of `event` points to that none of its reads or writes names: each must
/// be empty, since a kernel that is passed a pointer may load or store through it.
pub fn unlisted_pointers(event: &EventWire) -> Vec<BufferIxWire> {
    let listed: Vec<BufferIxWire> = event
        .reads
        .iter()
        .chain(&event.writes)
        .flat_map(|v| v.cells.iter().map(|c| c.buffer))
        .collect();
    event
        .launches
        .iter()
        .flat_map(|l| &l.args)
        .filter_map(|a| match a {
            ArgWire::Ptr { buffer, .. } if !listed.contains(buffer) => Some(*buffer),
            _ => None,
        })
        .collect()
}
