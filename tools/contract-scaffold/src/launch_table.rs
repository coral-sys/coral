//! **The launch digest table**: for every code object, library pick and collective call that a
//! device's kernels ship, the digest core's `Launch.digest` means, recomputed from its manifest
//! (the backend's `launch_digest` over the code's SHA-256 and the launch key the SIMT backend
//! builds from what it opens).
//!
//! - A code object (`kernels/gfx90a/manifests/<entry>.manifest`, and the family binder's copy under
//!   `kernels/gfx90a/own/**`, which must give the same row): its `code-sha256`, and the
//!   `coral.simt/kernel-code` key of its `symbol`, its `shared` bytes, its `cluster` line or
//!   `[1, 1, 1]` (gfx90a launches none, so a row of the MI210 with a `cluster` or `pdl` line is
//!   refused), no attribute, since a launch starts after the work ahead of it whatever its `pdl`
//!   line allows, and the parameters it takes by value, as startup reads them from the manifest and
//!   the struct table beside it (`structs/<entry>.fields`).
//! - A hipBLASLt pick (`kernels/hipblaslt/manifests/<entry>.manifest`, a library call): its
//!   `code-sha256` (the `library-files` set's digest) and the `coral.simt/blaslt` key of its eight
//!   `family lt-*` lines.
//! - A collective call (`kernels/rccl/manifests/<entry>.manifest`, the H100's under
//!   `kernels/nccl`): the collective library set's digest (the library's `code-sha256` with the
//!   pinned tuner, the vendor's `library_set_digest`) and the `coral.simt/coll-code` key of the
//!   call that its `family coll` line says (the README there), built by `comm::coll_code` on a
//!   world of the line's size, under the settings that the vendor's group of that size runs under.
//!   So another tuner, setting or size is another digest.
//!
//! `contract-scaffold sync` ([`crate::sync`]) writes [`render`] of [`table`] as
//! `std/kernels/mi210/src/launch_digests.rs`; that file is never edited by hand, and the check
//! (`launch_table_tests.rs`) fails when it differs from what the manifests give.

pub use coral_driver_ffi::gpu::CollOp;
use coral_backend_cuda::nccl;
use coral_backend_hip::rccl;
pub use coral_backend_hip::rccl::{RCCL_BFLOAT16, RCCL_INT32};
use coral_backend_gpu::device::comm::{coll_code, CollSettings};
use coral_backend_gpu::files::{by_value_of, launch_facts_of, ManifestFault};
use coral_backend_gpu::key::{blaslt_key, coll_code_key, kernel_code_key, KernelCode};
use coral_backend_gpu::layout::ByValue;
use coral_backend_gpu::lt::lines::lt_family;
use coral_backend_gpu::launch_digest::{launch_digest, LaunchKey};
use coral_kernel_manifest::{
    decode_sha256, family_spans, parse_manifest, CodeForm, ManifestSpan, ParsedManifest,
};
use coral_tcb::digest::sha256;
use std::path::Path;

/// **One row**: an entry, its launch digest, and the two things digested, so a caller takes them
/// from here and builds no second copy of the key.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Row {
    /// The manifest's entry name.
    pub entry: String,
    /// The launch digest: `launch_digest(code, how)`.
    pub digest: [u8; 32],
    /// The code digest: a code object's SHA-256, a pick's library set, a collective's library set
    /// with the tuner.
    pub code: [u8; 32],
    /// The launch key the SIMT backend builds for the launch.
    pub how: LaunchKey,
}

/// **The digest of a pinned library set**, which a launch key names as the code of a library call:
/// the SHA-256 of one line of name and digest a file, in the given order. `None`: a name is empty
/// or has white space, which would let two lists spell one.
#[must_use]
pub fn library_set(files: &[(&str, [u8; 32])]) -> Option<[u8; 32]> {
    if files
        .iter()
        .any(|(name, _)| name.is_empty() || name.contains(char::is_whitespace))
    {
        return None;
    }
    let listing: String = files
        .iter()
        .map(|(name, sha)| format!("{name} {}\n", hex(sha)))
        .collect();
    Some(sha256(listing.as_bytes()))
}

/// The row of `entry` for code `code` launched as `how`.
fn row(entry: String, code: [u8; 32], how: LaunchKey) -> Result<Row, String> {
    let digest = launch_digest(&code, &how);
    Ok(Row {
        entry,
        digest,
        code,
        how,
    })
}

/// The bytes of `s` in `b`.
fn text(b: &[u8], s: ManifestSpan) -> Result<String, String> {
    let part = b.get(s.start..s.end).ok_or("a span past the manifest")?;
    String::from_utf8(part.to_vec()).map_err(|_| "a span that is not UTF-8".to_string())
}

/// The manifest's code SHA-256.
fn code(b: &[u8], s: ManifestSpan) -> Result<[u8; 32], String> {
    decode_sha256(b, s)
        .ok_or_else(|| "a code-sha256 that is not 64 lowercase hex digits".to_string())
}

/// **The row of a code object's manifest**, of a kernel that takes no struct by value.
///
/// # Errors
/// As [`code_object_row_of`]; a kernel that takes a struct is one.
pub fn code_object_row(b: &[u8]) -> Result<Row, String> {
    code_object_row_of(b, None)
}

/// The parameters that the kernel of manifest `b` takes by value, by startup's own reader. A kernel
/// that the reader does not take has none: startup leaves its parameters out of its digest too, and
/// no plan may launch it. The tests name each that has a row.
fn by_value(b: &[u8], m: &ParsedManifest, structs: Option<&[u8]>) -> Result<Vec<ByValue>, String> {
    let is_struct = |kind: &str| {
        kind.strip_prefix('b')
            .is_some_and(|n| n.parse::<u64>().is_ok())
    };
    match by_value_of(b, structs) {
        Ok(all) => Ok(all),
        Err(ManifestFault::Table(i)) if structs.is_none() => {
            let p = m.params.get(i).ok_or("a parameter past the manifest's")?;
            let (name, kind) = (text(b, p.name)?, text(b, p.kind)?);
            if is_struct(&kind) {
                return Err(format!(
                    "parameter {name} is a struct ({kind}), and its table is not given"
                ));
            }
            Ok(Vec::new())
        }
        Err(ManifestFault::Table(_)) => Ok(Vec::new()),
        // A family binder's copy under `own/` has no `param` lines, so it cannot say a flag or a
        // struct, whose sizes no number and no pointer has.
        Err(ManifestFault::Slots) => match m.abis.iter().position(|a| !matches!(a.size, 4 | 8)) {
            None => Ok(Vec::new()),
            Some(i) => Err(format!(
                "parameter {i} has {} bytes, and no `param` line says what it is",
                m.abis[i].size
            )),
        },
        Err(why) => Err(format!("startup refuses it: {why:?}")),
    }
}

/// **The row of a code object's manifest**, whose struct table is `structs`.
///
/// # Errors
/// No kernel's manifest, a `cluster` or `pdl` line that startup does not take, or a struct without
/// its table, by the parameter's name.
pub fn code_object_row_of(b: &[u8], structs: Option<&[u8]>) -> Result<Row, String> {
    let m = parse_manifest(b).map_err(|e| format!("does not parse: {e:?}"))?;
    let CodeForm::Kernel(k) = m.code else {
        return Err("not a kernel binary".into());
    };
    let (cluster, _) = launch_facts_of(b).map_err(|e| format!("startup refuses it: {e:?}"))?;
    let key = kernel_code_key(&KernelCode {
        symbol: text(b, k.symbol)?,
        smem: k.shared,
        cluster,
        attrs: Vec::new(),
        tma: by_value(b, &m, structs)?,
    });
    row(text(b, m.entry)?, code(b, m.code_sha256)?, key)
}

/// The row of an MI210 kernel's manifest: [`code_object_row_of`], and neither line of a launch that
/// no MI210 has.
fn gfx90a_row(b: &[u8], structs: Option<&[u8]>) -> Result<Row, String> {
    let m = parse_manifest(b).map_err(|e| format!("does not parse: {e:?}"))?;
    if m.optional.cluster.is_some() || m.optional.pdl.is_some() {
        return Err("a cluster or pdl line (gfx90a launches no cluster, and nothing early)".into());
    }
    code_object_row_of(b, structs)
}

/// **The row of a hipBLASLt or cuBLASLt pick's manifest.**
pub fn pick_row(b: &[u8]) -> Result<Row, String> {
    let m = parse_manifest(b).map_err(|e| format!("does not parse: {e:?}"))?;
    if !matches!(m.code, CodeForm::Library) {
        return Err("not a library call".into());
    }
    let spans = family_spans(&m, b).ok_or("a family line past the manifest")?;
    let (p, c) = lt_family(b, &spans).map_err(|e| format!("family lines refused: {e:?}"))?;
    row(
        text(b, m.entry)?,
        code(b, m.code_sha256)?,
        blaslt_key(&p, &c),
    )
}

/// Both libraries' code of f32 elements: the binding's `RCCL_FLOAT32`, by a test.
pub const FLOAT32: i32 = 7;

/// The word behind a call that runs under the band table `BANDS_TREE`. A launch digest holds the
/// table, so one call under two tables is two manifests.
const TREE: &str = " tree";

/// The words of the one `family` line of a collective's manifest.
fn coll_line(b: &[u8]) -> Result<String, String> {
    let m = parse_manifest(b).map_err(|e| format!("does not parse: {e:?}"))?;
    if !matches!(m.code, CodeForm::Library) {
        return Err("not a library call".into());
    }
    let mut lines = m
        .family
        .iter()
        .map(|s| text(b, *s))
        .collect::<Result<Vec<_>, _>>()?;
    match (lines.pop(), lines.len()) {
        (Some(line), 0) => Ok(line),
        (last, more) => {
            let n = more + usize::from(last.is_some());
            Err(format!(
                "{n} `family` lines, where a collective has one, `family coll ..`"
            ))
        }
    }
}

/// Whether the manifest of a collective says that its group runs under the tree table.
fn under_the_tree(b: &[u8]) -> Result<bool, String> {
    Ok(coll_line(b)?.ends_with(TREE))
}

/// **The call that a collective's manifest says** (`kernels/rccl/README.md`, and
/// `kernels/nccl/README.md` for the H100): the collective, the library's code of the element type,
/// which is RCCL's and NCCL's alike, and the ranks of its group. The manifest's one `family` line
/// has them, a space between two words, and the entry's name says nothing:
///
/// ```text
/// family coll all-reduce-sum <ranks> <bf16|f32|i32>
/// family coll all-gather <ranks> <type>
/// family coll reduce-scatter-sum <ranks> <type>
/// family coll broadcast <root> <ranks> <type>
/// ```
///
/// Behind it stands `tree` in a manifest of RCCL's whose group runs under the band table
/// `BANDS_TREE`. It is no part of the call.
///
/// # Errors
/// A manifest that is no library call, one without that line or with a second, and a line of
/// another form, by its words.
pub fn manifest_call(b: &[u8]) -> Result<(CollOp, i32, u32), String> {
    let line = &coll_line(b)?;
    let line = line.strip_suffix(TREE).unwrap_or(line);
    let number = |word: &str| {
        let plain = word.parse::<u32>().ok().filter(|n| n.to_string() == word);
        plain.ok_or_else(|| format!("`family {line}`: `{word}` is no number in plain digits"))
    };
    let (call, ranks, element) = match line.split(' ').collect::<Vec<_>>()[..] {
        ["coll", "all-reduce-sum", ranks, element] => {
            (CollOp::AllReduceSum, number(ranks)?, element)
        }
        ["coll", "all-gather", ranks, element] => (CollOp::AllGather, number(ranks)?, element),
        ["coll", "reduce-scatter-sum", ranks, element] => {
            (CollOp::ReduceScatterSum, number(ranks)?, element)
        }
        ["coll", "broadcast", root, ranks, element] => {
            let (root, ranks) = (number(root)?, number(ranks)?);
            if root >= ranks {
                return Err(format!(
                    "`family {line}`: rank {root} is none of a group of {ranks}"
                ));
            }
            (CollOp::Broadcast { root }, ranks, element)
        }
        _ => return Err(format!("`family {line}`: no collective call")),
    };
    let dtype = match element {
        "bf16" => RCCL_BFLOAT16,
        "f32" => FLOAT32,
        "i32" => RCCL_INT32,
        _ => return Err(format!("`family {line}`: no element type `{element}`")),
    };
    Ok((call, dtype, ranks))
}

/// [`manifest_call`] of the committed manifest of `entry`, a call of NCCL's or RCCL's: what a test
/// asks that has a name.
///
/// # Errors
/// As [`manifest_call`], by the file's path, and an entry that is not in one of the two folders.
pub fn call_of(entry: &str) -> Result<(CollOp, i32, u32), String> {
    let kernels = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../std/kernels");
    let dirs = [
        "h100/kernels/nccl/manifests",
        "mi210/kernels/rccl/manifests",
    ];
    let paths = dirs.map(|dir| kernels.join(dir).join(format!("{entry}.manifest")));
    let mut of = paths.into_iter().filter(|p| p.is_file());
    let (Some(path), None) = (of.next(), of.next()) else {
        return Err(format!(
            "{entry}: not one manifest of a collective is of it"
        ));
    };
    let call = std::fs::read(&path)
        .map_err(|e| e.to_string())
        .and_then(|b| manifest_call(&b));
    call.map_err(|e| format!("{}: {e}", path.display()))
}

/// What a vendor's crate says of its collective library: the settings of a group of so many ranks,
/// the digest of the library's files (its pin, the tuner's), and the pin of the tuner of a group of
/// so many.
struct CollLibrary {
    settings: fn(u32) -> Option<CollSettings>,
    set_digest: fn([u8; 32], [u8; 32]) -> [u8; 32],
    tuner: fn(u32) -> [u8; 32],
}

/// The H100's band table that names a group of so many ranks; that of two for a number that none
/// names, under which such a group has no settings.
fn nccl_table(ranks: u32) -> nccl::BandTable<nccl::TunerFile> {
    let [two, four] = coral_tuning_h100::TABLES;
    if nccl::settings(ranks, &four).is_some() {
        four
    } else {
        two
    }
}

/// The settings of a group of so many H100s, under the band table that names their number.
fn nccl_settings(ranks: u32) -> Option<CollSettings> {
    nccl::settings(ranks, &nccl_table(ranks))
}

/// The pin of the tuner plug-in of a group of so many H100s, that of the same table.
fn nccl_tuner(ranks: u32) -> [u8; 32] {
    nccl::tuner_sha256(nccl_table(ranks).with)
}

/// The library whose file is `file`, the manifest's `vendor-lib`; RCCL under the tree table if
/// `tree`. NCCL has one table for each number of GPUs, and none by that word.
fn coll_library(file: &str, tree: bool) -> Option<CollLibrary> {
    if file == rccl::LIBRARY_SET[0] {
        Some(CollLibrary {
            settings: if tree {
                |ranks| {
                    let [_, tree] = coral_tuning_mi210::TABLES;
                    rccl::settings(ranks, &tree)
                }
            } else {
                |ranks| {
                    let [ring, _] = coral_tuning_mi210::TABLES;
                    rccl::settings(ranks, &ring)
                }
            },
            set_digest: rccl::library_set_digest,
            tuner: |_| rccl::TUNER_SHA256,
        })
    } else if file == nccl::LIBRARY_SET[0] && !tree {
        Some(CollLibrary {
            settings: nccl_settings,
            set_digest: nccl::library_set_digest,
            tuner: nccl_tuner,
        })
    } else {
        None
    }
}

/// **The row of a collective call's manifest**, RCCL's or NCCL's.
///
/// # Errors
/// As [`manifest_call`]; a `vendor-lib` that is neither library, and a call that the library's
/// settings do not cover.
pub fn coll_row(b: &[u8]) -> Result<Row, String> {
    let call = manifest_call(b)?;
    let m = parse_manifest(b).map_err(|e| format!("does not parse: {e:?}"))?;
    let file = text(b, m.optional.vendor_lib.ok_or("no `vendor-lib` line")?)?;
    let tree = under_the_tree(b)?;
    let library = coll_library(&file, tree).ok_or_else(|| {
        format!(
            "{file}: no collective library{}",
            if tree { " with a tree table" } else { "" }
        )
    })?;
    coll_row_of(text(b, m.entry)?, call, code(b, m.code_sha256)?, &library)
}

/// The row of `call`, its element type and its ranks, by the library whose file is pinned by `pin`.
fn coll_row_of(
    entry: String,
    call: (CollOp, i32, u32),
    pin: [u8; 32],
    library: &CollLibrary,
) -> Result<Row, String> {
    let under = (library.settings)(call.2)
        .ok_or_else(|| format!("no tuning is measured for a group of {}", call.2))?;
    let c = coll_code(call.0, call.1, &under)
        .ok_or("an element type the backend runs no collective with")?;
    row(
        entry,
        (library.set_digest)(pin, (library.tuner)(call.2)),
        coll_code_key(&c),
    )
}

/// **The rows of every collective call under `dir`**, a library's `manifests/`, sorted by entry.
///
/// # Errors
/// As [`coll_row`], by the file's path.
pub fn collectives(dir: &Path) -> Result<Vec<Row>, String> {
    rows_of(&manifests(dir, false)?, |b, _| coll_row(b))
}

/// Every `.manifest` file under `dir` (with `deep`, in its subdirectories too), sorted.
pub(crate) fn manifests(dir: &Path, deep: bool) -> Result<Vec<std::path::PathBuf>, String> {
    let mut out = Vec::new();
    for d in std::fs::read_dir(dir).map_err(|e| format!("{}: {e}", dir.display()))? {
        let p = d.map_err(|e| format!("{}: {e}", dir.display()))?.path();
        if p.is_dir() {
            if deep {
                out.extend(manifests(&p, true)?);
            }
        } else if p.extension().is_some_and(|x| x == "manifest") {
            out.push(p);
        }
    }
    out.sort();
    Ok(out)
}

/// What makes a row of a manifest and the struct table beside it, if it has one.
type RowOf = fn(&[u8], Option<&[u8]>) -> Result<Row, String>;

/// Where the table of the struct that the kernel of manifest `path` takes stands; none for a
/// manifest in no folder `manifests`.
pub(crate) fn struct_table_path(path: &Path) -> Option<std::path::PathBuf> {
    let dir = path.parent().filter(|d| d.ends_with("manifests"))?;
    Some(
        dir.with_file_name("structs")
            .join(format!("{}.fields", path.file_stem()?.to_string_lossy())),
    )
}

/// The struct table of the manifest at `path`, `structs/<entry>.fields` beside its `manifests/`.
///
/// # Errors
/// A table that is there and does not read.
pub fn struct_table(path: &Path) -> Result<Option<Vec<u8>>, String> {
    let Some(table) = struct_table_path(path) else {
        return Ok(None);
    };
    match std::fs::read(&table) {
        Ok(b) => Ok(Some(b)),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(format!("{}: {e}", table.display())),
    }
}

/// The rows of `files`, by `row`, each file's entry its file name.
fn rows_of(files: &[std::path::PathBuf], row: RowOf) -> Result<Vec<Row>, String> {
    let mut rows = Vec::with_capacity(files.len());
    for path in files {
        let n = path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or_default();
        let b = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let r = row(&b, struct_table(path)?.as_deref())
            .map_err(|e| format!("{}: {e}", path.display()))?;
        if format!("{}.manifest", r.entry) != n {
            return Err(format!("{}: its entry is {}", path.display(), r.entry));
        }
        rows.push(r);
    }
    Ok(rows)
}

/// **The table** of the kernels under `kernels` (the MI210 crate's `kernels/` directory): every
/// code object's and every pick's row, sorted by entry, each entry once.
pub fn table(kernels: &Path) -> Result<Vec<Row>, String> {
    let mut rows = rows_of(
        &manifests(&kernels.join("gfx90a/manifests"), false)?,
        gfx90a_row,
    )?;
    rows.extend(rows_of(
        &manifests(&kernels.join("gfx90a/own"), true)?,
        gfx90a_row,
    )?);
    rows.extend(rows_of(
        &manifests(&kernels.join("hipblaslt/manifests"), false)?,
        |b, _| pick_row(b),
    )?);
    rows.extend(collectives(&kernels.join("rccl/manifests"))?);
    rows.sort_by(|a, b| a.entry.cmp(&b.entry));
    // A binder's copy under own/ and its build manifest are one row; two different rows for one
    // entry are refused.
    if let Some(w) = rows
        .windows(2)
        .find(|w| w[0].entry == w[1].entry && w[0].digest != w[1].digest)
    {
        return Err(format!(
            "entry {} has two manifests with different launch facts",
            w[0].entry
        ));
    }
    rows.dedup();
    Ok(rows)
}

/// **The rows of the code objects `entries`** among the sets under `kernels` (a device's
/// `kernels/`), sorted by entry.
///
/// # Errors
/// An entry that no set has, or that two have.
pub fn code_objects(kernels: &Path, entries: &[&str]) -> Result<Vec<Row>, String> {
    named(kernels, entries, code_object_row_of)
}

/// **The rows of the library products `entries`**, as [`code_objects`] has them.
///
/// # Errors
/// As [`code_objects`].
pub fn picks(kernels: &Path, entries: &[&str]) -> Result<Vec<Row>, String> {
    named(kernels, entries, |b, _| pick_row(b))
}

/// The rows of `entries`, by `row`, sorted.
fn named(kernels: &Path, entries: &[&str], row: RowOf) -> Result<Vec<Row>, String> {
    let sets = manifests(kernels, true)?;
    let mut files = Vec::with_capacity(entries.len());
    for e in entries {
        let name = format!("manifests/{e}.manifest");
        let mut of = sets.iter().filter(|p| p.ends_with(&name));
        let (Some(one), None) = (of.next(), of.next()) else {
            return Err(format!("{e}: not one manifest is of it"));
        };
        files.push(one.clone());
    }
    let mut rows = rows_of(&files, row)?;
    rows.sort_by(|a, b| a.entry.cmp(&b.entry));
    Ok(rows)
}

/// **The generated file's text** (`std/kernels/mi210/src/launch_digests.rs`).
pub fn render(rows: &[Row]) -> String {
    render_of(rows, "kernels/mi210")
}

/// The same for the device whose crate is `of`, from `coral/std/`.
pub fn render_of(rows: &[Row], of: &str) -> String {
    let mut s = String::new();
    s.push_str(&format!(
        "//! Generated by `contract-scaffold sync` from the manifests under std/{of}/kernels/;\n"
    ));
    s.push_str("//! never edited by hand. One row per launched entry: (entry, launch digest in lowercase hex).\n\n");
    s.push_str("/// (entry, launch digest in lowercase hex), sorted by entry.\n");
    s.push_str("#[rustfmt::skip]\npub const LAUNCH_DIGESTS: &[(&str, &str)] = &[\n");
    for r in rows {
        s.push_str(&format!("    (\"{}\", \"{}\"),\n", r.entry, hex(&r.digest)));
    }
    s.push_str("];\n");
    s
}

/// The digests of the collectives alone, as a startup takes them for granted: no manifest that it
/// opens says anything of them.
pub fn render_collectives(rows: &[Row], of: &str) -> String {
    let mut s = format!(
        "//! Generated by `contract-scaffold sync` from the manifests of the collectives under std/{of}/kernels/; never edited by hand.\n\
         //! **Trusted**: a start opens no manifest of a collective, so it holds the card's digest of each against this list and nothing holds the list.\n\n\
         /// The collective and its launch digest, sorted by name.\n\
         #[rustfmt::skip]\npub const COLLECTIVE_DIGESTS: &[(&str, &str)] = &[\n"
    );
    for r in rows {
        s.push_str(&format!("    (\"{}\", \"{}\"),\n", r.entry, hex(&r.digest)));
    }
    s.push_str("];\n");
    s
}

/// `d` in lowercase hex digits.
fn hex(d: &[u8]) -> String {
    d.iter().map(|b| format!("{b:02x}")).collect()
}

#[cfg(test)]
#[path = "launch_table_tests.rs"]
mod tests;
