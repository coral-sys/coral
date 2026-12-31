//! **What each server on an H100 opens is its own pinned set, and no other's**: the lists and pins
//! of the card for a dense model (`std/devices/h100`), and those of Qwen3.6 on FP8 weights and of
//! DeepSeek-V4 (`engines/<model>/<card>-pins`), each against the committed kernel tree. A changed
//! tree fails here with the value to review.
use coral_backend_gpu::files::{by_value_of, kernel_files, ManifestFault, ObjectKind};
use coral_deepseek4_h100_pins as v4;
use coral_device_h100::pins::{self, Pins};
use coral_device_h100::{constants, H100Target};
use coral_qwen36_h100_fp8_pins as fp8;
use coral_runtime_plugin::plugin::pinned::{pinned_files, NamedBytes};
use coral_runtime_plugin::plugin::target::{NamedGroup, ServedTarget, TargetRefused};
use coral_tcb::digest::sha256;
use std::path::Path;

type Failure = Box<dyn std::error::Error>;

const TREE: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../std/kernels/h100");

fn hex(d: &[u8]) -> String {
    d.iter().map(|b| format!("{b:02x}")).collect()
}

/// The digest as `pins.rs` has it, to put in once it is reviewed.
fn constant(d: &[u8; 32]) -> String {
    let row = |r: &[u8]| {
        format!(
            "    {},\n",
            r.iter()
                .map(|b| format!("0x{b:02x}"))
                .collect::<Vec<_>>()
                .join(", ")
        )
    };
    d.chunks(16).map(row).collect()
}

/// The digest of a list of files, a line `<name> <sha256>` for each.
fn digest(files: &[(&str, &str)]) -> [u8; 32] {
    sha256(
        files
            .iter()
            .map(|(name, sha)| format!("{name} {sha}\n"))
            .collect::<String>()
            .as_bytes(),
    )
}

/// The files with the ending `ending` that `text` lists, as device initialization gets them: file
/// name and bytes. Each line is held to its file.
fn files_of(text: &str, ending: &str) -> Result<Vec<NamedBytes>, Failure> {
    let mut files: Vec<NamedBytes> = vec![];
    for line in text.lines().filter(|l| !l.starts_with('#')) {
        let [entry, path, sha] = line.split(' ').collect::<Vec<_>>()[..] else {
            return Err(line.into());
        };
        let bytes =
            std::fs::read(Path::new(TREE).join(path)).map_err(|e| format!("{path}: {e}"))?;
        assert_eq!(hex(&sha256(&bytes)), sha, "{path}: left is the tree's");
        let name = format!("{entry}{ending}");
        assert_eq!(
            path.rsplit('/').next(),
            Some(name.as_str()),
            "a file is named by its entry"
        );
        assert!(
            files.last().is_none_or(|f| f.0 < name),
            "{name}: by file name, each once"
        );
        files.push((name, bytes));
    }
    Ok(files)
}

#[test]
fn the_manifests_and_tables_are_the_pinned_sets() -> Result<(), Failure> {
    let mut off = vec![];
    for (text, ending, pin, what) in [
        (
            pins::KERNELS,
            ".manifest",
            pins::KERNEL_MANIFESTS,
            "KERNEL_MANIFESTS",
        ),
        (
            pins::PICKS,
            ".manifest",
            pins::PICK_MANIFESTS,
            "PICK_MANIFESTS",
        ),
        (
            pins::STRUCTS,
            ".fields",
            pins::STRUCT_TABLES,
            "STRUCT_TABLES",
        ),
        (
            fp8::QWEN36_FP8_KERNELS,
            ".manifest",
            fp8::QWEN36_FP8_KERNEL_MANIFESTS,
            "QWEN36_FP8_KERNEL_MANIFESTS",
        ),
        (
            fp8::QWEN36_FP8_PICKS,
            ".manifest",
            fp8::QWEN36_FP8_PICK_MANIFESTS,
            "QWEN36_FP8_PICK_MANIFESTS",
        ),
        (
            fp8::QWEN36_FP8_STRUCTS,
            ".fields",
            fp8::QWEN36_FP8_STRUCT_TABLES,
            "QWEN36_FP8_STRUCT_TABLES",
        ),
        (
            v4::DEEPSEEK4_KERNELS,
            ".manifest",
            v4::DEEPSEEK4_KERNEL_MANIFESTS,
            "DEEPSEEK4_KERNEL_MANIFESTS",
        ),
        (
            v4::DEEPSEEK4_PICKS,
            ".manifest",
            v4::DEEPSEEK4_PICK_MANIFESTS,
            "DEEPSEEK4_PICK_MANIFESTS",
        ),
        (
            v4::DEEPSEEK4_STRUCTS,
            ".fields",
            v4::DEEPSEEK4_STRUCT_TABLES,
            "DEEPSEEK4_STRUCT_TABLES",
        ),
    ] {
        let files = files_of(text, ending)?;
        let shas: Vec<String> = files.iter().map(|f| hex(&sha256(&f.1))).collect();
        let list: Vec<(&str, &str)> = files
            .iter()
            .zip(&shas)
            .map(|(f, s)| (f.0.as_str(), s.as_str()))
            .collect();
        let tree = digest(&list);
        if tree != pin {
            off.push(format!(
                "{what} is not of the {} files of its list: write\n{}",
                files.len(),
                constant(&tree)
            ));
            continue;
        }
        if !files.is_empty() {
            // Control: one manifest less is another set.
            assert!(pinned_files(files[1..].to_vec(), &pin).is_err());
        }
        // No device initialization takes an empty group, so a list that names nothing opens
        // nothing.
        let some = !files.is_empty();
        assert_eq!(pinned_files(files, &pin).is_ok(), some, "{what}");
    }
    assert!(
        off.is_empty(),
        "in std/devices/h100/src/pins.rs or in the model's crate of pins: {}",
        off.join("\n")
    );
    Ok(())
}

/// The pins of each server with its three lists.
fn servers() -> [(&'static str, Pins, [&'static str; 3]); 3] {
    [
        (
            "a dense model",
            pins::H100,
            [pins::KERNELS, pins::PICKS, pins::STRUCTS],
        ),
        (
            "Qwen3.6 on FP8 weights",
            fp8::H100_QWEN36_FP8,
            [
                fp8::QWEN36_FP8_KERNELS,
                fp8::QWEN36_FP8_PICKS,
                fp8::QWEN36_FP8_STRUCTS,
            ],
        ),
        (
            "DeepSeek-V4",
            v4::H100_DEEPSEEK4,
            [
                v4::DEEPSEEK4_KERNELS,
                v4::DEEPSEEK4_PICKS,
                v4::DEEPSEEK4_STRUCTS,
            ],
        ),
    ]
}

/// **Each server opens the files of its own lists and none of another's.** The kernel tree's own
/// files pass the pins of the server that lists them; under another's they are refused, and so is
/// an empty group, by each of the three lists by itself. The two vendor libraries are stand-ins
/// with pins of their own, as the tree does not hold them.
#[test]
fn each_server_opens_its_own_lists_alone() -> Result<(), Failure> {
    const GROUPS: [&str; 3] = ["kernel manifests", "pick manifests", "struct tables"];
    let library = |name: &str| vec![(name.to_string(), b"a stand-in".to_vec())];
    let pin = |name: &str| digest(&[(name, hex(&sha256(b"a stand-in")).as_str())]);
    let (runtime, matrix) = ("libcudart.so.13", "libcublasLt.so.13");
    let given = |lists: [&str; 3]| -> Result<Vec<NamedGroup>, Failure> {
        let mut all: Vec<NamedGroup> = vec![];
        for ((group, list), ending) in
            GROUPS
                .into_iter()
                .zip(lists)
                .zip([".manifest", ".manifest", ".fields"])
        {
            all.push((group.to_string(), files_of(list, ending)?));
        }
        all.push(("CUDA runtime".to_string(), library(runtime)));
        all.push(("cuBLASLt".to_string(), library(matrix)));
        all.push(("code objects".to_string(), vec![]));
        Ok(all)
    };
    let refused = |given: Vec<NamedGroup>, p: &Pins| {
        let p = Pins {
            runtime: pin(runtime),
            matrix_library: pin(matrix),
            ..*p
        };
        match H100Target::pinned(p).check(given, &[0]) {
            Ok(_) => None,
            Err(TargetRefused::Files { group, why, .. }) => Some((group, why)),
            Err(TargetRefused::Device { why, .. }) => Some((String::new(), why)),
        }
    };
    let off = |group: &str| Some((group.to_string(), "it is not the pinned one".to_string()));
    let servers = servers();
    for (a, (of, own, lists)) in servers.iter().enumerate() {
        let right = given(*lists)?;
        assert_eq!(refused(right.clone(), own), None, "{of}: the right files");
        for (i, group) in GROUPS.into_iter().enumerate() {
            let mut none = right.clone();
            none[i].1.clear();
            assert_eq!(refused(none, own), off(group), "{of}: no {group}");
        }
        for (_, (to, other, others)) in servers.iter().enumerate().filter(|(b, _)| *b != a) {
            assert_eq!(
                refused(right.clone(), other),
                off(GROUPS[0]),
                "{of}: under the pins of {to}"
            );
            for (i, (group, files)) in GROUPS.into_iter().zip(given(*others)?).enumerate() {
                let mut wrong = right.clone();
                wrong[i] = files;
                assert_eq!(refused(wrong, own), off(group), "{of}: the {group} of {to}");
            }
        }
    }
    Ok(())
}

/// Every manifest is of a build that an H100 runs: for `sm_90a`, the device kind of a plan for this
/// target, or for `sm_90`, whose code has none of the instructions that `sm_90a` adds.
#[test]
fn every_kernel_is_built_for_an_h100() -> Result<(), Failure> {
    let own = format!("target {}", constants().device_kind);
    for (_, _, [kernels, picks, _]) in servers() {
        for (name, bytes) in files_of(kernels, ".manifest")?
            .into_iter()
            .chain(files_of(picks, ".manifest")?)
        {
            assert!(
                String::from_utf8(bytes)?
                    .lines()
                    .any(|l| l == own || l == "target cuda:sm_90:32"),
                "{name}"
            );
        }
    }
    Ok(())
}

/// **Every listed kernel with a struct has its table in the list, which device initialization's own
/// reader takes, and no other kernel has one.** Without its table the struct is unread, so no plan
/// may launch the kernel.
#[test]
fn every_struct_of_a_listed_kernel_has_its_table() -> Result<(), Failure> {
    for (of, _, [kernels, _, structs]) in servers() {
        let (manifests, tables) = (
            files_of(kernels, ".manifest")?,
            files_of(structs, ".fields")?,
        );
        let mut with = vec![];
        for (name, bytes) in &manifests {
            let Some(at) = first_struct(std::str::from_utf8(bytes)?) else {
                continue;
            };
            let table_name = name.replace(".manifest", ".fields");
            let table = tables
                .iter()
                .find(|t| t.0 == table_name)
                .ok_or(format!("{table_name}: not in the list"))?;
            assert_eq!(
                by_value_of(bytes, Some(&table.1)).map(|x| x.is_empty()),
                Ok(false),
                "{name}"
            );
            assert_eq!(
                by_value_of(bytes, None),
                Err(ManifestFault::Table(at)),
                "{name}"
            );
            with.push(table_name);
        }
        assert!(
            !with.is_empty() && tables.iter().map(|t| &t.0).eq(&with),
            "{of}: {with:?}"
        );
        let read = kernel_files(ObjectKind::Cubin, &manifests, &tables, vec![]);
        let read = read.map_err(|e| format!("{}: {:?}", e.manifest, e.why))?;
        assert_eq!(
            (read.kernels.len(), read.missing.len()),
            (0, manifests.len()),
            "no object was given"
        );
    }
    Ok(())
}

/// The place of the first parameter of `manifest` that is a struct: `b` and its bytes.
fn first_struct(manifest: &str) -> Option<usize> {
    let mut kinds = manifest
        .lines()
        .filter_map(|l| l.strip_prefix("param ")?.split(' ').nth(1));
    kinds.position(|k| {
        k.strip_prefix('b')
            .is_some_and(|n| n.parse::<u32>().is_ok())
    })
}

/// The numbers that the pinned cuBLASLt was measured to ask (`std/devices/h100/tests/pins.rs`) are
/// those of each server: they open that one library.
#[test]
fn every_server_asks_the_matrix_library_what_was_measured() {
    for (of, p, _) in servers() {
        let same = |a: &Pins| {
            (
                a.matrix_library,
                a.matrix_operand,
                a.matrix_workspace,
                a.runtime,
            )
        };
        assert_eq!(same(&p), same(&pins::H100), "{of}");
    }
}
