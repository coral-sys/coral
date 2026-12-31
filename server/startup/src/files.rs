//! The files that a target opens, read as bytes. Nothing here decides whether they are right: the
//! checked startup hashes the same bytes that it then uses, against its own pins. A file that
//! cannot be read is refused by its path.
use crate::{Files, CardKernels};
use coral_plan_schema::data::DeploymentWire;
use coral_plan_schema::config::ConfigValue;
use coral_plan_schema::open::{FileGroup, NamedFile};
use coral_plan_schema::read_config::read_config;
use coral_plan_schema::token_step::CheckpointTensor;
use coral_server_command::{hex, Options};
use std::collections::{BTreeMap, BTreeSet};
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

/// The group of the kernels' manifests, under the name that startup pins it by.
pub const MANIFESTS: &str = "kernel manifests";
/// The group of the kernels' code objects, under the name that startup pins it by.
pub const OBJECTS: &str = "code objects";

/// The value of option `name`. Refused, by that name, if it was not given.
pub(crate) fn needed(options: &Options<'_>, name: &str) -> Result<PathBuf, String> {
    options
        .get(name)
        .map(PathBuf::from)
        .ok_or_else(|| format!("{name} <path> is needed"))
}

/// Turns an I/O error into a message that names `path`.
pub(crate) fn at(path: &Path) -> impl Fn(std::io::Error) -> String + '_ {
    move |e| format!("{}: {e}", path.display())
}

/// Every file of `dir` whose name ends in `suffix`, sorted by name.
pub fn named_files(dir: &Path, suffix: &str) -> Result<Vec<NamedFile>, String> {
    files_where(dir, |name| name.ends_with(suffix))
}

/// The files that `from` names. `kernels` is the directory of `--kernels`.
pub(crate) fn files_of(
    from: &Files,
    kernels: &Path,
    options: &Options<'_>,
) -> Result<Vec<NamedFile>, String> {
    match from {
        Files::Folder(dir) => named_files(&kernels.join(dir), ".manifest"),
        Files::CommittedList(list) => at_paths(list, kernels),
        Files::Listed { list, root } => listed_files(&kernels.join(list), &needed(options, root)?),
    }
}

/// The files whose paths under `root` are the second word of each line of `list`, in its order,
/// each under its file name alone. Lines that begin with `#` are skipped. Refused: a line without a
/// path, and two files of one name, which the group's digest could not tell apart.
fn at_paths(list: &str, root: &Path) -> Result<Vec<NamedFile>, String> {
    let mut files: Vec<NamedFile> = vec![];
    for line in list.lines().filter(|l| !l.starts_with('#')) {
        let path = line
            .split(' ')
            .nth(1)
            .ok_or_else(|| format!("the list of files: `{line}` names no path"))?;
        let name = path.rsplit('/').next().unwrap_or(path).to_string();
        if files.iter().any(|f| f.name == name) {
            return Err(format!("the list of files: two are named {name}"));
        }
        let from = root.join(path);
        files.push(NamedFile {
            name,
            bytes: std::fs::read(&from).map_err(at(&from))?,
        });
    }
    Ok(files)
}

impl CardKernels {
    /// **The code objects of the kernels that `plan` launches**, over all its GPUs, by file name:
    /// one for each `<entry>.manifest` of `manifests` whose launch digest a launch names. So a GPU
    /// loads the plan's kernels and no others of the table. A launch that gets no object here is
    /// reported by [`CardKernels::kernels_not_in`].
    pub fn objects_of(&self, plan: &DeploymentWire, manifests: &[NamedFile]) -> BTreeSet<String> {
        let launches = plan
            .contracts
            .iter()
            .flat_map(|c| &c.events)
            .flat_map(|e| &e.launches);
        let named: BTreeSet<String> = launches.map(|l| hex(&l.digest)).collect();
        let of_plan: BTreeSet<&str> = self
            .digests
            .iter()
            .filter(|(_, d)| named.contains(*d))
            .map(|(e, _)| *e)
            .collect();
        let entries = manifests
            .iter()
            .filter_map(|m| m.name.strip_suffix(".manifest"));
        entries
            .filter(|e| of_plan.contains(e))
            .map(|e| format!("{e}{}", self.object_suffix))
            .collect()
    }

    /// **The kernels that `plan` launches on the devices `device_ids` and that `files` does not
    /// bring**, a phrase for each, by name. `files` are the target's groups, with the kernels'
    /// manifests and code objects among them ([`MANIFESTS`], [`OBJECTS`]). A launch finds its
    /// kernel by the launch digest, which several entries of the table may share. One of them is
    /// enough: a kernel with its manifest and its object, or a product of the vendor's library with
    /// its manifest. Copies are left out, since they run no kernel, and so are collectives, whose
    /// library is given by options of its own.
    ///
    /// Nothing rests on this check. The checked startup refuses each of these launches too, but
    /// only after the checkpoint was read and hashed, and it names the launch by numbers and not by
    /// the kernel's name.
    pub fn kernels_not_in(
        &self,
        plan: &DeploymentWire,
        device_ids: &[u64],
        files: &[FileGroup],
    ) -> Vec<String> {
        let mut entries: BTreeMap<&str, Vec<&str>> = BTreeMap::new();
        for (entry, digest) in self.digests {
            entries.entry(digest).or_default().push(entry);
        }
        let named = |wanted: &dyn Fn(&str) -> bool, suffix: &str| -> BTreeSet<&str> {
            let of = files
                .iter()
                .filter(|g| wanted(&g.name))
                .flat_map(|g| &g.files);
            of.filter_map(|f| f.name.rsplit('/').next()?.strip_suffix(suffix))
                .collect()
        };
        let kernels = named(&|g| g == MANIFESTS, ".manifest");
        let objects = named(&|g| g == OBJECTS, self.object_suffix);
        let products = named(&|g| g != MANIFESTS && g != OBJECTS, ".manifest");
        let launches = plan
            .contracts
            .iter()
            .flat_map(|c| &c.events)
            .flat_map(|e| &e.launches);
        let asked: BTreeSet<&[u8]> = launches
            .filter(|l| device_ids.contains(&l.device) && l.peer.is_none() && l.comm.is_none())
            .map(|l| l.digest.as_slice())
            .collect();
        let why = |digest: &[u8]| {
            let digest = hex(digest);
            let Some(of) = entries.get(digest.as_str()) else {
                return Some(format!(
                    "the launch digest {digest}: no kernel of the target's table has it"
                ));
            };
            if of
                .iter()
                .any(|e| products.contains(e) || (kernels.contains(e) && objects.contains(e)))
            {
                return None;
            }
            Some(match of.iter().find(|e| kernels.contains(*e)) {
                Some(e) => format!(
                    "{e}: a list names it, and {e}{} is not in the directory of --objects",
                    self.object_suffix
                ),
                None => format!(
                    "{}: its object was left out: no list names it",
                    of.join(" or ")
                ),
            })
        };
        asked.into_iter().filter_map(why).collect()
    }
}

/// Every file of `dir` whose name `wanted` accepts, sorted by name. No other file is read.
pub(crate) fn files_where(
    dir: &Path,
    wanted: impl Fn(&str) -> bool,
) -> Result<Vec<NamedFile>, String> {
    let mut files = vec![];
    for e in std::fs::read_dir(dir).map_err(at(dir))? {
        let e = e.map_err(at(dir))?;
        let name = e.file_name().to_string_lossy().into_owned();
        if wanted(&name) {
            files.push(NamedFile {
                name,
                bytes: std::fs::read(e.path()).map_err(at(&e.path()))?,
            });
        }
    }
    files.sort_by(|a, b| a.name.cmp(&b.name));
    Ok(files)
}

/// The files that `list` names, in its order, read under `root`. The list (a line `<path>
/// <SHA-256>` for each file) only says what to read: startup pins the paths, their order and the
/// bytes.
pub(crate) fn listed_files(list: &Path, root: &Path) -> Result<Vec<NamedFile>, String> {
    let text = std::fs::read_to_string(list).map_err(at(list))?;
    let one = |line: &str| {
        let (path, _) = line
            .split_once(' ')
            .ok_or_else(|| format!("{}: `{line}` is no file line", list.display()))?;
        let from = root.join(path);
        Ok(NamedFile {
            name: path.to_string(),
            bytes: std::fs::read(&from).map_err(at(&from))?,
        })
    };
    text.lines().map(one).collect()
}

pub(crate) fn length(path: &Path, n: u64) -> Result<usize, String> {
    usize::try_from(n).map_err(|e| format!("{}: {e}", path.display()))
}

/// Opens the checkpoint file at `path` and reads its header. Returns the file, positioned behind
/// the header; the header with the 8 bytes that give its length; and how many bytes follow.
pub(crate) fn after_header(path: &Path) -> Result<(File, Vec<u8>, u64), String> {
    let mut file = File::open(path).map_err(at(path))?;
    let size = file.metadata().map_err(at(path))?.len();
    let mut word = [0; 8];
    file.read_exact(&mut word).map_err(at(path))?;
    let cut = u64::from_le_bytes(word)
        .checked_add(8)
        .filter(|n| *n <= size);
    let cut =
        cut.ok_or_else(|| format!("{}: its header is longer than the file", path.display()))?;
    let mut header = vec![0; length(path, cut)?];
    header[..8].copy_from_slice(&word);
    file.read_exact(&mut header[8..]).map_err(at(path))?;
    Ok((file, header, size - cut))
}

/// **The bytes of `tensor`, which one checkpoint file of `dir` holds as 16-bit brain floats**, for
/// `coral pin`. Nothing is pinned yet. Of the other files only the headers are read. Refused: no
/// file has it or two do, it has another format or shape, or its bytes lie outside the file.
pub(crate) fn bf16_tensor(dir: &Path, tensor: &CheckpointTensor) -> Result<Vec<u8>, String> {
    let CheckpointTensor { name, shape } = tensor;
    let mut found = None;
    for e in std::fs::read_dir(dir).map_err(at(dir))? {
        let path = e.map_err(at(dir))?.path();
        if path.extension().is_none_or(|e| e != "safetensors") {
            continue;
        }
        let (file, header, rest) = after_header(&path)?;
        let mut entries = read_config(&header[8..])
            .map_err(|e| format!("{}: its header: {e:?}", path.display()))?;
        let mut of = |part: &str| entries.get(&format!("{name}.{part}")).cloned();
        let Some(dtype) = of("dtype") else { continue };
        let numbers = |list: Option<ConfigValue>| {
            let Some(ConfigValue::List(list)) = list else {
                return None;
            };
            let one = |v| {
                if let ConfigValue::Int(n) = v {
                    u64::try_from(n).ok()
                } else {
                    None
                }
            };
            list.into_iter().map(one).collect::<Option<Vec<u64>>>()
        };
        if dtype != ConfigValue::Text("BF16".into()) || numbers(of("shape")).as_ref() != Some(shape)
        {
            return Err(format!(
                "{}: {name} is not of 16-bit brain floats in the shape {shape:?}",
                path.display()
            ));
        }
        let range =
            numbers(of("data_offsets")).filter(|r| r.len() == 2 && r[0] <= r[1] && r[1] <= rest);
        let range =
            range.ok_or_else(|| format!("{}: {name} lies outside the file", path.display()))?;
        if found
            .replace((
                path,
                file,
                header.len() as u64 + range[0],
                range[1] - range[0],
            ))
            .is_some()
        {
            return Err(format!("{name}: two files of {} have it", dir.display()));
        }
    }
    let (path, mut file, from, len) =
        found.ok_or_else(|| format!("{name}: no file of {} has it", dir.display()))?;
    let mut bytes = vec![0; length(&path, len)?];
    file.seek(SeekFrom::Start(from)).map_err(at(&path))?;
    file.read_exact(&mut bytes).map_err(at(&path))?;
    Ok(bytes)
}

#[cfg(test)]
mod tests {
    use super::*;
    use coral_plan_schema::data::{
        AffineWire, ContractWire, EventWire, GraphWire, HistoryWire, LaunchWire, LinearWire,
        PolicyWire,
    };

    /// A checkpoint file with the header `json`, followed by `data`.
    fn checkpoint_file(json: &str, data: &[u8]) -> Vec<u8> {
        [
            &(json.len() as u64).to_le_bytes()[..],
            json.as_bytes(),
            data,
        ]
        .concat()
    }

    /// **A tensor is found by its name in whichever file has it**, at its own place there. Refused
    /// by its name: one that no file has or two have, one of another format or shape, and one that
    /// lies past the file's end. A file that is not a checkpoint file is ignored.
    #[test]
    fn a_tensor_is_read_from_the_file_that_has_it() -> Result<(), String> {
        let dir =
            std::env::temp_dir().join(format!("coral-serve-boot-tensor-{}", std::process::id()));
        std::fs::create_dir_all(&dir).map_err(at(&dir))?;
        let put = |name: &str, json: &str, data: &[u8]| {
            std::fs::write(dir.join(name), checkpoint_file(json, data)).map_err(at(&dir))
        };
        let entry = |name: &str, dtype: &str, range: &str| {
            format!(r#""{name}":{{"dtype":"{dtype}","shape":[2,1],"data_offsets":{range}}}"#)
        };
        put(
            "a.safetensors",
            &format!("{{{}}}", entry("other", "BF16", "[0,4]")),
            b"othr",
        )?;
        let two = format!(
            r#"{{"__metadata__":{{"format":"pt"}},{},{}}}"#,
            entry("x", "F32", "[0,8]"),
            entry("w.weight", "BF16", "[8,12]")
        );
        put("b.safetensors", &two, b"--------this")?;
        std::fs::write(dir.join("notes.txt"), "no checkpoint file").map_err(at(&dir))?;
        let of = |name: &str, shape: &[u64]| {
            bf16_tensor(
                &dir,
                &CheckpointTensor {
                    name: name.to_string(),
                    shape: shape.to_vec(),
                },
            )
        };
        let refused = |name: &str, shape: &[u64], why: &str| {
            let said = of(name, shape).expect_err(why);
            assert!(said.contains(name) && said.contains(why), "{said}");
        };
        assert_eq!(of("w.weight", &[2, 1]), Ok(b"this".to_vec()));
        assert_eq!(of("other", &[2, 1]), Ok(b"othr".to_vec()));
        refused("w", &[2, 1], "no file of");
        refused("x", &[2, 1], "is not of 16-bit brain floats");
        refused("w.weight", &[1, 2], "in the shape [1, 2]");
        put(
            "c.safetensors",
            &format!("{{{}}}", entry("w.weight", "BF16", "[0,4]")),
            b"twin",
        )?;
        refused("w.weight", &[2, 1], "two files of");
        for range in ["[0,5]", "[3,2]", "[-1,3]", "[0]"] {
            put(
                "c.safetensors",
                &format!("{{{}}}", entry("y", "BF16", range)),
                b"four",
            )?;
            refused("y", &[2, 1], "lies outside the file");
        }
        std::fs::remove_dir_all(&dir).map_err(at(&dir))
    }

    /// **A launch whose kernel no file brings is reported by the kernel's name.** One entry of a
    /// digest is enough, and a library's product needs no object. Planted: each file taken away in
    /// turn, so that an object lacks its manifest and a manifest its object. Controls: a copy, a
    /// collective and a launch on the host are not asked for.
    #[test]
    fn a_kernel_that_no_file_brings_is_named() {
        const TABLE: CardKernels = CardKernels {
            manifests: Files::CommittedList(""),
            digests: &[
                ("add_v1", "01"),
                ("add_v2", "01"),
                ("norm", "02"),
                ("product", "03"),
            ],
            object_suffix: ".cubin",
        };
        let launch = |digest: u8, device, peer, comm| LaunchWire {
            kernel: 0,
            rank: 0,
            device,
            digest: vec![digest],
            grid: vec![],
            block: vec![],
            peer,
            args: vec![],
            comm,
        };
        let plan = |launches: Vec<LaunchWire>| {
            let event = EventWire {
                launches,
                preds: vec![],
                reads: vec![],
                writes: vec![],
                int_pre: vec![],
                int_post: vec![],
            };
            let hist = HistoryWire {
                pad: None,
                padded: vec![],
            };
            let g1 = GraphWire {
                nodes: vec![],
                kinds: vec![],
                laws: vec![],
                parts: vec![],
                stages: vec![],
                lens: vec![],
                hist,
            };
            let items = AffineWire {
                linear: LinearWire {
                    constant: 1,
                    terms: vec![],
                    stride_terms: vec![],
                },
                words: vec![],
            };
            let contracts = vec![ContractWire {
                events: vec![event],
                items,
                inputs: vec![],
                body: vec![],
                outputs: vec![],
            }];
            let policy = PolicyWire {
                ops: vec![],
                codecs: vec![],
                decode: vec![],
                laws: vec![],
                parts: vec![],
            };
            DeploymentWire {
                policy,
                devices: vec![],
                reference_graph: g1,
                cert: vec![],
                contracts,
                plans: vec![],
            }
        };
        let files = |manifests: &[&str], objects: &[&str], picks: &[&str]| {
            let group = |name: &str, of: &[&str]| {
                let file = |n: &&str| NamedFile {
                    name: n.to_string(),
                    bytes: vec![],
                };
                FileGroup {
                    name: name.to_string(),
                    files: of.iter().map(file).collect(),
                }
            };
            [
                group(MANIFESTS, manifests),
                group(OBJECTS, objects),
                group("pick manifests", picks),
            ]
        };
        let all = plan(vec![
            launch(1, 1, None, None),
            launch(2, 1, None, None),
            launch(3, 1, None, None),
            launch(7, 1, Some(0), None),
            launch(8, 1, None, Some(0)),
            launch(9, 0, None, None),
        ]);
        let (add, norm, product) = ("add_v2.manifest", "norm.manifest", "product.manifest");
        let (add_code, norm_code) = ("add_v2.cubin", "norm.cubin");
        let lacking = |manifests: &[&str], objects: &[&str], picks: &[&str]| {
            TABLE
                .kernels_not_in(&all, &[1], &files(manifests, objects, picks))
                .join("; ")
        };
        assert_eq!(
            lacking(&[add, norm], &[add_code, norm_code], &[product]),
            ""
        );
        let left_out = |of: &str| format!("{of}: its object was left out: no list names it");
        assert_eq!(
            lacking(&[norm], &[add_code, norm_code], &[product]),
            left_out("add_v1 or add_v2")
        );
        assert_eq!(lacking(&[add], &[add_code], &[product]), left_out("norm"));
        assert_eq!(
            lacking(&[add, norm], &[add_code, norm_code], &[]),
            left_out("product")
        );
        assert_eq!(
            lacking(&[add, norm], &[add_code], &[product]),
            "norm: a list names it, and norm.cubin is not in the directory of --objects"
        );
        let unknown = TABLE.kernels_not_in(
            &plan(vec![launch(9, 1, None, None)]),
            &[1],
            &files(&[], &[], &[]),
        );
        assert_eq!(
            unknown,
            ["the launch digest 09: no kernel of the target's table has it"]
        );
    }

    /// The listed files come in the list's order, not by name, and a missing one is refused by its
    /// path.
    #[test]
    fn listed_files_keep_the_lists_order() -> Result<(), String> {
        let dir =
            std::env::temp_dir().join(format!("coral-serve-boot-listed-{}", std::process::id()));
        std::fs::create_dir_all(dir.join("sub")).map_err(at(&dir))?;
        for (name, text) in [
            ("sub/b", "2"),
            ("a", "1"),
            ("list", "sub/b 00\na 11\n"),
            ("gone", "sub/c 00\n"),
        ] {
            std::fs::write(dir.join(name), text).map_err(at(&dir))?;
        }
        let file = |name: &str, bytes: &[u8]| NamedFile {
            name: name.to_string(),
            bytes: bytes.to_vec(),
        };
        assert_eq!(
            listed_files(&dir.join("list"), &dir),
            Ok(vec![file("sub/b", b"2"), file("a", b"1")])
        );
        assert!(listed_files(&dir.join("gone"), &dir).is_err_and(|e| e.contains("sub/c")));
        assert_eq!(
            named_files(&dir, "st"),
            Ok(vec![file("list", b"sub/b 00\na 11\n")])
        );
        // A list of paths: each file under its file name alone, in the list's order. A missing
        // file, a line without a path and a name that occurs twice are refused by name.
        std::fs::write(dir.join("sub/a"), "3").map_err(at(&dir))?;
        assert_eq!(
            at_paths("# kernels\nk sub/b 00\nl a 11\n", &dir),
            Ok(vec![file("b", b"2"), file("a", b"1")])
        );
        assert!(at_paths("k sub/c 00", &dir).is_err_and(|e| e.contains("sub/c")));
        assert!(at_paths("k", &dir).is_err_and(|e| e.contains("`k` names no path")));
        assert!(
            at_paths("k a 11\nl sub/a 33\n", &dir).is_err_and(|e| e.ends_with("two are named a"))
        );
        std::fs::remove_dir_all(&dir).map_err(at(&dir))
    }
}
