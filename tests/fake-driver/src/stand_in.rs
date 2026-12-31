//! **Stand-in files of an MI210 for startup on the fake GPU** ([`make`]), made in memory from the
//! kernel table of the checkout alone: a file of a few bytes for each code object, ROCm closure
//! file and hipBLASLt file that the table's lists name, and each manifest with its stand-in's
//! digest in place of the pin. A code object's stand-in is an ELF with the metadata note alone,
//! whose argument sizes are its manifest's `abi` lines. [`StandIn::pins`] are the pins of these
//! sets.
//!
//! A launch digest covers its code object's (or library's) digest, so a plan's launches are renamed
//! to match ([`StandIn::rename`]), and the renamed plan's contracts are declared by made-up kernels
//! ([`declare`]). The kernels, their shapes, arguments, grids and order stay the served plans'. It
//! says nothing about a kernel, a weight or a pin of the repository.
use coral_backend_gpu::files::{kernel_files, ObjectKind};
use coral_backend_gpu::table::{kernel_digest, pick_parts};
use coral_ffi_fakes::cuda::{accept, Main, Product};
use coral_backend_gpu_init::Pins;
use coral_plan_verifier::from_wire::deployment_of;
use coral_plan_schema::data::{DeploymentWire, DeviceKindWire, LaunchWire};
use coral_plan_schema::open::{NamedFile, OpenConfig};
use coral_plan_schema::origin::DeclarationOriginWire;
use coral_server_startup::Application;
use coral_tcb::digest::sha256;
use coral_plan_ir::plugin::kernels::KernelDeclarations;
use coral_test_plans::card_kernels::{launched_as, OfCard};
use coral_test_plans::made_up;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::path::Path;

/// The same pins again.
#[must_use]
pub fn copy_of(pins: &Pins) -> Pins {
    Pins { ..*pins }
}

/// **Puts the kernels of `c`'s plans among the made-up ones** ([`made_up::Kernels`]), with the
/// origins that name them in `c`: the plans launch stand-ins, at widths that no kernel has, so no
/// target's own declarations have their contracts. To be called once the launches have the
/// stand-ins' digests.
///
/// # Errors
/// As [`origins_that_may_run`].
pub fn declare(c: &mut OpenConfig) -> Result<(), String> {
    c.declaration_origins = origins_that_may_run(&c.plan, &c.declaration_origins)?;
    Ok(())
}

/// **How the kernels that a program's root names are declared to its start**, whose launches have
/// the digests of `made` already.
pub trait OverStandIns {
    /// What a start says of them, where it says what stands in for a real one.
    const WHAT: &'static str;

    /// Leaves in `c` the origins that these kernels know.
    ///
    /// # Errors
    /// As [`declare`], or a second start of one process.
    fn declare(made: &StandIn, c: &mut OpenConfig) -> Result<(), String>;
}

impl OverStandIns for made_up::Kernels {
    const WHAT: &'static str =
        "kernels declared by the plans' own contracts, weights of zeros and small widths";

    fn declare(_: &StandIn, c: &mut OpenConfig) -> Result<(), String> {
        declare(c)
    }
}

/// The plans' own origins stay: the card's table is asked by them, as at a real start.
impl<K: KernelDeclarations> OverStandIns for OfCard<K> {
    const WHAT: &'static str = "the card's own kernels launched as stand-ins of their code, weights of zeros and few layers";

    fn declare(made: &StandIn, _: &mut OpenConfig) -> Result<(), String> {
        launched_as(made.digests.clone())
    }
}

/// **The origins that name the contracts of `plan` among the made-up kernels**, which are put
/// there; `named`: the kernel that the planner names for each.
///
/// **Whether a kernel may run at all, the real card's table says** (`not_let_run`), and not the
/// plans: one that it refuses gets no origin here, so startup refuses the start for it as a real
/// one is refused, and its name is printed.
///
/// # Errors
/// As [`made_up::origins`].
pub fn origins_that_may_run(
    plan: &DeploymentWire,
    named: &[Option<DeclarationOriginWire>],
) -> Result<Vec<Option<DeclarationOriginWire>>, String> {
    let refused = not_let_run(plan, named)?;
    let mut origins = made_up::origins(&deployment_of(plan.clone()))?;
    for (at, what) in refused {
        eprintln!("the card's own table lets no such kernel run: contract {at}, {what}");
        origins[at] = None;
    }
    Ok(origins)
}

/// **The contracts that the plans of `plan` run and that the real card has no kernel for**, each
/// with the kernel that the planner names: the question of a real startup, asked of the same table
/// (`declared` of the H100's or the MI210's kernels) by the name, the row and the sizes. That the
/// launches are that kernel's is not asked, for these are stand-ins at widths of their own. A
/// contract that is among the made-up kernels already was asked before.
fn not_let_run(
    plan: &DeploymentWire,
    named: &[Option<DeclarationOriginWire>],
) -> Result<Vec<(usize, String)>, String> {
    let run: BTreeSet<u64> = plan
        .plans
        .iter()
        .flat_map(|p| &p.units)
        .map(|u| u.contract.0)
        .collect();
    let mut out = vec![];
    for at in run {
        let at = usize::try_from(at).map_err(|e| e.to_string())?;
        let contract = plan.contracts.get(at).ok_or("a unit without a contract")?;
        let on = |l: &LaunchWire| match (
            &l.peer,
            plan.devices
                .get(usize::try_from(l.device).ok()?)
                .map(|d| &d.kind),
        ) {
            (None, Some(DeviceKindWire::Device { backend })) => Some(backend.clone()),
            _ => None,
        };
        let Some(backend) = contract
            .events
            .iter()
            .flat_map(|e| &e.launches)
            .find_map(on)
        else {
            continue;
        };
        let table = if backend.starts_with("cuda") {
            coral_kernel_h100::declared::declared
        } else {
            coral_kernel_mi210::declared::declared
        };
        match named.get(at).and_then(Option::as_ref) {
            None => out.push((at, "without an origin".to_string())),
            Some(o) if made_up::is_made_up(o) || table(&o.name, o.variant, &o.sizes).is_some() => {}
            Some(o) => out.push((
                at,
                format!("`{}`, variant {}, at {:?}", o.name, o.variant, o.sizes),
            )),
        }
    }
    Ok(out)
}

/// **Gives one kernel launch of `plan` the code of another kernel**, for a test that plants it: the
/// launch is as good a launch as before, and the file that it now names is there. What refuses it
/// is that no kernel is declared so. The first launch whose arguments are as many as those of a
/// later one with other code; `named`: the first with this digest.
///
/// # Errors
/// No two such launches.
pub fn other_code(plan: &mut DeploymentWire, named: Option<&[u8]>) -> Result<(), String> {
    let kernel =
        |l: &LaunchWire| l.peer.is_none() && l.comm.is_none() && l.digest.iter().any(|b| *b != 0);
    let mut all = plan
        .contracts
        .iter_mut()
        .flat_map(|c| &mut c.events)
        .flat_map(|e| &mut e.launches)
        .collect::<Vec<_>>();
    all.retain(|l| kernel(l));
    let pair = (0..all.len())
        .filter(|at| named.is_none_or(|d| all[*at].digest == d))
        .find_map(|at| {
            let other = all
                .iter()
                .find(|l| l.digest != all[at].digest && l.args.len() == all[at].args.len())?;
            Some((at, other.digest.clone()))
        });
    let (at, digest) = pair.ok_or("no two kernels with as many arguments")?;
    all[at].digest = digest;
    Ok(())
}

/// The kernel table of the checkout this was built from.
pub const KERNELS: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../std/kernels/mi210/kernels"
);

/// **What the stand-in files and the small model take from a kind of GPU.**
#[derive(Clone, Copy)]
pub struct StandInCard {
    /// The target that serves on it: its constants, its pages and the ending of its code objects.
    pub target: Application,
    /// What its code objects are files of.
    kind: ObjectKind,
    /// The stand-in code object of a symbol, from its manifest and the pin that it stands for.
    object: fn(&str, &str, &str) -> Result<Vec<u8>, String>,
    /// The digest by which a pick names the matrix library of these files.
    library: fn(&[NamedFile]) -> [u8; 32],
    /// The names of the collective library's files.
    collective: [&'static str; 2],
    /// The band table in the pins of its targets, but for a target that has another.
    bands: Option<&'static str>,
}

/// The MI210. A pick names its library by the digest of its list.
pub const MI210: StandInCard = StandInCard {
    target: coral_llama31_mi210::MI210,
    kind: ObjectKind::Hsaco,
    object: code_object,
    library: |files| sha256(list(files).as_bytes()),
    collective: coral_backend_hip::rccl::LIBRARY_SET,
    bands: coral_device_mi210::pins::MI210.bands,
};

/// The H100. A code object is a line of text with a zero after it, as the loader takes a text; the
/// fake driver reads none. A pick names its library, one file, by that file's own digest.
pub const H100: StandInCard = StandInCard {
    target: coral_llama31_h100::H100,
    kind: ObjectKind::Cubin,
    object: |symbol, _, pin| Ok(format!("stand-in for {symbol} {pin}\n\0").into_bytes()),
    library: |files| files.first().map_or([0; 32], |f| sha256(&f.bytes)),
    collective: coral_backend_cuda::nccl::LIBRARY_SET,
    bands: coral_device_h100::pins::H100.bands,
};

/// The stand-in files, each set in the order its list has.
pub struct StandIn {
    /// The code objects' manifests.
    pub kernel_manifests: Vec<NamedFile>,
    /// The tables of the kernels' structs, as the kernel table has them. An MI210 has none.
    pub struct_tables: Vec<NamedFile>,
    /// The code objects.
    pub objects: Vec<NamedFile>,
    /// The picks' manifests.
    pub pick_manifests: Vec<NamedFile>,
    /// The ROCm closure.
    pub runtime_files: Vec<NamedFile>,
    /// The hipBLASLt tree.
    pub matrix_files: Vec<NamedFile>,
    /// The collective library and its tuner, for several GPUs. No launch digest is made from their
    /// stand-ins: a collective keeps the served one's.
    pub collective_files: Vec<NamedFile>,
    /// The band table that its pins name.
    pub bands: Option<&'static str>,
    /// Each launch digest of the served tables, and the one of its stand-in.
    digests: BTreeMap<Vec<u8>, Vec<u8>>,
    /// The algorithm of each pick, and the most workspace that it may ask for.
    algorithms: Vec<([u64; 8], u64)>,
}

/// The list of `files`, a line `<name> <SHA-256 in hex>` each: what one pin is the digest of.
pub fn list(files: &[NamedFile]) -> String {
    files.iter().fold(String::new(), |mut out, f| {
        // Writing to a string does not fail.
        let _ok = writeln!(out, "{} {}", f.name, hex(&sha256(&f.bytes)));
        out
    })
}

fn hex(d: &[u8]) -> String {
    d.iter().map(|b| format!("{b:02x}")).collect()
}

pub(crate) fn read(path: &Path) -> Result<String, String> {
    std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))
}

/// The manifests in `dir`: each file's name and text, in name order.
pub(crate) fn manifests(dir: &Path) -> Result<Vec<(String, String)>, String> {
    let files = std::fs::read_dir(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    let mut out = vec![];
    for f in files {
        let name = f
            .map_err(|e| e.to_string())?
            .file_name()
            .to_string_lossy()
            .into_owned();
        if name.ends_with(".manifest") {
            out.push((name.clone(), read(&dir.join(name))?));
        }
    }
    out.sort();
    Ok(out)
}

/// The rest of the one line of `text` that starts with `key` and a space.
pub(crate) fn line<'a>(text: &'a str, key: &str) -> Result<&'a str, String> {
    text.lines()
        .find_map(|l| l.strip_prefix(key)?.strip_prefix(' '))
        .ok_or(format!("a manifest without {key}"))
}

/// **The stand-ins for kernel table `from`.**
///
/// # Errors
/// The table is not as this reads it: which file, and why.
pub fn make(from: &Path) -> Result<StandIn, String> {
    make_with(from, usize::MAX, |pick| pick.to_string())
}

/// [`make`], with the text of each pick's manifest as `pick` changes it (another model's matrices,
/// say), and a hipBLASLt tree of at most `library` files: each open device holds every file of the
/// tree open.
///
/// # Errors
/// As [`make`].
pub fn make_with(
    from: &Path,
    library: usize,
    pick: impl Fn(&str) -> String,
) -> Result<StandIn, String> {
    let of_library = read(&from.join("hipblaslt/library-files"))?;
    let table = TableTexts {
        kernels: manifests(&from.join("gfx90a/manifests"))?,
        struct_tables: vec![],
        picks: manifests(&from.join("hipblaslt/manifests"))?,
        runtime: read(&from.join("rocm/closure-files"))?,
        matrix_library: of_library
            .lines()
            .take(library)
            .map(|l| format!("{l}\n"))
            .collect(),
    };
    table.stand_ins(MI210, pick)
}

/// A kernel table, read: each file by its name and text.
pub struct TableTexts {
    /// The code objects' manifests.
    pub kernels: Vec<(String, String)>,
    /// The tables of their structs.
    pub struct_tables: Vec<(String, String)>,
    /// The picks' manifests.
    pub picks: Vec<(String, String)>,
    /// The list of the runtime's files, a line `<path> <SHA-256>` each.
    pub runtime: String,
    /// The list of the matrix library's.
    pub matrix_library: String,
}

impl TableTexts {
    /// The stand-ins for this table on `card`, each pick's text as `pick` changes it.
    ///
    /// # Errors
    /// As [`make`].
    pub fn stand_ins(
        self,
        card: StandInCard,
        pick: impl Fn(&str) -> String,
    ) -> Result<StandIn, String> {
        let (mut digests, mut algorithms) = (BTreeMap::new(), vec![]);

        let (mut kernel_manifests, mut objects) = (vec![], vec![]);
        let named = |(name, text): (String, String)| NamedFile {
            name,
            bytes: text.into_bytes(),
        };
        let struct_tables: Vec<NamedFile> = self.struct_tables.into_iter().map(named).collect();
        let mut pins = BTreeMap::new();
        for (name, text) in self.kernels {
            let old = line(&text, "code-sha256")?;
            let bytes = (card.object)(line(&text, "symbol")?, &text, old)?;
            let new = hex(&sha256(&bytes));
            let renamed =
                text.replace(&format!("code-sha256 {old}"), &format!("code-sha256 {new}"));
            let ending = card.target.card.kernels.object_suffix;
            objects.push(NamedFile {
                name: format!("{}{ending}", line(&text, "entry")?),
                bytes,
            });
            kernel_manifests.push(NamedFile {
                name,
                bytes: renamed.into_bytes(),
            });
            pins.insert(new, old.to_string());
        }
        let pairs = |fs: &[NamedFile]| {
            fs.iter()
                .map(|f| (f.name.clone(), f.bytes.clone()))
                .collect::<Vec<_>>()
        };
        let kernels = kernel_files(
            card.kind,
            &pairs(&kernel_manifests),
            &pairs(&struct_tables),
            pairs(&objects),
        )
        .map_err(|e| format!("{}: {:?}", e.manifest, e.why))?
        .kernels;
        for k in &kernels {
            let mut served = k.clone();
            served.code_sha256 = unhex(
                pins.get(&hex(&k.code_sha256))
                    .ok_or("a kernel of no manifest")?,
            )?;
            let digest = |k| kernel_digest(k).ok_or("a kernel without a launch digest");
            digests.insert(digest(&served)?.to_vec(), digest(k)?.to_vec());
        }

        let tree = |list: &str| -> Result<Vec<NamedFile>, String> {
            let one = |l: &str| {
                let (path, pin) = l
                    .split_once(' ')
                    .ok_or(format!("{l}: a line without a pin"))?;
                Ok(NamedFile {
                    name: path.to_string(),
                    bytes: format!("stand-in for {path} {pin}\n").into_bytes(),
                })
            };
            list.lines().map(one).collect()
        };
        let (runtime_files, matrix_files) = (tree(&self.runtime)?, tree(&self.matrix_library)?);

        let library = hex(&(card.library)(&matrix_files));
        let mut pick_manifests = vec![];
        for (name, text) in self.picks {
            let old = line(&text, "code-sha256")?;
            let renamed = text.replace(
                &format!("code-sha256 {old}"),
                &format!("code-sha256 {library}"),
            );
            let bytes = pick(&renamed).into_bytes();
            let (was, is) = (pick_parts(text.as_bytes())?, pick_parts(&bytes)?);
            algorithms.push((is.algo, is.max_workspace));
            digests.insert(was.digest.to_vec(), is.digest.to_vec());
            pick_manifests.push(NamedFile { name, bytes });
        }
        let collective_files = card
            .collective
            .map(|name| NamedFile {
                name: name.to_string(),
                bytes: format!("stand-in for {name}\n").into_bytes(),
            })
            .into();
        Ok(StandIn {
            kernel_manifests,
            struct_tables,
            objects,
            pick_manifests,
            runtime_files,
            matrix_files,
            collective_files,
            bands: card.bands,
            digests,
            algorithms,
        })
    }
}

impl StandIn {
    /// **From now on the fake cuBLASLt takes these picks.** A captured product of one is one
    /// kernel, on plain edges: made up, so nothing here is about the algorithm that the real
    /// library takes, a product of several nodes, or the edges that it makes.
    pub fn accept(&self) {
        for (algo, _) in &self.algorithms {
            // The fake knows a product by its algorithm alone, so one of several picks asks for the
            // least that one of them allows.
            let least = self
                .algorithms
                .iter()
                .filter(|a| a.0 == *algo)
                .map(|a| a.1)
                .min()
                .unwrap_or(0);
            let kernel = Main {
                grid: [2, 64, 1],
                shared: 164_292,
            };
            accept(
                *algo,
                Product::One(kernel),
                usize::try_from(least).unwrap_or(usize::MAX),
            );
        }
    }

    /// The pins of these sets, in place of the MI210's.
    pub fn pins(&self) -> Pins {
        let pin = |files: &[NamedFile]| sha256(list(files).as_bytes());
        Pins {
            kernel_manifests: pin(&self.kernel_manifests),
            pick_manifests: pin(&self.pick_manifests),
            runtime: pin(&self.runtime_files),
            matrix_library: pin(&self.matrix_files),
            matrix_operand: 1,
            matrix_workspace: 1,
            collective_library: Some(pin(&self.collective_files)),
            bands: self.bands,
            struct_tables: (!self.struct_tables.is_empty()).then(|| pin(&self.struct_tables)),
        }
    }

    /// **Gives each launch of `plan` the digest of its stand-in.** A launch of nothing made here (a
    /// copy, host code, a collective) keeps its own.
    pub fn rename(&self, plan: &mut DeploymentWire) {
        for l in plan
            .contracts
            .iter_mut()
            .flat_map(|c| &mut c.events)
            .flat_map(|e| &mut e.launches)
        {
            if let Some(d) = self.digests.get(&l.digest) {
                l.digest.clone_from(d);
            }
        }
    }

    /// **Gives the first kernel, by its manifest's name, that is launched as one of `served` a
    /// manifest that says it was built for `cluster`.** Its launches in a plan get the new launch
    /// digest by [`StandIn::rename`]. Made up: the served kernel was built for no cluster. Gives
    /// the manifest's name.
    ///
    /// # Errors
    /// No kernel is launched so, or the new manifest is not taken.
    pub fn built_for(
        &mut self,
        card: &StandInCard,
        served: &BTreeSet<Vec<u8>>,
        cluster: [u32; 3],
    ) -> Result<String, String> {
        let pairs = |fs: &[NamedFile]| {
            fs.iter()
                .map(|f| (f.name.clone(), f.bytes.clone()))
                .collect::<Vec<_>>()
        };
        let (tables, objects) = (pairs(&self.struct_tables), pairs(&self.objects));
        let digests = |manifests: &[NamedFile]| -> Result<Vec<Vec<u8>>, String> {
            let read = kernel_files(card.kind, &pairs(manifests), &tables, objects.clone());
            let kernels = read
                .map_err(|e| format!("{}: {:?}", e.manifest, e.why))?
                .kernels;
            let of = |f: &NamedFile| {
                kernels
                    .iter()
                    .find(|k| k.manifest == f.name)
                    .and_then(kernel_digest)
            };
            manifests
                .iter()
                .map(|f| {
                    Ok(of(f)
                        .ok_or(format!("{}: no launch digest", f.name))?
                        .to_vec())
                })
                .collect()
        };
        let was = digests(&self.kernel_manifests)?;
        let wanted: BTreeSet<&[u8]> = served.iter().filter_map(|d| self.in_place_of(d)).collect();
        let at = was
            .iter()
            .position(|d| wanted.contains(d.as_slice()))
            .ok_or("no kernel is launched so")?;
        let file = &mut self.kernel_manifests[at];
        let text = String::from_utf8(file.bytes.clone()).map_err(|e| e.to_string())?;
        // The line stands after the shared memory's, as in the manifests that have one.
        let shared = format!("shared {}\n", line(&text, "shared")?);
        let [x, y, z] = cluster;
        file.bytes = text
            .replacen(&shared, &format!("{shared}cluster {x} {y} {z}\n"), 1)
            .into_bytes();
        let name = file.name.clone();
        let is = digests(&self.kernel_manifests)?.swap_remove(at);
        if is == was[at] {
            return Err(format!(
                "{name}: a kernel for a cluster has the launch digest of one for none"
            ));
        }
        self.digests
            .values_mut()
            .filter(|d| **d == was[at])
            .for_each(|d| d.clone_from(&is));
        Ok(name)
    }

    /// The launch digest of the stand-in for the kernel or pick that the served tables launch as
    /// `served`.
    #[must_use]
    pub fn in_place_of(&self, served: &[u8]) -> Option<&[u8]> {
        self.digests.get(served).map(Vec::as_slice)
    }
}

/// The digest `s` spells.
fn unhex(s: &str) -> Result<[u8; 32], String> {
    let bytes: Option<Vec<u8>> = (0..s.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(s.get(i..i + 2)?, 16).ok())
        .collect();
    bytes
        .and_then(|b| b.try_into().ok())
        .ok_or(format!("{s}: not a SHA-256"))
}

/// **The stand-in code object of `symbol`**: a 64-bit ELF whose one section is the AMDGPU metadata
/// note, which names the kernel and gives each argument the offset and size of the manifest's `abi`
/// lines. The pin it stands for is after it.
pub fn code_object(symbol: &str, manifest: &str, pin: &str) -> Result<Vec<u8>, String> {
    let mut args = vec![];
    for l in manifest.lines().filter_map(|l| l.strip_prefix("abi ")) {
        let n = |s: Option<&str>| {
            s.and_then(|s| s.parse::<u32>().ok())
                .ok_or(format!("{symbol}: abi {l}"))
        };
        let mut words = l.split_whitespace();
        let (offset, size) = (n(words.next())?, n(words.next())?);
        args.push(map(&[
            (".size", int(size)),
            (".offset", int(offset)),
            (".value_kind", string("by_value")),
        ]));
    }
    let kernel = map(&[
        (".name", string(symbol)),
        (".args", array(length(&args), &args.concat())),
    ]);
    let desc = map(&[("amdhsa.kernels", array(1, &kernel))]);
    // The note: name and descriptor sizes, type 32 (the metadata), the name padded to 8, the
    // descriptor padded to 4.
    let mut note = [7, length(&desc), 32]
        .iter()
        .flat_map(|x| x.to_le_bytes())
        .collect::<Vec<u8>>();
    note.extend_from_slice(b"AMDGPU\0\0");
    note.extend_from_slice(&desc);
    note.resize(note.len().next_multiple_of(4), 0);
    let mut elf = [0u8; 64];
    elf[..6].copy_from_slice(b"\x7fELF\x02\x01");
    elf[0x28..0x30].copy_from_slice(&(64 + note.len() as u64).to_le_bytes());
    elf[0x3a..0x3c].copy_from_slice(&64u16.to_le_bytes());
    elf[0x3c..0x3e].copy_from_slice(&1u16.to_le_bytes());
    let mut section = [0u8; 64];
    section[4..8].copy_from_slice(&7u32.to_le_bytes());
    section[0x18..0x20].copy_from_slice(&64u64.to_le_bytes());
    section[0x20..0x28].copy_from_slice(&(note.len() as u64).to_le_bytes());
    Ok([
        &elf[..],
        &note,
        &section,
        format!("stand-in for {pin}\n").as_bytes(),
    ]
    .concat())
}

// The MessagePack forms the metadata note uses.
fn length<T>(xs: &[T]) -> u32 {
    u32::try_from(xs.len()).unwrap_or(u32::MAX)
}
fn int(x: u32) -> Vec<u8> {
    [&[0xce][..], &x.to_be_bytes()].concat()
}
fn string(x: &str) -> Vec<u8> {
    [
        &[0xdb][..],
        &length(x.as_bytes()).to_be_bytes(),
        x.as_bytes(),
    ]
    .concat()
}
fn array(count: u32, items: &[u8]) -> Vec<u8> {
    [&[0xdd][..], &count.to_be_bytes(), items].concat()
}
fn map(xs: &[(&str, Vec<u8>)]) -> Vec<u8> {
    let pairs: Vec<u8> = xs
        .iter()
        .flat_map(|(k, v)| [string(k), v.clone()].concat())
        .collect();
    [&[0xdf][..], &length(xs).to_be_bytes(), &pairs].concat()
}
