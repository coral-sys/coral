//! What the probes beside `simt_capture` share: a kernel's words and files (the RMS norm's among
//! them), seeded host values, and one statement's runs with its control.
use coral_backend_gpu::device::libs::read_pinned;
use coral_backend_gpu::device::{Gpu, KernelHandle};
use coral_backend_gpu::backend::VendorDriver;
use coral_backend_gpu::files::{kernel_files, KernelFile, ObjectKind};
use coral_runtime_plugin::plugin::pinned::PinnedFile;
use coral_backend_gpu::pack::{kernel_args, PackedArgs, Slot};
use coral_backend_gpu::table::kernel_digest;
use coral_plan_schema::data::{ContractWire, DeploymentWire};
use coral_plan_schema::ids::ParamIxWire;
use coral_runtime_plugin::plugin::backend::{PackIn, InvocationFrame};
use coral_runtime_plugin::plugin::joined::JoinedCommunicators;
use coral_runtime_plugin::plugin::resolve::{resolve, ResolvedWord};
use coral_test_plans::read::{checked, nothing};
use std::path::Path;

/// The device's id in a probe's frame.
pub const DEV: u64 = 1;
/// The norm's entry in the H100's catalog, or in the MI210's.
pub const fn norm_entry(cuda: bool) -> &'static str {
    if cuda {
        "ind_86034d73_sm90"
    } else {
        "ind_86034d73"
    }
}
/// Elements a row.
pub const WIDTH: u64 = 4096;
/// Bytes of `n` bf16 rows.
pub const fn rows_bytes(n: u64) -> u64 {
    n * WIDTH * 2
}
/// The poison byte (0xffff is a bf16 NaN; the norm of a NaN row is NaN).
pub const POISON: u8 = 0xff;

// ---------------------------------------------------------------- the norm's words

/// **The words and grid a norm of `rows` rows hands the vendor** (an H100's if `cuda`, else an
/// MI210's), its input, weight and output at the addresses `at`: the catalog's launch resolved by
/// coral-runtime-plugin's `resolve`, each word a packing slot.
pub fn norm_words(cuda: bool, rows: u64, at: [u64; 3]) -> Result<(Vec<Slot>, [u32; 3]), String> {
    let n = usize::try_from(rows).map_err(|e| e.to_string())?;
    // Its buffers: x 0, w 1, y 2.
    let c = if cuda {
        coral_kernel_h100::contracts::rows::norm::norm::variant(0, ParamIxWire(0), n)?.contract()?
    } else {
        coral_kernel_mi210::contracts::rows::norm::norm::variant(0, ParamIxWire(0), n)?
            .contract()?
    };
    launch_words(c, norm_digest(cuda)?, rows, &at)
}

/// **The words and grid of the one launch of `c`**, a contract with one parameter, its live rows,
/// and its buffers at the addresses `at`, in their order.
pub fn launch_words(
    mut c: ContractWire,
    digest: [u8; 32],
    rows: u64,
    at: &[u64],
) -> Result<(Vec<Slot>, [u32; 3]), String> {
    c.events
        .iter_mut()
        .flat_map(|e| &mut e.launches)
        .for_each(|l| (l.device, l.digest) = (DEV, digest.to_vec()));
    let c = checked(&DeploymentWire {
        contracts: vec![c],
        ..nothing()
    })
    .contracts
    .remove(0);
    let l = c
        .events
        .into_iter()
        .next()
        .and_then(|e| e.launches.into_iter().next());
    let l = l.ok_or("the contract has no launch")?;
    let frame = InvocationFrame {
        bases: at.iter().zip(0..).map(|(&a, i)| (i, DEV, a)).collect(),
        params: vec![(0, rows.cast_signed())],
    };
    let x = PackIn {
        launches: std::slice::from_ref(&l),
        frame: &frame,
    };
    let calls = resolve(&x, DEV, &JoinedCommunicators::none())
        .map_err(|u| format!("resolve: launch {} {:?}", u.launch, u.why))?;
    let [call] = calls.as_slice() else {
        return Err(format!("{} calls, not one", calls.len()));
    };
    let slots = call
        .words
        .iter()
        .map(slot_of)
        .collect::<Result<Vec<_>, _>>()?;
    match call.grid.as_slice() {
        &[a, b, c] if a > 0 && b > 0 && c > 0 => Ok((slots, [a, b, c])),
        g => Err(format!("grid {g:?}")),
    }
}

/// One resolved word as a packing slot (a pointer on this device, a scalar in its width, a null).
pub fn slot_of(w: &ResolvedWord) -> Result<Slot, String> {
    match *w {
        ResolvedWord::Ptr { device, offset } if device == DEV => Ok(Slot::Ptr(offset)),
        ResolvedWord::Ptr { device, .. } => Err(format!("a pointer on device {device}")),
        ResolvedWord::Scalar { value, width } => {
            let width = u8::try_from(width)
                .ok()
                .filter(|w| (1..=8).contains(w))
                .ok_or(format!("width {width}"))?;
            let mask = if width == 8 {
                u64::MAX
            } else {
                (1u64 << (8 * width)) - 1
            };
            Ok(Slot::Scalar {
                value: (value as u64) & mask,
                width,
            })
        }
        ResolvedWord::Null => Ok(Slot::Null),
    }
}

// ---------------------------------------------------------------- the files the device opens

/// The pinned files list `list` names under `root`, with no file off its pin.
pub fn pinned(list: &Path, root: &Path) -> Result<Vec<PinnedFile>, String> {
    let text = std::fs::read_to_string(list).map_err(|e| format!("{}: {e}", list.display()))?;
    read_pinned(&text, root).map_err(|e| format!("{}: {e}", list.display()))
}

/// The norm's launch digest, by its catalog.
fn norm_digest(cuda: bool) -> Result<[u8; 32], String> {
    launch_digest(cuda, norm_entry(cuda))
}

/// The launch digest of `entry`, by the catalog of the card.
pub fn launch_digest(cuda: bool, entry: &str) -> Result<[u8; 32], String> {
    let digest = if cuda {
        coral_kernel_h100::declared::table_digest_of(entry)
    } else {
        coral_kernel_mi210::declared::table_digest_of(entry)
    };
    digest.ok_or_else(|| format!("the catalog has no launch digest for {entry}"))
}

/// **The norm's kernel, checked**: its object under `objects` against its manifest's `code-sha256`,
/// its launch digest against the catalog's.
pub fn norm_file(cuda: bool, repo: &Path, objects: &Path) -> Result<KernelFile, String> {
    kernel_of(
        cuda,
        repo,
        objects,
        norm_entry(cuda),
        "h100/kernels/sm90-ind-llama",
    )
}

/// **The kernel `entry`, checked** as the norm is; `h100` is the folder of its H100 build's
/// manifest.
pub fn kernel_of(
    cuda: bool,
    repo: &Path,
    objects: &Path,
    entry: &str,
    h100: &str,
) -> Result<KernelFile, String> {
    let (kind, folder, ending) = if cuda {
        (ObjectKind::Cubin, h100, "cubin")
    } else {
        (ObjectKind::Hsaco, "mi210/kernels/gfx90a", "hsaco")
    };
    let manifest = repo.join(format!(
        "coral/std/kernels/{folder}/manifests/{entry}.manifest"
    ));
    let object = format!("{entry}.{ending}");
    let read = |p: &Path| std::fs::read(p).map_err(|e| format!("{}: {e}", p.display()));
    let files = vec![(object.clone(), read(&objects.join(object))?)];
    let read = kernel_files(kind, &[(entry.to_string(), read(&manifest)?)], &[], files)
        .map_err(|e| format!("{e:?}"))?;
    let kernel = read
        .kernels
        .into_iter()
        .next()
        .ok_or_else(|| format!("{entry}: no kernel's manifest"))?;
    println!("kernel {entry}: object matches its manifest's code-sha256");
    if kernel_digest(&kernel) != Some(launch_digest(cuda, entry)?) {
        return Err(format!(
            "{entry}: the opened object's launch digest is not the catalog's"
        ));
    }
    println!("kernel {entry}: launch digest equals the catalog's");
    Ok(kernel)
}

/// The files under `root` that the vendor's runtime opens from, each on its pin.
pub fn runtime_files(cuda: bool, repo: &Path, root: &Path) -> Result<Vec<PinnedFile>, String> {
    let list = if cuda {
        "h100/kernels/cuda/closure-files"
    } else {
        "mi210/kernels/rocm/closure-files"
    };
    let files = pinned(&repo.join("coral/std/kernels").join(list), root)?;
    println!("runtime: {} files, all on their pin", files.len());
    Ok(files)
}

/// [`norm_file`] and [`runtime_files`].
pub fn files(
    cuda: bool,
    repo: &Path,
    objects: &Path,
    root: &Path,
) -> Result<(KernelFile, Vec<PinnedFile>), String> {
    Ok((
        norm_file(cuda, repo, objects)?,
        runtime_files(cuda, repo, root)?,
    ))
}

// ---------------------------------------------------------------- host values

/// Seeded bf16 values in `[-scale, scale)`.
pub struct Lcg(pub u64);

impl Lcg {
    pub fn bytes(&mut self, n: usize, scale: f32) -> Vec<u8> {
        let mut out = Vec::with_capacity(n * 2);
        for _ in 0..n {
            self.0 = self
                .0
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            let u = (self.0 >> 40) as f32 / (1u64 << 24) as f32;
            out.extend_from_slice(&to_bf16((2.0 * u - 1.0) * scale).to_le_bytes());
        }
        out
    }
}

/// `v` rounded to bf16, nearest even.
pub fn to_bf16(v: f32) -> u16 {
    let b = v.to_bits();
    ((b + 0x7fff + ((b >> 16) & 1)) >> 16) as u16
}

/// The number of non-finite bf16 values in `b`.
pub fn non_finite(b: &[u8]) -> usize {
    b.chunks_exact(2)
        .filter(|c| (u16::from_le_bytes([c[0], c[1]]) & 0x7f80) == 0x7f80)
        .count()
}

/// Where `got` first differs from `want`, `None` when equal.
pub fn first_difference(got: &[u8], want: &[u8]) -> Option<String> {
    if got == want {
        return None;
    }
    if got.len() != want.len() {
        return Some(format!("{} bytes, want {}", got.len(), want.len()));
    }
    got.iter()
        .zip(want)
        .position(|(a, b)| a != b)
        .map(|i| format!("byte {i}: {:#04x}, want {:#04x}", got[i], want[i]))
}

// ---------------------------------------------------------------- the device

/// A vendor or simt code, named.
pub fn vendor(what: &str, code: u32) -> String {
    format!(
        "{what}: code {code} ({:?})",
        coral_backend_gpu::backend::refusal(code as i32)
    )
}

/// A packed launch: the kernel, its arguments and its grid.
pub struct Packed {
    pub args: PackedArgs,
    pub grid: [u32; 3],
}

/// The kernel `k` loaded, its registered parameter sizes the manifest's.
pub fn load_norm<V: VendorDriver>(
    dev: &mut Gpu<V>,
    k: &KernelFile,
) -> Result<KernelHandle, String> {
    let name = std::ffi::CString::new(k.symbol.clone()).map_err(|_| "a symbol with a NUL")?;
    let id = dev
        .load(&k.code, &k.code_sha256, &name, k.block, k.smem)
        .map_err(|e| vendor("load", e.code()))?;
    if dev.kernel_sizes(id).as_deref() != Some(k.abi_sizes.as_slice()) {
        return Err(format!(
            "{}: registered parameter sizes are not the manifest's abi lines",
            String::from_utf8_lossy(&k.symbol)
        ));
    }
    Ok(id)
}

/// A norm of `rows` rows at `at`, packed for kernel `id`.
pub fn packed_norm<V: VendorDriver>(
    dev: &mut Gpu<V>,
    cuda: bool,
    id: KernelHandle,
    rows: u64,
    at: [u64; 3],
) -> Result<Packed, String> {
    let (slots, grid) = norm_words(cuda, rows, at)?;
    let sizes = dev.kernel_sizes(id).ok_or("no parameter sizes")?;
    let args = kernel_args(&slots, &sizes).map_err(|e| format!("pack: {e:?}"))?;
    Ok(Packed { args, grid })
}

// ---------------------------------------------------------------- one statement's runs

/// One statement's runs: the statement held in every plain run, and the planted control showed its
/// failure.
pub struct Outcome {
    pub runs: u32,
    pub held: u32,
    pub first_failure: Option<String>,
    pub control_runs: u32,
    pub control_caught: u32,
    pub note: String,
}

impl Outcome {
    pub fn new() -> Outcome {
        Outcome {
            runs: 0,
            held: 0,
            first_failure: None,
            control_runs: 0,
            control_caught: 0,
            note: String::new(),
        }
    }
    /// A plain run: `failure` is why the statement did not hold.
    pub fn plain(&mut self, failure: Option<String>) {
        self.runs += 1;
        match failure {
            None => self.held += 1,
            Some(f) => {
                self.first_failure.get_or_insert(f);
            }
        }
    }
    /// A control run: `caught` when it showed the failure the statement rules out.
    pub fn control(&mut self, caught: bool) {
        self.control_runs += 1;
        self.control_caught += u32::from(caught);
    }
    pub fn pass(&self) -> bool {
        self.runs > 0 && self.held == self.runs && self.control_caught > 0
    }
}

/// `got` against `want`, named.
pub fn compare(what: &str, got: &[u8], want: &[u8]) -> Option<String> {
    first_difference(got, want).map(|d| format!("{what}: {d}"))
}
