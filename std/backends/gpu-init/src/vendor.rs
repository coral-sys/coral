//! **What a vendor supplies** ([`VendorOpener`]): the calls that open its GPUs and its libraries,
//! and the names of its groups of files. Also the pins that every target of a SIMT GPU has
//! ([`Pins`]).
use coral_backend_gpu::backend::vendor::GpuOpenRefusal;
use coral_backend_gpu::backend::VendorDriver;
use coral_backend_gpu::device::comm::Collectives;
use coral_backend_gpu::device::Gpu;
use coral_backend_gpu::files::ObjectKind;
use coral_collections::same::same;
use coral_runtime_plugin::plugin::pinned::PinnedFile;
use crate::card::KernelCard;
use vstd::prelude::*;
use vstd::string::StringExecFns;

verus! {

/// The digest of each set of files that a GPU opens, and the settings that go with those files.
/// Reviewed constants of the device's own crate, never taken from a config.
pub struct Pins {
    /// The code objects' manifests.
    pub kernel_manifests: [u8; 32],
    /// The manifests of the picks, the products that the matrix library runs.
    pub pick_manifests: [u8; 32],
    /// The vendor's runtime.
    pub runtime: [u8; 32],
    /// The matrix library.
    pub matrix_library: [u8; 32],
    /// The alignment in bytes that the matrix library needs of each operand of a product (the
    /// weight, x and d); 1 asks nothing. It holds for the pinned file: measure it again for
    /// another.
    pub matrix_operand: u64,
    /// The alignment in bytes that it needs of a product's workspace.
    pub matrix_workspace: u64,
    /// The collective library, which a group of several GPUs opens and a single GPU does not.
    /// `None`: none is pinned for the device, so several GPUs are refused.
    pub collective_library: Option<[u8; 32]>,
    /// The band table that the collective library opens under, which says how it runs a call of
    /// each size: one of those that the vendor's backend has. `None`: the pins are for one GPU, so
    /// several are refused.
    pub bands: Option<&'static str>,
    /// The tables of the kernels' struct fields, each named `<entry>.fields`. `None`: none is
    /// pinned for the device, so no plan may launch a kernel with a struct.
    pub struct_tables: Option<[u8; 32]>,
}

/// The index of the first file named `name` in `files`, searching from index `from`.
fn file_in_list(name: &str, files: &[PinnedFile], from: usize) -> (r: Option<usize>)
    ensures
        r matches Some(i) ==> from <= i < files@.len() <= usize::MAX,
{
    let mut i = from;
    while i < files.len()
        invariant
            from <= i,
        decreases files@.len() - i,
    {
        let found = files[i].0.as_str();
        if same(found.as_bytes(), name.as_bytes()) {
            return Some(i);
        }
        i += 1;
    }
    None
}

/// **The collective library's files by their names**: those of `names`, in that order, out of
/// `files`, which must hold each of them once and no other. A vendor finds its files by name, never
/// by their position in the list. A refusal names the file that is missing, is there twice or has
/// no use.
pub fn collective_files<'f>(names: &[&'static str], files: &'f [PinnedFile]) -> (r: Result<
    Vec<&'f PinnedFile>,
    String,
>)
    ensures
        r matches Ok(x) ==> x@.len() == names@.len(),
{
    let mut out: Vec<&'f PinnedFile> = Vec::new();
    let mut n: usize = 0;
    while n < names.len()
        invariant
            n <= names@.len(),
            out@.len() == n,
        decreases names@.len() - n,
    {
        let at = match file_in_list(names[n], files, 0) {
            Some(i) => i,
            None => return Err(
                "the collective library lacks its file ".to_owned().concat(names[n]),
            ),
        };
        if file_in_list(names[n], files, at + 1).is_some() {
            return Err("the collective library has twice the file ".to_owned().concat(names[n]));
        }
        out.push(&files[at]);
        n += 1;
    }
    let mut i: usize = 0;
    while i < files.len()
        invariant
            i <= files@.len(),
        decreases files@.len() - i,
    {
        let name = files[i].0.as_str();
        let mut asked = false;
        let mut n: usize = 0;
        while n < names.len()
            invariant
                n <= names@.len(),
            decreases names@.len() - n,
        {
            asked = asked || same(names[n].as_bytes(), name.as_bytes());
            n += 1;
        }
        if !asked {
            return Err("the collective library has no use for the file ".to_owned().concat(name));
        }
        i += 1;
    }
    Ok(out)
}

/// **How a vendor opens a kind of GPU.** Its calls hand the files to the backend's trusted open
/// functions and, like those, promise nothing about them: no statement about a device rests on this
/// trait. The lint rule `simt-device-makers` lists the files that may call those functions.
pub trait VendorOpener: Sized {
    /// The driver of its GPUs, over which the shared backend runs.
    type Driver: VendorDriver;

    /// What it prepares for a group of its GPUs before any of them opens.
    type Prepared;

    /// The name of the group that is the vendor's runtime.
    spec fn runtime_group() -> Seq<char>;

    /// The name of the group that is its matrix library.
    spec fn matrix_library_group() -> Seq<char>;

    /// The two names differ from each other and from those of the groups that every target has, so
    /// each name belongs to one group.
    proof fn lemma_names_apart()
        ensures
            Self::runtime_group() != Self::matrix_library_group(),
            Self::runtime_group() != "kernel manifests"@ && Self::matrix_library_group()
                != "kernel manifests"@,
            Self::runtime_group() != "pick manifests"@ && Self::matrix_library_group()
                != "pick manifests"@,
            Self::runtime_group() != "collective library"@ && Self::matrix_library_group()
                != "collective library"@,
            Self::runtime_group() != "code objects"@ && Self::matrix_library_group()
                != "code objects"@,
            Self::runtime_group() != "struct tables"@ && Self::matrix_library_group()
                != "struct tables"@,
    ;

    /// The card of the kernels that its targets declare: the one that their declarations are read
    /// from. None for a card whose tables no start judges: they are trusted then.
    spec fn the_card() -> Option<KernelCard>;

    /// `the_card`, computed.
    fn card() -> (r: Option<KernelCard>)
        ensures
            r == Self::the_card(),
    ;

    /// The runtime group's name.
    fn runtime_name() -> (r: &'static str)
        ensures
            r@ == Self::runtime_group(),
    ;

    /// The matrix library group's name.
    fn matrix_library_name() -> (r: &'static str)
        ensures
            r@ == Self::matrix_library_group(),
    ;

    /// The device's name, as refusals print it.
    fn device_name() -> &'static str;

    /// The most shared memory that a block may have on this GPU, in bytes.
    spec fn block_shared() -> u32;

    /// `block_shared`. Device initialization refuses a kernel that asks for more.
    fn most_shared() -> (r: u32)
        ensures
            r == Self::block_shared(),
    ;

    /// The most blocks that this GPU runs together as one cluster; 1 for a GPU without clusters.
    spec fn blocks_together() -> u32;

    /// `blocks_together`. Device initialization refuses a kernel that is built for a larger
    /// cluster.
    fn most_together() -> (r: u32)
        ensures
            r == Self::blocks_together(),
    ;

    /// The kind of code object that the GPU takes. A file with the ending of another kind is not
    /// taken, and its manifest counts as one without its object.
    fn object_kind() -> ObjectKind;

    /// Opens the GPU `ordinal` on the files `runtime`. A refusal says whether the GPU is held.
    fn gpu(ordinal: i32, runtime: &[PinnedFile]) -> Result<Gpu<Self::Driver>, GpuOpenRefusal>;

    /// **[`VendorOpener::gpu`] for an operator who allows a kernel driver that Coral was not tested
    /// on.** No claim is made for a session on such a driver. A vendor whose driver is held to no
    /// list of builds has nothing to allow, and refuses.
    fn gpu_with_untested_driver(_ordinal: i32, _runtime: &[PinnedFile]) -> Result<
        Gpu<Self::Driver>,
        GpuOpenRefusal,
    > {
        Err(
            GpuOpenRefusal {
                why:
                    "no list of driver builds is kept for this device, so none can be allowed beside it".to_owned(),
                held: None,
            },
        )
    }

    /// Opens the matrix library of `files` on every GPU of `devs`.
    fn matrix_library(devs: &mut Vec<Gpu<Self::Driver>>, files: &[PinnedFile]) -> Result<
        (),
        String,
    >;

    /// Prepares what a group of `world` ranks needs before any of its GPUs opens: it sets every
    /// variable that the collective library reads, while the process has one thread. `files` are
    /// all of the library's files ([`collective_files`]). `bands` is the target's band table
    /// ([`Pins::bands`]). Refused: a `world` that the library's tuner was not measured for (the
    /// device's pins name the sizes), and `bands` that the vendor cannot open under.
    fn prepare(world: u32, bands: Option<&'static str>, files: &[PinnedFile]) -> Result<
        Self::Prepared,
        String,
    >;

    /// Opens the process's collective library for the group that `prepared` is for, from the open
    /// GPU `dev`. `files`: as for `prepare`.
    fn collectives(
        dev: &Gpu<Self::Driver>,
        prepared: Self::Prepared,
        files: &[PinnedFile],
    ) -> Result<Collectives<Self::Driver>, String>;
}

} // verus!
