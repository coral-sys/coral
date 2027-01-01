//! **What opens the chips** ([`ProgramVendor`]): the one thing that the checked startup asks of a
//! backend that runs compiled programs.
use crate::programs::LaunchProgram;
// What Verus knows of `ProgramWire` stands there.
use coral_backend_compiled_driver as _;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_fit::data::ported;
use coral_plan_schema::program::ProgramWire;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::backend::Device;
use coral_runtime_plugin::plugin::backend::DeviceMemory;
use coral_runtime_plugin::plugin::eager::{MarkUnusable, OpensEager};
use coral_runtime_plugin::plugin::pinned::PinnedFile;
use coral_runtime_plugin::plugin::records::DeviceRecords;
use vstd::prelude::*;

verus! {

/// **A program as a backend has it**: what a launch of it takes and gives, with the digest of the
/// text by which a launch names it, and the file that runs then.
pub ghost struct LoadedFile {
    /// What a launch takes and gives, and the digest of the program's text.
    pub wire: ProgramWire,
    // verus-lint: allow(bytes): a file is named by the bytes of its digest
    /// The SHA-256 of the compiled file.
    pub file: Seq<u8>,
}

/// Each of `programs` as a backend has it that was given these.
// verus-lint: allow(no-new-open-spec): the words of the vendor's promise, which its author has to see
pub open spec fn files_of(programs: Seq<LaunchProgram>) -> Seq<LoadedFile> {
    Seq::new(
        programs.len(),
        |i: int| LoadedFile { wire: programs[i].data(), file: programs[i].file() },
    )
}

/// The claim speaks of the program: it has a port for each of its values, and each result lies on
/// one chip.
// verus-lint: allow(no-new-open-spec): the words of the vendor's promise, which its author has to see
pub open spec fn has_its_ports(p: LoadedFile) -> bool {
    ported(p.wire)
}

/// The same list as a handle's view has it (`HandleView::programs`), which no call changes.
// verus-lint: allow(bytes): a file is named by the bytes of its digest
// verus-lint: allow(no-new-open-spec): the words of the vendor's promise, which its author has to see
pub open spec fn as_programs(files: Seq<LoadedFile>) -> Seq<(ProgramWire, Seq<u8>)> {
    Seq::new(files.len(), |i: int| (files[i].wire, files[i].file))
}

// verus-lint: allow(bytes): the digest is the core's Launch.digest, a Seq<u8>
/// One of `files` is the program whose text has the digest `text`.
#[verifier::opaque]
pub open spec fn has_text_among(files: Seq<LoadedFile>, text: Seq<u8>) -> bool {
    exists|k: int| 0 <= k < files.len() && (#[trigger] files[k]).wire.text_sha256@ == text
}

/// The longest time limit of a step that a caller may ask for, in seconds.
pub const LONGEST_STEP_SECS: u32 = 600;

/// **A backend of the mesh, as the startup sees it.**
pub trait ProgramVendor: Sized {
    /// The mesh, open.
    type D: DeviceMemory + DeviceRecords + MarkUnusable + Send + 'static;

    /// The mesh, ready to open as one device.
    type Opener: OpensEager<D = Self::D> + Send + 'static;

    /// What is known of the program with the text `text`, whose SHA-256 is `digest`. Nothing is
    /// promised of it: the startup compares the digest that the answer names. `None`: nobody says
    /// it, and the startup refuses the program.
    fn wire_of(text: &[u8], digest: &[u8; 32]) -> Option<ProgramWire>;

    /// The programs that `o` loads, in order.
    spec fn loads(o: &Self::Opener) -> Seq<LoadedFile>;

    /// The programs that `d` has: those among which it looks for the one that a launch names.
    spec fn held(d: &Self::D) -> Seq<LoadedFile>;

    /// The mesh, ready to open with the plugin's library `runtime` and `programs`. A step may take
    /// `step_limit_secs`, by which the backend's waits go. Refused in the backend's own words;
    /// nothing is open then.
    fn opener(runtime: PinnedFile, programs: Vec<LaunchProgram>, step_limit_secs: u32) -> (r:
        Result<Self::Opener, String>)
        requires
            1 <= step_limit_secs <= LONGEST_STEP_SECS,
        ensures
            r matches Ok(o) ==> Self::loads(&o) == files_of(programs@),
    ;

    /// A device that was opened with the files of `o` has the programs of `o`, and the claim speaks
    /// of each: it has a port for each of its values. Its view names them, so a session still knows
    /// them of the handle that it holds later.
    proof fn lemma_opened(o: &Self::Opener, d: &Self::D)
        requires
            o.files_in(d),
        ensures
            Self::held(d) == Self::loads(o),
            d.view().programs == as_programs(Self::held(d)),
            forall|k: int|
                0 <= k < Self::held(d).len() ==> has_its_ports(#[trigger] Self::held(d)[k]),
    ;

    /// Whether `d` has the program whose text has the digest `text`.
    fn has_program(d: &Self::D, text: &[u8]) -> (r: bool)
        ensures
            r ==> has_text_among(Self::held(d), text@),
    ;
}

} // verus!
