//! **What a start shows of the programs that it loads and of their texts** (`files_say`), in one
//! place for whoever shows it (the target, of the open device) and whoever takes it (the theorem
//! over a plan's texts).
#[cfg(verus_keep_ghost)]
use crate::data::ported;
#[cfg(verus_keep_ghost)]
use coral_plan_program_head::text_says;
#[cfg(verus_keep_ghost)]
use coral_plan_schema::program::ProgramWire;
#[cfg(verus_keep_ghost)]
use coral_tcb::digest::spec_sha256;
use vstd::prelude::*;

verus! {

/// The text of one program.
pub ghost struct ProgramText {
    /// Its bytes, in their order, as its digest takes them.
    pub bytes: Seq<u8>,
}

// verus-lint: allow(bytes): a file is named by the bytes of its digest
/// **`texts` are the texts of the programs `files`**, a program's data and its compiled file each,
/// one by one and in their order: the first lines of a text say the data that the start works with,
/// the digest by which a launch names the program is the SHA-256 of that text, and the claim speaks
/// of the program. That the file was compiled from the text is not said: it is believed
/// (`xla-file-of-text`).
#[verifier::opaque]
pub open spec fn files_say(files: Seq<(ProgramWire, Seq<u8>)>, texts: Seq<ProgramText>) -> bool {
    &&& files.len() == texts.len()
    &&& forall|k: int|
        #![trigger files[k]]
        #![trigger texts[k]]
        0 <= k < files.len() ==> text_says(texts[k].bytes, files[k].0) && files[k].0.text_sha256@
            == spec_sha256(texts[k].bytes) && ported(files[k].0)
}

} // verus!
