//! **A device that tells what it did by its driver's calls** ([`TellsItsStory`]): what the claim
//! asks of a device to show the assumptions about devices of the run that its story writes down
//! (`coral-backend-compiled-skeleton`). The trait stands below the session, so that the device
//! itself can keep it.
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::calls::*;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::kinds::did_by;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::told::*;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::whole::*;
use coral_runtime_plugin::plugin::backend::DeviceMemory;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::backend::Device;
use coral_runtime_plugin::plugin::eager::MarkUnusable;
use coral_runtime_plugin::plugin::records::DeviceRecords;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::serving::seen::log_and_in_flight;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::SubmitLog;
use vstd::prelude::*;

verus! {

/// **A device that tells what it did by its driver's calls.**
pub trait TellsItsStory: DeviceMemory + DeviceRecords + MarkUnusable {
    /// Its programs, its driver's calls and the story of its log.
    spec fn told(&self) -> ToldDevice;

    // verus-lint: allow(bytes): a file is named by its digest
    /// What the program of a file takes on a chip, in the order of the call. Its driver's word.
    spec fn file_takes(file: Seq<u8>) -> Seq<ArrayKind>;

    // verus-lint: allow(bytes): a file is named by its digest
    /// What a file does: with these arrays it may give those. Its driver's word.
    spec fn file_ran(file: Seq<u8>, ran: RanLists) -> bool;

    /// Its story is right by its driver's calls, and the claim's log of it tells that story: its
    /// own log, and behind it what a failed call may have left running, of which nothing is told. A
    /// device that has ended keeps the story that it had.
    proof fn lemma_told(&self)
        requires
            self.wf(),
        ensures
            self.told().dev == self.view().device,
            // `did_of` of the claim, written out: a trait's promise may not name a function that
            // asks for the trait.
            keeps_story(
                self.told(),
                log_and_in_flight(self.view()),
                did_by(
                    |file: Seq<u8>| Self::file_takes(file),
                    |file: Seq<u8>, ran: RanLists| Self::file_ran(file, ran),
                ),
            ),
    ;
}

/// A story that is kept by the word `says` of what a file does is kept by each word that says no
/// more.
// verus-lint: allow(bytes): a file is named by its digest, and an array holds bytes
pub proof fn lemma_kept_by_a_weaker_word(
    t: ToldDevice,
    log: SubmitLog,
    says: spec_fn(Seq<u8>, RanLists) -> bool,
    weaker: spec_fn(Seq<u8>, RanLists) -> bool,
)
    requires
        keeps_story(t, log, says),
        forall|file: Seq<u8>, ran: RanLists| #[trigger] says(file, ran) ==> weaker(file, ran),
    ensures
        keeps_story(t, log, weaker),
{
    reveal(keeps_story);
    reveal(ends_mean);
}

} // verus!
