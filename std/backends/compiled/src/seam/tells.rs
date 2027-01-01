//! **The device tells its story** ([`TellsItsStory`]): the claim's log of it is what its driver was
//! asked, also after the device has ended.
//!
//! What is told is the book by the driver's calls up to the last good one (`good_calls`), the last
//! up to which the book is written. A call that failed is behind it, and so is what it may have
//! left running: the claim's log has that at its end (`log_and_in_flight`), and of these entries
//! nothing is told. Both hold for ever (`CompiledDevice::on_record`).
use super::CompiledDevice;
#[cfg(verus_keep_ghost)]
use crate::own::{did, DeviceOwner};
use coral_backend_compiled_driver::driver::ProgramDriver;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_fit::data::data_of;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::calls::*;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::kinds::did_by;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::told::ToldDevice;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_records::device_story::file_does;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_records::tells::lemma_kept_by_a_weaker_word;
use coral_backend_compiled_records::tells::TellsItsStory;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::backend::Device;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::serving::seen::log_and_in_flight;
use vstd::prelude::*;

verus! {

impl<D: ProgramDriver> TellsItsStory for CompiledDevice<D> {
    /// The book, by the driver's calls up to the last good one.
    closed spec fn told(&self) -> ToldDevice {
        self.story.book().told(self.story.calls().take(self.story.good_calls()))
    }

    // verus-lint: allow(no-new-open-spec): the driver's own word, which whoever names the driver reads
    // verus-lint: allow(bytes): a file is named by its digest
    open spec fn file_takes(file: Seq<u8>) -> Seq<ArrayKind> {
        D::file_takes(file)
    }

    // verus-lint: allow(no-new-open-spec): the driver's own word, which whoever names the driver reads
    // verus-lint: allow(bytes): a file is named by its digest
    open spec fn file_ran(file: Seq<u8>, ran: RanLists) -> bool {
        D::file_ran(file, ran)
    }

    proof fn lemma_told(&self) {
        reveal(CompiledDevice::handle_wf);
        reveal(CompiledDevice::on_record);
        let more = self.in_flight.entries();
        self.story.lemma_kept_story_and_more(more);
        let log = log_and_in_flight(self.view());
        assert(log == self.story.book().log().entries() + more);
        let says = file_does::<DeviceOwner<D>>();
        let word = did_by(
            |file: Seq<u8>| Self::file_takes(file),
            |file: Seq<u8>, ran: RanLists| Self::file_ran(file, ran),
        );
        self.story.driver().lemma_calls();
        assert forall|file: Seq<u8>, ran: RanLists| #[trigger] says(file, ran) implies word(
            file,
            ran,
        ) by {
            assert(DeviceOwner::<D>::file_ran(file, ran) == did::<D>()(file, ran));
        }
        lemma_kept_by_a_weaker_word(self.told(), log, says, word);
    }
}

impl<D: ProgramDriver> CompiledDevice<D> {
    /// **The programs of the story are those that the device loaded**, in their order: what the
    /// start says of the programs that it gave (`files`) it says of the story's table. No call
    /// changes either, so this holds of a device that has ended too.
    pub proof fn lemma_told_table(&self)
        requires
            self.wf(),
        ensures
            self.told().table.len() == self.files().len(),
            forall|k: int|
                #![trigger self.told().table[k]]
                #![trigger self.files()[k]]
                0 <= k < self.files().len() ==> self.told().table[k] == data_of(
                    self.files()[k].0,
                    self.files()[k].1,
                ),
    {
        reveal(CompiledDevice::handle_wf);
        reveal(CompiledDevice::on_record);
        self.programs.lemma_files();
    }
}

} // verus!
