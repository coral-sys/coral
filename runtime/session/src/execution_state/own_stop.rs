//! **The session's own checks that stop it**, and what each says to an operator. When a session
//! stops for one of them, no call to a device failed.
use super::*;

verus! {

/// One of the session's own checks. Each is made in one place, so its words name that place.
/// Nothing is promised of the words.
#[derive(Clone, Copy)]
pub(super) enum OwnStop {
    PathEnded,
    OutOfTurn,
    Frame,
    Works,
    UncapturedCollectiveOverlap,
    HostCacheSlotCount,
    HostCacheSlotBuffer,
    HostCacheSlot,
    HostCacheSlotDirection,
    HostCacheSlotBusy,
    HostCacheSlotSource,
    HostCacheSlotLost,
    OffloadWithAuxInputs,
    NoOffloadPlan,
    OffloadRecordLimit,
    RecordNumbers,
    ReadLength,
    NothingSent,
    OutOfSlots,
    WrongSlot,
    SlotLength,
    UnknownFinishedRecord,
    LastWithoutPlan,
    TableUpdateNotCollected,
    OutboxHostUnknown,
    NotOnWay,
    OutputNumbers,
    NoOutputs,
    OtherOutputs,
    CardsParted,
}

impl OwnStop {
    /// What was wrong.
    fn words(self) -> &'static str {
        match self {
            OwnStop::PathEnded => "the way to the devices had ended before",
            OwnStop::OutOfTurn => "a record or a wait was out of turn",
            OwnStop::Frame => "a record's frame does not fit its plan",
            OwnStop::Works => "a record's work cannot be listed",
            OwnStop::UncapturedCollectiveOverlap => "a record would make its calls with other GPUs beside another submission's captured ones, since a buffer is not where the capture had it",
            OwnStop::HostCacheSlotCount => "a copy names more or fewer places in the host's memory than its plan has",
            OwnStop::HostCacheSlotBuffer => "a copy names a place in the host's memory for another buffer or another GPU than its plan",
            OwnStop::HostCacheSlot => "a copy names a place in the host's memory that the GPU does not have, or one of another length",
            OwnStop::HostCacheSlotDirection => "a copy would fill a place in the host's memory that its plan reads, or read one that it fills",
            OwnStop::HostCacheSlotBusy => "a copy names a place in the host's memory that another copy still holds, or names one twice",
            OwnStop::HostCacheSlotSource => "a copy would bring back from the host's memory what another record left there",
            OwnStop::HostCacheSlotLost => "a place in the host's memory came back that was not the one its copy held, so no copy goes any more",
            OwnStop::OffloadWithAuxInputs => "a copy to the host's memory was asked of a session whose requests bring values",
            OwnStop::NoOffloadPlan => "no plan of this deployment takes to the host's memory what was to go there",
            OwnStop::OffloadRecordLimit => "a copy to the host's memory found as many records on their way as may be",
            OwnStop::RecordNumbers => "no record number is left",
            OwnStop::ReadLength => "a host read gave another number of bytes than its outbox has",
            OwnStop::NothingSent => "nothing of a record was sent",
            OwnStop::OutOfSlots => "a record had too few staging slots",
            OwnStop::WrongSlot => "a record had a staging slot of another event",
            OwnStop::SlotLength => "a record had a staging slot of another length",
            OwnStop::UnknownFinishedRecord => "a record finished whose number is not one on its way",
            OwnStop::LastWithoutPlan => "a submission's last record has no plan",
            OwnStop::TableUpdateNotCollected => "a record that writes the block table could not be counted",
            OwnStop::OutboxHostUnknown => "an outbox lies on no host row of the session",
            OwnStop::NotOnWay => "a record was taken in while none was on its way",
            OwnStop::OutputNumbers => "no output number is left",
            OwnStop::NoOutputs => "a record that owes outputs brought none back",
            OwnStop::OtherOutputs => "a record's outputs are not those that its plan gives",
            OwnStop::CardsParted => "several GPUs each made one decision and did not decide alike, so no word of that step was given out",
        }
    }

    /// The reason that the session keeps.
    pub(super) fn why(self) -> (why: SessionFault)
        ensures
            why is Own,
    {
        SessionFault::Own { reason: self.words() }
    }
}

} // verus!
#[cfg(test)]
mod tests {
    use super::OwnStop;
    use std::collections::BTreeSet;

    /// The check after `s`. A new check does not compile until it has its place here.
    fn next(s: OwnStop) -> Option<OwnStop> {
        Some(match s {
            OwnStop::PathEnded => OwnStop::OutOfTurn,
            OwnStop::OutOfTurn => OwnStop::Frame,
            OwnStop::Frame => OwnStop::Works,
            OwnStop::Works => OwnStop::UncapturedCollectiveOverlap,
            OwnStop::UncapturedCollectiveOverlap => OwnStop::HostCacheSlotCount,
            OwnStop::HostCacheSlotCount => OwnStop::HostCacheSlotBuffer,
            OwnStop::HostCacheSlotBuffer => OwnStop::HostCacheSlot,
            OwnStop::HostCacheSlot => OwnStop::HostCacheSlotDirection,
            OwnStop::HostCacheSlotDirection => OwnStop::HostCacheSlotBusy,
            OwnStop::HostCacheSlotBusy => OwnStop::HostCacheSlotSource,
            OwnStop::HostCacheSlotSource => OwnStop::HostCacheSlotLost,
            OwnStop::HostCacheSlotLost => OwnStop::OffloadWithAuxInputs,
            OwnStop::OffloadWithAuxInputs => OwnStop::NoOffloadPlan,
            OwnStop::NoOffloadPlan => OwnStop::OffloadRecordLimit,
            OwnStop::OffloadRecordLimit => OwnStop::RecordNumbers,
            OwnStop::RecordNumbers => OwnStop::ReadLength,
            OwnStop::ReadLength => OwnStop::NothingSent,
            OwnStop::NothingSent => OwnStop::OutOfSlots,
            OwnStop::OutOfSlots => OwnStop::WrongSlot,
            OwnStop::WrongSlot => OwnStop::SlotLength,
            OwnStop::SlotLength => OwnStop::UnknownFinishedRecord,
            OwnStop::UnknownFinishedRecord => OwnStop::LastWithoutPlan,
            OwnStop::LastWithoutPlan => OwnStop::TableUpdateNotCollected,
            OwnStop::TableUpdateNotCollected => OwnStop::OutboxHostUnknown,
            OwnStop::OutboxHostUnknown => OwnStop::NotOnWay,
            OwnStop::NotOnWay => OwnStop::OutputNumbers,
            OwnStop::OutputNumbers => OwnStop::NoOutputs,
            OwnStop::NoOutputs => OwnStop::OtherOutputs,
            OwnStop::OtherOutputs => OwnStop::CardsParted,
            OwnStop::CardsParted => return None,
        })
    }

    /// **No two checks say the same**, so an operator finds the one that stopped the server.
    #[test]
    fn each_check_has_words_of_its_own() {
        let all: Vec<_> = std::iter::successors(Some(OwnStop::PathEnded), |s| next(*s))
            .map(OwnStop::words)
            .collect();
        assert_eq!(
            all.len(),
            OwnStop::CardsParted as usize + 1,
            "a check that `next` leaves out"
        );
        assert_eq!(
            all.iter().collect::<BTreeSet<_>>().len(),
            all.len(),
            "{all:?}"
        );
    }
}
