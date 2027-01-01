//! **Faults that the definitions take.** Each is proved to be taken, so that a definition which
//! starts to refuse it makes this file fail, and the case moves to `faults`.
#[cfg(verus_keep_ghost)]
use crate::bytes::*;
#[cfg(verus_keep_ghost)]
use crate::kept_rules::*;
#[cfg(verus_keep_ghost)]
use crate::small::*;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::laid::*;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::program::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
use vstd::prelude::*;

verus! {

/// A fresh result with the first two rows of the four that the event writes.
pub(crate) open spec fn too_short() -> ProgramRun {
    gave(seq![kept(), rows()], fresh(array(256, seq![7u8, 8])))
}

/// **A fresh result shorter than its write view is taken, on purpose.** Its last two rows are those
/// of an older array, and the record says so: this launch did not store them. A kernel may write
/// less than its event lets it (`event_ok`), so nothing false is claimed of the bytes. What a
/// contract says of the value of such a row is then not met: the fault is the emitter's, whose
/// program gives fewer rows than its contract names, and it is caught there.
pub(crate) proof fn short_result_is_taken()
    ensures
        handed_over(too_short()),
        program_ok(writes_result(), places(), too_short()),
        event_ok(
            writes_result(),
            places(),
            event_of_program(writes_result(), places(), too_short()),
        ),
        mem_of(too_short().after()).bytes[byte(257)] == 8,
        mem_of(too_short().after()).bytes[byte(258)] == 0,
        !event_of_program(writes_result(), places(), too_short()).stores.contains(byte(258)),
{
    let p = too_short();
    let given = array(256, seq![7u8, 8]);
    lemma_new(p.before, p.gives[0].array);
    lemma_result(mem_of(p.before));
    lemma_program(writes_result(), p.before, p.gives[0]);
    reveal(result_keeps);
    theorem_program_event(writes_result(), places(), p);
    lemma_after(p.before, p.gives[0]);
    lemma_lay(p.before, given);
    lemma_two_arrays(kept(), rows(), byte(258));
    lemma_one_array(given, byte(258));
    assert(covers(given, byte(257)));
    assert(given.at.addrs().complement().contains(byte(258)));
}

} // verus!
