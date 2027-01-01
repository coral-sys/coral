//! **What the owner is asked for ends, and what comes of it.** A wait or a question goes to the
//! owner of the arrays, over the story that lends it. What it says of a number becomes what may be
//! told of an entry in one place, [`all_ended`]; what a read brought becomes the bytes that its
//! entry laid in another, [`bytes_of`]. The handle around them is in `ends`.
//!
//! Each of these leaves the book as it was. While it goes well the device can be asked again
//! (`asked_well`), and every ticket is right as before.
use super::line::*;
#[cfg(verus_keep_ghost)]
use super::memory::PartAsked;
use super::memory::{RangeContents, Reading};
use super::stopped::{in_time, told, CallStopped};
use super::words;
use super::Work;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_fit::data::is_whole;
#[cfg(verus_keep_ghost)]
use crate::own::did;
#[cfg(verus_keep_ghost)]
use crate::own::DeviceValue;
#[cfg(verus_keep_ghost)]
use crate::own::view::{ended_below, quiet, went_on, OwnerView};
use crate::own::{DeviceOwner, ReadTaken, ReadTicket};
use coral_backend_compiled_driver::driver::ProgramDriver;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::calls::*;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::story::*;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_records::device_story::file_does;
use coral_backend_compiled_records::device_story::DeviceStory;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_records::grows::named_by;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::DeviceId;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- What a ticket says
/// Which bytes a read-back asked for, out of those that its one read brings.
// verus-lint: allow(bytes): what an array holds
pub(super) open(super) spec fn joins_of(asked: PartAsked) -> spec_fn(Seq<u8>) -> Option<Seq<u8>> {
    let (from, len) = (asked@.1, asked@.2);
    |came: Seq<u8>|
        if from + len <= came.len() {
            Some(came.subrange(from, from + len))
        } else {
            None
        }
}

/// The note `t` is of this work: its number is the work's, and a read-back joins as it asked.
pub(super) open(super) spec fn work_says(w: Work, t: TicketNote) -> bool {
    match w {
        Work::Call(call) => t.numbers == seq![call.at()] && t.joins is None,
        Work::Read(read) => t.numbers == seq![read.read.at()] && t.joins == Some(
            joins_of(read.asked),
        ) && is_whole(read.asked@.0.place) && t.slot is Some,
    }
}

// ---------------------------------------------------------------- What a call that asks for ends
// leaves
/// The device can be asked: every call is written down, the owner lives, and what lies on the
/// ranges is right for it.
#[verifier::opaque]
pub(super) open(super) spec fn can_ask<D: ProgramDriver>(
    story: DeviceStory<DeviceOwner<D>>,
    memory: RangeContents,
) -> bool {
    let owner = story.driver();
    &&& story.keeps() && owner.wf() && owner.view().live
    &&& memory.wf(owner.view(), story.book().dev())
}

/// Whatever came of a question, the book is the same one, and the calls of the driver only grew.
#[verifier::opaque]
pub(super) open(super) spec fn asked_on<D: ProgramDriver>(
    story: DeviceStory<DeviceOwner<D>>,
    story2: DeviceStory<DeviceOwner<D>>,
) -> bool {
    &&& story2.book() == story.book() && story.calls().is_prefix_of(story2.calls())
    &&& story.driver().wf() ==> story2.driver().wf()
}

/// The memory has the same bytes, and the same ranges were given.
#[verifier::opaque]
pub(super) open(super) spec fn same_bytes(memory: RangeContents, memory2: RangeContents) -> bool {
    memory2.mem() == memory.mem() && memory2.told().map.allocations == memory.told().map.allocations
}

/// The device can be asked still, and each number has its place in the line as before.
#[verifier::opaque]
pub(super) open(super) spec fn asked_well<D: ProgramDriver>(
    story: DeviceStory<DeviceOwner<D>>,
    memory: RangeContents,
    story2: DeviceStory<DeviceOwner<D>>,
    memory2: RangeContents,
) -> bool {
    &&& can_ask(story2, memory2) && same_bytes(memory, memory2)
    &&& line_goes_on(story.driver().view(), story2.driver().view())
}

/// The memory is right for an owner whose values are the same: each value that the memory names is
/// one of them.
proof fn lemma_values_same(memory: RangeContents, v: OwnerView, v2: OwnerView, dev: DeviceId)
    requires
        memory.wf(v, dev),
        v2.chips == v.chips && v2.values == v.values,
    ensures
        memory.wf(v2, dev),
{
    assert forall|x: DeviceValue| #[trigger] memory.names(x) implies v2.values.contains_key(x)
        && v2.values[x] == v.values[x] by {
        memory.lemma_named(v, dev, x);
    }
    memory.lemma_owner_went_on(v, v2, dev);
}

/// **The owner was asked for an end, and went on.** The one step of every wait.
pub(super) proof fn lemma_asked<D: ProgramDriver>(
    story: DeviceStory<DeviceOwner<D>>,
    story2: DeviceStory<DeviceOwner<D>>,
    memory: RangeContents,
)
    requires
        can_ask(story, memory),
        story2.book() == story.book(),
        story2.driver().wf(),
        went_on(story.driver().view(), story2.driver().view(), did::<D>()),
    ensures
        asked_on(story, story2),
        asked_well(story, memory, story2, memory),
{
    reveal(can_ask);
    reveal(asked_on);
    reveal(asked_well);
    reveal(same_bytes);
    let (v, v2) = (story.driver().view(), story2.driver().view());
    lemma_calls_of(story, story2);
    assert(v.calls.is_prefix_of(v2.calls)) by {
        reveal(quiet);
    }
    story2.driver_went_on(story);
    lemma_went_on(v, v2, did::<D>());
    lemma_values_same(memory, v, v2, story.book().dev());
}

/// The calls of a story are those of its owner's view, and its files do what the driver says.
pub(super) proof fn lemma_calls_of<D: ProgramDriver>(
    story: DeviceStory<DeviceOwner<D>>,
    story2: DeviceStory<DeviceOwner<D>>,
)
    ensures
        story.calls() == story.driver().view().calls,
        story2.calls() == story2.driver().view().calls,
        quiet(story.calls(), story2.calls(), did::<D>()) ==> quiet(
            story.calls(),
            story2.calls(),
            file_does::<DeviceOwner<D>>(),
        ),
{
    story.driver().lemma_calls();
    story2.driver().lemma_calls();
    reveal(quiet);
}

/// Two questions, one after the other.
pub(super) proof fn lemma_asked_twice<D: ProgramDriver>(
    s: DeviceStory<DeviceOwner<D>>,
    m: RangeContents,
    s2: DeviceStory<DeviceOwner<D>>,
    m2: RangeContents,
    s3: DeviceStory<DeviceOwner<D>>,
    m3: RangeContents,
)
    requires
        asked_on(s, s2),
        asked_on(s2, s3),
    ensures
        asked_on(s, s3),
        asked_well(s, m, s2, m2) && asked_well(s2, m2, s3, m3) ==> asked_well(s, m, s3, m3),
{
    reveal(asked_on);
    reveal(asked_well);
    reveal(same_bytes);
    if asked_well(s, m, s2, m2) && asked_well(s2, m2, s3, m3) {
        lemma_line_goes_on(s.driver().view(), s2.driver().view(), s3.driver().view());
    }
}

/// Nothing was asked.
proof fn lemma_not_asked<D: ProgramDriver>(s: DeviceStory<DeviceOwner<D>>, m: RangeContents)
    ensures
        asked_on(s, s),
        can_ask(s, m) ==> asked_well(s, m, s, m),
{
    reveal(asked_on);
    reveal(asked_well);
    reveal(same_bytes);
    reveal(line_goes_on);
}

/// A ticket is right still after a question that went well.
pub(super) proof fn lemma_right_after<D: ProgramDriver>(
    s: DeviceStory<DeviceOwner<D>>,
    m: RangeContents,
    s2: DeviceStory<DeviceOwner<D>>,
    m2: RangeContents,
    t: TicketNote,
)
    requires
        note_right(s.book(), s.driver().view(), t),
        asked_on(s, s2),
        asked_well(s, m, s2, m2),
    ensures
        note_right(s2.book(), s2.driver().view(), t),
        t.numbers.len() > 0,
        forall|j: int|
            0 <= j < t.numbers.len() ==> s.driver().view().line.contains_key(
                #[trigger] t.numbers[j],
            ) && s.driver().view().line[t.numbers[j]] <= s.driver().view().calls.len()
                && s2.driver().view().line.contains_key(t.numbers[j])
                && s2.driver().view().line[t.numbers[j]] == s.driver().view().line[t.numbers[j]],
{
    reveal(asked_on);
    reveal(asked_well);
    lemma_right_stays(s.book(), s.driver().view(), s2.book(), s2.driver().view(), t);
    reveal(note_right);
    reveal(note_stands);
    reveal(line_goes_on);
}

// ---------------------------------------------------------------- The driver's word
/// Asks the owner for the end of one read, with `wait` until it is there.
fn read_over<D: ProgramDriver>(
    story: &mut DeviceStory<DeviceOwner<D>>,
    memory: &RangeContents,
    read: &ReadTicket,
    wait: bool,
) -> (r: Result<bool, CallStopped>)
    requires
        can_ask(*old(story), *memory),
        old(story).driver().view().line.contains_key(read.at()),
    ensures
        asked_on(*old(story), *final(story)),
        r matches Ok(over) ==> asked_well(*old(story), *memory, *final(story), *memory) && (wait
            ==> over),
        r matches Ok(true) ==> ended_below(
            final(story).driver().view().calls,
            old(story).driver().view().line[read.at()],
        ),
{
    let ghost before = *story;
    proof {
        reveal(can_ask);
    }
    let owner = story.ask();
    let gave = if wait {
        match told(owner.read_wait(read)) {
            Ok(waited) => in_time(waited),
            Err(why) => Err(why),
        }
    } else {
        told(owner.read_ready(read))
    };
    proof {
        if gave is Ok {
            lemma_asked(before, *story, *memory);
        } else {
            lemma_calls_of(before, *story);
            reveal(asked_on);
            reveal(quiet);
        }
    }
    gave
}

/// **Whether a ticket's call and all calls before it are over**: with `wait`, they are when this
/// returns. Then the host gives up what those calls had brought to the chips for good.
pub(super) fn all_ended<D: ProgramDriver>(
    story: &mut DeviceStory<DeviceOwner<D>>,
    memory: &mut RangeContents,
    work: &Work,
    note: Ghost<TicketNote>,
    wait: bool,
) -> (r: Result<bool, CallStopped>)
    requires
        can_ask(*old(story), *old(memory)),
        note_right(old(story).book(), old(story).driver().view(), note@),
        work_says(*work, note@),
    ensures
        asked_on(*old(story), *final(story)),
        final(memory).told().map.allocations == old(memory).told().map.allocations,
        r matches Ok(over) ==> asked_well(*old(story), *old(memory), *final(story), *final(memory))
            && (wait ==> over),
        r matches Ok(true) ==> final(story).book().is_of(note@.submitted, note@.n) && may_tell(
            final(story).calls(),
            final(story).story(),
            note@.n,
        ),
{
    let ghost (first, had) = (*story, *memory);
    proof {
        lemma_not_asked(first, had);
        lemma_right_after(first, had, first, had, note@);
    }
    let over = match work {
        Work::Call(call) => {
            proof {
                reveal(can_ask);
                assert(note@.numbers[0] == call.at());
            }
            let owner = story.ask();
            let gave = if wait {
                match told(owner.wait(call)) {
                    Ok(waited) => in_time(waited),
                    Err(why) => Err(why),
                }
            } else {
                told(owner.ready(call))
            };
            proof {
                if gave is Ok {
                    lemma_asked(first, *story, had);
                    lemma_right_after(first, had, *story, had, note@);
                } else {
                    lemma_calls_of(first, *story);
                    reveal(asked_on);
                    reveal(quiet);
                }
            }
            gave?
        },
        Work::Read(read) => {
            assert(note@.numbers[0] == read.read.at());
            let over = read_over(story, memory, &read.read, wait)?;
            proof {
                lemma_right_after(first, had, *story, had, note@);
            }
            over
        },
    };
    let ghost waited = *story;
    proof {
        assert(can_ask(waited, had)) by {
            reveal(asked_well);
        }
    }
    let gave = give_up(story, memory);
    proof {
        lemma_asked_twice(first, had, waited, had, *story, *memory);
        if gave is Ok {
            lemma_right_after(first, had, waited, had, note@);
            lemma_right_after(waited, had, *story, *memory, note@);
            if over {
                lemma_calls_of(waited, *story);
                reveal(asked_well);
                reveal(can_ask);
                lemma_right_tells(story.book(), story.driver().view(), note@);
            }
        }
    }
    gave?;
    Ok(over)
}

/// The host gives up what has come to the chips for good. The driver is asked nothing.
pub(super) fn give_up<D: ProgramDriver>(
    story: &mut DeviceStory<DeviceOwner<D>>,
    memory: &mut RangeContents,
) -> (r: Result<(), CallStopped>)
    requires
        can_ask(*old(story), *old(memory)),
    ensures
        asked_on(*old(story), *final(story)),
        final(memory).told().map.allocations == old(memory).told().map.allocations,
        r is Ok ==> asked_well(*old(story), *old(memory), *final(story), *final(memory))
            && final(story).calls() == old(story).calls(),
{
    let ghost (before, had) = (*story, *memory);
    proof {
        reveal(can_ask);
        had.lemma_on_dev(before.driver().view(), before.book().dev());
    }
    let gave = memory.let_go(story.ask());
    proof {
        lemma_calls_of(before, *story);
        reveal(asked_on);
        if gave is Ok {
            reveal(asked_well);
            reveal(same_bytes);
            reveal(line_goes_on);
        }
    }
    gave
}

/// **The bytes of a read-back that is over**: those that its entry laid.
pub(super) fn bytes_of<D: ProgramDriver>(
    story: &mut DeviceStory<DeviceOwner<D>>,
    memory: &RangeContents,
    read: Reading,
    note: Ghost<TicketNote>,
) -> (r: Result<Vec<u8>, CallStopped>)
    requires
        can_ask(*old(story), *memory),
        note_right(old(story).book(), old(story).driver().view(), note@),
        work_says(Work::Read(read), note@),
    ensures
        asked_on(*old(story), *final(story)),
        r matches Ok(bytes) ==> {
            &&& asked_well(*old(story), *memory, *final(story), *memory)
            &&& bytes@ == note@.bytes && slot_holds(final(story).story(), note@.n, bytes@)
        },
{
    let ghost first = *story;
    let Reading { read, asked } = read;
    assert(note@.numbers[0] == read.at());
    proof {
        lemma_not_asked(first, *memory);
        reveal(can_ask);
    }
    let taken = told(story.ask().take(read));
    proof {
        if taken is Ok && taken->Ok_0 is Bytes {
            lemma_taken(first, first, *story, *memory, note@, 0, taken->Ok_0->Bytes_0@);
        } else if taken is Ok {
            lemma_asked(first, *story, *memory);
        } else {
            lemma_calls_of(first, *story);
            reveal(asked_on);
            reveal(quiet);
        }
    }
    let came = match taken? {
        ReadTaken::Bytes(bytes) => bytes,
        ReadTaken::Running(_) => return Err(CallStopped::lost(words::WRONG_ANSWER)),
    };
    proof {
        reveal(note_right);
        lemma_note_brings(first.story(), first.driver().view(), note@, came@);
        reveal(asked_on);
    }
    match asked.bytes(came) {
        Some(bytes) => Ok(bytes),
        None => Err(CallStopped::lost(words::WRONG_ANSWER)),
    }
}

/// The bytes of read `j` were taken: they are what its read brought, and the owner went on.
proof fn lemma_taken<D: ProgramDriver>(
    first: DeviceStory<DeviceOwner<D>>,
    before: DeviceStory<DeviceOwner<D>>,
    after: DeviceStory<DeviceOwner<D>>,
    memory: RangeContents,
    t: TicketNote,
    j: int,
    bytes: Seq<u8>,
)
    requires
        note_right(first.book(), first.driver().view(), t),
        t.joins is Some,
        0 <= j < t.numbers.len(),
        asked_on(first, before),
        asked_well(first, memory, before, memory),
        after.book() == before.book(),
        after.driver().wf(),
        ({
            let (was, now) = (before.driver().view(), after.driver().view());
            &&& was.reads.contains_key(t.numbers[j])
            &&& was.calls[was.reads[t.numbers[j]]] matches CallMade::Read { array } && bytes
                == array.bytes
            &&& quiet(was.calls, now.calls, did::<D>())
            &&& now == (OwnerView {
                calls: now.calls,
                reads: was.reads.remove(t.numbers[j]),
                ..was
            })
        }),
    ensures
        asked_on(before, after),
        asked_well(before, memory, after, memory),
        bytes == brought(first.driver().view().calls, named_by(first.story().entries[t.n].note)[j]),
{
    let (v, was, now) = (first.driver().view(), before.driver().view(), after.driver().view());
    assert(can_ask(before, memory) && line_goes_on(v, was)) by {
        reveal(asked_well);
    }
    lemma_calls_of(before, after);
    assert(was.calls.is_prefix_of(now.calls)) by {
        reveal(quiet);
    }
    assert(can_ask(after, memory) && asked_on(before, after)) by {
        reveal(can_ask);
        reveal(asked_on);
        after.driver_went_on(before);
        lemma_values_same(memory, was, now, before.book().dev());
    }
    assert(asked_well(before, memory, after, memory)) by {
        reveal(asked_well);
        reveal(same_bytes);
        reveal(line_goes_on);
    }
    reveal(note_right);
    reveal(note_stands);
    reveal(brings);
    reveal(line_goes_on);
    let by = named_by(first.story().entries[t.n].note);
    assert(v.line.contains_key(t.numbers[j]));
    assert(v.reads.contains_key(t.numbers[j]) && was.reads[t.numbers[j]] == by[j]);
    assert(was.calls[by[j]] == v.calls[by[j]]);
}

} // verus!
