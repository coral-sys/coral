//! **Every part of a record's checked block goes to a host unit of the record.** The check of a
//! record's block (`CheckedBlock`) says what holds where the block's bytes lie. The record's host
//! units bring them there: they copy each part from its host buffer into a staging slot. So a part
//! that no unit takes would be checked and never sent.
//!
//! [`give_block`] cuts from the block, by its parts, the bytes that the session gives for the
//! record's work list. [`check_inbox_given`] then looks in the list, for each part, for a host unit
//! that reads the part's buffer from its first byte on, as many bytes as the part has. It compares
//! an address and a length and no bytes, since the list says that a unit has the bytes given at the
//! range it reads (`record_works`).
//!
//! Its result, `inbox_given`, is about the list. The runner's log says that a host entry has its
//! item's source and bytes, which makes it the `block_given` that `block_stays` takes.
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::host_units::HostUnits;
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::event_work::{lemma_host_work, work_right, SessionInput, SideIndices};
use coral_runtime_runner::runner::plan_events::sources::HostSource;
use coral_runtime_runner::runner::record::runs_at::RunAt;
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::work_list::{
    holds_unsliced_events, lemma_rest_entry, lemma_rest_slice,
};
use coral_runtime_runner::runner::record::work_list::WorkList;
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::EventWork;
use coral_runtime_runner::runner::record::Doing;
use coral_runtime_table_checks::staged_facts::record_check::InboxPart;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::record_check::{parts_apart, parts_inside};
#[cfg(verus_keep_ghost)]
use super::record_works::{
    extra_right, first_given, given_at, item_right, part_of, slot_right, works_right,
    InvocationParts,
};
use coral_runtime_plugin::plugin::backend::InvocationFrame;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::backend::{frame_args, Backend, HostKernel};
use crate::session::homes::opened::AllocationSourceBytes;
use coral_runtime_plugin::plugin::host_sources::LiveHostSlice;
#[cfg(verus_keep_ghost)]
use crate::session::homes::{opened::given_named, AllocationRange};
#[cfg(verus_keep_ghost)]
use coral_plan_ir::data::FrameData;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::backend::DevRange;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::SessionId;
use coral_runtime_plugin::plugin::resolve::base_value;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::BufferId;
use vstd::prelude::*;
use vstd::slice::slice_subrange;

verus! {

/// What a record sends from the host: what the session gave for its list, and its checked block.
// verus-lint: allow(bytes): the block is host bytes, as the host kernel's `runs` takes them
pub ghost struct HostInputs<'a> {
    /// The bytes given, by host buffer.
    pub given: Seq<(u64, LiveHostSlice<'a>)>,
    /// The block.
    pub block: Seq<u8>,
}

/// Item `i` of the list gives part `p` of the block to a host unit: its source starts at the first
/// byte of the part's buffer and is as long as the part, and its bytes are the part's.
// verus-lint: allow(bytes): the block is host bytes, as the host kernel's `runs` takes them
#[verifier::opaque]
pub open spec fn part_item(
    frame: InvocationFrame,
    ws: Seq<EventWork>,
    p: InboxPart,
    block: Seq<u8>,
    i: int,
) -> bool {
    let b = BufferId(p.buffer.0 as nat);
    &&& 0 <= i < ws.len() && 0 <= p.start <= p.end <= block.len() && frame_args(
        frame,
    ).base.contains_key(b)
    &&& ws[i].work matches Doing::Host { from, .. } && from.range().addr() == frame_args(
        frame,
    ).base[b] && from.range().len() == p.end - p.start && from@ == block.subrange(
        p.start as int,
        p.end as int,
    )
}

/// Some host unit of the list takes the whole of part `p`.
// verus-lint: allow(bytes): the block is host bytes, as the host kernel's `runs` takes them
#[verifier::opaque]
pub open spec fn part_taken(
    frame: InvocationFrame,
    ws: Seq<EventWork>,
    p: InboxPart,
    block: Seq<u8>,
) -> bool {
    exists|i: int| #[trigger] part_item(frame, ws, p, block, i)
}

/// **Every part of the block is given to some host unit of the list.** If the fills of two devices
/// read one inbox, one of them is enough here. That each device's upload stages the part is what
/// `part_sent` says (`block_stays`).
// verus-lint: allow(bytes): the block is host bytes, as the host kernel's `runs` takes them
#[verifier::opaque]
pub open spec fn inbox_given(
    frame: InvocationFrame,
    ws: Seq<EventWork>,
    parts: Seq<InboxPart>,
    block: Seq<u8>,
) -> bool {
    forall|x: int| 0 <= x < parts.len() ==> part_taken(frame, ws, #[trigger] parts[x], block)
}

/// The first bytes that the session gives for the buffer of part `p` are the part's bytes.
// verus-lint: allow(bytes): the block is host bytes, as the host kernel's `runs` takes them
#[verifier::opaque]
pub open spec fn gives_part(
    given: Seq<(u64, LiveHostSlice)>,
    p: InboxPart,
    block: Seq<u8>,
) -> bool {
    0 <= p.start <= p.end <= block.len() && exists|n: int| #[trigger]
        first_given(given, p.buffer.0, n) && given[n].1@ == block.subrange(
            p.start as int,
            p.end as int,
        )
}

/// `gives_part` for every part.
// verus-lint: allow(bytes): the block is host bytes, as the host kernel's `runs` takes them
#[verifier::opaque]
pub open spec fn gives_block(
    given: Seq<(u64, LiveHostSlice)>,
    parts: Seq<InboxPart>,
    block: Seq<u8>,
) -> bool {
    forall|x: int| 0 <= x < parts.len() ==> gives_part(given, #[trigger] parts[x], block)
}

/// Item `i` of the list, if it is a host unit, reads the one buffer that `of` has for it, and its
/// bytes are those given at its source.
#[verifier::opaque]
pub open spec fn host_item_given(
    of: Seq<HostSource>,
    given: Seq<(u64, LiveHostSlice)>,
    frame: InvocationFrame,
    ws: Seq<EventWork>,
    i: int,
) -> bool {
    ws[i].work matches Doing::Host { from, .. } ==> (of[i] matches HostSource::Host { buffer }
        && given_at(given, buffer, frame, from.range(), from@))
}

/// `host_item_given` for every item of the list.
#[verifier::opaque]
pub open spec fn hosts_given(
    of: Seq<HostSource>,
    given: Seq<(u64, LiveHostSlice)>,
    frame: InvocationFrame,
    ws: Seq<EventWork>,
) -> bool {
    of.len() == ws.len() && forall|i: int|
        0 <= i < ws.len() ==> #[trigger] host_item_given(of, given, frame, ws, i)
}

/// **`hosts_given` holds for a record's work list**: it is what `works_right` says of the host
/// units.
pub proof fn lemma_hosts_given<B: Backend, K: HostKernel<B>>(
    k: (K, Seq<K::Unit>),
    hu: HostUnits<K::Unit>,
    x: InvocationParts,
    at: (InvocationFrame, SideIndices),
    ws: Seq<EventWork>,
)
    requires
        works_right::<B, K>(k, hu, x, at, ws),
        x.read_sources.of@.len() == x.events.events@.len(),
    ensures
        hosts_given(x.read_sources.of@, x.host_buffer_bytes@, at.0, ws),
{
    reveal(works_right);
    reveal(hosts_given);
    assert forall|i: int| 0 <= i < ws.len() implies #[trigger] host_item_given(
        x.read_sources.of@,
        x.host_buffer_bytes@,
        at.0,
        ws,
        i,
    ) by {
        reveal(host_item_given);
        assert(item_right::<B, K>(k, hu, x, i, at, ws));
        reveal(item_right);
        if ws[i].work is Host {
            let e = choose|e: SessionInput| #[trigger]
                work_right(
                    *x.deployment,
                    x.plan as int,
                    x.events.events@,
                    i,
                    (at.0, at.1, e),
                    ws[i],
                ) && extra_right::<B, K>(k, hu, x, i, at.0, e) && slot_right(x, i, ws, e);
            lemma_host_work(
                *x.deployment,
                x.plan as int,
                x.events.events@,
                i,
                (at.0, at.1, e),
                ws[i],
            );
            reveal(extra_right);
        }
    }
}

/// `given` has the parts of the block in order, each for its buffer.
// verus-lint: allow(bytes): the block is host bytes, as the host kernel's `runs` takes them
#[verifier::opaque]
pub open spec fn block_cut(
    given: Seq<(u64, AllocationSourceBytes)>,
    parts: Seq<InboxPart>,
    block: Seq<u8>,
) -> bool {
    given.len() == parts.len() && forall|j: int|
        0 <= j < parts.len() ==> (#[trigger] given[j]).0 == parts[j].buffer.0 && given[j].1@
            == block.subrange(parts[j].start as int, parts[j].end as int)
}

/// The parts' bytes, one entry for each part, for `SessionAllocations::record_frame` to name.
// verus-lint: allow(bytes): the block is host bytes, as the host kernel's `runs` takes them
pub fn give_block<'a>(parts: &[InboxPart], block: &'a [u8]) -> (given: Vec<
    (u64, AllocationSourceBytes<'a>),
>)
    requires
        parts_inside(parts@, block@.len() as int),
    ensures
        block_cut(given@, parts@, block@),
{
    let mut given: Vec<(u64, AllocationSourceBytes<'a>)> = Vec::with_capacity(parts.len());
    let mut x: usize = 0;
    while x < parts.len()
        invariant
            x <= parts@.len(),
            given@.len() == x,
            parts_inside(parts@, block@.len() as int),
            forall|j: int|
                0 <= j < x ==> (#[trigger] given@[j]).0 == parts@[j].buffer.0 && given@[j].1@
                    == block@.subrange(parts@[j].start as int, parts@[j].end as int),
        decreases parts@.len() - x,
    {
        proof {
            reveal(parts_inside);
        }
        let p = &parts[x];
        assert(*p == parts@[x as int]);
        given.push(
            (p.buffer.0, AllocationSourceBytes::Inbox(slice_subrange(block, p.start, p.end))),
        );
        x += 1;
    }
    proof {
        reveal(block_cut);
    }
    given
}

/// The slices that `SessionAllocations::record_frame` returned for the parts give the block.
// verus-lint: allow(bytes): the block is host bytes, as the host kernel's `runs` takes them
pub proof fn lemma_block_given(
    f: FrameData,
    h: (Seq<AllocationRange>, Seq<usize>, (SessionId, Seq<(DevRange, Seq<u8>)>)),
    given: Seq<(u64, AllocationSourceBytes)>,
    named: Seq<(u64, LiveHostSlice)>,
    parts: Seq<InboxPart>,
    block: Seq<u8>,
)
    requires
        parts_apart(parts),
        parts_inside(parts, block.len() as int),
        block_cut(given, parts, block),
        given_named(f, h.0, h.1, h.2, given, named),
    ensures
        gives_block(named, parts, block),
{
    reveal(gives_block);
    reveal(block_cut);
    reveal(given_named);
    assert forall|j: int| 0 <= j < parts.len() implies gives_part(
        named,
        #[trigger] parts[j],
        block,
    ) by {
        reveal(gives_part);
        reveal(parts_inside);
        reveal(parts_apart);
        reveal(first_given);
        assert(named[j].0 == given[j].0 && given[j].0 == parts[j].buffer.0);
        assert forall|m: int| 0 <= m < j implies (#[trigger] named[m]).0 != parts[j].buffer.0 by {
            assert(named[m].0 == given[m].0 && given[m].0 == parts[m].buffer.0);
            assert(parts[m].buffer != parts[j].buffer);
        }
        assert(first_given(named, parts[j].buffer.0, j));
    }
}

/// A unit that reads the buffer's first bytes, as many as the part has, takes the whole part.
// verus-lint: allow(bytes): the block is host bytes, as the host kernel's `runs` takes them
proof fn lemma_whole_part(
    of: Seq<HostSource>,
    given: Seq<(u64, LiveHostSlice)>,
    frame: InvocationFrame,
    ws: Seq<EventWork>,
    p: InboxPart,
    block: Seq<u8>,
    i: int,
)
    requires
        hosts_given(of, given, frame, ws),
        gives_part(given, p, block),
        0 <= i < ws.len(),
        of[i] == (HostSource::Host { buffer: p.buffer.0 }),
        ws[i].work matches Doing::Host { from, .. } && from.range().addr() == frame_args(
            frame,
        ).base[BufferId(p.buffer.0 as nat)] && from.range().len() == p.end - p.start,
    ensures
        part_item(frame, ws, p, block, i),
{
    reveal(hosts_given);
    assert(host_item_given(of, given, frame, ws, i));
    reveal(host_item_given);
    reveal(gives_part);
    reveal(given_at);
    reveal(first_given);
    reveal(part_of);
    reveal(part_item);
    let b = p.buffer.0;
    if let Doing::Host { from, .. } = ws[i].work {
        let n = choose|n: int| #[trigger]
            first_given(given, b, n) && given[n].1@ == block.subrange(p.start as int, p.end as int);
        let m = choose|m: int| #[trigger]
            first_given(given, b, m) && part_of(frame, b, given[m].1@, from.range(), from@);
        assert(n == m) by {
            if n < m {
                assert(given[n].0 != b);
            } else if m < n {
                assert(given[m].0 != b);
            }
        }
        assert(from@ =~= given[n].1@);
    }
}

/// Item `i` of the list is a host unit that reads part `p`'s buffer from its first byte on, as many
/// bytes as the part has.
pub(crate) open spec fn reads_part(
    of: Seq<HostSource>,
    frame: InvocationFrame,
    ws: Seq<EventWork>,
    p: InboxPart,
    i: int,
) -> bool {
    let b = BufferId(p.buffer.0 as nat);
    &&& 0 <= i < ws.len() && of[i] == (HostSource::Host { buffer: p.buffer.0 }) && frame_args(
        frame,
    ).base.contains_key(b)
    &&& ws[i].work matches Doing::Host { from, .. } && from.range().addr() == frame_args(
        frame,
    ).base[b] && from.range().len() == p.end - p.start
}

/// Whether an item of the list gives part `p` to a host unit. `false`: no item does.
// verus-lint: allow(bytes): the block is host bytes, as the host kernel's `runs` takes them
pub(crate) fn check_part_taken(
    of: &[HostSource],
    ws: &WorkList,
    frame: &InvocationFrame,
    p: &InboxPart,
    sent: Ghost<HostInputs>,
    at: Ghost<Seq<RunAt>>,
) -> (r: bool)
    requires
        holds_unsliced_events(*ws, at@),
        hosts_given(of@, sent@.given, *frame, ws@),
        gives_part(sent@.given, *p, sent@.block),
    ensures
        r ==> part_taken(*frame, ws@, *p, sent@.block),
        !r ==> forall|i: int| !#[trigger] reads_part(of@, *frame, ws@, *p, i),
{
    let (device, first) = match base_value(frame.bases.as_slice(), p.buffer.0) {
        Some(x) => x,
        None => return false,
    };
    proof {
        reveal(gives_part);
    }
    let len = (p.end - p.start) as u64;
    let own = ws.own();
    let mut j: usize = 0;
    while j < own.len()
        invariant
            forall|a: int|
                0 <= a < j ==> !reads_part(of@, *frame, ws@, *p, (#[trigger] own@[a]).0 as int),
            j <= own@.len() && own@ == ws.spec_unsliced_entries() && holds_unsliced_events(
                *ws,
                at@,
            ),
            hosts_given(of@, sent@.given, *frame, ws@),
            gives_part(sent@.given, *p, sent@.block),
            len == p.end - p.start,
            frame_args(*frame).base.contains_key(BufferId(p.buffer.0 as nat)),
            frame_args(*frame).base[BufferId(p.buffer.0 as nat)].device.0 == device,
            frame_args(*frame).base[BufferId(p.buffer.0 as nat)].offset == first,
        decreases own@.len() - j,
    {
        let i = own[j].0;
        proof {
            lemma_rest_entry(*ws, at@, j as int);
            reveal(hosts_given);
        }
        if let (HostSource::Host { buffer }, Doing::Host { from, .. }) = (&of[i], &own[j].1.work) {
            let src = from.at();
            if *buffer == p.buffer.0 && src.device_id() == device && src.base_addr() == first
                && src.length() == len {
                proof {
                    lemma_whole_part(of@, sent@.given, *frame, ws@, *p, sent@.block, i as int);
                    reveal(part_taken);
                }
                return true;
            }
        }
        j += 1;
    }
    proof {
        assert forall|i: int| !#[trigger] reads_part(of@, *frame, ws@, *p, i) by {
            if reads_part(of@, *frame, ws@, *p, i) && forall|a: int|
                0 <= a < own@.len() ==> (#[trigger] own@[a]).0 != i {
                lemma_rest_slice(*ws, at@, i);
            }
        }
    }
    false
}

/// **Whether every part of the block goes to a host unit of the list `ws`**, whose events read what
/// `of` says. `sent`: what the session gave for the list, and the block. `Err`: the first part for
/// which no such unit was found.
// verus-lint: allow(bytes): the block is host bytes, as the host kernel's `runs` takes them
pub fn check_inbox_given(
    of: &[HostSource],
    ws: &WorkList,
    frame: &InvocationFrame,
    parts: &[InboxPart],
    sent: Ghost<HostInputs>,
    at: Ghost<Seq<RunAt>>,
) -> (r: Result<(), usize>)
    requires
        holds_unsliced_events(*ws, at@),
        hosts_given(of@, sent@.given, *frame, ws@),
        gives_block(sent@.given, parts@, sent@.block),
    ensures
        r is Ok ==> inbox_given(*frame, ws@, parts@, sent@.block),
{
    let mut x: usize = 0;
    while x < parts.len()
        invariant
            x <= parts@.len() && holds_unsliced_events(*ws, at@),
            hosts_given(of@, sent@.given, *frame, ws@),
            gives_block(sent@.given, parts@, sent@.block),
            forall|j: int|
                0 <= j < x ==> part_taken(*frame, ws@, #[trigger] parts@[j], sent@.block),
        decreases parts@.len() - x,
    {
        proof {
            reveal(gives_block);
            assert(gives_part(sent@.given, parts@[x as int], sent@.block));
        }
        if !check_part_taken(of, ws, frame, &parts[x], sent, at) {
            return Err(x);
        }
        x += 1;
    }
    proof {
        reveal(inbox_given);
    }
    Ok(())
}

} // verus!
