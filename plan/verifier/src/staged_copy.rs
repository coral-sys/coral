//! **One staged copy, as a plan states it** (`staged_copy`): a host unit fills a slot from an
//! inbox, and a later upload copies the slot to a device buffer. A record's block part and a run of
//! a table's rows both reach a GPU this way; they differ only in where the copy starts in the
//! device buffer: at its first byte, or at the word that a parameter of the plan gives (`first`).
//!
//! Each of the two units is the only writer of its target, no event writes the inbox, and the
//! three buffers have constant lengths. The copy moves `len` bytes, more than none and a multiple
//! of four. What the bytes mean is not said here: a table's meaning is a statement about the words
//! that arrive, and the channel of `coral-runtime-staged-copies` says which bytes arrived.
#[cfg(verus_keep_ghost)]
use crate::const_len::const_len;
#[cfg(verus_keep_ghost)]
use crate::only_upload::never_written;
#[cfg(verus_keep_ghost)]
use coral_plan_devices::copy::upload_in;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::data::{AffineData, ArgData, ContractData};
use coral_plan_ir::ids::{BufferIx, ParamIx};
#[cfg(verus_keep_ghost)]
use coral_plan_ir::data::DeploymentData;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::staged_tables::only_upload_writes;
use vstd::prelude::*;

verus! {

/// **A copy of `len` bytes from an inbox to a device buffer, through a host slot.**
#[derive(Clone, Copy)]
pub struct StagedCopy {
    /// The host buffer that the bytes are put in.
    pub inbox: BufferIx,
    /// The unit that fills the slot from the inbox.
    pub fill: usize,
    /// The host slot between.
    pub slot: BufferIx,
    /// The unit that uploads the slot.
    pub upload: usize,
    /// The device buffer.
    pub dst: BufferIx,
    /// The parameter that gives the first word written in `dst`. `None` is word 0.
    pub first: Option<ParamIx>,
    /// The bytes moved: those of the inbox and the slot.
    pub len: usize,
    /// The bytes of `dst`.
    pub dst_len: usize,
}

/// The term reads no memory and is `n` under `args`.
// verus-lint: allow(no-new-open-spec): one evaluation
pub open spec fn evaluates_to(args: Args, a: AffineData, n: int) -> bool {
    a.words@.len() == 0 && eval_linear(args, Seq::empty(), a.linear.den()) == Some(n)
}

/// The byte of the destination at which a copy that starts at `first` writes, under `args`.
// verus-lint: allow(no-new-open-spec): one lookup, which a reader of `moves` meets at its record's arguments
pub open spec fn dst_at(args: Args, first: Option<ParamIx>) -> int {
    match first {
        Some(p) => 4 * args.ints[ParamId(p.0 as nat)],
        None => 0,
    }
}

/// **The one launch of contract `k` copies `len` bytes** from the first byte of `from` to `to`, at
/// the byte that `first` gives (`dst_at`), under all arguments that give that parameter.
#[verifier::opaque]
pub open spec fn moves(
    k: ContractData,
    from: BufferIx,
    to: BufferIx,
    first: Option<ParamIx>,
    len: int,
) -> bool {
    let args = k.events@[0].launches@[0].args@;
    &&& k.events@.len() == 1 && k.events@[0].launches@.len() == 1 && args.len() == 3
    &&& match (args[0], args[1], args[2]) {
        (
            ArgData::Ptr { buffer: a, offset: x },
            ArgData::Ptr { buffer: b, offset: y },
            ArgData::Scalar { value: n, .. },
        ) => {
            &&& a == from && b == to
            &&& forall|v: Args|
                #![trigger dst_at(v, first)]
                (first matches Some(p) ==> v.ints.contains_key(ParamId(p.0 as nat)))
                    ==> evaluates_to(v, x, 0) && evaluates_to(v, y, dst_at(v, first))
                    && evaluates_to(v, n, len)
        },
        _ => false,
    }
}

/// **Copy `c` is plan `q`'s.** The fill comes before the upload. The upload copies the whole slot
/// to the device buffer at `c.first`'s word, and it is the only writer of that buffer. The fill
/// copies the whole inbox to the slot, and it is the only writer of the slot. No event writes the
/// inbox. Inbox and slot are `c.len` bytes long, the device buffer `c.dst_len`, all constants. A
/// copy to word 0 fits in the device buffer.
#[verifier::opaque]
pub open spec fn staged_copy(d: DeploymentData, q: int, c: StagedCopy) -> bool {
    let p = d.plans@[q];
    let up = d.contracts@[p.units@[c.upload as int].contract.0 as int];
    let fill = d.contracts@[p.units@[c.fill as int].contract.0 as int];
    &&& 0 <= q < d.plans@.len() && c.fill < c.upload < p.units@.len()
    &&& upload_in(d.devices@, p.frame, up)
    &&& moves(up, c.slot, c.dst, c.first, c.len as int)
    &&& moves(fill, c.inbox, c.slot, None, c.len as int)
    &&& only_upload_writes(d.den(), q as nat, c.upload as int, 0, BufferId(c.dst.0 as nat))
    &&& only_upload_writes(d.den(), q as nat, c.fill as int, 0, BufferId(c.slot.0 as nat))
    &&& never_written(d.den(), q as nat, BufferId(c.inbox.0 as nat))
    &&& const_len(p.frame, c.inbox.0 as int, c.len as int) && const_len(
        p.frame,
        c.slot.0 as int,
        c.len as int,
    )
    &&& const_len(p.frame, c.dst.0 as int, c.dst_len as int)
    &&& 0 < c.len && c.len % 4 == 0 && (c.first is None ==> c.len <= c.dst_len)
}

} // verus!
