//! What a plan's copies say of its tables, found once for all who ask while the plan is opened: the
//! pairs of words that the copies make equal, the one listing of the plan's events, and the staged
//! copies found so far. A listing walks every event of the plan and is made for the first question
//! about a writer; each question after it only looks through the list.
//!
//! A staged copy is read off the plan's launches (`open_staged_copy`): the upload's launch names
//! its slot and its device buffer, the slot's one writer is the fill, and the fill's launch names
//! the inbox. A record's block part and a run of the block table both come this way.
use super::record_open::{find_part_copy, PlanPlacesFault};
use coral_plan_verifier::const_len::find_const_len;
use coral_plan_analysis::event_tiles::EventTiles;
use coral_plan_devices::copy::check_upload;
use coral_plan_devices::copy::host::pair_of;
use coral_plan_ir::data::{AffineData, ArgData, ContractData, DeploymentData, FrameData, VarData};
use coral_plan_ir::ids::{BufferIx, ParamIx};
use coral_plan_verifier::only_upload::{find_one_writer, list_plan_events};
use coral_plan_verifier::staged_copy::StagedCopy;
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use {
    super::record_open::part_copy,
    coral_plan_verifier::const_len::const_len,
    coral_plan_ir::bounds::input_bounds_ok,
    coral_plan_ir::data::LinearData,
    coral_plan_verifier::only_upload::never_written,
    coral_plan_verifier::staged_copy::{dst_at, evaluates_to, moves, staged_copy},
    coral_spec::execution::memory::{
        eval_linear, sum_strides, sum_terms, var_val, Args, BufferId, ParamId,
    },
    coral_spec::execution::run::staged_tables::only_upload_writes,
};

verus! {

/// Why `open_staged_copy` refused a unit.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum CopyFault {
    /// The unit's launch is not a copy of a constant length, more than none and whole words, from
    /// the first byte of a buffer to the first byte of another or to the word that a parameter
    /// gives; or it is no upload.
    Upload,
    /// Another event than the upload writes the device buffer.
    Writers,
    /// The slot is not filled by one earlier unit alone, with as many bytes, from the first byte
    /// of a buffer that no event writes.
    Fill,
    /// The slot or the inbox is not as long as the copy, a constant.
    Length,
    /// The device buffer has no constant length, or a copy to its first byte is longer.
    DstLength,
}

/// What the one launch of a contract copies (`moves`).
struct LaunchCopy {
    from: BufferIx,
    to: BufferIx,
    first: Option<ParamIx>,
    len: usize,
}

/// `4 * p` and a constant, as the core evaluates them.
proof fn lemma_terms(v: Args, l: LinearData, first: Option<ParamIx>)
    requires
        l.stride_terms@.len() == 0,
        first matches Some(p) ==> v.ints.contains_key(ParamId(p.0 as nat)),
    ensures
        l.terms@.len() == 0 ==> eval_linear(v, Seq::empty(), l.den()) == Some(l.constant as int),
        first is Some && l.constant == 0 && l.terms@.len() == 1 && l.terms@[0] == (
            4i64,
            VarData::Param(first->Some_0),
        ) ==> eval_linear(v, Seq::empty(), l.den()) == Some(
            4 * v.ints[ParamId(first->Some_0.0 as nat)],
        ),
{
    reveal(var_val);
    reveal_with_fuel(sum_terms, 2);
    reveal_with_fuel(sum_strides, 1);
    let ts = l.den().terms;
    assert(ts.len() == l.terms@.len() && l.den().stride_terms.len() == 0);
    if ts.len() == 1 {
        assert(ts[0] == (l.terms@[0].0 as int, l.terms@[0].1.den()));
    }
}

/// **The three terms of a copy's launch**: a source at byte 0, a count of `len`, and a destination
/// at byte 0 or at the word that parameter `first` gives, under every argument that gives it.
proof fn lemma_copy_terms(
    x: AffineData,
    y: AffineData,
    n: AffineData,
    first: Option<ParamIx>,
    len: int,
)
    requires
        x.words@.len() == 0 && x.linear.stride_terms@.len() == 0 && x.linear.terms@.len() == 0
            && x.linear.constant == 0,
        n.words@.len() == 0 && n.linear.stride_terms@.len() == 0 && n.linear.terms@.len() == 0
            && n.linear.constant == len,
        y.words@.len() == 0 && y.linear.stride_terms@.len() == 0,
        first is None ==> y.linear.terms@.len() == 0 && y.linear.constant == 0,
        first is Some ==> y.linear.constant == 0 && y.linear.terms@.len() == 1 && y.linear.terms@[0]
            == (4i64, VarData::Param(first->Some_0)),
    ensures
        forall|v: Args|
            #![trigger dst_at(v, first)]
            (first matches Some(p) ==> v.ints.contains_key(ParamId(p.0 as nat))) ==> evaluates_to(
                v,
                x,
                0,
            ) && evaluates_to(v, y, dst_at(v, first)) && evaluates_to(v, n, len),
{
    assert forall|v: Args|
        #![trigger dst_at(v, first)]
        (first matches Some(p) ==> v.ints.contains_key(ParamId(p.0 as nat))) implies evaluates_to(
        v,
        x,
        0,
    ) && evaluates_to(v, y, dst_at(v, first)) && evaluates_to(v, n, len) by {
        lemma_terms(v, x.linear, first);
        lemma_terms(v, y.linear, first);
        lemma_terms(v, n.linear, first);
    }
}

/// The constant that the term is, if it is one.
fn constant_of(a: &AffineData) -> (r: Option<i64>)
    ensures
        r matches Some(n) ==> a.words@.len() == 0 && a.linear.stride_terms@.len() == 0
            && a.linear.terms@.len() == 0 && a.linear.constant == n,
{
    if a.words.is_empty() && a.linear.stride_terms.is_empty() && a.linear.terms.is_empty() {
        Some(a.linear.constant)
    } else {
        None
    }
}

/// The parameter `p`, if the term is `4 * p`.
fn words_at(a: &AffineData) -> (r: Option<ParamIx>)
    ensures
        r matches Some(p) ==> a.words@.len() == 0 && a.linear.constant == 0
            && a.linear.stride_terms@.len() == 0 && a.linear.terms@.len() == 1 && a.linear.terms@[0]
            == (4i64, VarData::Param(p)),
{
    let l = &a.linear;
    if !a.words.is_empty() || l.constant != 0 || !l.stride_terms.is_empty() || l.terms.len() != 1
        || l.terms[0].0 != 4 {
        return None;
    }
    match l.terms[0].1 {
        VarData::Param(p) => Some(p),
        _ => None,
    }
}

/// The launch of `k`, if it is a copy of whole words, more than none, from the first byte of a
/// buffer, to the first byte of another or to the word that a parameter gives.
fn match_copy(k: &ContractData) -> (r: Option<LaunchCopy>)
    ensures
        r matches Some(m) ==> moves(*k, m.from, m.to, m.first, m.len as int) && 0 < m.len && m.len
            % 4 == 0,
{
    if k.events.len() != 1 || k.events[0].launches.len() != 1 || k.events[0].launches[0].args.len()
        != 3 {
        return None;
    }
    let args = &k.events[0].launches[0].args;
    let (from, x, to, y, n) = match (&args[0], &args[1], &args[2]) {
        (
            ArgData::Ptr { buffer: a, offset: x },
            ArgData::Ptr { buffer: b, offset: y },
            ArgData::Scalar { value: n, .. },
        ) => (*a, x, *b, y, n),
        _ => return None,
    };
    let bytes = constant_of(n)?;
    if constant_of(x)? != 0 || bytes <= 0 || bytes % 4 != 0 || bytes as u64 > usize::MAX as u64 {
        return None;
    }
    let first = words_at(y);
    if first.is_none() && constant_of(y)? != 0 {
        return None;
    }
    let len = bytes as usize;
    proof {
        reveal(moves);
        lemma_copy_terms(*x, *y, *n, first, len as int);
    }
    Some(LaunchCopy { from, to, first, len })
}

/// The unit of plan `q` whose first event alone writes buffer `b`, or `None` if no event does.
/// `Err`: another event writes it too.
fn writer_of(d: &DeploymentData, q: usize, b: BufferIx, listed: &EventTiles, steps: &mut u64) -> (r:
    Result<Option<usize>, ()>)
    requires
        input_bounds_ok(*d),
        q < d.plans@.len(),
        listed.are_of(d.plans@[q as int], d.contracts@),
    ensures
        r matches Ok(Some(u)) ==> u < d.plans@[q as int].units@.len() && only_upload_writes(
            d.den(),
            q as nat,
            u as int,
            0,
            BufferId(b.0 as nat),
        ),
        r matches Ok(None) ==> never_written(d.den(), q as nat, BufferId(b.0 as nat)),
{
    if b.0 > usize::MAX as u64 {
        return Err(());
    }
    proof {
        assert(b.0 as usize as nat == b.0 as nat);
    }
    match find_one_writer(d, q, b.0 as usize, listed, steps) {
        Ok(Some((u, 0))) => Ok(Some(u)),
        Ok(None) => Ok(None),
        _ => Err(()),
    }
}

/// The constant length of buffer `b` of frame `f`, if it has one.
fn len_of(f: &FrameData, b: BufferIx) -> (r: Option<usize>)
    ensures
        r matches Some(n) ==> const_len(*f, b.0 as int, n as int),
{
    if b.0 > usize::MAX as u64 {
        return None;
    }
    assert(b.0 as usize as int == b.0 as int);
    find_const_len(f, b.0 as usize)
}

/// **The staged copy whose upload is unit `u` of plan `q`**, read off the two launches. Refused by
/// name: an upload that is no copy of a run of words, a device buffer with another writer, a slot
/// that is not filled by one earlier copy of as many bytes from a buffer that no event writes, and
/// buffers without constant lengths.
pub fn open_staged_copy(
    d: &DeploymentData,
    q: usize,
    u: usize,
    listed: &EventTiles,
    steps: &mut u64,
) -> (r: Result<StagedCopy, CopyFault>)
    requires
        input_bounds_ok(*d),
        q < d.plans@.len(),
        u < d.plans@[q as int].units@.len(),
        listed.are_of(d.plans@[q as int], d.contracts@),
    ensures
        r matches Ok(c) ==> c.upload == u && staged_copy(*d, q as int, c) && const_len(
            d.plans@[q as int].frame,
            c.inbox.0 as int,
            c.len as int,
        ) && const_len(d.plans@[q as int].frame, c.slot.0 as int, c.len as int) && const_len(
            d.plans@[q as int].frame,
            c.dst.0 as int,
            c.dst_len as int,
        ),
{
    let p = &d.plans[q];
    proof {
        coral_plan_ir::bounds::lemma_bounds_unit(*d, q as int, u as int);
    }
    let nk = d.contracts.len();
    let ci = p.units[u].contract.0;
    assert(ci < nk as u64);
    let k = &d.contracts[ci as usize];
    let Some(up) = match_copy(k) else { return Err(CopyFault::Upload) };
    if !check_upload(d.devices.as_slice(), &p.frame, k) {
        return Err(CopyFault::Upload);
    }
    match writer_of(d, q, up.to, listed, steps) {
        Ok(Some(w)) if w == u => {},
        _ => return Err(CopyFault::Writers),
    }
    let fill = match writer_of(d, q, up.from, listed, steps) {
        Ok(Some(w)) if w < u => w,
        _ => return Err(CopyFault::Fill),
    };
    proof {
        coral_plan_ir::bounds::lemma_bounds_unit(*d, q as int, fill as int);
    }
    let cf = p.units[fill].contract.0;
    assert(cf < nk as u64);
    let inbox = match match_copy(&d.contracts[cf as usize]) {
        Some(m) if m.first.is_none() && m.to.0 == up.from.0 && m.len == up.len => m.from,
        _ => return Err(CopyFault::Fill),
    };
    match writer_of(d, q, inbox, listed, steps) {
        Ok(None) => {},
        _ => return Err(CopyFault::Fill),
    }
    let f = &p.frame;
    match (len_of(f, inbox), len_of(f, up.from)) {
        (Some(a), Some(b)) if a == up.len && b == up.len => {},
        _ => return Err(CopyFault::Length),
    }
    let dst_len = match len_of(f, up.to) {
        Some(n) if up.first.is_some() || up.len <= n => n,
        _ => return Err(CopyFault::DstLength),
    };
    let c = StagedCopy {
        inbox,
        fill,
        slot: up.from,
        upload: u,
        dst: up.to,
        first: up.first,
        len: up.len,
        dst_len,
    };
    proof {
        reveal(staged_copy);
    }
    Ok(c)
}

/// Whether `a` and `b` are one copy.
pub fn same_copy(a: &StagedCopy, b: &StagedCopy) -> (r: bool)
    ensures
        r ==> *a == *b,
{
    let first = match (a.first, b.first) {
        (None, None) => true,
        (Some(x), Some(y)) => x.0 == y.0,
        _ => false,
    };
    first && a.inbox.0 == b.inbox.0 && a.fill == b.fill && a.slot.0 == b.slot.0 && a.upload
        == b.upload && a.dst.0 == b.dst.0 && a.len == b.len && a.dst_len == b.dst_len
}

/// Every word pair the plan's units state after their first event.
fn plan_pairs(d: &DeploymentData, q: usize) -> (r: Vec<(BufferIx, BufferIx, i64)>)
    requires
        input_bounds_ok(*d),
        q < d.plans@.len(),
{
    let p = &d.plans[q];
    let mut r: Vec<(BufferIx, BufferIx, i64)> = Vec::new();
    let mut u: usize = 0;
    while u < p.units.len()
        invariant
            input_bounds_ok(*d),
            q < d.plans@.len(),
            *p == d.plans@[q as int],
        decreases p.units@.len() - u,
    {
        proof {
            coral_plan_ir::bounds::lemma_bounds_unit(*d, q as int, u as int);
        }
        let c = p.units[u].contract.0;
        let nk = d.contracts.len();
        assert(c < nk as u64);
        let k = &d.contracts[c as usize];
        if !k.events.is_empty() {
            let post = &k.events[0].int_post;
            let mut i: usize = 0;
            while i < post.len()
                decreases post@.len() - i,
            {
                if let Some(x) = pair_of(&post[i]) {
                    r.push(x);
                }
                i += 1;
            }
        }
        u += 1;
    }
    r
}

/// What the copies of one plan say, as far as somebody asked.
pub struct CopyChains {
    /// The pairs of words that the plan's copies make equal.
    pairs: Vec<(BufferIx, BufferIx, i64)>,
    /// The memory tiles of each event of the plan, once somebody asked who writes a buffer.
    listed: Option<EventTiles>,
    /// The copies of block parts found so far.
    chains: Vec<StagedCopy>,
}

impl CopyChains {
    /// The listing and each copy belong to plan `q`.
    pub closed spec fn of(self, d: DeploymentData, q: int) -> bool {
        &&& self.listed matches Some(t) ==> t.are_of(d.plans@[q], d.contracts@)
        &&& forall|i: int|
            0 <= i < self.chains@.len() ==> #[trigger] part_copy(d, q, self.chains@[i])
    }

    /// The pairs of plan `q`, before anybody asked for a writer or a copy.
    pub fn of_plan(d: &DeploymentData, q: usize) -> (r: Self)
        requires
            input_bounds_ok(*d) && q < d.plans@.len(),
        ensures
            r.of(*d, q as int),
    {
        CopyChains { pairs: plan_pairs(d, q), listed: None, chains: Vec::new() }
    }

    /// The pairs of words that the plan's copies make equal.
    pub fn pairs(&self) -> &[(BufferIx, BufferIx, i64)] {
        self.pairs.as_slice()
    }

    /// Lists the plan's events, if nobody did yet. `Err`: one of them cannot be listed.
    fn list(&mut self, d: &DeploymentData, q: usize, steps: &mut u64) -> (r: Result<
        (),
        PlanPlacesFault,
    >)
        requires
            input_bounds_ok(*d) && q < d.plans@.len(),
            old(self).of(*d, q as int),
        ensures
            final(self).of(*d, q as int),
            r is Ok ==> final(self).listed is Some,
    {
        if self.listed.is_none() {
            match list_plan_events(d, q, 0, steps) {
                Ok(t) => self.listed = Some(t),
                Err(_) => return Err(PlanPlacesFault::Writers),
            }
        }
        Ok(())
    }

    /// **The one event of plan `q` that writes buffer `b`**, or `None` if no event writes it
    /// (`find_one_writer`). `Err`: two events write it, or the plan's events cannot be listed.
    pub fn one_writer(&mut self, d: &DeploymentData, q: usize, b: usize, steps: &mut u64) -> (r:
        Result<Option<(usize, usize)>, PlanPlacesFault>)
        requires
            input_bounds_ok(*d) && q < d.plans@.len(),
            old(self).of(*d, q as int),
        ensures
            final(self).of(*d, q as int),
            r matches Ok(Some((u0, j0))) ==> only_upload_writes(
                d.den(),
                q as nat,
                u0 as int,
                j0 as int,
                BufferId(b as nat),
            ),
            r matches Ok(Some((u0, j0))) ==> u0 < d.plans@[q as int].units@.len(),
            r matches Ok(None) ==> never_written(d.den(), q as nat, BufferId(b as nat)),
    {
        self.list(d, q, steps)?;
        let Some(listed) = &self.listed else {
            return Err(PlanPlacesFault::Writers);
        };
        match find_one_writer(d, q, b, listed, steps) {
            Ok(w) => Ok(w),
            Err(_) => Err(PlanPlacesFault::Writers),
        }
    }

    /// **The copy of a block part to device block `dev`** (`find_part_copy`), searched for once:
    /// every cache fact of one GPU names the same block.
    pub fn chain(&mut self, d: &DeploymentData, q: usize, dev: BufferIx, steps: &mut u64) -> (r:
        Result<StagedCopy, PlanPlacesFault>)
        requires
            input_bounds_ok(*d) && q < d.plans@.len(),
            old(self).of(*d, q as int),
        ensures
            final(self).of(*d, q as int),
            r matches Ok(c) ==> c.dst == dev && part_copy(*d, q as int, c),
    {
        let mut i: usize = 0;
        while i < self.chains.len()
            invariant
                self.of(*d, q as int),
                i <= self.chains@.len(),
            decreases self.chains@.len() - i,
        {
            if self.chains[i].dst.0 == dev.0 {
                return Ok(self.chains[i]);
            }
            i += 1;
        }
        self.list(d, q, steps)?;
        let Some(listed) = &self.listed else {
            return Err(PlanPlacesFault::Writers);
        };
        let c = find_part_copy(d, q, dev, listed, steps)?;
        let ghost had = self.chains@;
        self.chains.push(c);
        assert(forall|k: int| 0 <= k < had.len() ==> #[trigger] self.chains@[k] == had[k]);
        Ok(c)
    }
}

} // verus!
