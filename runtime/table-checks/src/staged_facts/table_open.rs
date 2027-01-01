//! **The plans that update the block table, read once when the session opens** ([`open_table`]):
//! one plan for each number of table rows that a run may have (`table_runs::slot_rows`). For each
//! plan this finds the GPUs that have a copy of the table, the host buffer from which each gets the
//! run, and which of the plan's integers is the run's first word. The caller does not give these:
//! they are read off the plan's own launches, as `record_open` reads where a record's tables lie.
//! Refused by name: a plan that copies anything but one run of whole rows to each GPU, a table of
//! another size than the engine's, and a run length without a plan.
//!
//! What it gives, for a record with the integers of a run (`run_ints`): on each GPU there is one
//! upload, whose launch copies the run's bytes from the slot to the run's own place in the table
//! there; the slot has those bytes from the first byte of that GPU's inbox; and slot and inbox are
//! exactly as long as the run. `session/table_sent.rs` in the engine takes the place of the run
//! from the submitted copy.
//!
//! What the plans read of the table, and which other plans may write it, is checked in
//! `table_words` and is part of the conclusion here (`table_opened`).
use super::block_table::BlockTable;
use super::carried::table_facts::{check_update, CopyRefused};
#[cfg(verus_keep_ghost)]
use super::carried::table_facts::{update_keeps, updates_keep};
use super::copy_chains::{open_staged_copy, CopyFault};
use super::device_table::TableRun;
#[cfg(verus_keep_ghost)]
use super::exit_lens::device_of;
use super::exit_lens::find_device_of;
use super::table_words::{
    check_table_reads, check_table_writers, ReadRefused, TableShape, WriteRefused,
};
#[cfg(verus_keep_ghost)]
use super::table_words::{only_writers_write_table, table_read, SpecTableShape};
#[cfg(verus_keep_ghost)]
use super::table_runs::slot_rows;
use coral_plan_ir::data::{ContractData, DeploymentData};
use super::table_runs::slot_length_ok;
use coral_plan_ir::ids::{BufferIx, ParamIx};
use coral_plan_analysis::event_tiles::EventTiles;
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::event_tiles::plans_listed;
use coral_plan_verifier::staged_copy::StagedCopy;
#[cfg(verus_keep_ghost)]
use coral_plan_verifier::staged_copy::staged_copy;
#[cfg(verus_keep_ghost)]
use coral_plan_verifier::const_len::const_len;
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::bounds::input_bounds_ok;

pub use fault::TableFault;

/// Why the table was refused, in a module of its own: Verus generates undocumented accessors for a
/// variant that carries data, so the module allows that and holds nothing else.
mod fault {
    #![allow(
        missing_docs,
        reason = "Verus generates undocumented accessors for variants that carry data"
    )]
    use super::{CopyRefused, ReadRefused, WriteRefused};
    use vstd::prelude::*;

    verus! {

/// Why the block table and the plans do not fit.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum TableFault {
    /// The deployment has no plan of this number.
    NoPlan(usize),
    /// The update plan does not bring the table to any GPU.
    NoCopy,
    /// Unit `unit` of update plan `plan` copies from another device but does not copy a run: it
    /// has more than one launch, or its launch is not a copy of a constant length from a slot's
    /// first byte to four times one parameter.
    Upload { plan: usize, unit: usize },
    /// This unit uploads another run than the plan's first upload.
    OtherRun { plan: usize, unit: usize },
    /// The slot of this upload is not filled as it must be: by one earlier unit alone, with the
    /// same run, from the first byte of a buffer that no event writes. Or the slot or that
    /// buffer is not as long as the run.
    Fill { plan: usize, unit: usize },
    /// An event of the update plan other than this upload writes its table.
    Writers { plan: usize, unit: usize },
    /// This unit uploads to a GPU that an earlier one uploads to.
    OneGpu { plan: usize, unit: usize },
    /// The table that this unit uploads to is not as long as the engine's.
    Size { plan: usize, unit: usize },
    /// The range of parameter `param` leaves out a run of the table or, if no run sets the
    /// parameter, has more than one value.
    Param { plan: usize, param: usize },
    /// The run of this plan is not a whole number of rows, or has a number of rows that no run
    /// may have.
    Rows { plan: usize },
    /// No plan sends a run of this many rows.
    NoLength(usize),
    /// Unit `unit` of update plan `plan` takes part in a call with other GPUs (a collective).
    Collective { plan: usize, unit: usize },
    /// The copies of this plan differ from those of the first update plan.
    OtherCopies { plan: usize },
    /// Unit `unit` of update plan `plan` copies to one GPU, but its fill does not say what it
    /// copies, or its upload states an integer fact that a run of pages may break
    /// (`table_facts::check_update`).
    States { plan: usize, unit: usize, why: CopyRefused },
    /// A plan reads the table in a way that is not allowed (`check_table_reads`).
    Reads(ReadRefused),
    /// A plan that must not write the table does (`check_table_writers`).
    Written(WriteRefused),
}

} // verus!
}

verus! {

/// **A plan that writes a run of `rows` rows of the table to every GPU**, as `open_table` read it
/// from the deployment. The value alone proves nothing: what a proof uses is `update_opened`.
pub struct UpdatePlan {
    /// The plan's number.
    pub plan: usize,
    /// The rows of its run.
    pub rows: usize,
    /// The plan's integers. The one that a run sets has an arbitrary value here.
    pub ints: Vec<i64>,
    /// Which integer is the run's first word.
    pub first: ParamIx,
    /// The GPUs' copies, each to the run's place in that GPU's table.
    pub copies: Vec<StagedCopy>,
}

// ---------------------------------------------------------------- Statements
/// The contract of unit `u` of plan `q`.
// verus-lint: allow(no-new-open-spec): one lookup
pub open spec fn contract_at(d: DeploymentData, q: int, u: int) -> ContractData {
    d.contracts@[d.plans@[q].units@[u].contract.0 as int]
}

/// **Copy `c` of plan `q` brings a run of `len` bytes to one GPU**, to the word that parameter
/// `first` gives in a table of `all` bytes there (`staged_copy`). The three lengths are those of
/// the frame's buffers (`const_len`), as the slot counts compare them.
#[verifier::opaque]
pub open spec fn run_copy(
    d: DeploymentData,
    q: int,
    c: StagedCopy,
    first: ParamIx,
    len: int,
    all: int,
) -> bool {
    let f = d.plans@[q].frame;
    &&& staged_copy(d, q, c) && c.first == Some(first) && c.len == len && c.dst_len == all
    &&& const_len(f, c.dst.0 as int, all) && const_len(f, c.slot.0 as int, len) && const_len(
        f,
        c.inbox.0 as int,
        len,
    )
}

/// Some launch of contract `k`, in any of its events, is a copy from another device.
#[verifier::opaque]
pub open spec fn from_peer(k: ContractData) -> bool {
    exists|j: int, l: int|
        0 <= j < k.events@.len() && 0 <= l < k.events@[j].launches@.len() && (
        #[trigger] k.events@[j].launches@[l]).peer is Some
}

/// The copies between devices that plan `q` makes are those of `cs`, each to a different GPU, so a
/// GPU gets one upload in each record.
#[verifier::opaque]
pub open spec fn uploads_listed(d: DeploymentData, q: int, cs: Seq<StagedCopy>) -> bool {
    &&& forall|u: int|
        0 <= u < d.plans@[q].units@.len() && from_peer(#[trigger] contract_at(d, q, u)) ==> exists|
            c: int,
        |
            0 <= c < cs.len() && (#[trigger] cs[c]).upload == u
    &&& forall|x: int, y: int|
        0 <= x < y < cs.len() ==> device_of(d.plans@[q].frame, (#[trigger] cs[x]).dst.0)
            != device_of(d.plans@[q].frame, (#[trigger] cs[y]).dst.0)
}

/// Some launch of contract `k`, in any of its events, is one GPU's part of a collective.
#[verifier::opaque]
pub open spec fn joins(k: ContractData) -> bool {
    exists|j: int, l: int|
        0 <= j < k.events@.len() && 0 <= l < k.events@[j].launches@.len() && (
        #[trigger] k.events@[j].launches@[l]).comm is Some
}

/// **Plan `q` has no collective.** A submission is the records of the updates and then that of the
/// step, sent with no wait between, and a session on several GPUs counts submissions, not records.
/// So a collective of an update would run at the same time as the step's own, and one would be
/// called directly while a captured graph replays the other. What the libraries say of the two
/// together is not known.
#[verifier::opaque]
pub open spec fn no_collective(d: DeploymentData, q: int) -> bool {
    forall|u: int| 0 <= u < d.plans@[q].units@.len() ==> !joins(#[trigger] contract_at(d, q, u))
}

/// The integers `u.ints`, with the run's own one set, may be a record's. No run sets the others,
/// and each of those has only one allowed value. The range of the run's own integer admits every
/// place of a run of `u.rows` whole rows.
#[verifier::opaque]
pub open spec fn ints_opened(u: UpdatePlan, ps: Seq<(i64, i64)>, rows: int, width: int) -> bool {
    let s = u.first.0 as int;
    &&& s < ps.len() && u.ints@.len() == ps.len()
    &&& forall|p: int| 0 <= p < ps.len() && p != s ==> (#[trigger] ps[p]).0 == u.ints@[p] == ps[p].1
    &&& ps[s].0 <= 0 && width * (rows - u.rows) <= ps[s].1
}

/// **`u` sends runs of `u.rows` rows of a table of `rows` rows of `width` words** to every GPU that
/// has a copy.
#[verifier::opaque]
pub open spec fn update_opened(d: DeploymentData, u: UpdatePlan, rows: int, width: int) -> bool {
    &&& u.plan < d.plans@.len() && u.copies@.len() > 0 && 0 < width
    &&& 0 < u.rows <= rows && slot_rows(u.rows as int, rows)
    &&& ints_opened(u, d.plans@[u.plan as int].frame.params@, rows, width)
    &&& forall|c: int|
        0 <= c < u.copies@.len() ==> run_copy(
            d,
            u.plan as int,
            #[trigger] u.copies@[c],
            u.first,
            4 * (width * u.rows),
            4 * (width * rows),
        )
    &&& uploads_listed(d, u.plan as int, u.copies@)
    &&& no_collective(d, u.plan as int)
}

/// The copies of the table that `u` writes, one buffer for each.
// verus-lint: allow(no-new-open-spec): one field of each copy
pub open spec fn tables_of(u: UpdatePlan) -> Seq<BufferIx> {
    u.copies@.map_values(|c: StagedCopy| c.dst)
}

/// One of the plans sends runs of `n` rows.
#[verifier::opaque]
pub open spec fn has_length(us: Seq<UpdatePlan>, n: int) -> bool {
    exists|i: int| 0 <= i < us.len() && (#[trigger] us[i]).rows == n
}

/// **The update plans of a table**: each sends its run to the same buffers, and there is one for
/// every length that a run may have.
#[verifier::opaque]
pub open spec fn updates_opened(
    d: DeploymentData,
    us: Seq<UpdatePlan>,
    rows: int,
    width: int,
) -> bool {
    &&& us.len() > 0
    &&& forall|i: int|
        0 <= i < us.len() ==> update_opened(d, #[trigger] us[i], rows, width) && tables_of(us[i])
            == tables_of(us[0])
    &&& forall|n: int| 0 < n <= rows && #[trigger] slot_rows(n, rows) ==> has_length(us, n)
}

/// The table in the form in which the plans are compared with it. `size`: its rows and the words in
/// a row. `None`: the deployment has no table.
// verus-lint: allow(no-new-open-spec): three values side by side
pub open spec fn rows_of(us: Seq<UpdatePlan>, size: Option<(int, int)>) -> SpecTableShape {
    match size {
        Some(x) => SpecTableShape { buffers: tables_of(us[0]), rows: x.0, width: x.1 },
        None => SpecTableShape { buffers: Seq::empty(), rows: 0, width: 0 },
    }
}

/// **The block table and the plans fit**: the update plans write a table of the engine's size, and
/// no other plan except `load` writes it. Every plan reads it with the engine's width, at rows that
/// it has. Without a table there is no update plan, and no plan reads one.
#[verifier::opaque]
pub open spec fn table_opened(
    d: DeploymentData,
    us: Seq<UpdatePlan>,
    load: usize,
    size: Option<(int, int)>,
) -> bool {
    &&& match size {
        Some(x) => updates_opened(d, us, x.0, x.1),
        None => us.len() == 0,
    }
    &&& table_read(d, rows_of(us, size))
    &&& only_writers_write_table(
        d,
        rows_of(us, size),
        us.map_values(|u: UpdatePlan| u.plan).push(load),
    )
}

/// **The integers of the record that sends the run from row `row` on** of a table with `width`
/// words a row.
// verus-lint: allow(no-new-open-spec): the plan's integers with one of them set
pub open spec fn run_ints(u: UpdatePlan, width: int, row: int) -> Seq<i64> {
    u.ints@.update(u.first.0 as int, (width * row) as i64)
}

/// `v` is a list of integers that a record of the plan with ranges `ps` may have.
#[verifier::opaque]
pub open spec fn ints_admitted(v: Seq<i64>, ps: Seq<(i64, i64)>) -> bool {
    v.len() == ps.len() && forall|p: int|
        0 <= p < v.len() ==> (#[trigger] ps[p]).0 <= v[p] <= ps[p].1
}

/// Reads unit `u` of plan `q`, which copies from another device, as the upload of one run to one
/// GPU, for a table of `all` words (`open_staged_copy`). Returns the copy, the parameter that gives
/// the run's first word, and the words of the run.
fn open_copy(
    d: &DeploymentData,
    q: usize,
    u: usize,
    all: usize,
    listed: &EventTiles,
    steps: &mut u64,
) -> (r: Result<(StagedCopy, ParamIx, usize), TableFault>)
    requires
        input_bounds_ok(*d),
        q < d.plans@.len(),
        u < d.plans@[q as int].units@.len(),
        listed.are_of(d.plans@[q as int], d.contracts@),
    ensures
        r matches Ok((c, first, words)) ==> c.upload == u && run_copy(
            *d,
            q as int,
            c,
            first,
            4 * words,
            4 * all,
        ),
{
    let (plan, unit) = (q, u);
    let c = match open_staged_copy(d, q, u, listed, steps) {
        Ok(c) => c,
        Err(CopyFault::Upload) => return Err(TableFault::Upload { plan, unit }),
        Err(CopyFault::Writers) => return Err(TableFault::Writers { plan, unit }),
        Err(CopyFault::DstLength) => return Err(TableFault::Size { plan, unit }),
        Err(_) => return Err(TableFault::Fill { plan, unit }),
    };
    let Some(first) = c.first else { return Err(TableFault::Upload { plan, unit }) };
    if c.len % 4 != 0 {
        return Err(TableFault::Upload { plan, unit });
    }
    if c.dst_len % 4 != 0 || c.dst_len / 4 != all {
        return Err(TableFault::Size { plan, unit });
    }
    proof {
        reveal(run_copy);
    }
    Ok((c, first, c.len / 4))
}

/// Decides `from_peer`.
fn check_copies_from_peer(k: &ContractData) -> (r: bool)
    ensures
        r == from_peer(*k),
{
    let mut j: usize = 0;
    while j < k.events.len()
        invariant
            j <= k.events@.len(),
            forall|x: int, l: int|
                0 <= x < j && 0 <= l < k.events@[x].launches@.len() ==> (
                #[trigger] k.events@[x].launches@[l]).peer is None,
        decreases k.events@.len() - j,
    {
        let ls = &k.events[j].launches;
        let mut l: usize = 0;
        while l < ls.len()
            invariant
                j < k.events@.len(),
                *ls == k.events@[j as int].launches,
                l <= ls@.len(),
                forall|y: int| 0 <= y < l ==> (#[trigger] ls@[y]).peer is None,
            decreases ls@.len() - l,
        {
            if ls[l].peer.is_some() {
                proof {
                    reveal(from_peer);
                    assert(k.events@[j as int].launches@[l as int].peer is Some);
                }
                return true;
            }
            l += 1;
        }
        j += 1;
    }
    proof {
        reveal(from_peer);
    }
    false
}

/// Decides `joins`.
pub fn joins_x(k: &ContractData) -> (r: bool)
    ensures
        r == joins(*k),
{
    let mut j: usize = 0;
    while j < k.events.len()
        invariant
            j <= k.events@.len(),
            forall|x: int, l: int|
                0 <= x < j && 0 <= l < k.events@[x].launches@.len() ==> (
                #[trigger] k.events@[x].launches@[l]).comm is None,
        decreases k.events@.len() - j,
    {
        let ls = &k.events[j].launches;
        let mut l: usize = 0;
        while l < ls.len()
            invariant
                j < k.events@.len(),
                *ls == k.events@[j as int].launches,
                l <= ls@.len(),
                forall|y: int| 0 <= y < l ==> (#[trigger] ls@[y]).comm is None,
            decreases ls@.len() - l,
        {
            if ls[l].comm.is_some() {
                proof {
                    reveal(joins);
                    assert(k.events@[j as int].launches@[l as int].comm is Some);
                }
                return true;
            }
            l += 1;
        }
        j += 1;
    }
    proof {
        reveal(joins);
    }
    false
}

/// The first unit of plan `q` that has a collective. `None` exactly when the plan has none
/// (`no_collective`).
pub fn first_collective(d: &DeploymentData, q: usize) -> (r: Option<usize>)
    requires
        input_bounds_ok(*d),
        q < d.plans@.len(),
    ensures
        r is None <==> no_collective(*d, q as int),
{
    let p = &d.plans[q];
    let mut u: usize = 0;
    while u < p.units.len()
        invariant
            input_bounds_ok(*d),
            q < d.plans@.len(),
            *p == d.plans@[q as int],
            u <= p.units@.len(),
            forall|x: int| 0 <= x < u ==> !joins(#[trigger] contract_at(*d, q as int, x)),
        decreases p.units@.len() - u,
    {
        proof {
            coral_plan_ir::bounds::lemma_bounds_unit(*d, q as int, u as int);
        }
        let ci = p.units[u].contract.0;
        let nk = d.contracts.len();
        assert(ci < nk as u64);
        if joins_x(&d.contracts[ci as usize]) {
            proof {
                reveal(no_collective);
                assert(joins(contract_at(*d, q as int, u as int)));
            }
            return Some(u);
        }
        u += 1;
    }
    proof {
        reveal(no_collective);
    }
    None
}

/// Checks that plan `q` has no collective. A refusal names the first unit that has one.
fn check_no_collective(d: &DeploymentData, q: usize) -> (r: Result<(), TableFault>)
    requires
        input_bounds_ok(*d),
        q < d.plans@.len(),
    ensures
        r is Ok ==> no_collective(*d, q as int),
{
    match first_collective(d, q) {
        Some(unit) => Err(TableFault::Collective { plan: q, unit }),
        None => Ok(()),
    }
}

/// Reads every unit of plan `q` that copies from another device, each as the upload of one run to a
/// GPU of its own.
fn open_copies(
    d: &DeploymentData,
    q: usize,
    all: usize,
    listed: &EventTiles,
    steps: &mut u64,
) -> (r: Result<(Vec<StagedCopy>, ParamIx, usize), TableFault>)
    requires
        input_bounds_ok(*d),
        q < d.plans@.len(),
        listed.are_of(d.plans@[q as int], d.contracts@),
    ensures
        r matches Ok((cs, first, words)) ==> {
            &&& cs@.len() > 0 && uploads_listed(*d, q as int, cs@)
            &&& forall|c: int|
                0 <= c < cs@.len() ==> run_copy(
                    *d,
                    q as int,
                    #[trigger] cs@[c],
                    first,
                    4 * words,
                    4 * all,
                )
        },
{
    let p = &d.plans[q];
    let mut cs: Vec<StagedCopy> = Vec::new();
    let mut run: (ParamIx, usize) = (ParamIx(0), 0);
    let mut u: usize = 0;
    proof {
        reveal(copy_units_uploaded_below);
        reveal(gpus_apart);
    }
    while u < p.units.len()
        invariant
            input_bounds_ok(*d),
            q < d.plans@.len(),
            *p == d.plans@[q as int],
            u <= p.units@.len(),
            listed.are_of(d.plans@[q as int], d.contracts@),
            forall|c: int|
                0 <= c < cs@.len() ==> run_copy(
                    *d,
                    q as int,
                    #[trigger] cs@[c],
                    run.0,
                    4 * run.1,
                    4 * all,
                ),
            copy_units_uploaded_below(*d, q as int, cs@, u as int),
            gpus_apart(*d, q as int, cs@),
        decreases p.units@.len() - u,
    {
        proof {
            coral_plan_ir::bounds::lemma_bounds_unit(*d, q as int, u as int);
        }
        let ci = p.units[u].contract.0;
        let nk = d.contracts.len();
        assert(ci < nk as u64);
        let k = &d.contracts[ci as usize];
        // If the copy from another device is not the unit's only launch, `open_copy` refuses the
        // unit, since it is not the upload of a run (`open_staged_copy`).
        if check_copies_from_peer(k) {
            let (c, first, words) = open_copy(d, q, u, all, listed, steps)?;
            if !cs.is_empty() && (first.0 != run.0.0 || words != run.1) {
                return Err(TableFault::OtherRun { plan: q, unit: u });
            }
            if same_gpu(d, q, cs.as_slice(), &c) {
                return Err(TableFault::OneGpu { plan: q, unit: u });
            }
            let ghost had = cs@;
            cs.push(c);
            run = (first, words);
            proof {
                lemma_copy_more(*d, q as int, had, c, u as int);
                assert(cs@ == had.push(c));
            }
        } else {
            proof {
                lemma_copies_skip(*d, q as int, cs@, u as int);
            }
        }
        u += 1;
    }
    if cs.is_empty() {
        return Err(TableFault::NoCopy);
    }
    proof {
        reveal(uploads_listed);
        reveal(copy_units_uploaded_below);
        reveal(gpus_apart);
    }
    Ok((cs, run.0, run.1))
}

/// Each of the first `n` units that copies from another device is the upload of one of the copies.
#[verifier::opaque]
spec fn copy_units_uploaded_below(d: DeploymentData, q: int, cs: Seq<StagedCopy>, n: int) -> bool {
    forall|u: int|
        0 <= u < n && from_peer(#[trigger] contract_at(d, q, u)) ==> exists|c: int|
            0 <= c < cs.len() && (#[trigger] cs[c]).upload == u
}

/// No two of the copies go to the same GPU.
#[verifier::opaque]
spec fn gpus_apart(d: DeploymentData, q: int, cs: Seq<StagedCopy>) -> bool {
    forall|x: int, y: int|
        0 <= x < y < cs.len() ==> device_of(d.plans@[q].frame, (#[trigger] cs[x]).dst.0)
            != device_of(d.plans@[q].frame, (#[trigger] cs[y]).dst.0)
}

/// One more copy, unit `u`'s.
proof fn lemma_copy_more(d: DeploymentData, q: int, cs: Seq<StagedCopy>, c: StagedCopy, u: int)
    requires
        copy_units_uploaded_below(d, q, cs, u) && gpus_apart(d, q, cs),
        c.upload == u,
        forall|x: int|
            0 <= x < cs.len() ==> device_of(d.plans@[q].frame, (#[trigger] cs[x]).dst.0)
                != device_of(d.plans@[q].frame, c.dst.0),
    ensures
        copy_units_uploaded_below(d, q, cs.push(c), u + 1) && gpus_apart(d, q, cs.push(c)),
{
    reveal(copy_units_uploaded_below);
    reveal(gpus_apart);
    let n = cs.push(c);
    assert forall|v: int|
        0 <= v < u + 1 && from_peer(#[trigger] contract_at(d, q, v)) implies exists|x: int|
        0 <= x < n.len() && (#[trigger] n[x]).upload == v by {
        if v < u {
            let x = choose|x: int| 0 <= x < cs.len() && (#[trigger] cs[x]).upload == v;
            assert(n[x] == cs[x]);
        } else {
            assert(n[cs.len() as int] == c);
        }
    }
    assert forall|x: int, y: int| 0 <= x < y < n.len() implies device_of(
        d.plans@[q].frame,
        (#[trigger] n[x]).dst.0,
    ) != device_of(d.plans@[q].frame, (#[trigger] n[y]).dst.0) by {
        assert(n[x] == cs[x]);
        if y < cs.len() {
            assert(n[y] == cs[y]);
        }
    }
}

/// Unit `u` copies nothing from another device.
proof fn lemma_copies_skip(d: DeploymentData, q: int, cs: Seq<StagedCopy>, u: int)
    requires
        copy_units_uploaded_below(d, q, cs, u),
        !from_peer(contract_at(d, q, u)),
    ensures
        copy_units_uploaded_below(d, q, cs, u + 1),
{
    reveal(copy_units_uploaded_below);
}

/// Whether one of `cs` goes to the GPU of `c`. A table without a device counts as being on every
/// GPU, so that it is refused.
fn same_gpu(d: &DeploymentData, q: usize, cs: &[StagedCopy], c: &StagedCopy) -> (r: bool)
    requires
        q < d.plans@.len(),
    ensures
        !r ==> forall|x: int|
            0 <= x < cs@.len() ==> device_of(d.plans@[q as int].frame, (#[trigger] cs@[x]).dst.0)
                != device_of(d.plans@[q as int].frame, c.dst.0),
{
    let f = &d.plans[q].frame;
    let g = find_device_of(f, c.dst.0);
    let mut x: usize = 0;
    while x < cs.len()
        invariant
            x <= cs@.len(),
            *f == d.plans@[q as int].frame,
            g matches Some(n) ==> device_of(*f, c.dst.0) == n,
            forall|y: int|
                0 <= y < x ==> device_of(*f, (#[trigger] cs@[y]).dst.0) != device_of(*f, c.dst.0),
        decreases cs@.len() - x,
    {
        match (find_device_of(f, cs[x].dst.0), g) {
            (Some(a), Some(b)) if a != b => {},
            _ => return true,
        }
        x += 1;
    }
    false
}

/// The integers of plan `plan`, whose parameters have the ranges `ps` and whose run may start at
/// any word from 0 to `last`.
fn open_ints(plan: usize, ps: &[(i64, i64)], first: ParamIx, last: usize) -> (r: Result<
    Vec<i64>,
    TableFault,
>)
    ensures
        r matches Ok(v) ==> {
            &&& first.0 < ps@.len() && v@.len() == ps@.len() && ps@[first.0 as int].0 <= 0 && last
                <= ps@[first.0 as int].1
            &&& forall|p: int|
                0 <= p < ps@.len() && p != first.0 ==> (#[trigger] ps@[p]).0 == v@[p] == ps@[p].1
        },
{
    if first.0 >= ps.len() as u64 {
        return Err(TableFault::Param { plan, param: ps.len() });
    }
    let mut v: Vec<i64> = Vec::new();
    let mut p: usize = 0;
    while p < ps.len()
        invariant
            first.0 < ps@.len(),
            p <= ps@.len(),
            v@.len() == p,
            forall|x: int|
                0 <= x < p && x != first.0 ==> (#[trigger] ps@[x]).0 == v@[x] == ps@[x].1,
            first.0 < p ==> ps@[first.0 as int].0 <= 0 && last <= ps@[first.0 as int].1,
        decreases ps@.len() - p,
    {
        let (lo, hi) = ps[p];
        if !(if p as u64 == first.0 {
            lo <= 0 && last as i128 <= hi as i128
        } else {
            lo == hi
        }) {
            return Err(TableFault::Param { plan, param: p });
        }
        v.push(lo);
        p += 1;
    }
    Ok(v)
}

/// The lists of plan `q`'s events, among those of every plan.
proof fn lemma_listed_at(d: DeploymentData, events: Seq<EventTiles>, q: int)
    requires
        plans_listed(d, events),
        0 <= q < d.plans@.len(),
    ensures
        q < events.len() && events[q].are_of(d.plans@[q], d.contracts@),
{
    reveal(plans_listed);
}

/// **Reads plan `q` as an update of a table of `size`** (its rows and the words in a row), with
/// `all` words in total.
fn open_update(
    d: &DeploymentData,
    q: usize,
    size: (usize, usize),
    all: usize,
    events: &[EventTiles],
    steps: &mut u64,
) -> (r: Result<UpdatePlan, TableFault>)
    requires
        input_bounds_ok(*d),
        0 < size.0 && 0 < size.1 && all == size.1 * size.0,
        plans_listed(*d, events@),
    ensures
        r matches Ok(u) ==> u.plan == q && update_opened(*d, u, size.0 as int, size.1 as int),
{
    if q >= d.plans.len() {
        return Err(TableFault::NoPlan(q));
    }
    proof {
        lemma_listed_at(*d, events@, q as int);
    }
    let (copies, first, words) = open_copies(d, q, all, &events[q], steps)?;
    // After the copies: a plan of steps that is wrongly in the list is refused because it is not an
    // update plan, not because of its collectives.
    check_no_collective(d, q)?;
    let rows = words / size.1;
    if words % size.1 != 0 || rows == 0 || rows > size.0 || !slot_length_ok(rows, size.0) {
        return Err(TableFault::Rows { plan: q });
    }
    proof {
        let (w, n, r) = (size.1 as int, size.0 as int, rows as int);
        vstd::arithmetic::div_mod::lemma_fundamental_div_mod(words as int, w);
        vstd::arithmetic::mul::lemma_mul_is_distributive_sub(w, n, r);
        vstd::arithmetic::mul::lemma_mul_nonnegative(w, n - r);
        assert(words == w * r && all - words == w * (n - r));
    }
    let ints = open_ints(q, d.plans[q].frame.params.as_slice(), first, all - words)?;
    let u = UpdatePlan { plan: q, rows, ints, first, copies };
    proof {
        reveal(ints_opened);
        reveal(update_opened);
    }
    Ok(u)
}

// ---------------------------------------------------------------- All of them
/// The table's buffers, with which the other plans are compared.
pub fn buffers_of(u: &UpdatePlan) -> (r: Vec<BufferIx>)
    ensures
        r@ == tables_of(*u),
{
    let cs = &u.copies;
    let mut out: Vec<BufferIx> = Vec::new();
    let mut c: usize = 0;
    while c < cs.len()
        invariant
            *cs == u.copies,
            c <= cs@.len(),
            out@.len() == c,
            forall|x: int| 0 <= x < c ==> #[trigger] out@[x] == cs@[x].dst,
        decreases cs@.len() - c,
    {
        out.push(cs[c].dst);
        c += 1;
    }
    proof {
        assert(out@ =~= tables_of(*u));
    }
    out
}

/// Whether `u` writes exactly the buffers `bs`, in that order.
fn writes_those(u: &UpdatePlan, bs: &[BufferIx]) -> (r: bool)
    ensures
        r ==> tables_of(*u) == bs@,
{
    if u.copies.len() != bs.len() {
        return false;
    }
    let mut c: usize = 0;
    while c < bs.len()
        invariant
            c <= bs@.len() == u.copies@.len(),
            forall|x: int| 0 <= x < c ==> (#[trigger] u.copies@[x]).dst == bs@[x],
        decreases bs@.len() - c,
    {
        if u.copies[c].dst.0 != bs[c].0 {
            return false;
        }
        c += 1;
    }
    proof {
        assert(tables_of(*u) =~= bs@);
    }
    true
}

/// Decides `has_length`, and gives the plan.
fn length_at(us: &[UpdatePlan], n: usize) -> (r: Option<usize>)
    ensures
        r matches Some(i) ==> i < us@.len() && us@[i as int].rows == n,
        r is Some == has_length(us@, n as int),
{
    let mut i: usize = 0;
    while i < us.len()
        invariant
            i <= us@.len(),
            forall|x: int| 0 <= x < i ==> (#[trigger] us@[x]).rows != n,
        decreases us@.len() - i,
    {
        if us[i].rows == n {
            proof {
                reveal(has_length);
                assert(us@[i as int].rows == n);
            }
            return Some(i);
        }
        i += 1;
    }
    proof {
        reveal(has_length);
    }
    None
}

/// Checks that there is a plan for every length that a run of a table of `rows` rows may have. A
/// refusal gives the first length without one.
fn lengths_there(us: &[UpdatePlan], rows: usize) -> (r: Result<(), usize>)
    ensures
        r is Ok ==> forall|n: int|
            0 < n <= rows && #[trigger] slot_rows(n, rows as int) ==> has_length(us@, n),
{
    let mut l: usize = 0;
    while l < rows
        invariant
            l <= rows,
            forall|n: int|
                0 < n <= l && #[trigger] slot_rows(n, rows as int) ==> has_length(us@, n),
        decreases rows - l,
    {
        l += 1;
        if slot_length_ok(l, rows) && length_at(us, l).is_none() {
            return Err(l);
        }
    }
    Ok(())
}

/// **Reads the update plans `qs`** of a table of `size`: its rows and the words in a row.
fn open_updates(
    d: &DeploymentData,
    qs: &[usize],
    size: (usize, usize),
    events: &[EventTiles],
    steps: &mut u64,
) -> (r: Result<Vec<UpdatePlan>, TableFault>)
    requires
        input_bounds_ok(*d),
        0 < size.0 && 0 < size.1,
        plans_listed(*d, events@),
    ensures
        r matches Ok(us) ==> updates_opened(*d, us@, size.0 as int, size.1 as int),
{
    // A table of that length fits no memory, and `BlockTable::open` makes none.
    let Some(all) = size.1.checked_mul(size.0) else {
        return Err(TableFault::NoCopy);
    };
    let mut us: Vec<UpdatePlan> = Vec::new();
    let mut i: usize = 0;
    while i < qs.len()
        invariant
            input_bounds_ok(*d),
            0 < size.0 && 0 < size.1 && all == size.1 * size.0,
            plans_listed(*d, events@),
            i <= qs@.len(),
            us@.len() == i,
            forall|x: int|
                0 <= x < i ==> update_opened(*d, #[trigger] us@[x], size.0 as int, size.1 as int)
                    && tables_of(us@[x]) == tables_of(us@[0]),
        decreases qs@.len() - i,
    {
        let u = open_update(d, qs[i], size, all, events, steps)?;
        if i > 0 {
            let first = buffers_of(&us[0]);
            if !writes_those(&u, first.as_slice()) {
                return Err(TableFault::OtherCopies { plan: qs[i] });
            }
        }
        us.push(u);
        i += 1;
    }
    if us.is_empty() {
        return Err(TableFault::NoCopy);
    }
    if let Err(n) = lengths_there(us.as_slice(), size.0) {
        return Err(TableFault::NoLength(n));
    }
    proof {
        reveal(updates_opened);
    }
    Ok(us)
}

/// **Checks that what each update plan states of the table holds for every run of a pool of `pool`
/// pages** (`updates_keep`), plan by plan.
fn check_updates(d: &DeploymentData, us: &[UpdatePlan], size: (usize, usize), pool: u32) -> (r:
    Result<(), TableFault>)
    requires
        input_bounds_ok(*d),
        updates_opened(*d, us@, size.0 as int, size.1 as int),
        0 < pool,
    ensures
        r is Ok ==> updates_keep(*d, us@, Some((size.0 as int, size.1 as int)), pool as int),
{
    let mut i: usize = 0;
    while i < us.len()
        invariant
            i <= us@.len(),
            input_bounds_ok(*d),
            updates_opened(*d, us@, size.0 as int, size.1 as int),
            0 < pool,
            forall|x: int|
                0 <= x < i ==> update_keeps(
                    *d,
                    #[trigger] us@[x],
                    (size.0 as int, size.1 as int),
                    pool as int,
                ),
        decreases us@.len() - i,
    {
        proof {
            reveal(updates_opened);
        }
        if let Err((unit, why)) = check_update(d, &us[i], size, pool) {
            return Err(TableFault::States { plan: us[i].plan, unit, why });
        }
        i += 1;
    }
    proof {
        reveal(updates_keep);
    }
    Ok(())
}

// ---------------------------------------------------------------- The calls
impl UpdatePlan {
    /// The integers of the record that sends the run from row `row` on. They are in the plan's
    /// ranges for every run of the plan's length.
    pub fn ints_at(&self, row: usize, size: (usize, usize), d: Ghost<DeploymentData>) -> (r: Vec<
        i64,
    >)
        requires
            update_opened(d@, *self, size.0 as int, size.1 as int),
            row + self.rows <= size.0,
        ensures
            r@ == run_ints(*self, size.1 as int, row as int),
            ints_admitted(r@, d@.plans@[self.plan as int].frame.params@),
    {
        proof {
            reveal(update_opened);
            reveal(ints_opened);
            reveal(ints_admitted);
            vstd::arithmetic::mul::lemma_mul_nonnegative(size.1 as int, row as int);
            vstd::arithmetic::mul::lemma_mul_is_commutative(size.1 as int, row as int);
            vstd::arithmetic::mul::lemma_mul_is_commutative(size.1 as int, size.0 - self.rows);
            vstd::arithmetic::mul::lemma_mul_inequality(
                row as int,
                size.0 - self.rows,
                size.1 as int,
            );
        }
        let mut v = self.ints.clone();
        v.set(self.first.0 as usize, (size.1 as i128 * row as i128) as i64);
        v
    }

    /// The integers of the record that sends `run`.
    pub fn ints_of(&self, run: &TableRun, size: (usize, usize), d: Ghost<DeploymentData>) -> (r:
        Vec<i64>)
        requires
            update_opened(d@, *self, size.0 as int, size.1 as int),
            run.spec_row_count() == self.rows && run.spec_first_row() + run.spec_row_count()
                <= size.0,
        ensures
            r@ == run_ints(*self, size.1 as int, run.spec_first_row()),
            ints_admitted(r@, d@.plans@[self.plan as int].frame.params@),
    {
        self.ints_at(run.row(), size, d)
    }
}

/// The plan that sends runs of `run`'s length. `with_tables` gives only runs of such lengths
/// (`slots_fit`).
pub fn plan_for(
    us: &[UpdatePlan],
    run: &TableRun,
    d: Ghost<DeploymentData>,
    size: Ghost<(int, int)>,
) -> (i: usize)
    requires
        updates_opened(d@, us@, size@.0, size@.1),
        0 < run.spec_row_count() <= size@.0 && slot_rows(run.spec_row_count(), size@.0),
    ensures
        i < us@.len() && us@[i as int].rows == run.spec_row_count(),
{
    proof {
        reveal(updates_opened);
    }
    match length_at(us, run.rows()) {
        Some(i) => i,
        None => {
            assert(false);
            0
        },
    }
}

/// The rows of the table and the words of a row; `None` without a table.
// verus-lint: allow(no-new-open-spec): two fields of the table, side by side
pub open spec fn size_of(table: Option<(&[usize], &BlockTable)>) -> Option<(int, int)> {
    match table {
        Some(t) => Some((t.1.rows(), t.1.width())),
        None => None,
    }
}

/// **Reads the update plans and compares every plan with the engine's block table**, before any
/// memory is allocated. `table`: the numbers of the update plans, which only say where to look, and
/// the table that the session starts with; `None` for a deployment without one. `load`: the plan
/// that loads the weights, which may clear the table before anything reads it. It also checks what
/// each update plan states of the table, for the table's own pool (`updates_keep`); a refusal names
/// the plan and the unit. A table of 0 rows never comes here: `BlockTable::wf` rules it out, and
/// `BlockTable::open` makes none.
///
/// **`load` is taken on the caller's word, and the result exempts that plan** from "no other plan
/// writes the table" (`only_writers_write_table`). It is not shown here that this plan runs once,
/// as record 0, before any update: the session must prove that before it concludes that nothing
/// else writes the table between updates.
pub fn open_table(
    d: &DeploymentData,
    table: Option<(&[usize], &BlockTable)>,
    load: usize,
    events: &[EventTiles],
    steps: &mut u64,
) -> (r: Result<Vec<UpdatePlan>, TableFault>)
    requires
        input_bounds_ok(*d),
        table matches Some(t) ==> t.1.wf(),
        plans_listed(*d, events@),
    ensures
        r matches Ok(us) ==> table_opened(*d, us@, load, size_of(table)),
        r matches Ok(us) ==> forall|pool: int|
            (table matches Some(t) ==> pool == t.1.pool()) ==> #[trigger] updates_keep(
                *d,
                us@,
                size_of(table),
                pool,
            ),
{
    let ghost size = size_of(table);
    let (us, shape) = match table {
        Some((qs, t)) => {
            let (rows, width) = t.size();
            let us = open_updates(d, qs, (rows, width), events, steps)?;
            check_updates(d, us.as_slice(), (rows, width), t.pages())?;
            proof {
                reveal(updates_opened);
            }
            let buffers = buffers_of(&us[0]);
            (us, TableShape { buffers, rows, width })
        },
        None => {
            proof {
                reveal(updates_keep);
            }
            (Vec::new(), TableShape { buffers: Vec::new(), rows: 0, width: 0 })
        },
    };
    assert(shape.den() == rows_of(us@, size)) by {
        assert(shape.den().buffers =~= rows_of(us@, size).buffers);
    }
    if let Err(why) = check_table_reads(d, &shape) {
        return Err(TableFault::Reads(why));
    }
    let mut writers: Vec<usize> = Vec::new();
    let mut i: usize = 0;
    while i < us.len()
        invariant
            i <= us@.len(),
            writers@.len() == i,
            forall|x: int| 0 <= x < i ==> #[trigger] writers@[x] == us@[x].plan,
        decreases us@.len() - i,
    {
        writers.push(us[i].plan);
        i += 1;
    }
    writers.push(load);
    assert(writers@ =~= us@.map_values(|u: UpdatePlan| u.plan).push(load));
    if let Err(why) = check_table_writers(d, &shape, writers.as_slice(), events, steps) {
        return Err(TableFault::Written(why));
    }
    proof {
        reveal(table_opened);
    }
    Ok(us)
}

} // verus!
