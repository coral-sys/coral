//! Six static facts about host memory and entry facts, each decided from the plan data, event by
//! event. The core's ownership proof reads the first five
//! (`coral_spec::execution::run::host_static`), the engine's proof about neighbouring records the
//! last:
//!
//! - every copy's peer is a host (`copy_peers_host`);
//! - a view that names host memory loads no index word for its cells (a guard of it may load one),
//!   and its cells and words stay in their buffers at every argument, so every host byte lies in a
//!   host buffer the event names (`host_bytes_in_buffers`);
//! - no integer fact before an event loads a host word (`no_host_word_facts`); one after it may,
//!   inside a buffer (a copy says that each word it moved is the word it read);
//! - every integer entry fact's terms are closed: they name parameters, coordinates and buffers
//!   that exist (`int_facts_defined`);
//! - every integer entry fact loads a word (`entry_facts_read_words`);
//! - no integer entry fact loads a host word (`entry_words_off_host`).
//!
//! One pass over the views and facts of each unit.
#[cfg(verus_keep_ghost)]
use coral_plan_ir::bounds::{input_bounds_ok, lemma_bounds_unit};
use coral_plan_ir::data::*;
use coral_plan_analysis::defined::*;
#[cfg(verus_keep_ghost)]
use crate::devices::{lemma_contract_den, lemma_plan_den, lemma_unit_contract};
#[cfg(verus_keep_ghost)]
use coral_plan_ir::facts::lemma_launch_den;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::facts::lemma_event_den;
use coral_plan_ir::ids::*;
use coral_plan_analysis::inside::*;
use coral_plan_ir::place::*;
use coral_plan_ir::refusal::*;
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::touch::{assert_fits, guards_fit};
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::room::at_box;
use coral_spec::execution::plan_verifier::*;
use coral_spec::execution::kernel_contract::*;
use coral_spec::execution::memory::View;
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::evaluates::lemma_frame_known;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::event_writes_buffer;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::host_static::*;
use vstd::prelude::*;
use vstd::view::View as _; // the trait behind `@`, which `execution::memory::View` hides

mod entry;
pub mod meet;
pub mod uses;
pub mod writes_fixed;
#[cfg(verus_keep_ghost)]
use entry::{lemma_entry_words, lemma_entry_words_off, lemma_facts_defined};

verus! {

/// The refusal cause of a launch whose peer is no host, such as a copy between two GPUs.
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const PEER_NOT_HOST: &'static str =
    "a launch names a peer that is not a host (a copy between two GPUs is not supported yet)";

/// The refusal cause of a view that names host memory and finds a cell by an index word, or may
/// leave its buffers.
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const HOST_VIEW: &'static str =
    "a view of host memory loads an index word, or may leave its buffers";

/// The refusal cause of a fact that an event asks for at its start and that is no integer fact off
/// the hosts.
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const HOST_FACT: &'static str =
    "an integer fact before an event loads a word of host memory or of an unlisted buffer, or states stored values";

/// The refusal cause of a fact at an event's end that is neither off the hosts nor sure to stay in
/// its buffers.
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const FACT_AFTER: &'static str =
    "an integer fact after an event names host memory and may load a word past its buffer, or states stored values";

/// The refusal cause of an integer entry fact whose terms name something that the plan's frame or
/// its box lacks.
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const OPEN_FACT: &'static str =
    "an integer entry fact names a parameter, a coordinate or a buffer that does not exist";

/// The refusal cause of an integer entry fact about parameters and coordinates alone.
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const WORDLESS_FACT: &'static str =
    "an integer entry fact loads no word (a fact about parameters alone cannot be carried from record to record)";

/// The refusal cause of an integer entry fact with a word that is not off the hosts
/// (`entry_words_off_host`).
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const ENTRY_HOST_FACT: &'static str =
    "an integer entry fact loads a word of host memory, whose address may change from record to record";

// ---------------------------------------------------------------- What the check decides
/// The static facts about host memory and about entry facts, all six of the module doc: what the
/// core's ownership proof and the engine's proofs read of a verified plan.
// verus-lint: allow(no-new-open-spec): six named facts, which callers read as stated
pub open spec fn host_facts(d: Deployment) -> bool {
    copy_peers_host(d) && host_bytes_in_buffers(d) && no_host_word_facts(d) && int_facts_defined(d)
        && entry_facts_read_words(d) && entry_words_off_host(d)
}

/// **No integer entry fact reads a host word**: `no_host_word_facts` for the facts a plan's records
/// begin with. Such a word is carried from one record to the next, so its buffer must keep one
/// address, and the buffers on host rows do not: an inbox has a new name in every record, and a
/// staging slot is another one.
#[verifier::opaque]
pub open spec fn entry_words_off_host(d: Deployment) -> bool {
    forall|q: int, x: int, b: BufferId|
        0 <= q < d.plans.len() && 0 <= x < d.plans[q].entry.len() && !(
        d.plans[q].entry[x] is Stores) && #[trigger] fact_loads(d.plans[q].entry[x], b)
            ==> !is_host(d.devices, buffer_device(d.plans[q].frame, b))
}

/// Buffer `b` is listed and lies on a device that is no host.
spec fn off_host(d: DeploymentData, f: FrameData, b: BufferIx) -> bool {
    buffer_wf(f, b.0 as int) && !is_host(
        d.den().devices,
        DeviceId(f.allocs@[f.buffers@[b.0 as int].alloc as int].device as nat),
    )
}

/// Every word of `a` is off the hosts.
spec fn words_off(d: DeploymentData, f: FrameData, a: AffineData) -> bool {
    forall|k: int| 0 <= k < a.words@.len() ==> off_host(d, f, (#[trigger] a.words@[k]).1.buffer)
}

/// Every word of every term is off the hosts.
spec fn terms_off(d: DeploymentData, f: FrameData, gs: Seq<AffineData>) -> bool {
    forall|k: int| 0 <= k < gs.len() ==> words_off(d, f, #[trigger] gs[k])
}

/// The cells and the words of their offsets are off the hosts.
spec fn cells_off(d: DeploymentData, f: FrameData, cs: Seq<CellData>) -> bool {
    forall|k: int|
        0 <= k < cs.len() ==> off_host(d, f, (#[trigger] cs[k]).buffer) && words_off(
            d,
            f,
            cs[k].offset,
        )
}

/// Nothing of the view is host memory.
spec fn view_off(d: DeploymentData, f: FrameData, v: ViewData) -> bool {
    cells_off(d, f, v.cells@) && cells_off(d, f, v.write_units@) && terms_off(d, f, v.guards@)
}

/// The view is off the hosts, or its cells load no word and it stays in its buffers.
spec fn view_good(d: DeploymentData, f: FrameData, v: ViewData) -> bool {
    view_off(d, f, v) || view_fits(f, v)
}

/// The fact is an integer fact whose words are all off the hosts.
spec fn fact_off(d: DeploymentData, f: FrameData, a: AssertData) -> bool {
    match a {
        AssertData::Stores { .. } => false,
        AssertData::AllHold { guards, conclusion, .. } => terms_off(d, f, guards@) && words_off(
            d,
            f,
            conclusion,
        ),
        AssertData::Distinct { guards, value, .. } => terms_off(d, f, guards@) && words_off(
            d,
            f,
            value,
        ),
        AssertData::Apart { left, right } => {
            &&& terms_off(d, f, left.guards@) && words_off(d, f, left.value)
            &&& terms_off(d, f, right.guards@) && words_off(d, f, right.value)
        },
    }
}

/// The launch has no peer, or a host.
spec fn peer_host(d: DeploymentData, l: LaunchData) -> bool {
    l.peer matches Some(p) ==> is_host(d.den().devices, DeviceId(p as nat))
}

spec fn views_good(d: DeploymentData, f: FrameData, vs: Seq<ViewData>) -> bool {
    forall|k: int| 0 <= k < vs.len() ==> view_good(d, f, #[trigger] vs[k])
}

/// Each fact is off the hosts, or loads its words from inside their buffers.
spec fn facts_in(d: DeploymentData, f: FrameData, fs: Seq<AssertData>) -> bool {
    forall|k: int| 0 <= k < fs.len() ==> fact_off(d, f, #[trigger] fs[k]) || assert_fits(f, fs[k])
}

spec fn facts_off(d: DeploymentData, f: FrameData, fs: Seq<AssertData>) -> bool {
    forall|k: int| 0 <= k < fs.len() ==> fact_off(d, f, #[trigger] fs[k])
}

/// Everything the check asks of an event.
#[verifier::opaque]
spec fn event_good(d: DeploymentData, f: FrameData, e: EventData) -> bool {
    &&& forall|l: int| 0 <= l < e.launches@.len() ==> peer_host(d, #[trigger] e.launches@[l])
    &&& views_good(d, f, e.reads@) && views_good(d, f, e.writes@)
    &&& facts_off(d, f, e.int_pre@) && facts_in(d, f, e.int_post@)
}

/// Every event of the contract is good in frame `f`.
#[verifier::opaque]
spec fn contract_good(d: DeploymentData, f: FrameData, k: ContractData) -> bool {
    forall|j: int| 0 <= j < k.events@.len() ==> event_good(d, f, #[trigger] k.events@[j])
}

/// The term loads a word.
spec fn has_word(a: AffineData) -> bool {
    a.words@.len() > 0
}

/// The guarded term loads a word: its own or a guard's.
spec fn family_reads(gs: Seq<AffineData>, v: AffineData) -> bool {
    has_word(v) || exists|k: int| 0 <= k < gs.len() && has_word(#[trigger] gs[k])
}

/// The fact states stored values, or loads a word.
spec fn fact_reads(a: AssertData) -> bool {
    match a {
        AssertData::Stores { .. } => true,
        AssertData::AllHold { guards, conclusion, .. } => family_reads(guards@, conclusion),
        AssertData::Distinct { guards, value, .. } => family_reads(guards@, value),
        AssertData::Apart { left, right } => family_reads(left.guards@, left.value) || family_reads(
            right.guards@,
            right.value,
        ),
    }
}

/// The term and its words' indices name coordinates below `r`, parameters below `np` and buffers
/// below `nb`.
spec fn affine_closed(a: Affine, r: nat, np: nat, nb: nat) -> bool {
    &&& linear_known(a.linear, r, np)
    &&& forall|k: int|
        0 <= k < a.words.len() ==> linear_known((#[trigger] a.words[k]).1.index, r, np)
            && a.words[k].1.buffer.0 < nb
}

/// Guards and a term over a box of rank `r`, all closed in frame `f`.
spec fn family_closed(f: FrameData, r: u64, gs: Seq<AffineData>, v: AffineData) -> bool {
    let (np, nb) = (f.params@.len(), f.buffers@.len());
    &&& affine_closed(v.den(), r as nat, np, nb)
    &&& forall|k: int|
        0 <= k < gs.len() ==> affine_closed((#[trigger] gs[k]).den(), r as nat, np, nb)
}

/// The fact's terms are closed in frame `f`.
spec fn fact_closed(f: FrameData, a: AssertData) -> bool {
    match a {
        AssertData::Stores { .. } => true,
        AssertData::AllHold { rank, guards, conclusion, .. } => family_closed(
            f,
            rank,
            guards@,
            conclusion,
        ),
        AssertData::Distinct { rank, guards, value, .. } => family_closed(f, rank, guards@, value),
        AssertData::Apart { left, right } => family_closed(f, left.rank, left.guards@, left.value)
            && family_closed(f, right.rank, right.guards@, right.value),
    }
}

/// Everything the check asks of plan `q`.
#[verifier::opaque]
spec fn plan_good(d: DeploymentData, q: int) -> bool {
    let p = d.plans@[q];
    &&& forall|u: int|
        0 <= u < p.units@.len() ==> contract_good(
            d,
            p.frame,
            d.contracts@[(#[trigger] p.units@[u]).contract.0 as int],
        )
    &&& forall|x: int| 0 <= x < p.entry@.len() ==> fact_closed(p.frame, #[trigger] p.entry@[x])
}

/// Every plan passes the check: what `uses` builds on.
pub closed spec fn plans_good(d: DeploymentData) -> bool {
    forall|q: int| 0 <= q < d.plans@.len() ==> #[trigger] plan_good(d, q)
}

/// Every integer entry fact of plan `q` is off the hosts.
#[verifier::opaque]
spec fn entry_off(d: DeploymentData, q: int) -> bool {
    let p = d.plans@[q];
    forall|x: int|
        0 <= x < p.entry@.len() ==> (#[trigger] p.entry@[x]) is Stores || fact_off(
            d,
            p.frame,
            p.entry@[x],
        )
}

/// Every integer entry fact of the plan loads a word.
#[verifier::opaque]
spec fn entry_reads(p: PlanData) -> bool {
    forall|x: int| 0 <= x < p.entry@.len() ==> fact_reads(#[trigger] p.entry@[x])
}

// ---------------------------------------------------------------- Executable
/// Device `r` is a host.
pub(crate) fn check_device_is_host(d: &DeploymentData, r: u64) -> (ok: bool)
    ensures
        ok == is_host(d.den().devices, DeviceId(r as nat)),
{
    if r < d.devices.len() as u64 {
        assert(d.den().devices[r as int] == d.devices@[r as int].den());
        matches!(d.devices[r as usize].kind, DeviceKindData::Host)
    } else {
        false
    }
}

fn check_buffer_off_host(d: &DeploymentData, f: &FrameData, b: u64) -> (ok: bool)
    ensures
        ok == off_host(*d, *f, BufferIx(b)),
{
    if b >= f.buffers.len() as u64 {
        return false;
    }
    let i = b as usize;
    if !buffer_ok(f, i) || f.buffers[i].alloc >= f.allocs.len() as u64 {
        return false;
    }
    !check_device_is_host(d, f.allocs[f.buffers[i].alloc as usize].device)
}

fn check_words_off_host(d: &DeploymentData, f: &FrameData, a: &AffineData, steps: &mut u64) -> (ok:
    bool)
    ensures
        ok ==> words_off(*d, *f, *a),
{
    let mut k: usize = 0;
    while k < a.words.len()
        invariant
            k <= a.words@.len(),
            forall|i: int| 0 <= i < k ==> off_host(*d, *f, (#[trigger] a.words@[i]).1.buffer),
        decreases a.words@.len() - k,
    {
        *steps = steps.saturating_add(1);
        if !check_buffer_off_host(d, f, a.words[k].1.buffer.0) {
            return false;
        }
        k += 1;
    }
    true
}

fn check_terms_off_host(
    d: &DeploymentData,
    f: &FrameData,
    gs: &[AffineData],
    steps: &mut u64,
) -> (ok: bool)
    ensures
        ok ==> terms_off(*d, *f, gs@),
{
    let mut k: usize = 0;
    while k < gs.len()
        invariant
            k <= gs@.len(),
            forall|i: int| 0 <= i < k ==> words_off(*d, *f, #[trigger] gs@[i]),
        decreases gs@.len() - k,
    {
        *steps = steps.saturating_add(1);
        if !check_words_off_host(d, f, &gs[k], steps) {
            return false;
        }
        k += 1;
    }
    true
}

fn check_cells_off_host(d: &DeploymentData, f: &FrameData, cs: &[CellData], steps: &mut u64) -> (ok:
    bool)
    ensures
        ok ==> cells_off(*d, *f, cs@),
{
    let mut k: usize = 0;
    while k < cs.len()
        invariant
            k <= cs@.len(),
            forall|i: int|
                0 <= i < k ==> off_host(*d, *f, (#[trigger] cs@[i]).buffer) && words_off(
                    *d,
                    *f,
                    cs@[i].offset,
                ),
        decreases cs@.len() - k,
    {
        *steps = steps.saturating_add(1);
        if !check_buffer_off_host(d, f, cs[k].buffer.0) || !check_words_off_host(
            d,
            f,
            &cs[k].offset,
            steps,
        ) {
            return false;
        }
        k += 1;
    }
    true
}

/// Every view is good; else the first that is not.
fn first_bad_view(d: &DeploymentData, f: &FrameData, vs: &[ViewData], steps: &mut u64) -> (r:
    Option<usize>)
    ensures
        r is None ==> views_good(*d, *f, vs@),
{
    let mut k: usize = 0;
    while k < vs.len()
        invariant
            k <= vs@.len(),
            forall|i: int| 0 <= i < k ==> view_good(*d, *f, #[trigger] vs@[i]),
        decreases vs@.len() - k,
    {
        *steps = steps.saturating_add(1);
        let v = &vs[k];
        let off = check_cells_off_host(d, f, &v.cells, steps) && check_cells_off_host(
            d,
            f,
            &v.write_units,
            steps,
        ) && check_terms_off_host(d, f, &v.guards, steps);
        if !off && !check_view_fits(f, v, steps) {
            return Some(k);
        }
        k += 1;
    }
    None
}

fn check_fact_off_host(d: &DeploymentData, f: &FrameData, a: &AssertData, steps: &mut u64) -> (ok:
    bool)
    ensures
        ok ==> fact_off(*d, *f, *a),
{
    match a {
        AssertData::Stores { .. } => false,
        AssertData::AllHold { guards, conclusion, .. } => check_terms_off_host(d, f, guards, steps)
            && check_words_off_host(d, f, conclusion, steps),
        AssertData::Distinct { guards, value, .. } => check_terms_off_host(d, f, guards, steps)
            && check_words_off_host(d, f, value, steps),
        AssertData::Apart { left, right } => check_terms_off_host(d, f, &left.guards, steps)
            && check_words_off_host(d, f, &left.value, steps) && check_terms_off_host(
            d,
            f,
            &right.guards,
            steps,
        ) && check_words_off_host(d, f, &right.value, steps),
    }
}

/// Every fact is off the hosts; else the first that is not.
fn first_host_fact(d: &DeploymentData, f: &FrameData, fs: &[AssertData], steps: &mut u64) -> (r:
    Option<usize>)
    ensures
        r is None ==> facts_off(*d, *f, fs@),
{
    let mut k: usize = 0;
    while k < fs.len()
        invariant
            k <= fs@.len(),
            forall|i: int| 0 <= i < k ==> fact_off(*d, *f, #[trigger] fs@[i]),
        decreases fs@.len() - k,
    {
        *steps = steps.saturating_add(1);
        if !check_fact_off_host(d, f, &fs[k], steps) {
            return Some(k);
        }
        k += 1;
    }
    None
}

fn check_guards_fit(f: &FrameData, gs: &[AffineData], bs: &Vec<LinearData>, steps: &mut u64) -> (ok:
    bool)
    ensures
        ok ==> guards_fit(*f, gs@, linears_den(bs@)),
{
    let mut k: usize = 0;
    while k < gs.len()
        invariant
            k <= gs@.len(),
            forall|i: int| 0 <= i < k ==> words_fit(*f, #[trigger] gs@[i], linears_den(bs@)),
        decreases gs@.len() - k,
    {
        *steps = steps.saturating_add(1);
        if !check_words_fit(f, &gs[k], bs, steps) {
            return false;
        }
        k += 1;
    }
    proof {
        reveal(guards_fit);
    }
    true
}

/// `assert_fits`, computed.
fn check_fact_fits(f: &FrameData, a: &AssertData, steps: &mut u64) -> (ok: bool)
    ensures
        ok ==> assert_fits(*f, *a),
{
    proof {
        reveal(assert_fits);
    }
    match a {
        AssertData::Stores { .. } => false,
        AssertData::AllHold { rank, bounds, guards, conclusion } => *rank == bounds.len() as u64
            && check_guards_fit(f, guards, bounds, steps) && check_words_fit(
            f,
            conclusion,
            bounds,
            steps,
        ),
        AssertData::Distinct { rank, bounds, guards, value } => *rank == bounds.len() as u64
            && check_guards_fit(f, guards, bounds, steps) && check_words_fit(
            f,
            value,
            bounds,
            steps,
        ),
        AssertData::Apart { left, right } => left.rank == left.bounds.len() as u64 && right.rank
            == right.bounds.len() as u64 && check_guards_fit(f, &left.guards, &left.bounds, steps)
            && check_words_fit(f, &left.value, &left.bounds, steps) && check_guards_fit(
            f,
            &right.guards,
            &right.bounds,
            steps,
        ) && check_words_fit(f, &right.value, &right.bounds, steps),
    }
}

/// Every fact is off the hosts or loads its words from inside their buffers; else the first that
/// does neither.
fn first_loose_fact(d: &DeploymentData, f: &FrameData, fs: &[AssertData], steps: &mut u64) -> (r:
    Option<usize>)
    ensures
        r is None ==> facts_in(*d, *f, fs@),
{
    let mut k: usize = 0;
    while k < fs.len()
        invariant
            k <= fs@.len(),
            forall|i: int|
                0 <= i < k ==> fact_off(*d, *f, #[trigger] fs@[i]) || assert_fits(*f, fs@[i]),
        decreases fs@.len() - k,
    {
        *steps = steps.saturating_add(1);
        if !check_fact_off_host(d, f, &fs[k], steps) && !check_fact_fits(f, &fs[k], steps) {
            return Some(k);
        }
        k += 1;
    }
    None
}

/// The first launch whose peer is no host.
fn first_peer(d: &DeploymentData, ls: &[LaunchData], steps: &mut u64) -> (r: Option<usize>)
    ensures
        r is None ==> forall|l: int| 0 <= l < ls@.len() ==> peer_host(*d, #[trigger] ls@[l]),
{
    let mut l: usize = 0;
    while l < ls.len()
        invariant
            l <= ls@.len(),
            forall|i: int| 0 <= i < l ==> peer_host(*d, #[trigger] ls@[i]),
        decreases ls@.len() - l,
    {
        *steps = steps.saturating_add(1);
        if let Some(p) = ls[l].peer {
            if !check_device_is_host(d, p) {
                return Some(l);
            }
        }
        l += 1;
    }
    None
}

/// The event is good; else the cause and the number of the launch, the view (the writes counted on
/// after the reads) or the fact (in its own list, of the facts before or of those after).
fn check_event_host_static(d: &DeploymentData, f: &FrameData, e: &EventData, steps: &mut u64) -> (r:
    Result<(), (&'static str, usize)>)
    ensures
        r is Ok ==> event_good(*d, *f, *e),
{
    proof {
        reveal(event_good);
    }
    if let Some(l) = first_peer(d, &e.launches, steps) {
        return Err((PEER_NOT_HOST, l));
    }
    if let Some(k) = first_bad_view(d, f, &e.reads, steps) {
        return Err((HOST_VIEW, k));
    }
    if let Some(k) = first_bad_view(d, f, &e.writes, steps) {
        return Err((HOST_VIEW, e.reads.len().saturating_add(k)));
    }
    if let Some(k) = first_host_fact(d, f, &e.int_pre, steps) {
        return Err((HOST_FACT, k));
    }
    if let Some(k) = first_loose_fact(d, f, &e.int_post, steps) {
        return Err((FACT_AFTER, k));
    }
    Ok(())
}

/// Every event of the contract is good; else the cause, the event and what in it.
fn check_contract_host_static(
    d: &DeploymentData,
    f: &FrameData,
    k: &ContractData,
    steps: &mut u64,
) -> (r: Result<(), (&'static str, usize, usize)>)
    ensures
        r is Ok ==> contract_good(*d, *f, *k),
{
    proof {
        reveal(contract_good);
    }
    let mut j: usize = 0;
    while j < k.events.len()
        invariant
            j <= k.events@.len(),
            forall|i: int| 0 <= i < j ==> event_good(*d, *f, #[trigger] k.events@[i]),
        decreases k.events@.len() - j,
    {
        if let Err((cause, i)) = check_event_host_static(d, f, &k.events[j], steps) {
            return Err((cause, j, i));
        }
        j += 1;
    }
    Ok(())
}

fn some_word(gs: &[AffineData], steps: &mut u64) -> (r: bool)
    ensures
        r ==> exists|k: int| 0 <= k < gs@.len() && has_word(#[trigger] gs@[k]),
{
    let mut k: usize = 0;
    while k < gs.len()
        invariant
            k <= gs@.len(),
        decreases gs@.len() - k,
    {
        *steps = steps.saturating_add(1);
        if !gs[k].words.is_empty() {
            assert(has_word(gs@[k as int]));
            return true;
        }
        k += 1;
    }
    false
}

fn check_fact_reads(a: &AssertData, steps: &mut u64) -> (r: bool)
    ensures
        r ==> fact_reads(*a),
{
    match a {
        AssertData::Stores { .. } => true,
        AssertData::AllHold { guards, conclusion, .. } => !conclusion.words.is_empty() || some_word(
            guards,
            steps,
        ),
        AssertData::Distinct { guards, value, .. } => !value.words.is_empty() || some_word(
            guards,
            steps,
        ),
        AssertData::Apart { left, right } => !left.value.words.is_empty()
            || !right.value.words.is_empty() || some_word(&left.guards, steps) || some_word(
            &right.guards,
            steps,
        ),
    }
}

fn check_affine_closed(a: &AffineData, r: u64, np: u64, nb: u64, steps: &mut u64) -> (ok: bool)
    ensures
        ok ==> affine_closed(a.den(), r as nat, np as nat, nb as nat),
{
    if !check_linear_known(&a.linear, r, np) {
        return false;
    }
    let mut k: usize = 0;
    while k < a.words.len()
        invariant
            k <= a.words@.len(),
            forall|i: int|
                0 <= i < k ==> linear_known(
                    (#[trigger] a.den().words[i]).1.index,
                    r as nat,
                    np as nat,
                ) && a.den().words[i].1.buffer.0 < nb,
        decreases a.words@.len() - k,
    {
        *steps = steps.saturating_add(1);
        let w = &a.words[k].1;
        assert(a.den().words[k as int].1 == w.den());
        if w.buffer.0 >= nb || !check_linear_known(&w.index, r, np) {
            return false;
        }
        k += 1;
    }
    true
}

fn check_family_closed(
    f: &FrameData,
    r: u64,
    gs: &[AffineData],
    v: &AffineData,
    steps: &mut u64,
) -> (ok: bool)
    ensures
        ok ==> family_closed(*f, r, gs@, *v),
{
    let (np, nb) = (f.params.len() as u64, f.buffers.len() as u64);
    if !check_affine_closed(v, r, np, nb, steps) {
        return false;
    }
    let mut k: usize = 0;
    while k < gs.len()
        invariant
            k <= gs@.len(),
            np == f.params@.len(),
            nb == f.buffers@.len(),
            forall|i: int|
                0 <= i < k ==> affine_closed(
                    (#[trigger] gs@[i]).den(),
                    r as nat,
                    np as nat,
                    nb as nat,
                ),
        decreases gs@.len() - k,
    {
        *steps = steps.saturating_add(1);
        if !check_affine_closed(&gs[k], r, np, nb, steps) {
            return false;
        }
        k += 1;
    }
    true
}

/// Every entry fact is closed; else the first that is not.
fn first_open(f: &FrameData, es: &[AssertData], steps: &mut u64) -> (r: Option<usize>)
    ensures
        r is None ==> forall|x: int| 0 <= x < es@.len() ==> fact_closed(*f, #[trigger] es@[x]),
{
    let mut x: usize = 0;
    while x < es.len()
        invariant
            x <= es@.len(),
            forall|i: int| 0 <= i < x ==> fact_closed(*f, #[trigger] es@[i]),
        decreases es@.len() - x,
    {
        *steps = steps.saturating_add(1);
        let ok = match &es[x] {
            AssertData::Stores { .. } => true,
            AssertData::AllHold { rank, guards, conclusion, .. } => check_family_closed(
                f,
                *rank,
                guards,
                conclusion,
                steps,
            ),
            AssertData::Distinct { rank, guards, value, .. } => check_family_closed(
                f,
                *rank,
                guards,
                value,
                steps,
            ),
            AssertData::Apart { left, right } => check_family_closed(
                f,
                left.rank,
                &left.guards,
                &left.value,
                steps,
            ) && check_family_closed(f, right.rank, &right.guards, &right.value, steps),
        };
        if !ok {
            return Some(x);
        }
        x += 1;
    }
    None
}

fn check_plan_host_static(d: &DeploymentData, q: usize, steps: &mut u64) -> (r: Result<(), Refusal>)
    requires
        input_bounds_ok(*d),
        q < d.plans@.len(),
    ensures
        r is Ok ==> plan_good(*d, q as int),
{
    proof {
        reveal(plan_good);
    }
    let p = &d.plans[q];
    let at = Site { plan: Some(q as u64), ..Site::none() };
    let listed = d.contracts.len();
    let mut u: usize = 0;
    while u < p.units.len()
        invariant
            input_bounds_ok(*d),
            listed == d.contracts@.len(),
            q < d.plans@.len(),
            *p == d.plans@[q as int],
            u <= p.units@.len(),
            forall|i: int|
                0 <= i < u ==> contract_good(
                    *d,
                    p.frame,
                    d.contracts@[(#[trigger] p.units@[i]).contract.0 as int],
                ),
        decreases p.units@.len() - u,
    {
        proof {
            lemma_bounds_unit(*d, q as int, u as int);
        }
        *steps = steps.saturating_add(1);
        let c = p.units[u].contract.0 as usize;
        assert(c < listed && c as int == p.units@[u as int].contract.0 as int);
        if let Err((cause, j, i)) = check_contract_host_static(
            d,
            &p.frame,
            &d.contracts[c],
            steps,
        ) {
            let site = Site { unit: Some(UnitIx(u as u64)), ..at };
            return Err(
                Refusal::Failed {
                    rule: Rule::Devices,
                    cause,
                    site,
                    values: vec![j as i64, i as i64],
                },
            );
        }
        u += 1;
    }
    if let Some(x) = first_open(&p.frame, &p.entry, steps) {
        return Err(
            Refusal::Failed {
                rule: Rule::Devices,
                cause: OPEN_FACT,
                site: at,
                values: vec![x as i64],
            },
        );
    }
    Ok(())
}

/// **The static facts about host memory, and closed entry facts.** A refusal names the unit and, as
/// values, the event and the launch, view or fact in it; for `OPEN_FACT`, `WORDLESS_FACT` and
/// `ENTRY_HOST_FACT` the plan and the entry fact.
pub fn check_host_static(d: &DeploymentData, steps: &mut u64) -> (r: Result<(), Refusal>)
    requires
        input_bounds_ok(*d),
    ensures
        r is Ok ==> host_facts(d.den()) && plans_good(*d),
{
    let mut q: usize = 0;
    while q < d.plans.len()
        invariant
            input_bounds_ok(*d),
            q <= d.plans@.len(),
            forall|i: int| 0 <= i < q ==> #[trigger] plan_good(*d, i),
        decreases d.plans@.len() - q,
    {
        check_plan_host_static(d, q, steps)?;
        q += 1;
    }
    proof {
        lemma_peers(*d);
        lemma_host_bytes(*d);
        lemma_host_facts(*d);
        lemma_facts_defined(*d);
    }
    check_entry_words(d, steps)
}

/// Every integer entry fact loads a word, and none of a host. A refusal names the plan and, as its
/// value, the entry fact.
fn check_entry_words(d: &DeploymentData, steps: &mut u64) -> (r: Result<(), Refusal>)
    ensures
        r is Ok ==> entry_facts_read_words(d.den()) && entry_words_off_host(d.den()),
{
    let mut q: usize = 0;
    while q < d.plans.len()
        invariant
            q <= d.plans@.len(),
            forall|i: int| 0 <= i < q ==> #[trigger] entry_reads(d.plans@[i]),
            forall|i: int| 0 <= i < q ==> #[trigger] entry_off(*d, i),
        decreases d.plans@.len() - q,
    {
        if let Some(x) = first_wordless(&d.plans[q].entry, steps) {
            let site = Site { plan: Some(q as u64), ..Site::none() };
            return Err(
                Refusal::Failed {
                    rule: Rule::Devices,
                    cause: WORDLESS_FACT,
                    site,
                    values: vec![x as i64],
                },
            );
        }
        if let Some(x) = first_entry_on_host(d, &d.plans[q].frame, &d.plans[q].entry, steps) {
            let site = Site { plan: Some(q as u64), ..Site::none() };
            return Err(
                Refusal::Failed {
                    rule: Rule::Devices,
                    cause: ENTRY_HOST_FACT,
                    site,
                    values: vec![x as i64],
                },
            );
        }
        proof {
            reveal(entry_reads);
            reveal(entry_off);
        }
        q += 1;
    }
    proof {
        lemma_entry_words(*d);
        lemma_entry_words_off(*d);
    }
    Ok(())
}

/// Every integer entry fact is off the hosts; else the first that is not.
fn first_entry_on_host(d: &DeploymentData, f: &FrameData, es: &[AssertData], steps: &mut u64) -> (r:
    Option<usize>)
    ensures
        r is None ==> forall|x: int|
            0 <= x < es@.len() ==> (#[trigger] es@[x]) is Stores || fact_off(*d, *f, es@[x]),
{
    let mut x: usize = 0;
    while x < es.len()
        invariant
            x <= es@.len(),
            forall|i: int| 0 <= i < x ==> (#[trigger] es@[i]) is Stores || fact_off(*d, *f, es@[i]),
        decreases es@.len() - x,
    {
        *steps = steps.saturating_add(1);
        if !matches!(es[x], AssertData::Stores { .. }) && !check_fact_off_host(
            d,
            f,
            &es[x],
            steps,
        ) {
            return Some(x);
        }
        x += 1;
    }
    None
}

fn first_wordless(es: &[AssertData], steps: &mut u64) -> (r: Option<usize>)
    ensures
        r is None ==> forall|x: int| 0 <= x < es@.len() ==> fact_reads(#[trigger] es@[x]),
{
    let mut x: usize = 0;
    while x < es.len()
        invariant
            x <= es@.len(),
            forall|i: int| 0 <= i < x ==> fact_reads(#[trigger] es@[i]),
        decreases es@.len() - x,
    {
        *steps = steps.saturating_add(1);
        if !check_fact_reads(&es[x], steps) {
            return Some(x);
        }
        x += 1;
    }
    None
}

// ---------------------------------------------------------------- Soundness: bytes
/// Plan `q`'s frame, and where a listed buffer lies.
proof fn lemma_buffer(d: DeploymentData, q: int, b: int)
    requires
        0 <= q < d.plans@.len(),
        buffer_wf(d.plans@[q].frame, b),
    ensures
        ({
            let (f, g) = (d.plans@[q].frame, d.den().plans[q].frame);
            &&& g == f.den() && g.buffers.contains_key(BufferId(b as nat))
            &&& buffer_device(g, BufferId(b as nat)) == DeviceId(
                f.allocs@[f.buffers@[b].alloc as int].device as nat,
            )
        }),
{
    lemma_plan_den(d.plans@[q]);
    reveal(FrameData::den);
    let f = d.plans@[q].frame;
    assert(f.den().buffers[BufferId(b as nat)] == f.buffers@[b].den());
    assert(f.den().allocs[AllocId(f.buffers@[b].alloc as nat)]
        == f.allocs@[f.buffers@[b].alloc as int].den());
}

/// A byte at a buffer's base device is on the buffer's device.
proof fn lemma_off_byte(d: DeploymentData, q: int, args: Args, b: BufferIx, x: Addr)
    requires
        0 <= q < d.plans@.len(),
        args_ok(d.den(), q as nat, args),
        off_host(d, d.plans@[q].frame, b),
        args.base.contains_key(BufferId(b.0 as nat)),
        x.device == args.base[BufferId(b.0 as nat)].device,
    ensures
        !is_host(d.den().devices, x.device),
{
    lemma_buffer(d, q, b.0 as int);
    reveal(args_ok);
}

/// An index word off the hosts is no host byte.
proof fn lemma_word_off(d: DeploymentData, q: int, args: Args, pt: Point, a: AffineData, x: Addr)
    requires
        0 <= q < d.plans@.len(),
        args_ok(d.den(), q as nat, args),
        words_off(d, d.plans@[q].frame, a),
        affine_reads(args, pt, a.den()).contains(x),
    ensures
        !is_host(d.den().devices, x.device),
{
    let k = choose|k: int|
        0 <= k < a.den().words.len() && #[trigger] word_bytes(
            args,
            pt,
            a.den().words[k].1,
        ).contains(x);
    assert(a.den().words[k].1 == a.words@[k].1.den());
    assert(off_host(d, d.plans@[q].frame, a.words@[k].1.buffer));
    lemma_off_byte(d, q, args, a.words@[k].1.buffer, x);
}

/// A word of the guards off the hosts is no host byte.
proof fn lemma_guards_off(
    d: DeploymentData,
    q: int,
    args: Args,
    pt: Point,
    gs: Seq<AffineData>,
    x: Addr,
)
    requires
        0 <= q < d.plans@.len(),
        args_ok(d.den(), q as nat, args),
        terms_off(d, d.plans@[q].frame, gs),
        guards_reads(args, pt, affines_den(gs)).contains(x),
    ensures
        !is_host(d.den().devices, x.device),
{
    let k = choose|k: int|
        0 <= k < affines_den(gs).len() && #[trigger] affine_reads(
            args,
            pt,
            affines_den(gs)[k],
        ).contains(x);
    assert(words_off(d, d.plans@[q].frame, gs[k]));
    lemma_word_off(d, q, args, pt, gs[k], x);
}

/// A cell off the hosts, or a word of its offset, is no host byte.
proof fn lemma_cells_off(
    d: DeploymentData,
    q: int,
    args: Args,
    at: (Mem, Point),
    cs: Seq<CellData>,
    x: Addr,
)
    requires
        0 <= q < d.plans@.len(),
        args_ok(d.den(), q as nat, args),
        cells_off(d, d.plans@[q].frame, cs),
        cells_reads(args, at.1, cells_den(cs)).contains(x) || cells_bytes(
            at.0,
            args,
            at.1,
            cells_den(cs),
        ).contains(x),
    ensures
        !is_host(d.den().devices, x.device),
{
    let (m, pt) = at;
    if cells_reads(args, pt, cells_den(cs)).contains(x) {
        let k = choose|k: int|
            0 <= k < cells_den(cs).len() && #[trigger] affine_reads(
                args,
                pt,
                cells_den(cs)[k].offset,
            ).contains(x);
        assert(words_off(d, d.plans@[q].frame, cs[k].offset));
        lemma_word_off(d, q, args, pt, cs[k].offset, x);
    } else {
        let k = choose|k: int|
            0 <= k < cells_den(cs).len() && #[trigger] cell_bytes(
                m,
                args,
                pt,
                cells_den(cs)[k],
            ).contains(x);
        assert(off_host(d, d.plans@[q].frame, cs[k].buffer));
        lemma_off_byte(d, q, args, cs[k].buffer, x);
    }
}

/// A host byte of a fact off the hosts: there is none.
proof fn lemma_fact_byte(d: DeploymentData, q: int, args: Args, m: Mem, a: AssertData, x: Addr)
    requires
        0 <= q < d.plans@.len(),
        args_ok(d.den(), q as nat, args),
        fact_off(d, d.plans@[q].frame, a),
        footprint(m, args, a.den()).contains(x),
    ensures
        !is_host(d.den().devices, x.device),
{
    reveal(AssertData::den);
    match a {
        AssertData::Stores { .. } => {},
        AssertData::AllHold { rank, bounds, guards, conclusion } => {
            lemma_family_byte(
                d,
                q,
                args,
                m,
                (rank as nat, linears_den(bounds@)),
                (guards@, conclusion),
                x,
            );
        },
        AssertData::Distinct { rank, bounds, guards, value } => {
            lemma_family_byte(
                d,
                q,
                args,
                m,
                (rank as nat, linears_den(bounds@)),
                (guards@, value),
                x,
            );
        },
        AssertData::Apart { left, right } => {
            let side = |s: FamilyData|
                family_bytes(
                    args,
                    m,
                    (s.rank as nat, linears_den(s.bounds@)),
                    affines_den(s.guards@),
                    s.value.den(),
                ).contains(x);
            if side(left) {
                lemma_family_byte(
                    d,
                    q,
                    args,
                    m,
                    (left.rank as nat, linears_den(left.bounds@)),
                    (left.guards@, left.value),
                    x,
                );
            } else {
                assert(side(right));
                lemma_family_byte(
                    d,
                    q,
                    args,
                    m,
                    (right.rank as nat, linears_den(right.bounds@)),
                    (right.guards@, right.value),
                    x,
                );
            }
        },
    }
}

/// The bytes of a guarded term over a box, as the core's `footprint` writes them.
spec fn family_bytes(
    args: Args,
    m: Mem,
    bx: (nat, Seq<Linear>),
    gs: Seq<Affine>,
    v: Affine,
) -> ISet<Addr> {
    ISet::new(
        |x: Addr|
            exists|pt: Point| #[trigger]
                in_box(args, pt, bx.0, bx.1) && (guards_reads(args, pt, gs).contains(x) || (
                guards_hold(m, args, pt, gs) && affine_reads(args, pt, v).contains(x))),
    )
}

proof fn lemma_family_byte(
    d: DeploymentData,
    q: int,
    args: Args,
    m: Mem,
    bx: (nat, Seq<Linear>),
    t: (Seq<AffineData>, AffineData),
    x: Addr,
)
    requires
        0 <= q < d.plans@.len(),
        args_ok(d.den(), q as nat, args),
        terms_off(d, d.plans@[q].frame, t.0),
        words_off(d, d.plans@[q].frame, t.1),
        family_bytes(args, m, bx, affines_den(t.0), t.1.den()).contains(x),
    ensures
        !is_host(d.den().devices, x.device),
{
    let (gs, v) = (affines_den(t.0), t.1.den());
    let pt = choose|pt: Point| #[trigger]
        in_box(args, pt, bx.0, bx.1) && (guards_reads(args, pt, gs).contains(x) || (guards_hold(
            m,
            args,
            pt,
            gs,
        ) && affine_reads(args, pt, v).contains(x)));
    if guards_reads(args, pt, gs).contains(x) {
        lemma_guards_off(d, q, args, pt, t.0, x);
    } else {
        lemma_word_off(d, q, args, pt, t.1, x);
    }
}

// ---------------------------------------------------------------- Soundness: views
/// Buffer `b` is a host buffer of the frame and holds `x`.
spec fn holds_host(d: Deployment, q: nat, args: Args, b: BufferId, x: Addr) -> bool {
    let f = d.plans[q as int].frame;
    f.buffers.contains_key(b) && is_host(d.devices, buffer_device(f, b)) && buffer_bytes(
        args,
        f,
        b,
    ).contains(x)
}

/// A byte in a listed buffer's range is on its device.
proof fn lemma_holds(d: DeploymentData, q: int, args: Args, b: int, x: Addr)
    requires
        0 <= q < d.plans@.len(),
        args_ok(d.den(), q as nat, args),
        buffer_wf(d.plans@[q].frame, b),
        buffer_bytes(args, d.plans@[q].frame.den(), BufferId(b as nat)).contains(x),
        is_host(d.den().devices, x.device),
    ensures
        holds_host(d.den(), q as nat, args, BufferId(b as nat), x),
{
    lemma_buffer(d, q, b);
    reveal(args_ok);
}

/// A host byte a good view names lies in a host buffer: one it may store (`store`), in a buffer of
/// a write unit; an index word, in a buffer it loads a word from; any other byte of its footprint,
/// in a buffer of a cell or of an index word.
proof fn lemma_view_byte(
    d: DeploymentData,
    q: int,
    args: Args,
    m: Mem,
    v: ViewData,
    x: Addr,
    store: bool,
) -> (b: BufferId)
    requires
        0 <= q < d.plans@.len(),
        args_ok(d.den(), q as nat, args),
        view_good(d, d.plans@[q].frame, v),
        is_host(d.den().devices, x.device),
        store ==> view_write_bytes(m, args, v.den()).contains(x),
        !store ==> view_footprint(m, args, v.den()).contains(x) || view_index_words(
            args,
            v.den(),
        ).contains(x),
    ensures
        holds_host(d.den(), q as nat, args, b, x),
        store ==> coral_spec::execution::plan_verifier::cells_in(v.den().write_units, b),
        !store ==> coral_spec::execution::plan_verifier::cells_in(v.den().cells, b) || view_loads(
            v.den(),
            b,
        ),
        !store && view_index_words(args, v.den()).contains(x) ==> view_loads(v.den(), b),
{
    reveal(ViewData::den);
    let (f, w) = (d.plans@[q].frame, v.den());
    lemma_plan_den(d.plans@[q]);
    if store {
        let pt = choose|pt: Point| #[trigger]
            point_ok(m, args, w, pt) && cells_bytes(m, args, pt, w.write_units).contains(x);
        assert(in_box(args, pt, w.rank, w.bounds));
        if view_off(d, f, v) {
            lemma_cells_off(d, q, args, (m, pt), v.write_units@, x);
        }
        lemma_view_in(d.den(), q as nat, args, m, f, v);
        let k = lemma_cell_byte(d, q, args, (m, pt), v, v.write_units@, x);
        assert(w.write_units[k].buffer == BufferId(v.write_units@[k].buffer.0 as nat));
        w.write_units[k].buffer
    } else {
        // An index word, when the byte is one; a loaded cell otherwise.
        let word = view_index_words(args, w).contains(x);
        let pt = choose|pt: Point| #[trigger]
            in_box(args, pt, w.rank, w.bounds) && (guards_reads(args, pt, w.guards).contains(x)
                || cells_reads(args, pt, w.cells).contains(x) || cells_reads(
                args,
                pt,
                w.write_units,
            ).contains(x) || (!word && guards_hold(m, args, pt, w.guards) && cells_bytes(
                m,
                args,
                pt,
                w.cells,
            ).contains(x)));
        if view_off(d, f, v) {
            if guards_reads(args, pt, w.guards).contains(x) {
                lemma_guards_off(d, q, args, pt, v.guards@, x);
            } else if cells_reads(args, pt, w.write_units).contains(x) {
                lemma_cells_off(d, q, args, (m, pt), v.write_units@, x);
            } else {
                lemma_cells_off(d, q, args, (m, pt), v.cells@, x);
            }
        }
        lemma_view_in(d.den(), q as nat, args, m, f, v);
        if guards_reads(args, pt, w.guards).contains(x) {
            let (g, k) = lemma_guard_byte(d, q, args, (m, pt), v, x);
            assert(affine_uses_buffer(w.guards[g], w.guards[g].words[k].1.buffer));
            w.guards[g].words[k].1.buffer
        } else {
            lemma_no_cell_words(f, args, pt, v, x);
            let k = lemma_cell_byte(d, q, args, (m, pt), v, v.cells@, x);
            assert(w.cells[k].buffer == BufferId(v.cells@[k].buffer.0 as nat));
            w.cells[k].buffer
        }
    }
}

/// A view that fits loads no word for its cells or write units.
proof fn lemma_no_cell_words(f: FrameData, args: Args, pt: Point, v: ViewData, x: Addr)
    requires
        view_fits(f, v),
    ensures
        !cells_reads(args, pt, v.den().cells).contains(x),
        !cells_reads(args, pt, v.den().write_units).contains(x),
{
    reveal(ViewData::den);
    reveal(view_fits);
    reveal(cells_fit);
    assert forall|k: int| 0 <= k < v.den().cells.len() implies !(#[trigger] affine_reads(
        args,
        pt,
        v.den().cells[k].offset,
    )).contains(x) by {
        assert(v.cells@[k].offset.words@.len() == 0);
    }
    assert forall|k: int| 0 <= k < v.den().write_units.len() implies !(#[trigger] affine_reads(
        args,
        pt,
        v.den().write_units[k].offset,
    )).contains(x) by {
        assert(v.write_units@[k].offset.words@.len() == 0);
    }
}

/// A host byte of the cells `cs` (the view's cells or its write units) of a view that fits lies in
/// one of their buffers.
proof fn lemma_cell_byte(
    d: DeploymentData,
    q: int,
    args: Args,
    at: (Mem, Point),
    v: ViewData,
    cs: Seq<CellData>,
    x: Addr,
) -> (k: int)
    requires
        0 <= q < d.plans@.len(),
        args_ok(d.den(), q as nat, args),
        view_fits(d.plans@[q].frame, v),
        view_in(at.0, args, d.plans@[q].frame.den(), v.den()),
        in_box(args, at.1, v.den().rank, v.den().bounds),
        cs == v.cells@ || cs == v.write_units@,
        cells_bytes(at.0, args, at.1, cells_den(cs)).contains(x),
        is_host(d.den().devices, x.device),
    ensures
        0 <= k < cs.len(),
        holds_host(d.den(), q as nat, args, BufferId(cs[k].buffer.0 as nat), x),
{
    reveal(ViewData::den);
    reveal(view_fits);
    reveal(cells_fit);
    reveal(view_in);
    reveal(coral_plan_analysis::inside::cells_in);
    let (m, pt) = at;
    let k = choose|k: int|
        0 <= k < cells_den(cs).len() && #[trigger] cell_bytes(
            m,
            args,
            pt,
            cells_den(cs)[k],
        ).contains(x);
    assert(cell_in(m, args, d.plans@[q].frame.den(), pt, cells_den(cs)[k]));
    assert(buffer_wf(d.plans@[q].frame, cs[k].buffer.0 as int));
    lemma_holds(d, q, args, cs[k].buffer.0 as int, x);
    k
}

/// A host word of a guard of a view that fits lies in the buffer it names.
proof fn lemma_guard_byte(
    d: DeploymentData,
    q: int,
    args: Args,
    at: (Mem, Point),
    v: ViewData,
    x: Addr,
) -> (r: (int, int))
    requires
        0 <= q < d.plans@.len(),
        args_ok(d.den(), q as nat, args),
        view_fits(d.plans@[q].frame, v),
        view_in(at.0, args, d.plans@[q].frame.den(), v.den()),
        in_box(args, at.1, v.den().rank, v.den().bounds),
        guards_reads(args, at.1, v.den().guards).contains(x),
        is_host(d.den().devices, x.device),
    ensures
        0 <= r.0 < v.den().guards.len(),
        0 <= r.1 < v.den().guards[r.0].words.len(),
        holds_host(d.den(), q as nat, args, v.den().guards[r.0].words[r.1].1.buffer, x),
{
    reveal(ViewData::den);
    reveal(view_fits);
    reveal(view_in);
    reveal(words_in);
    reveal(words_fit);
    let (w, pt, f) = (v.den(), at.1, d.plans@[q].frame);
    let g = choose|g: int|
        0 <= g < w.guards.len() && #[trigger] affine_reads(args, pt, w.guards[g]).contains(x);
    let k = choose|k: int|
        0 <= k < w.guards[g].words.len() && #[trigger] word_bytes(
            args,
            pt,
            w.guards[g].words[k].1,
        ).contains(x);
    assert(words_in(args, f.den(), pt, w.guards[g]));
    assert(word_in(args, f.den(), pt, w.guards[g].words[k].1));
    assert(words_fit(f, v.guards@[g], linears_den(v.bounds@)));
    assert(w.guards[g].words[k].1 == v.guards@[g].words@[k].1.den());
    lemma_holds(d, q, args, v.guards@[g].words@[k].1.buffer.0 as int, x);
    (g, k)
}

// ---------------------------------------------------------------- Soundness: the four facts
/// Event `j` of unit `u` is a good event of the data.
proof fn lemma_good_event(d: DeploymentData, q: int, u: int, j: int) -> (e: EventData)
    requires
        input_bounds_ok(d),
        plan_good(d, q),
        0 <= q < d.plans@.len(),
        0 <= u < d.den().plans[q].units.len(),
        0 <= j < contract_of(d.den(), q as nat, u).events.len(),
    ensures
        event_good(d, d.plans@[q].frame, e),
        contract_of(d.den(), q as nat, u).events[j] == e.den(),
{
    lemma_plan_den(d.plans@[q]);
    lemma_bounds_unit(d, q, u);
    lemma_unit_contract(d, q, u);
    let k = d.contracts@[d.plans@[q].units@[u].contract.0 as int];
    lemma_contract_den(k);
    assert(contract_good(d, d.plans@[q].frame, k)) by {
        reveal(plan_good);
    }
    reveal(contract_good);
    k.events@[j]
}

proof fn lemma_peers(d: DeploymentData)
    requires
        input_bounds_ok(d),
        forall|q: int| 0 <= q < d.plans@.len() ==> #[trigger] plan_good(d, q),
    ensures
        copy_peers_host(d.den()),
{
    reveal(copy_peers_host);
    let dd = d.den();
    assert forall|q: int, u: int, j: int, l: int|
        0 <= q < dd.plans.len() && 0 <= u < dd.plans[q].units.len() && 0 <= j < contract_of(
            dd,
            q as nat,
            u,
        ).events.len() && 0 <= l < contract_of(
            dd,
            q as nat,
            u,
        ).events[j].launches.len() implies match (#[trigger] contract_of(
        dd,
        q as nat,
        u,
    ).events[j].launches[l]).peer {
        Some(p) => is_host(dd.devices, p),
        None => true,
    } by {
        assert(plan_good(d, q));
        let e = lemma_good_event(d, q, u, j);
        lemma_event_den(e);
        lemma_launch_den(e.launches@[l]);
        reveal(event_good);
        assert(peer_host(d, e.launches@[l]));
    }
}

/// `host_byte_in_buffer` for a byte that view `at.1` of the event's reads (`at.0`) or of its writes
/// names: a byte that the event only reads, or a byte that the write view may store or an index
/// word of it.
proof fn lemma_from_view(
    d: DeploymentData,
    q: int,
    args: Args,
    m: Mem,
    e: EventData,
    at: (bool, int),
    x: Addr,
)
    requires
        0 <= q < d.plans@.len(),
        args_ok(d.den(), q as nat, args),
        event_good(d, d.plans@[q].frame, e),
        is_host(d.den().devices, x.device),
        at.0 ==> 0 <= at.1 < e.reads@.len() && view_footprint(
            m,
            args,
            e.reads@[at.1].den(),
        ).contains(x) && !views_write_bytes(m, args, e.den().writes).contains(x),
        !at.0 ==> 0 <= at.1 < e.writes@.len() && (view_write_bytes(
            m,
            args,
            e.writes@[at.1].den(),
        ).contains(x) || (view_index_words(args, e.writes@[at.1].den()).contains(x)
            && !views_write_bytes(m, args, e.den().writes).contains(x))),
    ensures
        host_byte_in_buffer(d.den(), q as nat, args, e.den(), m, x),
{
    reveal(host_byte_in_buffer);
    reveal(event_accesses);
    lemma_event_den(e);
    let v = if at.0 {
        e.reads@[at.1]
    } else {
        e.writes@[at.1]
    };
    let store = !at.0 && view_write_bytes(m, args, v.den()).contains(x);
    assert(view_good(d, d.plans@[q].frame, v)) by {
        reveal(event_good);
    }
    let b = lemma_view_byte(d, q, args, m, v, x, store);
    let c = e.den();
    if at.0 {
        assert(c.reads[at.1] == v.den());
    } else {
        assert(c.writes[at.1] == v.den());
    }
    assert(event_accesses(c, b));
    assert(store ==> event_writes_buffer(c, b)) by {
        reveal(event_writes_buffer);
    }
    assert(buffer_bytes(args, d.den().plans[q].frame, b).contains(x));
}

/// A host byte of a term's words lies in the buffer of one of them, when each word's index fits.
proof fn lemma_word_byte(
    d: DeploymentData,
    q: int,
    args: Args,
    pt: Point,
    a: AffineData,
    bs: Seq<Linear>,
    x: Addr,
) -> (b: BufferId)
    requires
        0 <= q < d.plans@.len(),
        args_ok(d.den(), q as nat, args),
        at_box(args, pt, bs),
        words_fit(d.plans@[q].frame, a, bs),
        affine_reads(args, pt, a.den()).contains(x),
        is_host(d.den().devices, x.device),
    ensures
        holds_host(d.den(), q as nat, args, b, x),
        affine_uses_buffer(a.den(), b),
{
    let f = d.plans@[q].frame;
    lemma_plan_den(d.plans@[q]);
    lemma_frame_params(d.den(), q as nat, args, f);
    let k = choose|k: int|
        0 <= k < a.den().words.len() && #[trigger] word_bytes(
            args,
            pt,
            a.den().words[k].1,
        ).contains(x);
    let w = a.words@[k].1;
    assert(a.den().words[k].1 == w.den());
    assert(buffer_wf(f, w.buffer.0 as int) && fits(
        f,
        w.buffer.0 as int,
        w.index.den(),
        bs,
        word_width(w.kind.den()) as int,
        word_width(w.kind.den()) as int,
    )) by {
        reveal(words_fit);
    }
    assert(buf_ready(args, f, w.buffer.0 as int));
    lemma_word_in(args, f, pt, w, bs);
    lemma_holds(d, q, args, w.buffer.0 as int, x);
    BufferId(w.buffer.0 as nat)
}

/// The same of a guarded term over a box.
proof fn lemma_family_in(
    d: DeploymentData,
    q: int,
    args: Args,
    m: Mem,
    bs: Seq<LinearData>,
    t: (Seq<AffineData>, AffineData),
    x: Addr,
) -> (b: BufferId)
    requires
        0 <= q < d.plans@.len(),
        args_ok(d.den(), q as nat, args),
        guards_fit(d.plans@[q].frame, t.0, linears_den(bs)),
        words_fit(d.plans@[q].frame, t.1, linears_den(bs)),
        family_bytes(args, m, (bs.len(), linears_den(bs)), affines_den(t.0), t.1.den()).contains(x),
        is_host(d.den().devices, x.device),
    ensures
        holds_host(d.den(), q as nat, args, b, x),
        affine_uses_buffer(t.1.den(), b) || exists|k: int|
            0 <= k < affines_den(t.0).len() && affine_uses_buffer(
                #[trigger] affines_den(t.0)[k],
                b,
            ),
{
    let (gs, v, bx) = (affines_den(t.0), t.1.den(), linears_den(bs));
    let pt = choose|pt: Point| #[trigger]
        in_box(args, pt, bs.len(), bx) && (guards_reads(args, pt, gs).contains(x) || (guards_hold(
            m,
            args,
            pt,
            gs,
        ) && affine_reads(args, pt, v).contains(x)));
    assert(at_box(args, pt, bx));
    if guards_reads(args, pt, gs).contains(x) {
        let g = choose|g: int|
            0 <= g < gs.len() && #[trigger] affine_reads(args, pt, gs[g]).contains(x);
        assert(words_fit(d.plans@[q].frame, t.0[g], bx)) by {
            reveal(guards_fit);
        }
        assert(gs[g] == t.0[g].den());
        lemma_word_byte(d, q, args, pt, t.0[g], bx, x)
    } else {
        lemma_word_byte(d, q, args, pt, t.1, bx, x)
    }
}

/// A host byte that a fact reads lies in a host buffer the fact loads, when its words stay in their
/// buffers.
proof fn lemma_fact_in(d: DeploymentData, q: int, args: Args, m: Mem, a: AssertData, x: Addr) -> (b:
    BufferId)
    requires
        0 <= q < d.plans@.len(),
        args_ok(d.den(), q as nat, args),
        assert_fits(d.plans@[q].frame, a),
        footprint(m, args, a.den()).contains(x),
        is_host(d.den().devices, x.device),
    ensures
        holds_host(d.den(), q as nat, args, b, x),
        fact_loads(a.den(), b),
{
    reveal(AssertData::den);
    reveal(assert_fits);
    match a {
        AssertData::Stores { .. } => BufferId(0),
        AssertData::AllHold { bounds, guards, conclusion, .. } => lemma_family_in(
            d,
            q,
            args,
            m,
            bounds@,
            (guards@, conclusion),
            x,
        ),
        AssertData::Distinct { bounds, guards, value, .. } => lemma_family_in(
            d,
            q,
            args,
            m,
            bounds@,
            (guards@, value),
            x,
        ),
        AssertData::Apart { left, right } => {
            let side = |s: FamilyData|
                family_bytes(
                    args,
                    m,
                    (s.bounds@.len(), linears_den(s.bounds@)),
                    affines_den(s.guards@),
                    s.value.den(),
                ).contains(x);
            if side(left) {
                lemma_family_in(d, q, args, m, left.bounds@, (left.guards@, left.value), x)
            } else {
                assert(side(right));
                lemma_family_in(d, q, args, m, right.bounds@, (right.guards@, right.value), x)
            }
        },
    }
}

/// `host_bytes_in_buffers` at one good event.
proof fn lemma_event_bytes(d: DeploymentData, q: int, args: Args, m: Mem, e: EventData, x: Addr)
    requires
        0 <= q < d.plans@.len(),
        args_ok(d.den(), q as nat, args),
        event_good(d, d.plans@[q].frame, e),
        is_host(d.den().devices, x.device),
        views_footprint(m, args, e.den().reads).contains(x) || views_write_bytes(
            m,
            args,
            e.den().writes,
        ).contains(x) || views_index_words(args, e.den().writes).contains(x) || asserts_footprint(
            m,
            args,
            e.den().int_pre,
        ).contains(x) || asserts_footprint(m, args, e.den().int_post).contains(x),
    ensures
        host_byte_in_buffer(d.den(), q as nat, args, e.den(), m, x),
{
    lemma_event_den(e);
    let c = e.den();
    if views_write_bytes(m, args, c.writes).contains(x) {
        let k = choose|k: int|
            0 <= k < c.writes.len() && #[trigger] view_write_bytes(m, args, c.writes[k]).contains(
                x,
            );
        assert(c.writes[k] == e.writes@[k].den());
        lemma_from_view(d, q, args, m, e, (false, k), x);
    } else if views_footprint(m, args, c.reads).contains(x) {
        let k = choose|k: int|
            0 <= k < c.reads.len() && #[trigger] view_footprint(m, args, c.reads[k]).contains(x);
        assert(c.reads[k] == e.reads@[k].den());
        lemma_from_view(d, q, args, m, e, (true, k), x);
    } else if views_index_words(args, c.writes).contains(x) {
        let k = choose|k: int|
            0 <= k < c.writes.len() && #[trigger] view_index_words(args, c.writes[k]).contains(x);
        assert(c.writes[k] == e.writes@[k].den());
        lemma_from_view(d, q, args, m, e, (false, k), x);
    } else if asserts_footprint(m, args, c.int_pre).contains(x) {
        let k = choose|k: int|
            0 <= k < c.int_pre.len() && #[trigger] footprint(m, args, c.int_pre[k]).contains(x);
        assert(c.int_pre[k] == e.int_pre@[k].den());
        assert(fact_off(d, d.plans@[q].frame, e.int_pre@[k])) by {
            reveal(event_good);
        }
        lemma_fact_byte(d, q, args, m, e.int_pre@[k], x);
    } else {
        let k = choose|k: int|
            0 <= k < c.int_post.len() && #[trigger] footprint(m, args, c.int_post[k]).contains(x);
        assert(c.int_post[k] == e.int_post@[k].den());
        assert(fact_off(d, d.plans@[q].frame, e.int_post@[k]) || assert_fits(
            d.plans@[q].frame,
            e.int_post@[k],
        )) by {
            reveal(event_good);
        }
        if fact_off(d, d.plans@[q].frame, e.int_post@[k]) {
            lemma_fact_byte(d, q, args, m, e.int_post@[k], x);
        }
        let b = lemma_fact_in(d, q, args, m, e.int_post@[k], x);
        assert(event_states(c, b));
        reveal(event_accesses);
        reveal(host_byte_in_buffer);
        assert(buffer_bytes(args, d.den().plans[q].frame, b).contains(x));
    }
}

proof fn lemma_host_bytes(d: DeploymentData)
    requires
        input_bounds_ok(d),
        forall|q: int| 0 <= q < d.plans@.len() ==> #[trigger] plan_good(d, q),
    ensures
        host_bytes_in_buffers(d.den()),
{
    reveal(host_bytes_in_buffers);
    let dd = d.den();
    assert forall|q: nat, u: int, j: int, args: Args, m: Mem, x: Addr|
        q < dd.plans.len() && plan_event(dd, q, u, j) && args_ok(dd, q, args) && is_host(
            dd.devices,
            x.device,
        ) && (views_footprint(m, args, contract_of(dd, q, u).events[j].reads).contains(x)
            || views_write_bytes(m, args, contract_of(dd, q, u).events[j].writes).contains(x)
            || views_index_words(args, contract_of(dd, q, u).events[j].writes).contains(x)
            || asserts_footprint(m, args, contract_of(dd, q, u).events[j].int_pre).contains(x)
            || asserts_footprint(m, args, contract_of(dd, q, u).events[j].int_post).contains(
            x,
        )) implies #[trigger] host_byte_in_buffer(
        dd,
        q,
        args,
        contract_of(dd, q, u).events[j],
        m,
        x,
    ) by {
        assert(plan_good(d, q as int));
        let e = lemma_good_event(d, q as int, u, j);
        lemma_event_bytes(d, q as int, args, m, e, x);
    }
}

/// A word of terms off the hosts is in no host buffer.
proof fn lemma_loads_off(d: DeploymentData, q: int, a: AffineData, b: BufferId)
    requires
        0 <= q < d.plans@.len(),
        words_off(d, d.plans@[q].frame, a),
        affine_uses_buffer(a.den(), b),
    ensures
        !is_host(d.den().devices, buffer_device(d.den().plans[q].frame, b)),
{
    let k = choose|k: int|
        0 <= k < a.den().words.len() && (#[trigger] a.den().words[k]).1.buffer == b;
    assert(a.den().words[k].1 == a.words@[k].1.den());
    assert(off_host(d, d.plans@[q].frame, a.words@[k].1.buffer));
    lemma_buffer(d, q, a.words@[k].1.buffer.0 as int);
}

proof fn lemma_guards_loads_off(d: DeploymentData, q: int, gs: Seq<AffineData>, b: BufferId)
    requires
        0 <= q < d.plans@.len(),
        terms_off(d, d.plans@[q].frame, gs),
        exists|k: int|
            0 <= k < affines_den(gs).len() && affine_uses_buffer(#[trigger] affines_den(gs)[k], b),
    ensures
        !is_host(d.den().devices, buffer_device(d.den().plans[q].frame, b)),
{
    let k = choose|k: int|
        0 <= k < affines_den(gs).len() && affine_uses_buffer(#[trigger] affines_den(gs)[k], b);
    assert(words_off(d, d.plans@[q].frame, gs[k]));
    lemma_loads_off(d, q, gs[k], b);
}

/// A term, or one of its guards, that loads `b`, all off the hosts.
proof fn lemma_family_loads(
    d: DeploymentData,
    q: int,
    gs: Seq<AffineData>,
    v: AffineData,
    b: BufferId,
)
    requires
        0 <= q < d.plans@.len(),
        terms_off(d, d.plans@[q].frame, gs),
        words_off(d, d.plans@[q].frame, v),
        affine_uses_buffer(v.den(), b) || exists|k: int|
            0 <= k < affines_den(gs).len() && affine_uses_buffer(#[trigger] affines_den(gs)[k], b),
    ensures
        !is_host(d.den().devices, buffer_device(d.den().plans[q].frame, b)),
{
    if affine_uses_buffer(v.den(), b) {
        lemma_loads_off(d, q, v, b);
    } else {
        lemma_guards_loads_off(d, q, gs, b);
    }
}

/// A fact that is off the hosts loads no word of a host buffer.
proof fn lemma_fact_off(d: DeploymentData, q: int, a: AssertData, b: BufferId)
    requires
        0 <= q < d.plans@.len(),
        fact_off(d, d.plans@[q].frame, a),
        fact_loads(a.den(), b),
    ensures
        !is_host(d.den().devices, buffer_device(d.den().plans[q].frame, b)),
{
    reveal(AssertData::den);
    match a {
        AssertData::Stores { .. } => {},
        AssertData::AllHold { guards, conclusion, .. } => {
            lemma_family_loads(d, q, guards@, conclusion, b);
        },
        AssertData::Distinct { guards, value, .. } => {
            lemma_family_loads(d, q, guards@, value, b);
        },
        AssertData::Apart { left, right } => {
            if affine_uses_buffer(left.value.den(), b) || exists|k: int|
                0 <= k < affines_den(left.guards@).len() && affine_uses_buffer(
                    #[trigger] affines_den(left.guards@)[k],
                    b,
                ) {
                lemma_family_loads(d, q, left.guards@, left.value, b);
            } else {
                lemma_family_loads(d, q, right.guards@, right.value, b);
            }
        },
    }
}

proof fn lemma_host_facts(d: DeploymentData)
    requires
        input_bounds_ok(d),
        forall|q: int| 0 <= q < d.plans@.len() ==> #[trigger] plan_good(d, q),
    ensures
        no_host_word_facts(d.den()),
{
    reveal(no_host_word_facts);
    let dd = d.den();
    assert forall|q: int, u: int, j: int, f: int, b: BufferId|
        0 <= q < dd.plans.len() && 0 <= u < dd.plans[q].units.len() && 0 <= j < contract_of(
            dd,
            q as nat,
            u,
        ).events.len() && 0 <= f < contract_of(dd, q as nat, u).events[j].int_pre.len()
            && #[trigger] fact_loads(
            contract_of(dd, q as nat, u).events[j].int_pre[f],
            b,
        ) implies !is_host(dd.devices, buffer_device(dd.plans[q].frame, b)) by {
        assert(plan_good(d, q));
        let e = lemma_good_event(d, q, u, j);
        lemma_event_den(e);
        let a = e.int_pre@[f];
        assert(fact_off(d, d.plans@[q].frame, a)) by {
            reveal(event_good);
        }
        lemma_fact_off(d, q, a, b);
    }
}

} // verus!
