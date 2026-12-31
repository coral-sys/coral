//! Host copies. A host unit with no body and no peer that writes (the host's fill, from a record's
//! inbox to a staging slot) is a copy, judged like a peer copy: the copy form on its contract, and
//! in each plan that runs it its ports inside the moved block (`ports_inside`), a length that is
//! never negative (`length_ok`), both ends on its host and sharing no byte (`host_ends`), and after
//! it only word pairs and its count's lower bound (`host_facts`). The block lies inside both
//! buffers by the plan verifier's check of `c1_ok`, which fits every view of every unit inside its
//! buffers.
//!
//! A word pair (`pair_ok`) is the one integer fact a block copy makes true: for each of the first
//! `n` 32-bit words, the destination's word less the source's word at the same index is at least 0,
//! or the reverse; the copy's write at the read's offset, so one index names one place in both
//! buffers; and the `n` words inside the bytes the copy reads. `words_equal` builds the two pairs,
//! one each way, which say the words are equal; every builder and the host's fill kernel take them
//! from it. A host copy states nothing else; an upload states a fact that loads a word of its
//! source only as a pair (`src_pairs`). The unit's own proof (the host's fill kernel, the engine's
//! upload check at open) shows the pairs; this check makes sure each one names the right words.
#[cfg(verus_keep_ghost)]
use coral_plan_ir::facts::const_linear;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::facts::pair_den;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::facts::word_d0_den;
use super::ends::*;
use coral_plan_analysis::span::*;
use super::*;
use coral_plan_analysis::bytes_apart::*;
#[cfg(verus_keep_ghost)]
use crate::devices::lemma_contract_den;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::facts::lemma_event_den;
use coral_spec::model::value::WordKindData;
use coral_plan_ir::data::kind_width;

verus! {

// ---------------------------------------------------------------- The rule
/// Device `x` is listed and is a host.
pub closed spec fn host_dev(ds: Seq<DeviceData>, x: u64) -> bool {
    x < ds.len() && ds[x as int].kind is Host
}

/// Some launch of `k` runs on a listed host.
pub closed spec fn on_host(ds: Seq<DeviceData>, k: ContractData) -> bool {
    exists|e: int, l: int|
        0 <= e < k.events@.len() && 0 <= l < k.events@[e].launches@.len() && host_dev(
            ds,
            (#[trigger] k.events@[e].launches@[l]).device,
        )
}

/// `k` writes: some event writes a view, or it has an output.
pub closed spec fn writes_some(k: ContractData) -> bool {
    k.outputs@.len() > 0 || exists|e: int|
        0 <= e < k.events@.len() && (#[trigger] k.events@[e]).writes@.len() > 0
}

/// **A host copy's two ends**, in frame `f`: its launch runs on a listed host, the read's buffer
/// and the write's lie on that host, and the two share no byte at any argument in `f`'s ranges.
pub closed spec fn host_ends(ds: Seq<DeviceData>, f: FrameData, k: ContractData) -> bool {
    let e = k.events@[0];
    let r = e.reads@[0];
    let w = e.writes@[0];
    &&& k.events@.len() >= 1 && e.launches@.len() >= 1 && e.reads@.len() >= 1 && e.writes@.len()
        >= 1
    &&& r.cells@.len() >= 1 && w.cells@.len() >= 1
    &&& host_dev(ds, e.launches@[0].device)
    &&& buffer_dev(f, r.cells@[0].buffer.0) == Some(e.launches@[0].device)
    &&& buffer_dev(f, w.cells@[0].buffer.0) == Some(e.launches@[0].device)
    &&& places_apart(f, cell_place(r.cells@[0], r), cell_place(w.cells@[0], w))
}

/// Word `x` is a 32-bit signed word at index coordinate 0 (`1 * d0`, nothing else).
pub closed spec fn is_word_at_coordinate_0(x: WordData) -> bool {
    &&& x.kind is I32 && x.index.constant == 0 && x.index.stride_terms@.len() == 0
        && x.index.terms@.len() == 1
    &&& x.index.terms@[0].0 == 1 && x.index.terms@[0].1 is Dim && x.index.terms@[0].1->Dim_0 == 0
}

/// Fact `a` has a word pair's form (`words_equal`'s): rank 1 over a constant bound `n`, no guard,
/// and its conclusion is word `x` less word `y`, both 32-bit words at index `d0`, with no other
/// term.
pub closed spec fn pair_shape(a: AssertData) -> bool {
    a matches AssertData::AllHold { rank, bounds, guards, conclusion } && rank == 1 && bounds@.len()
        == 1 && bounds@[0].terms@.len() == 0 && bounds@[0].stride_terms@.len() == 0 && guards@.len()
        == 0 && conclusion.linear.constant == 0 && conclusion.linear.terms@.len() == 0
        && conclusion.linear.stride_terms@.len() == 0 && conclusion.words@.len() == 2
        && conclusion.words@[0].0 == 1 && conclusion.words@[1].0 == -1 && is_word_at_coordinate_0(
        conclusion.words@[0].1,
    ) && is_word_at_coordinate_0(conclusion.words@[1].1)
}

/// Words `x` and `y` lie one in buffer `dst` and the other in buffer `src`.
pub closed spec fn pair_ends(src: BufferIx, dst: BufferIx, x: WordData, y: WordData) -> bool {
    (x.buffer.0 == dst.0 && y.buffer.0 == src.0) || (x.buffer.0 == src.0 && y.buffer.0 == dst.0)
}

/// The bytes of word `x` over the box `bs`: `n` bytes from byte `n * index`, `n` its width.
pub closed spec fn word_at(x: WordData, bs: Seq<LinearData>) -> Place {
    let n = word_width(x.kind.den());
    Place { buf: x.buffer, l: x.index.den(), bs: linears_den(bs), k: n as int, w: n }
}

/// **A word pair the copy makes true**, in frame `f`: a pair in form, its two words one in the
/// copy's source and one in its destination, the write's cell at the read's offset (one index, one
/// place in both), and the word inside the bytes the copy reads at every argument in `f`'s ranges.
pub closed spec fn pair_ok(f: FrameData, k: ContractData, a: AssertData) -> bool {
    let e = k.events@[0];
    let r = e.reads@[0];
    let w = e.writes@[0];
    &&& pair_shape(a)
    &&& w.cells@.len() >= 1 && w.cells@[0].offset.den() == r.cells@[0].offset.den()
    &&& a matches AssertData::AllHold { bounds, conclusion, .. } && pair_ends(
        r.cells@[0].buffer,
        w.cells@[0].buffer,
        conclusion.words@[0].1,
        conclusion.words@[1].1,
    ) && place_within(
        f.params@,
        block_first(r),
        r.bounds@[0].den(),
        r.cells@[0].width as int,
        word_at(conclusion.words@[0].1, bounds@),
    )
}

/// Every fact after a host copy is a word pair it makes true, or its count's lower bound
/// (`counts_fact`: a run whose length is parameters, as the table update's `END - START`). Its own
/// kernel proves both: the pairs by the copy, the bound by checking the length before it copies.
pub closed spec fn host_facts(f: FrameData, k: ContractData) -> bool {
    forall|i: int|
        0 <= i < k.events@[0].int_post@.len() ==> pair_ok(
            f,
            k,
            #[trigger] k.events@[0].int_post@[i],
        ) || counts_fact(k.events@[0].int_post@[i], k.events@[0].reads@[0])
}

/// Term `x` loads a word of buffer `b`.
pub closed spec fn affine_reads(x: AffineData, b: BufferIx) -> bool {
    exists|i: int| 0 <= i < x.words@.len() && (#[trigger] x.words@[i]).1.buffer.0 == b.0
}

/// Some guard of `gs`, or the term `v`, loads a word of buffer `b`.
pub closed spec fn terms_read(gs: Seq<AffineData>, v: AffineData, b: BufferIx) -> bool {
    affine_reads(v, b) || exists|g: int| 0 <= g < gs.len() && affine_reads(#[trigger] gs[g], b)
}

/// Fact `a` loads a word of buffer `b` in its conclusion, value or a guard (an `Apart` fact in
/// either family's), or is a `Stores` fact.
pub closed spec fn fact_reads(a: AssertData, b: BufferIx) -> bool {
    match a {
        AssertData::AllHold { guards, conclusion, .. } => terms_read(guards@, conclusion, b),
        AssertData::Distinct { guards, value, .. } => terms_read(guards@, value, b),
        AssertData::Apart { left, right } => terms_read(left.guards@, left.value, b) || terms_read(
            right.guards@,
            right.value,
            b,
        ),
        AssertData::Stores { .. } => true,
    }
}

/// Every fact after the copy that loads a word of its source is a word pair it makes true.
pub closed spec fn src_pairs(f: FrameData, k: ContractData) -> bool {
    forall|i: int|
        0 <= i < k.events@[0].int_post@.len() && fact_reads(
            #[trigger] k.events@[0].int_post@[i],
            k.events@[0].reads@[0].cells@[0].buffer,
        ) ==> pair_ok(f, k, k.events@[0].int_post@[i])
}

/// **What a host copy asks of the plan that runs it**, in its frame `f`: its ports inside the bytes
/// it moves, its two ends on its host and apart, a length that is never negative, and after it only
/// word pairs and its count's lower bound.
#[verifier::opaque]
pub closed spec fn host_copy_ok(ds: Seq<DeviceData>, f: FrameData, k: ContractData) -> bool {
    ports_inside(f, k) && host_ends(ds, f, k) && length_ok(f, k) && host_facts(f, k)
}

/// A judged host copy has its ports inside the bytes it moves, and both its ends in the plan's
/// frame.
pub proof fn lemma_host_copy_listed(ds: Seq<DeviceData>, f: FrameData, k: ContractData)
    requires
        host_copy_ok(ds, f, k),
    ensures
        ports_inside(f, k),
        k.events@[0].reads@[0].cells@[0].buffer.0 < f.buffers@.len()
            && k.events@[0].writes@[0].cells@[0].buffer.0 < f.buffers@.len(),
{
    reveal(host_copy_ok);
    lemma_dev_listed(f, k.events@[0].reads@[0].cells@[0].buffer.0);
    lemma_dev_listed(f, k.events@[0].writes@[0].cells@[0].buffer.0);
}

// ---------------------------------------------------------------- What a host copy's facts mean
/// Buffers `x` and `y` are the copy's destination and source, in either order.
// verus-lint: allow(no-new-open-spec): names the copy's two ends; the fill kernel compares them with its ranges
pub open spec fn ends_of(k: ContractData, x: BufferIx, y: BufferIx) -> bool {
    let src = k.events@[0].reads@[0].cells@[0].buffer.0;
    let dst = k.events@[0].writes@[0].cells@[0].buffer.0;
    (x.0 == dst && y.0 == src) || (x.0 == src && y.0 == dst)
}

/// **A word pair, in the core's terms**: a fact of pair form is `pair_den(x, y, n)` of its two
/// words' buffers and its bound `n`. The host fill kernel and the upload's proved list read a pair
/// through this.
pub proof fn lemma_pair_den(a: AssertData) -> (r: (BufferIx, BufferIx, int))
    requires
        pair_shape(a),
    ensures
        a.den() == pair_den(r.0, r.1, r.2),
        a matches AssertData::AllHold { bounds, conclusion, .. } && r.0
            == conclusion.words@[0].1.buffer && r.1 == conclusion.words@[1].1.buffer && r.2
            == bounds@[0].constant,
{
    reveal(AssertData::den);
    let (bounds, guards, conclusion) = (
        a->AllHold_bounds,
        a->AllHold_guards,
        a->AllHold_conclusion,
    );
    let (x, y) = (conclusion.words@[0].1, conclusion.words@[1].1);
    let n = bounds@[0].constant as int;
    assert(x.index.den().terms =~= seq![(1int, Var::Dim(DimId(0)))]);
    assert(x.index.den().stride_terms =~= Seq::<(DimId, ParamId)>::empty());
    assert(y.index.den().terms =~= seq![(1int, Var::Dim(DimId(0)))]);
    assert(y.index.den().stride_terms =~= Seq::<(DimId, ParamId)>::empty());
    assert(x.den() == word_d0_den(x.buffer));
    assert(y.den() == word_d0_den(y.buffer));
    assert(conclusion.linear.den().terms =~= Seq::<(int, Var)>::empty());
    assert(conclusion.linear.den().stride_terms =~= Seq::<(DimId, ParamId)>::empty());
    assert(conclusion.den().words =~= seq![
        (1int, word_d0_den(x.buffer)),
        (-1int, word_d0_den(y.buffer)),
    ]);
    assert(bounds@[0].den().terms =~= Seq::<(int, Var)>::empty());
    assert(bounds@[0].den().stride_terms =~= Seq::<(DimId, ParamId)>::empty());
    assert(linears_den(bounds@) =~= seq![const_linear(n)]);
    assert(affines_den(guards@) =~= Seq::<Affine>::empty());
    (x.buffer, y.buffer, n)
}

/// **A word pair the copy makes true, in the core's terms**: `pair_den` of its two words, one the
/// copy's source and one its destination, its write at its read's offset, and its `n` words inside
/// the read block at every argument in `f`'s ranges.
pub proof fn lemma_pair_ok(f: FrameData, k: ContractData, a: AssertData) -> (r: (
    BufferIx,
    BufferIx,
    int,
))
    requires
        pair_ok(f, k, a),
    ensures
        a.den() == pair_den(r.0, r.1, r.2),
        ends_of(k, r.0, r.1),
        k.events@[0].writes@[0].cells@.len() >= 1,
        k.events@[0].writes@[0].cells@[0].offset.den()
            == k.events@[0].reads@[0].cells@[0].offset.den(),
        place_within(
            f.params@,
            block_first(k.events@[0].reads@[0]),
            k.events@[0].reads@[0].bounds@[0].den(),
            k.events@[0].reads@[0].cells@[0].width as int,
            Place { buf: r.0, l: word_d0_den(r.0).index, bs: seq![const_linear(r.2)], k: 4, w: 4 },
        ),
{
    let r = lemma_pair_den(a);
    let (bounds, conclusion) = (a->AllHold_bounds, a->AllHold_conclusion);
    let x = conclusion.words@[0].1;
    assert(x.index.den().terms =~= seq![(1int, Var::Dim(DimId(0)))]);
    assert(x.index.den().stride_terms =~= Seq::<(DimId, ParamId)>::empty());
    assert(bounds@[0].den().terms =~= Seq::<(int, Var)>::empty());
    assert(bounds@[0].den().stride_terms =~= Seq::<(DimId, ParamId)>::empty());
    assert(linears_den(bounds@) =~= seq![const_linear(r.2)]);
    assert(word_at(x, bounds@) == Place {
        buf: r.0,
        l: word_d0_den(r.0).index,
        bs: seq![const_linear(r.2)],
        k: 4,
        w: 4,
    });
    r
}

/// **A copy's launch, in the core's terms**: one event of one launch with no grid and no block,
/// whose three slots are a pointer into the source buffer, a pointer into the destination buffer
/// and an 8-byte count, none loading a word. A host kernel that runs the copy receives them
/// (`received` at any memory gives the same words).
pub proof fn lemma_copy_slots(k: ContractData)
    requires
        copy_form(k),
    ensures
        k.den().events.len() == 1,
        k.den().events[0].launches.len() == 1,
        k.den().events[0].launches[0].grid.len() == 0 && k.den().events[0].launches[0].block.len()
            == 0,
        k.den().events[0].launches[0].slots.len() == 3,
        k.den().events[0].launches[0].slots[0] matches ArgSlot::Ptr { buffer, offset }
            && offset.words.len() == 0 && buffer.0 == k.events@[0].reads@[0].cells@[0].buffer.0,
        k.den().events[0].launches[0].slots[1] matches ArgSlot::Ptr { buffer, offset }
            && offset.words.len() == 0 && buffer.0 == k.events@[0].writes@[0].cells@[0].buffer.0,
        k.den().events[0].launches[0].slots[2] matches ArgSlot::Scalar { value, width }
            && value.words.len() == 0 && width == 8,
{
    let e = k.events@[0];
    let (src, buf, sh) = choose|src: BufferId, buf: BufferId, sh: Linear|
        param_shift(sh) && moves_at(e, src, buf, sh) && ports_move(k, src, buf, sh) && args_name(
            e.launches@[0],
            e.reads@[0],
            src,
            buf,
            sh,
        );
    lemma_contract_den(k);
    lemma_event_den(e);
    let l = e.launches@[0];
    reveal(LaunchData::den);
    assert(l.den().slots == l.args@.map_values(|a: ArgData| a.den()));
    assert(affines_den(l.grid@) =~= Seq::<Affine>::empty());
    assert(affines_den(l.block@) =~= Seq::<Affine>::empty());
    let (a0, a1, a2) = (l.args@[0], l.args@[1], l.args@[2]);
    assert(a0.den() == l.den().slots[0] && a1.den() == l.den().slots[1] && a2.den()
        == l.den().slots[2]);
    assert(view_in(e.reads@[0].den(), src));
    lemma_view_den_all(e.reads@[0]);
    assert(e.reads@[0].den().cells[0] == e.reads@[0].cells@[0].den());
    assert(block_read(e.reads@[0]));
    assert(e.reads@[0].den().cells.len() == 1);
    assert(e.writes@[0].den() == write_of(e.reads@[0].den(), buf, sh));
    assert(e.writes@[0].den().cells.len() == 1);
    lemma_view_den_all(e.writes@[0]);
    assert(e.writes@[0].cells@.len() == 1);
    assert(e.writes@[0].den().cells[0] == e.writes@[0].cells@[0].den());
    assert(a0->Ptr_offset.den().words =~= Seq::<(int, Word)>::empty());
    assert(a1->Ptr_offset.den().words =~= Seq::<(int, Word)>::empty());
    assert(a2->Scalar_value.den().words =~= Seq::<(int, Word)>::empty());
}

/// **A count's lower bound, in the core's terms**: an `AllHold` of rank 0 over no bound and no
/// guard whose conclusion loads no word, so it holds at every memory alike.
pub proof fn lemma_counts_den(a: AssertData, r: ViewData)
    requires
        counts_fact(a, r),
    ensures
        a is AllHold,
        a->AllHold_rank == 0 && a->AllHold_bounds@.len() == 0 && a->AllHold_guards@.len() == 0
            && a->AllHold_conclusion.words@.len() == 0,
        a.den() matches MemAssert::AllHold { rank, bounds, guards, conclusion } && rank == 0
            && bounds.len() == 0 && guards.len() == 0 && conclusion.words.len() == 0
            && conclusion.linear == a->AllHold_conclusion.linear.den(),
{
    reveal(AssertData::den);
}

/// What `host_facts` says of fact `i`: a word pair the copy makes true, or its count's lower bound.
pub proof fn lemma_host_facts(f: FrameData, k: ContractData, i: int)
    requires
        host_facts(f, k),
        0 <= i < k.events@[0].int_post@.len(),
    ensures
        pair_ok(f, k, k.events@[0].int_post@[i]) || counts_fact(
            k.events@[0].int_post@[i],
            k.events@[0].reads@[0],
        ),
{
}

// ---------------------------------------------------------------- Causes
/// A host copy's two ends are not both on the host its launch runs on, or they share a byte at some
/// argument in the plan's ranges (`site.plan`, `site.unit`, `site.contract`).
pub fn copy_host_ends() -> &'static str {
    "a host copy's source and destination are not both on its host, or they share a byte"
}

/// A host copy states a fact that is no word pair it makes true, or an upload states a fact on its
/// source's words that is none: another place, another buffer, a word past the moved bytes, or
/// another form (`site.plan`, `site.unit`, `site.contract`).
pub fn copy_pair() -> &'static str {
    "a copy states a fact that is not its destination's word equal to its source's word at one place inside the moved bytes"
}

// ---------------------------------------------------------------- Decided
/// Some launch of `k` runs on a listed host.
fn check_contract_on_host(ds: &[DeviceData], k: &ContractData) -> (r: bool)
    ensures
        r == on_host(ds@, *k),
{
    let mut e: usize = 0;
    while e < k.events.len()
        invariant
            e <= k.events@.len(),
            forall|x: int, l: int|
                0 <= x < e && 0 <= l < k.events@[x].launches@.len() ==> !host_dev(
                    ds@,
                    (#[trigger] k.events@[x].launches@[l]).device,
                ),
        decreases k.events@.len() - e,
    {
        let ls = &k.events[e].launches;
        let mut l: usize = 0;
        while l < ls.len()
            invariant
                e < k.events@.len(),
                *ls == k.events@[e as int].launches,
                l <= ls@.len(),
                forall|x: int, y: int|
                    0 <= x < e && 0 <= y < k.events@[x].launches@.len() ==> !host_dev(
                        ds@,
                        (#[trigger] k.events@[x].launches@[y]).device,
                    ),
                forall|y: int| 0 <= y < l ==> !host_dev(ds@, (#[trigger] ls@[y]).device),
            decreases ls@.len() - l,
        {
            if check_is_host(ds, ls[l].device) {
                assert(host_dev(ds@, k.events@[e as int].launches@[l as int].device));
                return true;
            }
            l += 1;
        }
        e += 1;
    }
    false
}

/// `k` writes.
fn check_writes_some(k: &ContractData) -> (r: bool)
    ensures
        r == writes_some(*k),
{
    if !k.outputs.is_empty() {
        return true;
    }
    let mut e: usize = 0;
    while e < k.events.len()
        invariant
            e <= k.events@.len(),
            forall|x: int| 0 <= x < e ==> (#[trigger] k.events@[x]).writes@.len() == 0,
        decreases k.events@.len() - e,
    {
        if !k.events[e].writes.is_empty() {
            return true;
        }
        e += 1;
    }
    false
}

/// `k` has no body, runs a launch on a host, and writes: with no peer, it is a host copy.
pub fn check_host_writer(ds: &[DeviceData], k: &ContractData) -> (r: bool)
    ensures
        r == (k.body@.len() == 0 && on_host(ds@, *k) && writes_some(*k)),
{
    k.body.is_empty() && check_contract_on_host(ds, k) && check_writes_some(k)
}

/// `host_ends`, decided.
fn check_host_ends(ds: &[DeviceData], f: &FrameData, k: &ContractData, steps: &mut u64) -> (r: bool)
    ensures
        r ==> host_ends(ds@, *f, *k),
{
    if k.events.is_empty() {
        return false;
    }
    let e = &k.events[0];
    if e.launches.is_empty() || e.reads.is_empty() || e.writes.is_empty()
        || e.reads[0].cells.is_empty() || e.writes[0].cells.is_empty() {
        return false;
    }
    let dev = e.launches[0].device;
    let (r, w) = (&e.reads[0], &e.writes[0]);
    check_is_host(ds, dev) && find_listed_buffer_device(f, r.cells[0].buffer.0) == Some(dev)
        && find_listed_buffer_device(f, w.cells[0].buffer.0) == Some(dev) && check_places_apart(
        f,
        cell_place_ref(&r.cells[0], r),
        cell_place_ref(&w.cells[0], w),
        steps,
    )
}

fn check_word_at_coordinate_0(x: &WordData) -> (r: bool)
    ensures
        r ==> is_word_at_coordinate_0(*x),
{
    matches!(x.kind, WordKindData::I32) && x.index.constant == 0 && x.index.stride_terms.is_empty()
        && x.index.terms.len() == 1 && x.index.terms[0].0 == 1
        && matches!(x.index.terms[0].1, VarData::Dim(0))
}

/// `pair_ok`, decided.
fn check_word_pair(f: &FrameData, k: &ContractData, a: &AssertData, steps: &mut u64) -> (r: bool)
    ensures
        r ==> pair_ok(*f, *k, *a),
{
    if k.events.is_empty() || k.events[0].reads.is_empty() || k.events[0].writes.is_empty() {
        return false;
    }
    let e = &k.events[0];
    let (r, w) = (&e.reads[0], &e.writes[0]);
    if !check_block_read(r) || r.cells.is_empty() || r.bounds.is_empty() || w.cells.is_empty()
        || r.cells[0].width > i64::MAX as u64 {
        return false;
    }
    if !same_wordless_affine(&w.cells[0].offset, &r.cells[0].offset) {
        return false;
    }
    match a {
        AssertData::AllHold { rank, bounds, guards, conclusion } => {
            let c = conclusion;
            if *rank != 1 || bounds.len() != 1 || !bounds[0].terms.is_empty()
                || !bounds[0].stride_terms.is_empty() || !guards.is_empty() || c.linear.constant
                != 0 || !c.linear.terms.is_empty() || !c.linear.stride_terms.is_empty()
                || c.words.len() != 2 || c.words[0].0 != 1 || c.words[1].0 != -1 {
                return false;
            }
            let (x, y) = (&c.words[0].1, &c.words[1].1);
            if !check_word_at_coordinate_0(x) || !check_word_at_coordinate_0(y) {
                return false;
            }
            let (src, dst) = (r.cells[0].buffer.0, w.cells[0].buffer.0);
            if !((x.buffer.0 == dst && y.buffer.0 == src) || (x.buffer.0 == src && y.buffer.0
                == dst)) {
                return false;
            }
            let n = kind_width(&x.kind);
            let first = first_block_byte(r);
            *steps = steps.saturating_add(1);
            check_offset_within_span(
                &f.params,
                &first,
                &r.bounds[0],
                r.cells[0].width as i64,
                PlaceRef { buf: x.buffer, l: &x.index, bs: bounds, k: n as i64, w: n },
            )
        },
        _ => false,
    }
}

/// `pair_shape`, decided.
pub fn check_pair_shape(a: &AssertData) -> (r: bool)
    ensures
        r ==> pair_shape(*a),
{
    match a {
        AssertData::AllHold { rank, bounds, guards, conclusion } => {
            let c = conclusion;
            *rank == 1 && bounds.len() == 1 && bounds[0].terms.is_empty()
                && bounds[0].stride_terms.is_empty() && guards.is_empty() && c.linear.constant == 0
                && c.linear.terms.is_empty() && c.linear.stride_terms.is_empty() && c.words.len()
                == 2 && c.words[0].0 == 1 && c.words[1].0 == -1 && check_word_at_coordinate_0(
                &c.words[0].1,
            ) && check_word_at_coordinate_0(&c.words[1].1)
        },
        _ => false,
    }
}

/// `host_facts`, decided.
fn check_host_facts(f: &FrameData, k: &ContractData, steps: &mut u64) -> (r: bool)
    ensures
        r ==> host_facts(*f, *k),
{
    if k.events.is_empty() || k.events[0].reads.is_empty()
        || k.events[0].reads[0].bounds.is_empty() {
        return false;
    }
    let fs = &k.events[0].int_post;
    let rd = &k.events[0].reads[0];
    let mut i: usize = 0;
    while i < fs.len()
        invariant
            k.events@.len() >= 1,
            *fs == k.events@[0].int_post,
            *rd == k.events@[0].reads@[0],
            rd.bounds@.len() >= 1,
            i <= fs@.len(),
            forall|x: int|
                0 <= x < i ==> pair_ok(*f, *k, #[trigger] fs@[x]) || counts_fact(fs@[x], *rd),
        decreases fs@.len() - i,
    {
        if !check_word_pair(f, k, &fs[i], steps) && !check_counts_fact(&fs[i], rd) {
            return false;
        }
        i += 1;
    }
    true
}

/// `affine_reads`, decided.
fn affine_may_read(x: &AffineData, b: BufferIx) -> (r: bool)
    ensures
        !r ==> !affine_reads(*x, b),
{
    let mut i: usize = 0;
    while i < x.words.len()
        invariant
            i <= x.words@.len(),
            forall|y: int| 0 <= y < i ==> (#[trigger] x.words@[y]).1.buffer.0 != b.0,
        decreases x.words@.len() - i,
    {
        if x.words[i].1.buffer.0 == b.0 {
            return true;
        }
        i += 1;
    }
    false
}

/// `terms_read`, decided.
fn terms_may_read(gs: &[AffineData], v: &AffineData, b: BufferIx) -> (r: bool)
    ensures
        !r ==> !terms_read(gs@, *v, b),
{
    affine_may_read(v, b) || guards_may_read(gs, b)
}

/// Some guard of `gs` loads a word of buffer `b`.
fn guards_may_read(gs: &[AffineData], b: BufferIx) -> (r: bool)
    ensures
        !r ==> forall|g: int| 0 <= g < gs@.len() ==> !affine_reads(#[trigger] gs@[g], b),
{
    let mut g: usize = 0;
    while g < gs.len()
        invariant
            g <= gs@.len(),
            forall|y: int| 0 <= y < g ==> !affine_reads(#[trigger] gs@[y], b),
        decreases gs@.len() - g,
    {
        if affine_may_read(&gs[g], b) {
            return true;
        }
        g += 1;
    }
    false
}

/// `fact_reads`, decided.
fn fact_may_read(a: &AssertData, b: BufferIx) -> (r: bool)
    ensures
        !r ==> !fact_reads(*a, b),
{
    match a {
        AssertData::AllHold { guards, conclusion, .. } => terms_may_read(guards, conclusion, b),
        AssertData::Distinct { guards, value, .. } => terms_may_read(guards, value, b),
        AssertData::Apart { left, right } => terms_may_read(&left.guards, &left.value, b)
            || terms_may_read(&right.guards, &right.value, b),
        AssertData::Stores { .. } => true,
    }
}

/// `src_pairs`, decided.
pub fn check_source_word_pairs(f: &FrameData, k: &ContractData, steps: &mut u64) -> (r: bool)
    ensures
        r ==> src_pairs(*f, *k),
{
    if k.events.is_empty() || k.events[0].reads.is_empty()
        || k.events[0].reads[0].cells.is_empty() {
        return false;
    }
    let fs = &k.events[0].int_post;
    let src = k.events[0].reads[0].cells[0].buffer;
    let mut i: usize = 0;
    while i < fs.len()
        invariant
            k.events@.len() >= 1,
            *fs == k.events@[0].int_post,
            src == k.events@[0].reads@[0].cells@[0].buffer,
            i <= fs@.len(),
            forall|x: int|
                0 <= x < i && fact_reads(#[trigger] fs@[x], src) ==> pair_ok(*f, *k, fs@[x]),
        decreases fs@.len() - i,
    {
        if fact_may_read(&fs[i], src) && !check_word_pair(f, k, &fs[i], steps) {
            return false;
        }
        i += 1;
    }
    true
}

/// The plan check's part of a host copy that a host kernel reads, in frame `f`: its ports inside
/// the moved block and only word pairs and its count's lower bound after it.
pub fn check_host_frame(f: &FrameData, k: &ContractData, steps: &mut u64) -> (r: bool)
    ensures
        r ==> ports_inside(*f, *k) && host_facts(*f, *k),
{
    check_ports_inside(f, k, steps) && check_host_facts(f, k, steps)
}

/// `host_copy_ok`, decided; `Err(cause)` otherwise.
pub fn check_host_copy(ds: &[DeviceData], f: &FrameData, k: &ContractData, steps: &mut u64) -> (r:
    Result<(), &'static str>)
    ensures
        r is Ok ==> host_copy_ok(ds@, *f, *k),
{
    if !check_ports_inside(f, k, steps) {
        return Err(copy_outside());
    }
    if !check_host_ends(ds, f, k, steps) {
        return Err(copy_host_ends());
    }
    if !check_length_not_negative(f, k) {
        return Err(copy_length());
    }
    if !check_host_facts(f, k, steps) {
        return Err(copy_pair());
    }
    proof {
        reveal(host_copy_ok);
    }
    Ok(())
}

// ---------------------------------------------------------------- The builder (beside the check,
// one form)
/// The index `1 * d0`.
fn d0_index() -> (r: LinearData)
    ensures
        r.den() == word_d0_den(BufferIx(0)).index,
        r.constant == 0 && r.stride_terms@.len() == 0 && r.terms@.len() == 1 && r.terms@[0].0 == 1
            && r.terms@[0].1 == VarData::Dim(0),
{
    let r = LinearData {
        constant: 0,
        terms: vec![(1i64, VarData::Dim(0))],
        stride_terms: Vec::new(),
    };
    proof {
        assert(r.den().terms =~= seq![(1int, Var::Dim(DimId(0)))]);
        assert(r.den().stride_terms =~= Seq::empty());
    }
    r
}

/// The word pair: for each `d0` below `n`, word `d0` of `x` less word `d0` of `y` is at least 0.
fn pair_fact(x: BufferIx, y: BufferIx, n: i64) -> (r: AssertData)
    ensures
        r.den() == pair_den(x, y, n as int),
        pair_shape(r),
        r matches AssertData::AllHold { conclusion, .. } && conclusion.words@[0].1.buffer == x
            && conclusion.words@[1].1.buffer == y,
{
    let words =
        vec![
        (1i64, WordData { buffer: x, index: d0_index(), kind: WordKindData::I32 }),
        (-1i64, WordData { buffer: y, index: d0_index(), kind: WordKindData::I32 }),
    ];
    let bounds = vec![LinearData { constant: n, terms: Vec::new(), stride_terms: Vec::new() }];
    let conclusion = AffineData {
        linear: LinearData { constant: 0, terms: Vec::new(), stride_terms: Vec::new() },
        words,
    };
    let r = AssertData::AllHold { rank: 1, bounds, guards: Vec::new(), conclusion };
    proof {
        reveal(AssertData::den);
        let c = Affine {
            linear: Linear { constant: 0, terms: Seq::empty(), stride_terms: Seq::empty() },
            words: seq![(1int, word_d0_den(x)), (-1int, word_d0_den(y))],
        };
        assert(r->AllHold_conclusion.linear.den().terms =~= Seq::<(int, Var)>::empty());
        assert(r->AllHold_conclusion.linear.den().stride_terms =~= Seq::<
            (DimId, ParamId),
        >::empty());
        assert(r->AllHold_conclusion.den().words =~= c.words);
        assert(r->AllHold_conclusion.den() == c);
        assert(linears_den(r->AllHold_bounds@) =~= seq![
            Linear { constant: n as int, terms: Seq::empty(), stride_terms: Seq::empty() },
        ]);
        assert(affines_den(r->AllHold_guards@) =~= Seq::<Affine>::empty());
    }
    r
}

/// **The word pair a fact states**, if it has `words_equal`'s form: `Some((x, y, n))`, the fact
/// being `pair_den(x, y, n)` (for each `d0` below `n`, word `d0` of `x` less word `d0` of `y` is at
/// least 0). The reader beside the builder: one form, read where a check needs to know which two
/// buffers a copy makes equal.
pub fn pair_of(a: &AssertData) -> (r: Option<(BufferIx, BufferIx, i64)>)
    ensures
        r matches Some((x, y, n)) ==> a.den() == pair_den(x, y, n as int),
{
    match a {
        AssertData::AllHold { rank, bounds, guards, conclusion } => {
            let c = conclusion;
            if *rank != 1 || bounds.len() != 1 || !bounds[0].terms.is_empty()
                || !bounds[0].stride_terms.is_empty() || !guards.is_empty() || c.linear.constant
                != 0 || !c.linear.terms.is_empty() || !c.linear.stride_terms.is_empty()
                || c.words.len() != 2 || c.words[0].0 != 1 || c.words[1].0 != -1 {
                return None;
            }
            let (x, y) = (&c.words[0].1, &c.words[1].1);
            if !check_word_at_coordinate_0(x) || !check_word_at_coordinate_0(y) {
                return None;
            }
            let n = bounds[0].constant;
            proof {
                reveal(AssertData::den);
                reveal(is_word_at_coordinate_0);
                let w = seq![(1int, word_d0_den(x.buffer)), (-1int, word_d0_den(y.buffer))];
                assert(x.index.den().terms =~= seq![(1int, Var::Dim(DimId(0)))]);
                assert(x.index.den().stride_terms =~= Seq::<(DimId, ParamId)>::empty());
                assert(y.index.den().terms =~= seq![(1int, Var::Dim(DimId(0)))]);
                assert(y.index.den().stride_terms =~= Seq::<(DimId, ParamId)>::empty());
                assert(x.den() == word_d0_den(x.buffer));
                assert(y.den() == word_d0_den(y.buffer));
                assert(c.linear.den().terms =~= Seq::<(int, Var)>::empty());
                assert(c.linear.den().stride_terms =~= Seq::<(DimId, ParamId)>::empty());
                assert(c.den().words =~= w);
                assert(bounds@[0].den().terms =~= Seq::<(int, Var)>::empty());
                assert(bounds@[0].den().stride_terms =~= Seq::<(DimId, ParamId)>::empty());
                assert(bounds@[0].den() == const_linear(n as int));
                assert(linears_den(bounds@) =~= seq![const_linear(n as int)]);
                assert(affines_den(guards@) =~= Seq::<Affine>::empty());
            }
            Some((x.buffer, y.buffer, n))
        },
        _ => None,
    }
}

/// **The block copy's word facts**: for each of the first `n` 32-bit words, `dst`'s word less
/// `src`'s is at least 0, then `src`'s less `dst`'s: the two buffers' words are equal there. The
/// one form a copy may state after it (`pair_ok`) for its own two ends, with `n` words inside the
/// block it moves: the fill (`dst` its slot, `src` the inbox) and the upload (`dst` the device
/// buffer, `src` the slot) put them last in their `int_post`, and the host's fill kernel proves
/// them.
pub fn words_equal(dst: BufferIx, src: BufferIx, n: i64) -> (r: Vec<AssertData>)
    ensures
        r@.len() == 2,
        r@[0].den() == pair_den(dst, src, n as int),
        r@[1].den() == pair_den(src, dst, n as int),
        pair_shape(r@[0]) && pair_shape(r@[1]),
{
    vec![pair_fact(dst, src, n), pair_fact(src, dst, n)]
}

} // verus!
