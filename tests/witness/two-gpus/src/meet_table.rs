//! **Which events of the two-GPU deployment meet** (`events_meet`): a table of the device each
//! event runs on and its copy's peer (`tab_on`, `tab_may`), the table's agreement with the
//! contracts' launches (`lemma_tab_launches`), and the table lemma that two events sharing a buffer
//! one of them writes meet at that buffer's device (`lemma_tab_meet`). The conflict check
//! (`startup_conflicts`) reads it: a sync edge orders only events that meet, and every pair that
//! shares a written buffer meets.
use crate::deploy::*;
use crate::head_units::*;
use crate::ingress_copy::*;
use crate::launches::*;
use crate::local::*;
use crate::ranks::*;
use crate::record_names::*;
use crate::sampler::*;
use crate::startup_bind::*;
use crate::startup_conflicts::*;
use crate::startup_frames::*;
use crate::units::*;
use crate::uploads::*;
use crate::copy::*;
use crate::block::*;
use crate::flow::*;
use crate::load_table::*;
use crate::places::*;
use crate::tile::*;
use coral_spec::execution::plan_verifier::*;
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
use coral_spec::model::graph::*;
use coral_spec::execution::memory::*;
use coral_spec::execution::memory::View; // explicit: vstd's prelude also exports a `View` trait
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::meet_proof::{lemma_events_meet_sym, lemma_tile_meets};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::event_writes_buffer;
use vstd::prelude::*;

verus! {

/// Unit `u` of plan `q` is a collective over both GPUs (the all-reduce, the gather).
pub open spec fn tab_coll(q: nat, u: int) -> bool {
    q == 1 && (u == 16 || u == 21)
}

/// The device event `(u, j)` of plan `q` runs on, when it has one launch: the host's cuts and
/// copies on the host (2), every rank's kernel and copy on its GPU, the read-back on GPU 0, the
/// read on the reading thread (3).
pub open spec fn tab_dev(q: nat, u: int, j: int) -> nat {
    if q == 0 {
        if host_place(u) {
            2
        } else {
            (u % 2) as nat
        }
    } else if u < 12 && host_place(u) {
        2
    } else if u < 16 {
        (u % 2) as nat
    } else if u < 21 {
        ((u - 17) % 2) as nat
    } else if u < 24 {
        ((u - 22) % 2) as nat
    } else if u == 24 {
        j as nat
    } else if u == 25 {
        0
    } else {
        3
    }
}

/// The peer of the copy unit `u` of plan `q` names, if any: the host for the uploads, the reading
/// thread for the read-back.
pub open spec fn tab_peer(q: nat, u: int) -> Option<nat> {
    if (q == 0 || q == 1 && u < 12) && !host_place(u) {
        Some(2)
    } else if q == 1 && u == 25 {
        Some(3)
    } else {
        None
    }
}

/// Event `(u, j)` runs on device `x`.
pub open spec fn tab_on(q: nat, u: int, j: int, x: nat) -> bool {
    if tab_coll(q, u) {
        x < 2
    } else {
        x == tab_dev(q, u, j)
    }
}

/// Event `(u, j)` may touch device `x`: it runs there, or its copy names it as the peer.
pub open spec fn tab_may(q: nat, u: int, j: int, x: nat) -> bool {
    tab_on(q, u, j, x) || tab_peer(q, u) == Some(x)
}

/// The two events meet at device `x` by the table.
pub open spec fn tab_meet_at(q: nat, u: int, j: int, v: int, k: int, x: nat) -> bool {
    (tab_on(q, u, j, x) && tab_may(q, v, k, x)) || (tab_on(q, v, k, x) && tab_may(q, u, j, x))
}

/// **Two events sharing a buffer one of them writes meet at the buffer's device**, by the tables: a
/// GPU's buffers are touched only by events running there, a host buffer is written by an event
/// running on that host, and the host's token table, written by the read-back from GPU 0, is read
/// by the read that runs where it lies.
proof fn lemma_tab_meet(q: nat, u: int, j: int, v: int, k: int, b: nat)
    requires
        u != v,
        q < 2,
        q == 0 ==> 0 <= u < 8 && 0 <= v < 8,
        q == 1 ==> 0 <= u < 27 && 0 <= v < 27,
        0 <= j < event_count(q, u),
        0 <= k < event_count(q, v),
        writes_buf(q, u, j, b),
        touch_buf(q, v, k, b),
    ensures
        tab_meet_at(q, u, j, v, k, crate::deploy::buffer_device(b).0),
{
    if q == 0 {
        lemma_tab_meet_load(u, v, b);
    } else if u < 12 {
        lemma_tab_meet_copies(u, j, v, k, b);
    } else {
        lemma_tab_meet_body(u, j, v, k, b);
    }
}

proof fn lemma_tab_meet_load(u: int, v: int, b: nat)
    requires
        0 <= u < 8 && 0 <= v < 8,
        writes_buf(0, u, 0, b),
        touch_buf(0, v, 0, b),
    ensures
        tab_meet_at(0, u, 0, v, 0, crate::deploy::buffer_device(b).0),
{
}

proof fn lemma_tab_meet_copies(u: int, j: int, v: int, k: int, b: nat)
    requires
        0 <= u < 12,
        0 <= v < 27,
        0 <= j < event_count(1, u),
        0 <= k < event_count(1, v),
        writes_buf(1, u, j, b),
        touch_buf(1, v, k, b),
    ensures
        tab_meet_at(1, u, j, v, k, crate::deploy::buffer_device(b).0),
{
}

proof fn lemma_tab_meet_body(u: int, j: int, v: int, k: int, b: nat)
    requires
        u != v,
        12 <= u < 27,
        0 <= v < 27,
        0 <= j < event_count(1, u),
        0 <= k < event_count(1, v),
        writes_buf(1, u, j, b),
        touch_buf(1, v, k, b),
    ensures
        tab_meet_at(1, u, j, v, k, crate::deploy::buffer_device(b).0),
{
    if u < 16 {
        lemma_tab_meet_body_lo(u, j, v, k, b);
    } else if u < 21 {
        lemma_tab_meet_body_mid(u, j, v, k, b);
    } else {
        lemma_tab_meet_body_hi(u, j, v, k, b);
    }
}

proof fn lemma_tab_meet_body_lo(u: int, j: int, v: int, k: int, b: nat)
    requires
        12 <= u < 16,
        0 <= v < 27,
        0 <= j < event_count(1, u),
        0 <= k < event_count(1, v),
        writes_buf(1, u, j, b),
        touch_buf(1, v, k, b),
    ensures
        tab_meet_at(1, u, j, v, k, crate::deploy::buffer_device(b).0),
{
    assert(j == 0);
    if u == 12 {
        assert(b == 22 || b == 64 || b == 66);
    } else if u == 13 {
        assert(b == 23 || b == 65 || b == 67);
    } else if u == 14 {
        assert(b == 10);
    } else {
        assert(b == 11);
    }
}

proof fn lemma_tab_meet_body_mid(u: int, j: int, v: int, k: int, b: nat)
    requires
        16 <= u < 21,
        0 <= v < 27,
        0 <= j < event_count(1, u),
        0 <= k < event_count(1, v),
        writes_buf(1, u, j, b),
        touch_buf(1, v, k, b),
    ensures
        tab_meet_at(1, u, j, v, k, crate::deploy::buffer_device(b).0),
{
    assert(j == 0);
    if u == 16 {
        assert(b == 10 || b == 11);
    } else if u == 17 {
        assert(b == 50);
    } else if u == 18 {
        assert(b == 51);
    } else if u == 19 {
        assert(b == 34);
    } else {
        assert(b == 35);
    }
}

proof fn lemma_tab_meet_body_hi(u: int, j: int, v: int, k: int, b: nat)
    requires
        u != v,
        21 <= u < 27,
        0 <= v < 27,
        0 <= j < event_count(1, u),
        0 <= k < event_count(1, v),
        writes_buf(1, u, j, b),
        touch_buf(1, v, k, b),
    ensures
        tab_meet_at(1, u, j, v, k, crate::deploy::buffer_device(b).0),
{
    let x = crate::deploy::buffer_device(b).0;
    if u == 21 {
        if b == 36 {
            assert(v == 21 || v == 22);
            assert(x == 0);
        } else {
            assert(b == 37);
            assert(v == 21 || v == 23);
            assert(x == 1);
        }
    } else if u == 22 {
        assert(b == 40 && x == 0);
        assert(v == 22 || (v == 24 && k == 0));
    } else if u == 23 {
        assert(b == 41 && x == 1);
        assert(v == 23 || (v == 24 && k == 1));
    } else if u == 24 {
        if j == 0 {
            assert(b == 42 && x == 0);
            assert((v == 24 && k == 0) || v == 25);
        } else {
            assert(b == 43 && x == 1);
            assert(v == 24 && k == 1);
        }
    } else {
        assert(u == 25 && b == 86 && x == 3);
        assert(v == 26);
        assert(tab_on(1, v, k, 3) && tab_may(1, 25, j, 3));
    }
}

/// The launches of event `(u, j)` as the table gives them: one launch on `tab_dev` with peer
/// `tab_peer`, or a collective's two launches on GPUs 0 and 1.
pub open spec fn launches_by_table(q: nat, u: int, j: int, e: AtomicEvent) -> bool {
    if tab_coll(q, u) {
        e.launches.len() == 2 && e.launches[0].device == DeviceId(0) && e.launches[1].device
            == DeviceId(1)
    } else {
        &&& e.launches.len() == 1
        &&& e.launches[0].device == DeviceId(tab_dev(q, u, j))
        &&& e.launches[0].peer == match tab_peer(q, u) {
            Some(p) => Some(DeviceId(p)),
            None => None,
        }
    }
}

/// The load plan's events run where the table says.
proof fn lemma_tab_load(codec: CodecId, u: int)
    requires
        0 <= u < 8,
    ensures
        launches_by_table(
            0,
            u,
            0,
            split_contracts(codec)[load_plan(codec).units[u].contract].events[0],
        ),
{
    crate::load_table::lemma_load_unit(codec, u);
    crate::load_table::lemma_load_lane(u);
    let s = crate::load_table::up_shard(lane(u));
    if host_place(u) {
        lemma_local_event(shard_local(s, codec));
    } else {
        reveal(copy_contract);
    }
}

/// The client-input copies (serving units 0 to 11) run where the table says.
proof fn lemma_tab_ingress(codec: CodecId, u: int)
    requires
        0 <= u < 12,
    ensures
        launches_by_table(
            1,
            u,
            0,
            split_contracts(codec)[serve_plan(codec).units[u].contract].events[0],
        ),
{
    lemma_serve_plan_ingress(codec);
    let c = sample_codecs(codec);
    let (v, r) = ((u / 4) as nat, (u % 2) as nat);
    lemma_split_ingress_contracts(codec, v, r);
    let f = feed(client_of(v), 0, c);
    if host_place(u) {
        assert(serve_plan(codec).units[(4 * v + r) as int].contract == c_inbox(v, r));
        reveal(copy_contract);
    } else {
        assert(serve_plan(codec).units[(4 * v + 2 + r) as int].contract == c_stage(v, r));
        lemma_fact_copy(stage_copy(f, r), feed_facts(client_of(v), b_rank(client_of(v), r)));
    }
}

/// The serving body and head (units 12 to 26) run where the table says.
proof fn lemma_tab_body(codec: CodecId, u: int, j: int)
    requires
        12 <= u < 27,
        0 <= j < event_count(1, u),
    ensures
        launches_by_table(
            1,
            u,
            j,
            split_contracts(codec)[serve_plan(codec).units[u].contract].events[j],
        ),
{
    if u < 16 {
        lemma_tab_body_ranks(codec, u);
    } else if u == 16 || u == 21 {
        lemma_tab_body_joint(codec, u);
    } else if u < 21 {
        lemma_tab_body_head(codec, u);
    } else {
        lemma_tab_body_tail(codec, u, j);
    }
}

/// The norms and the parts (units 12 to 15).
proof fn lemma_tab_body_ranks(codec: CodecId, u: int)
    requires
        12 <= u < 16,
    ensures
        launches_by_table(
            1,
            u,
            0,
            split_contracts(codec)[serve_plan(codec).units[u].contract].events[0],
        ),
{
    lemma_serve_units(codec);
    lemma_split_contract_at(codec, serve_plan(codec).units[u].contract);
    if u < 14 {
        lemma_local_event(norm_local((u - 12) as nat, codec));
    } else {
        reveal(part_local);
        lemma_local_event(part_local((u - 14) as nat, codec));
    }
}

/// The all-reduce and the gather (units 16 and 21).
proof fn lemma_tab_body_joint(codec: CodecId, u: int)
    requires
        u == 16 || u == 21,
    ensures
        launches_by_table(
            1,
            u,
            0,
            split_contracts(codec)[serve_plan(codec).units[u].contract].events[0],
        ),
{
    lemma_serve_units(codec);
    lemma_split_contract_at(codec, serve_plan(codec).units[u].contract);
    if u == 16 {
        lemma_reduce_contract(codec);
    } else {
        lemma_gather_contract(codec);
    }
}

/// The final norms and the shares (units 17 to 20).
proof fn lemma_tab_body_head(codec: CodecId, u: int)
    requires
        17 <= u < 21,
    ensures
        launches_by_table(
            1,
            u,
            0,
            split_contracts(codec)[serve_plan(codec).units[u].contract].events[0],
        ),
{
    lemma_serve_units(codec);
    lemma_split_contract_at(codec, serve_plan(codec).units[u].contract);
    if u < 19 {
        lemma_fnorm_local((u - 17) as nat, codec);
        lemma_local_event(fnorm_local((u - 17) as nat, codec));
    } else {
        lemma_share_local((u - 19) as nat, codec);
        lemma_local_event(share_local((u - 19) as nat, codec));
    }
}

/// The permutes, the sampler, the read-back and the read (units 22 to 26).
proof fn lemma_tab_body_tail(codec: CodecId, u: int, j: int)
    requires
        22 <= u < 27,
        0 <= j < event_count(1, u),
    ensures
        launches_by_table(
            1,
            u,
            j,
            split_contracts(codec)[serve_plan(codec).units[u].contract].events[j],
        ),
{
    if u < 24 {
        lemma_tab_permute(codec, u);
    } else if u == 24 {
        lemma_tab_sampler(codec, j);
    } else {
        lemma_tab_token(codec, u);
    }
}

/// The permutes.
proof fn lemma_tab_permute(codec: CodecId, u: int)
    requires
        22 <= u < 24,
    ensures
        launches_by_table(
            1,
            u,
            0,
            split_contracts(codec)[serve_plan(codec).units[u].contract].events[0],
        ),
{
    lemma_serve_units(codec);
    lemma_split_contract_at(codec, serve_plan(codec).units[u].contract);
    lemma_permute_contract((u - 22) as nat, codec);
}

/// The sampler.
proof fn lemma_tab_sampler(codec: CodecId, j: int)
    requires
        0 <= j < event_count(1, 24),
    ensures
        launches_by_table(
            1,
            24,
            j,
            split_contracts(codec)[serve_plan(codec).units[24].contract].events[j],
        ),
{
    lemma_serve_units(codec);
    lemma_split_contract_at(codec, serve_plan(codec).units[24].contract);
    lemma_sampler_contract(sample_codecs(codec));
}

/// The read-back and the read.
proof fn lemma_tab_token(codec: CodecId, u: int)
    requires
        25 <= u < 27,
    ensures
        launches_by_table(
            1,
            u,
            0,
            split_contracts(codec)[serve_plan(codec).units[u].contract].events[0],
        ),
{
    lemma_serve_units(codec);
    lemma_split_contract_at(codec, serve_plan(codec).units[u].contract);
    if u == 25 {
        reveal(copy_contract);
    }
}

/// **Every event of both plans runs where the table says.**
pub proof fn lemma_tab_launches(sr: SplitRun, q: nat, u: int, j: int)
    requires
        q < 2,
        0 <= u < d_split(sr.reference_graph, sr.p, sr.z, sr.codec).plans[q as int].units.len(),
        0 <= j < event_count(q, u),
    ensures
        launches_by_table(
            q,
            u,
            j,
            event_of(d_split(sr.reference_graph, sr.p, sr.z, sr.codec), q, u, j),
        ),
{
    let (g1, p, z, codec) = (sr.reference_graph, sr.p, sr.z, sr.codec);
    let d = d_split(g1, p, z, codec);
    if q == 0 {
        lemma_load_plan_units(codec);
        assert(d.plans[0].units == load_plan(codec).units);
        lemma_tab_load(codec, u);
        assert(j == 0);
    } else {
        lemma_serve_plan_ingress(codec);
        assert(d.plans[1].units == serve_plan(codec).units);
        if u < 12 {
            lemma_tab_ingress(codec, u);
            assert(j == 0);
        } else {
            lemma_tab_body(codec, u, j);
        }
    }
}

/// Launches as the table gives them share the device that the table says.
pub proof fn lemma_table_launches_share(
    q: nat,
    uj: (int, int),
    vk: (int, int),
    x: nat,
    a: AtomicEvent,
    c: AtomicEvent,
)
    requires
        launches_by_table(q, uj.0, uj.1, a),
        launches_by_table(q, vk.0, vk.1, c),
        tab_meet_at(q, uj.0, uj.1, vk.0, vk.1, x),
    ensures
        share_card(a, c),
{
    let (u, j, v, k) = (uj.0, uj.1, vk.0, vk.1);
    reveal(share_card);
    let dx = DeviceId(x);
    assert(tab_on(q, u, j, x) ==> launched_on(a, dx)) by {
        if tab_on(q, u, j, x) {
            if tab_coll(q, u) {
                if x == 0 {
                    assert(a.launches[0].device == dx);
                } else {
                    assert(a.launches[1].device == dx);
                }
            } else {
                assert(a.launches[0].device == dx);
            }
        }
    }
    assert(tab_on(q, v, k, x) ==> launched_on(c, dx)) by {
        if tab_on(q, v, k, x) {
            if tab_coll(q, v) {
                if x == 0 {
                    assert(c.launches[0].device == dx);
                } else {
                    assert(c.launches[1].device == dx);
                }
            } else {
                assert(c.launches[0].device == dx);
            }
        }
    }
    assert(tab_may(q, u, j, x) ==> may_touch(a, dx));
    assert(tab_may(q, v, k, x) ==> may_touch(c, dx));
    assert((launched_on(a, dx) && may_touch(c, dx)) || (launched_on(c, dx) && may_touch(a, dx)));
}

// ---------------------------------------------------------------- The tables of buffers against
// the contracts
/// View `v`'s first cell, read, lies in buffer `b`.
spec fn reads_first(v: View, b: nat) -> bool {
    v.cells.len() > 0 && v.cells[0].buffer == BufferId(b)
}

/// View `v`'s first cell, written, lies in buffer `b`.
spec fn writes_first(v: View, b: nat) -> bool {
    v.write_units.len() > 0 && v.write_units[0].buffer == BufferId(b)
}

/// The first cell of each form of view lies in the buffer that the view is of.
proof fn lemma_first_cells()
    ensures
        forall|t: Tile, c: CodecId|
            (#[trigger] tile_view(t, c)).cells.len() == 1 && tile_view(t, c).cells[0].buffer
                == t.buffer && tile_view(t, c).write_units.len() == 1 && tile_view(
                t,
                c,
            ).write_units[0].buffer == t.buffer,
        forall|b: BufferId, w: nat, n: nat, c: CodecId|
            (#[trigger] table_view(b, w, n, c)).cells.len() == 1 && table_view(
                b,
                w,
                n,
                c,
            ).cells[0].buffer == b && table_view(b, w, n, c).write_units.len() == 1 && table_view(
                b,
                w,
                n,
                c,
            ).write_units[0].buffer == b,
        forall|r: nat, c: CodecId|
            (#[trigger] row_view(r, c)).cells.len() == 1 && row_view(r, c).cells[0].buffer
                == BufferId(10 + r) && row_view(r, c).write_units.len() == 1 && row_view(
                r,
                c,
            ).write_units[0].buffer == BufferId(10 + r),
        forall|r: nat, c: CodecId|
            (#[trigger] rm_view(r, c)).cells.len() == 1 && rm_view(r, c).cells[0].buffer
                == BufferId(36 + r) && rm_view(r, c).write_units.len() == 1 && rm_view(
                r,
                c,
            ).write_units[0].buffer == BufferId(36 + r),
        forall|b: Block|
            (#[trigger] block_read(b)).cells.len() == 1 && block_read(b).cells[0].buffer
                == b.buffer,
        forall|b: Block|
            (#[trigger] block_write(b)).write_units.len() == 1 && block_write(
                b,
            ).write_units[0].buffer == b.buffer,
{
    reveal(tile_view);
    reveal(table_view);
    reveal(row_view);
    reveal(rm_view);
    reveal(block_read);
    reveal(block_write);
}

/// Event `j` of unit `f` of a table writes buffer `b`: an output or a side view of it, as the
/// unit's events share them.
spec fn flow_writes(f: FlowUnit, j: int, b: nat) -> bool {
    match f.split {
        EventSplit::PerRank(_, _) => f.outs[j].buf == b && writes_first(f.outs[j].view, b),
        EventSplit::Moved(_) => exists|x: int|
            0 <= x < f.side_writes.len() && (#[trigger] f.side_writes[x]).buf == b && writes_first(
                f.side_writes[x].view,
                b,
            ),
        EventSplit::Whole => (exists|o: int|
            0 <= o < f.outs.len() && (#[trigger] f.outs[o]).buf == b && writes_first(
                f.outs[o].view,
                b,
            )) || exists|x: int|
            0 <= x < f.side_writes.len() && (#[trigger] f.side_writes[x]).buf == b && writes_first(
                f.side_writes[x].view,
                b,
            ),
    }
}

/// Event `j` of unit `f` of a table reads buffer `b`.
spec fn flow_reads(f: FlowUnit, j: int, b: nat) -> bool {
    match f.split {
        EventSplit::PerRank(h, _) => exists|p: int|
            j * h <= p < j * h + h && (#[trigger] f.ports[p]).buf == b && reads_first(
                f.ports[p].view,
                b,
            ),
        EventSplit::Moved(_) => exists|x: int|
            0 <= x < f.side_reads.len() && (#[trigger] f.side_reads[x]).buf == b && reads_first(
                f.side_reads[x].view,
                b,
            ),
        EventSplit::Whole => (exists|p: int|
            0 <= p < f.ports.len() && (#[trigger] f.ports[p]).buf == b && reads_first(
                f.ports[p].view,
                b,
            )) || exists|x: int|
            0 <= x < f.side_reads.len() && (#[trigger] f.side_reads[x]).buf == b && reads_first(
                f.side_reads[x].view,
                b,
            ),
    }
}

/// An event writes the buffer of the first cell of each view that it writes, and accesses that of
/// each view.
proof fn lemma_first_named(e: AtomicEvent, k: int, b: nat)
    ensures
        0 <= k < e.writes.len() && writes_first(e.writes[k], b) ==> event_writes_buffer(
            e,
            BufferId(b),
        ) && event_accesses(e, BufferId(b)),
        0 <= k < e.reads.len() && reads_first(e.reads[k], b) ==> event_accesses(e, BufferId(b)),
{
    reveal(event_accesses);
    reveal(event_writes_buffer);
    if 0 <= k < e.writes.len() && writes_first(e.writes[k], b) {
        assert(cells_in(e.writes[k].write_units, BufferId(b)));
    }
    if 0 <= k < e.reads.len() && reads_first(e.reads[k], b) {
        assert(cells_in(e.reads[k].cells, BufferId(b)));
    }
}

/// What a table says that an event writes or reads, the contract's event writes or accesses.
proof fn lemma_flow_named(d: Deployment, q: nat, fl: Flow, u: int, j: int, b: nat)
    requires
        flow_is(d, q, fl),
        0 <= u < fl.units.len(),
        fl.units[u].split is PerRank ==> 0 <= j < 2,
        !(fl.units[u].split is PerRank) ==> j == 0,
    ensures
        flow_writes(fl.units[u], j, b) ==> event_writes_buffer(event_of(d, q, u, j), BufferId(b))
            && event_accesses(event_of(d, q, u, j), BufferId(b)),
        flow_reads(fl.units[u], j, b) ==> event_accesses(event_of(d, q, u, j), BufferId(b)),
{
    let (f, e) = (fl.units[u], event_of(d, q, u, j));
    assert(unit_is(contract_of(d, q, u), plan_unit(d, q, u).binding, f)) by {
        reveal(flow_is);
    }
    reveal(unit_as);
    reveal(unit_ranks);
    reveal(unit_moved);
    assert forall|k: int|
        #![trigger e.writes[k]]
        0 <= k < e.writes.len() && writes_first(e.writes[k], b) implies event_writes_buffer(
        e,
        BufferId(b),
    ) && event_accesses(e, BufferId(b)) by {
        lemma_first_named(e, k, b);
    }
    assert forall|k: int|
        #![trigger e.reads[k]]
        0 <= k < e.reads.len() && reads_first(e.reads[k], b) implies event_accesses(
        e,
        BufferId(b),
    ) by {
        lemma_first_named(e, k, b);
    }
    if flow_writes(f, j, b) {
        match f.split {
            EventSplit::PerRank(_, _) => {
                assert(e.writes[0] == f.outs[j].view);
            },
            EventSplit::Moved(_) => {
                let x = choose|x: int|
                    0 <= x < f.side_writes.len() && (#[trigger] f.side_writes[x]).buf == b
                        && writes_first(f.side_writes[x].view, b);
                assert(e.writes[x] == f.side_writes[x].view);
            },
            EventSplit::Whole => {
                if exists|o: int|
                    0 <= o < f.outs.len() && (#[trigger] f.outs[o]).buf == b && writes_first(
                        f.outs[o].view,
                        b,
                    ) {
                    let o = choose|o: int|
                        0 <= o < f.outs.len() && (#[trigger] f.outs[o]).buf == b && writes_first(
                            f.outs[o].view,
                            b,
                        );
                    assert(e.writes[o] == f.outs[o].view);
                } else {
                    let x = choose|x: int|
                        0 <= x < f.side_writes.len() && (#[trigger] f.side_writes[x]).buf == b
                            && writes_first(f.side_writes[x].view, b);
                    assert(e.writes[f.outs.len() + x] == f.side_writes[x].view);
                }
            },
        }
    }
    if flow_reads(f, j, b) {
        match f.split {
            EventSplit::PerRank(h, _) => {
                let p = choose|p: int|
                    j * h <= p < j * h + h && (#[trigger] f.ports[p]).buf == b && reads_first(
                        f.ports[p].view,
                        b,
                    );
                let i = p - j * h;
                assert(j * h + i == p);
                assert(contract_of(d, q, u).events[j].reads[i] == f.ports[j * h + i].view);
            },
            EventSplit::Moved(_) => {
                let x = choose|x: int|
                    0 <= x < f.side_reads.len() && (#[trigger] f.side_reads[x]).buf == b
                        && reads_first(f.side_reads[x].view, b);
                assert(e.reads[x] == f.side_reads[x].view);
            },
            EventSplit::Whole => {
                if exists|p: int|
                    0 <= p < f.ports.len() && (#[trigger] f.ports[p]).buf == b && reads_first(
                        f.ports[p].view,
                        b,
                    ) {
                    let p = choose|p: int|
                        0 <= p < f.ports.len() && (#[trigger] f.ports[p]).buf == b && reads_first(
                            f.ports[p].view,
                            b,
                        );
                    assert(e.reads[p] == f.ports[p].view);
                } else {
                    let x = choose|x: int|
                        0 <= x < f.side_reads.len() && (#[trigger] f.side_reads[x]).buf == b
                            && reads_first(f.side_reads[x].view, b);
                    assert(e.reads[f.ports.len() + x] == f.side_reads[x].view);
                }
            },
        }
    }
}

/// The table of buffers says of a unit of the load plan what the plan's own table does.
proof fn lemma_load_named(codec: CodecId, u: int, b: nat)
    requires
        0 <= u < 8,
    ensures
        writes_buf(0, u, 0, b) ==> flow_writes(load_flow(codec).units[u], 0, b),
        reads_buf(0, u, 0, b) ==> flow_reads(load_flow(codec).units[u], 0, b),
{
    lemma_load_flow_unit(codec, u);
    lemma_first_cells();
    let f = load_flow(codec).units[u];
    let n = lane(u);
    assert(0 <= n < 4) by {
        assert(u == 0 || u == 1 || u == 2 || u == 3 || u == 4 || u == 5 || u == 6 || u == 7);
    }
    if host_place(u) {
        lemma_shard_buffers(n);
        assert(f.outs[0] == pl_cut(n, codec) && f.ports[0] == pl_from(n, codec));
        assert(writes_first(f.outs[0].view, f.outs[0].buf));
        assert(reads_first(f.ports[0].view, f.ports[0].buf));
        assert(writes_buf(0, u, 0, b) ==> f.outs[0].buf == b);
        assert(reads_buf(0, u, 0, b) ==> f.ports[0].buf == b);
    } else {
        assert(writes_first(f.side_writes[0].view, f.side_writes[0].buf));
        assert(reads_first(f.side_reads[0].view, f.side_reads[0].buf));
        assert(writes_buf(0, u, 0, b) ==> f.side_writes[0].buf == b);
        assert(reads_buf(0, u, 0, b) ==> f.side_reads[0].buf == b);
    }
}

/// The same of a copy of the serving plan, units 0 to 11.
proof fn lemma_copies_named(codec: CodecId, u: int, b: nat)
    requires
        0 <= u < 12,
    ensures
        writes_buf(1, u, 0, b) ==> flow_writes(serve_flow(codec).units[u], 0, b),
        reads_buf(1, u, 0, b) ==> flow_reads(serve_flow(codec).units[u], 0, b),
{
    lemma_serve_flow_unit(codec, u);
    lemma_first_cells();
    let f = serve_flow(codec).units[u];
    assert(writes_first(f.side_writes[0].view, f.side_writes[0].buf));
    assert(reads_first(f.side_reads[0].view, f.side_reads[0].buf));
}

/// The same of its other units.
proof fn lemma_body_named(codec: CodecId, u: int, j: int, b: nat)
    requires
        12 <= u < 27,
        0 <= j < event_count(1, u),
    ensures
        writes_buf(1, u, j, b) ==> flow_writes(serve_flow(codec).units[u], j, b),
        reads_buf(1, u, j, b) ==> flow_reads(serve_flow(codec).units[u], j, b),
{
    lemma_serve_flow_unit(codec, u);
    lemma_first_cells();
    let f = serve_flow(codec).units[u];
    if u == 24 {
        assert(f.split == EventSplit::PerRank(3, sampler_pres()));
        assert(writes_first(f.outs[j].view, f.outs[j].buf));
        let at = 3 * j;
        assert(j * 3 == at);
        assert(f.ports[at].buf == 40 + j && reads_first(f.ports[at].view, (40 + j) as nat));
        assert(f.ports[at + 1].buf == 44 + j && reads_first(f.ports[at + 1].view, (44 + j) as nat));
        assert(f.ports[at + 2].buf == 46 + j && reads_first(f.ports[at + 2].view, (46 + j) as nat));
        assert(reads_buf(1, u, j, b) ==> flow_reads(f, j, b));
    } else if u == 25 {
        assert(writes_first(f.side_writes[0].view, f.side_writes[0].buf));
        assert(reads_first(f.side_reads[0].view, f.side_reads[0].buf));
        assert(f.side_writes[0].buf == 86 && f.side_reads[0].buf == 42);
    } else if u == 26 {
        assert(reads_first(f.side_reads[0].view, f.side_reads[0].buf));
        assert(f.side_reads[0].buf == 86);
    } else {
        assert(writes_first(f.outs[0].view, f.outs[0].buf));
        assert(reads_first(f.ports[0].view, f.ports[0].buf));
        if f.outs.len() > 1 {
            assert(writes_first(f.outs[1].view, f.outs[1].buf));
        }
        if f.ports.len() > 1 {
            assert(reads_first(f.ports[1].view, f.ports[1].buf));
        }
        if u < 14 {
            assert(writes_first(f.side_writes[0].view, f.side_writes[0].buf));
            assert(writes_first(f.side_writes[1].view, f.side_writes[1].buf));
            assert(reads_first(f.side_reads[0].view, f.side_reads[0].buf));
            assert(reads_first(f.side_reads[1].view, f.side_reads[1].buf));
            assert(f.side_writes[0].buf == 52 + u && f.side_writes[1].buf == 54 + u);
            assert(f.side_reads[0].buf == 48 + u && f.side_reads[1].buf == 50 + u);
        }
    }
}

/// **The tables of buffers name what the contracts do**: an event writes each buffer that
/// `writes_buf` names, accesses each that `touch_buf` names, and each is one tile of the plan's
/// frame.
proof fn lemma_table_buffers(sr: SplitRun, q: nat, u: int, j: int, b: nat)
    requires
        q < 2,
        0 <= u < d_split(sr.reference_graph, sr.p, sr.z, sr.codec).plans[q as int].units.len(),
        0 <= j < event_count(q, u),
        touch_buf(q, u, j, b),
    ensures
        ({
            let d = d_split(sr.reference_graph, sr.p, sr.z, sr.codec);
            &&& writes_buf(q, u, j, b) ==> event_writes_buffer(event_of(d, q, u, j), BufferId(b))
            &&& event_accesses(event_of(d, q, u, j), BufferId(b))
            &&& tiles_meet(d.plans[q as int].frame, BufferId(b), BufferId(b))
        }),
{
    let (g1, p, z, codec) = (sr.reference_graph, sr.p, sr.z, sr.codec);
    let d = d_split(g1, p, z, codec);
    let fl = plan_flow(q, codec);
    crate::startup_reach::lemma_plan_is(g1, p, z, codec, q);
    lemma_is_plan(d, q, fl);
    if q == 0 {
        lemma_load_flow_unit(codec, 0);
        lemma_load_named(codec, u, b);
        lemma_load_flow_unit(codec, u);
    } else {
        lemma_serve_flow_unit(codec, 0);
        if u < 12 {
            lemma_copies_named(codec, u, b);
        } else {
            lemma_body_named(codec, u, j, b);
        }
        lemma_serve_flow_unit(codec, u);
    }
    lemma_flow_named(d, q, fl, u, j, b);
    lemma_split_plans(g1, p, z, codec);
    lemma_table_frame(z, codec, q, u, j, b);
    reveal(tiles_meet);
}

/// Rank `r`'s copy of the positions meets the host's copy into its staging (on the host), and the
/// sampler's launch on rank `r` (on GPU `r`): where their integer facts come from.
pub proof fn lemma_pos_meets(sr: SplitRun, r: int)
    requires
        0 <= r < 2,
    ensures
        events_meet(
            d_split(sr.reference_graph, sr.p, sr.z, sr.codec).plans[1].frame,
            event_of(d_split(sr.reference_graph, sr.p, sr.z, sr.codec), 1, 8 + r, 0),
            event_of(d_split(sr.reference_graph, sr.p, sr.z, sr.codec), 1, 10 + r, 0),
        ),
        events_meet(
            d_split(sr.reference_graph, sr.p, sr.z, sr.codec).plans[1].frame,
            event_of(d_split(sr.reference_graph, sr.p, sr.z, sr.codec), 1, 10 + r, 0),
            event_of(d_split(sr.reference_graph, sr.p, sr.z, sr.codec), 1, 24, r),
        ),
{
    let d = d_split(sr.reference_graph, sr.p, sr.z, sr.codec);
    lemma_serve_plan_ingress(sr.codec);
    lemma_tab_launches(sr, 1, 8 + r, 0);
    lemma_tab_launches(sr, 1, 10 + r, 0);
    lemma_tab_launches(sr, 1, 24, r);
    assert(tab_meet_at(1, 8 + r, 0, 10 + r, 0, 2));
    lemma_table_launches_share(
        1,
        (8 + r, 0),
        (10 + r, 0),
        2,
        event_of(d, 1, 8 + r, 0),
        event_of(d, 1, 10 + r, 0),
    );
    let (f, slot, own) = (d.plans[1].frame, (78 + r) as nat, (46 + r) as nat);
    lemma_table_buffers(sr, 1, 8 + r, 0, slot);
    lemma_table_buffers(sr, 1, 10 + r, 0, slot);
    lemma_tile_meets(
        f,
        event_of(d, 1, 8 + r, 0),
        event_of(d, 1, 10 + r, 0),
        BufferId(slot),
        BufferId(slot),
    );
    assert(tab_meet_at(1, 10 + r, 0, 24, r, r as nat));
    lemma_table_launches_share(
        1,
        (10 + r, 0),
        (24, r),
        r as nat,
        event_of(d, 1, 10 + r, 0),
        event_of(d, 1, 24, r),
    );
    lemma_table_buffers(sr, 1, 10 + r, 0, own);
    lemma_table_buffers(sr, 1, 24, r, own);
    lemma_tile_meets(
        f,
        event_of(d, 1, 10 + r, 0),
        event_of(d, 1, 24, r),
        BufferId(own),
        BufferId(own),
    );
}

/// **Two events of different units of a plan that share a buffer one of them writes meet, both
/// ways.**
pub proof fn lemma_shared_buf_meets(sr: SplitRun, q: nat, u: int, j: int, v: int, k: int, b: nat)
    requires
        u != v,
        q < 2,
        0 <= u < d_split(sr.reference_graph, sr.p, sr.z, sr.codec).plans[q as int].units.len(),
        0 <= v < d_split(sr.reference_graph, sr.p, sr.z, sr.codec).plans[q as int].units.len(),
        0 <= j < event_count(q, u),
        0 <= k < event_count(q, v),
        writes_buf(q, u, j, b),
        touch_buf(q, v, k, b),
    ensures
        events_meet(
            d_split(sr.reference_graph, sr.p, sr.z, sr.codec).plans[q as int].frame,
            event_of(d_split(sr.reference_graph, sr.p, sr.z, sr.codec), q, u, j),
            event_of(d_split(sr.reference_graph, sr.p, sr.z, sr.codec), q, v, k),
        ),
        events_meet(
            d_split(sr.reference_graph, sr.p, sr.z, sr.codec).plans[q as int].frame,
            event_of(d_split(sr.reference_graph, sr.p, sr.z, sr.codec), q, v, k),
            event_of(d_split(sr.reference_graph, sr.p, sr.z, sr.codec), q, u, j),
        ),
{
    let d = d_split(sr.reference_graph, sr.p, sr.z, sr.codec);
    assert(q == 0 ==> d.plans[q as int].units.len() == 8) by {
        lemma_load_plan_units(sr.codec);
    }
    assert(q == 1 ==> d.plans[q as int].units.len() == 27) by {
        lemma_serve_plan_ingress(sr.codec);
    }
    lemma_tab_meet(q, u, j, v, k, b);
    lemma_tab_launches(sr, q, u, j);
    lemma_tab_launches(sr, q, v, k);
    let (a, c) = (event_of(d, q, u, j), event_of(d, q, v, k));
    lemma_table_launches_share(q, (u, j), (v, k), crate::deploy::buffer_device(b).0, a, c);
    lemma_table_buffers(sr, q, u, j, b);
    lemma_table_buffers(sr, q, v, k, b);
    lemma_tile_meets(d.plans[q as int].frame, a, c, BufferId(b), BufferId(b));
    lemma_events_meet_sym(d.plans[q as int].frame, a, c);
}

} // verus!
