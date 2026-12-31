//! **What a peer copy writes, for the engine's record statement**: one block of one buffer, which
//! lies on the launch's device or on its peer (`lemma_peer_one_write`); its call's two pointers are
//! into the buffer it reads and the one it writes, one on each of the two (`lemma_peer_pointers`);
//! and exactly the range that its call names (`lemma_peer_writes_named`).
#[cfg(verus_keep_ghost)]
use {
    super::ends::*,
    super::meets::named::{lemma_copy_writes_named, names_range},
    super::*,
    coral_plan_ir::facts::{lemma_event_den, lemma_launch_den},
    crate::devices::lemma_contract_den,
    coral_spec::execution::plan_verifier::{buffer_device, cells_in, view_touches},
    coral_spec::execution::kernel_contract::{views_write_bytes, ContractId},
};
use vstd::prelude::*;
use vstd::view::View as _; // the trait behind `@`, which `execution::memory::View` hides

verus! {

/// **A copy's event writes one block of one buffer**, listed in the frame, on the launch's device
/// or on its peer.
pub proof fn lemma_peer_one_write(d: DeploymentData, p: int, u: int)
    requires
        copies_ok(d),
        0 <= p < d.plans@.len(),
        0 <= u < d.plans@[p].units@.len(),
        d.plans@[p].units@[u].contract.0 < d.contracts@.len(),
        d.contracts@[d.plans@[p].units@[u].contract.0 as int].events@.len() > 0,
        d.contracts@[d.plans@[p].units@[u].contract.0 as int].events@[0].launches@.len() > 0,
        d.contracts@[d.plans@[p].units@[u].contract.0 as int].events@[0].launches@[0].peer is Some,
    ensures
        ({
            let (f, k) = (d.plans@[p].frame, d.contracts@[d.plans@[p].units@[u].contract.0 as int]);
            let (e, l) = (k.events@[0], k.events@[0].launches@[0]);
            let b = e.writes@[0].cells@[0].buffer.0;
            &&& k.events@.len() == 1 && e.writes@.len() == 1 && e.writes@[0].cells@.len() == 1
            &&& e.den().writes.len() == 1 && e.den().writes[0].write_units.len() == 1
                && e.den().writes[0].write_units[0].buffer == BufferId(b as nat)
            &&& b < f.buffers@.len() && f.buffers@[b as int].alloc < f.allocs@.len()
            &&& f.allocs@[f.buffers@[b as int].alloc as int].device == l.device || Some(
                f.allocs@[f.buffers@[b as int].alloc as int].device,
            ) == l.peer
        }),
{
    let (f, k) = (d.plans@[p].frame, d.contracts@[d.plans@[p].units@[u].contract.0 as int]);
    lemma_peer_copy_in(d, p, u, 0, 0);
    reveal(unit_copy_ok);
    let e = k.events@[0];
    assert(copy_form(k) && ends_apart(f, k));
    lemma_two_ends(f, k);
    let (src, buf, sh) = choose|src: BufferId, buf: BufferId, sh: Linear|
        param_shift(sh) && moves_at(e, src, buf, sh) && ports_move(k, src, buf, sh) && args_name(
            e.launches@[0],
            e.reads@[0],
            src,
            buf,
            sh,
        );
    lemma_event_den(e);
    let (rv, wv) = (e.reads@[0].den(), e.writes@[0].den());
    assert(wv == write_of(rv, buf, sh));
    reveal(ViewData::den);
    assert(rv.cells.len() == 1);
    assert(wv.cells.len() == 1 && wv.write_units.len() == 1 && wv.write_units[0].buffer == buf
        && wv.cells[0].buffer == buf);
    assert(wv.cells[0] == e.writes@[0].cells@[0].den());
    assert(e.den().writes[0] == wv);
}

/// **A copy's two pointers are its two ends**: the first is into the buffer it reads, the second
/// into the one it writes, both listed in the frame, one on the launch's device and the other on
/// its peer.
pub proof fn lemma_peer_pointers(d: DeploymentData, p: int, u: int)
    requires
        copies_ok(d),
        0 <= p < d.plans@.len(),
        0 <= u < d.plans@[p].units@.len(),
        d.plans@[p].units@[u].contract.0 < d.contracts@.len(),
        d.contracts@[d.plans@[p].units@[u].contract.0 as int].events@.len() > 0,
        d.contracts@[d.plans@[p].units@[u].contract.0 as int].events@[0].launches@.len() > 0,
        d.contracts@[d.plans@[p].units@[u].contract.0 as int].events@[0].launches@[0].peer is Some,
    ensures
        ({
            let (f, k) = (d.plans@[p].frame, d.contracts@[d.plans@[p].units@[u].contract.0 as int]);
            let (e, l) = (k.events@[0], k.events@[0].launches@[0]);
            let (r, w) = (e.reads@[0].cells@[0].buffer, e.writes@[0].cells@[0].buffer);
            let (x, y) = (
                f.allocs@[f.buffers@[r.0 as int].alloc as int].device,
                f.allocs@[f.buffers@[w.0 as int].alloc as int].device,
            );
            &&& l.args@.len() == 3
            &&& l.args@[0] matches ArgData::Ptr { buffer, .. } && buffer == r
            &&& l.args@[1] matches ArgData::Ptr { buffer, .. } && buffer == w
            &&& r.0 < f.buffers@.len() && f.buffers@[r.0 as int].alloc < f.allocs@.len()
            &&& w.0 < f.buffers@.len() && f.buffers@[w.0 as int].alloc < f.allocs@.len()
            &&& (x == l.device && Some(y) == l.peer) || (Some(x) == l.peer && y == l.device)
        }),
{
    let (f, k) = (d.plans@[p].frame, d.contracts@[d.plans@[p].units@[u].contract.0 as int]);
    lemma_peer_copy_in(d, p, u, 0, 0);
    reveal(unit_copy_ok);
    let e = k.events@[0];
    assert(copy_form(k) && ends_apart(f, k));
    lemma_two_ends(f, k);
    let (src, buf, sh) = choose|src: BufferId, buf: BufferId, sh: Linear|
        param_shift(sh) && moves_at(e, src, buf, sh) && ports_move(k, src, buf, sh) && args_name(
            e.launches@[0],
            e.reads@[0],
            src,
            buf,
            sh,
        );
    let (rv, wv) = (e.reads@[0].den(), e.writes@[0].den());
    assert(view_in(rv, src) && wv == write_of(rv, buf, sh));
    reveal(ViewData::den);
    assert(rv.cells.len() == 1 && rv.cells[0] == e.reads@[0].cells@[0].den());
    assert(rv.cells[0].buffer == src);
    assert(wv.cells.len() == 1 && wv.cells[0].buffer == buf);
    assert(wv.cells[0] == e.writes@[0].cells@[0].den());
}

/// **A copy's two ends, in the core's terms**: all its reads touch one buffer, `ends.0`, its write
/// touches one, `ends.1`, and of the two one is on the launch's device and the other on its peer.
pub proof fn lemma_peer_ends(d: DeploymentData, p: int, u: int, j: int, l: int) -> (ends: (
    BufferId,
    BufferId,
))
    requires
        copies_ok(d),
        0 <= p < d.plans@.len(),
        0 <= u < d.plans@[p].units@.len(),
        d.plans@[p].units@[u].contract.0 < d.contracts@.len(),
        0 <= j < d.contracts@[d.plans@[p].units@[u].contract.0 as int].events@.len(),
        0 <= l < d.contracts@[d.plans@[p].units@[u].contract.0 as int].events@[j].launches@.len(),
        d.contracts@[d.plans@[p].units@[u].contract.0 as int].events@[j].launches@[l].peer is Some,
    ensures
        ({
            let (f, k) = (
                d.plans@[p].frame.den(),
                d.contracts@[d.plans@[p].units@[u].contract.0 as int].den(),
            );
            let (e, x) = (k.events[j], k.events[j].launches[l]);
            let (from, to) = (buffer_device(f, ends.0), buffer_device(f, ends.1));
            &&& forall|v: int, b: BufferId|
                0 <= v < e.reads.len() && #[trigger] view_touches(e.reads[v], b) ==> b == ends.0
            &&& e.writes.len() == 1 && cells_in(e.writes[0].write_units, ends.1)
            &&& forall|b: BufferId| #[trigger] view_touches(e.writes[0], b) ==> b == ends.1
            &&& (from == x.device && Some(to) == x.peer) || (Some(from) == x.peer && to == x.device)
        }),
{
    let (f, k) = (d.plans@[p].frame, d.contracts@[d.plans@[p].units@[u].contract.0 as int]);
    lemma_peer_one_event(d, d.plans@[p].units@[u].contract.0 as int, j, l);
    lemma_peer_one_launch(d, d.plans@[p].units@[u].contract.0 as int, j, l);
    lemma_peer_copy_in(d, p, u, 0, 0);
    lemma_peer_pointers(d, p, u);
    let e = k.events@[0];
    lemma_core_ends(k);
    let (rx, wx) = (e.reads@[0].cells@[0].buffer.0, e.writes@[0].cells@[0].buffer.0);
    lemma_end_device(f, rx);
    lemma_end_device(f, wx);
    (BufferId(rx as nat), BufferId(wx as nat))
}

/// The same in the core's terms: its event reads one buffer and writes one, and its launch names
/// the two devices as the plan does.
proof fn lemma_core_ends(k: ContractData)
    requires
        copy_form(k) && k.events@.len() == 1 && k.events@[0].launches@.len() == 1,
    ensures
        ({
            let (e, l) = (k.events@[0], k.events@[0].launches@[0]);
            let (ce, x) = (k.den().events[0], k.den().events[0].launches[0]);
            let (from, to) = (
                BufferId(e.reads@[0].cells@[0].buffer.0 as nat),
                BufferId(e.writes@[0].cells@[0].buffer.0 as nat),
            );
            &&& forall|v: int, b: BufferId|
                0 <= v < ce.reads.len() && #[trigger] view_touches(ce.reads[v], b) ==> b == from
            &&& ce.writes.len() == 1 && cells_in(ce.writes[0].write_units, to)
            &&& forall|b: BufferId| #[trigger] view_touches(ce.writes[0], b) ==> b == to
            &&& x.device == DeviceId(l.device as nat) && (l.peer matches Some(p) ==> x.peer == Some(
                DeviceId(p as nat),
            ))
        }),
{
    let (e, l) = (k.events@[0], k.events@[0].launches@[0]);
    let (ce, x) = (k.den().events[0], k.den().events[0].launches[0]);
    let (r, w) = (e.reads@[0], e.writes@[0]);
    let (from, to) = (BufferId(r.cells@[0].buffer.0 as nat), BufferId(w.cells@[0].buffer.0 as nat));
    lemma_form_ends(k);
    lemma_contract_den(k);
    lemma_event_den(e);
    lemma_launch_den(l);
    assert(ce == e.den() && x == l.den());
    assert(ce.reads.len() == 1 && ce.reads[0] == r.den());
    assert(ce.writes.len() == 1 && ce.writes[0] == w.den());
    assert forall|v: int, b: BufferId|
        0 <= v < ce.reads.len() && #[trigger] view_touches(ce.reads[v], b) implies b == from by {
        assert(v == 0);
        assert(view_touches(r.den(), b));
    }
    assert forall|b: BufferId| #[trigger] view_touches(ce.writes[0], b) implies b == to by {
        assert(view_touches(w.den(), b));
    }
    assert(cells_in(ce.writes[0].write_units, to));
    assert(x.device == DeviceId(l.device as nat));
    assert(l.peer matches Some(p) ==> x.peer == Some(DeviceId(p as nat)));
}

/// What a copy's own form says of its two views: the read touches the buffer of its one cell alone,
/// and the write that of its own.
proof fn lemma_form_ends(k: ContractData)
    requires
        copy_form(k),
    ensures
        ({
            let e = k.events@[0];
            let (r, w) = (e.reads@[0], e.writes@[0]);
            &&& e.reads@.len() == 1 && e.writes@.len() == 1
            &&& forall|b: BufferId| #[trigger]
                view_touches(r.den(), b) ==> b == BufferId(r.cells@[0].buffer.0 as nat)
            &&& forall|b: BufferId| #[trigger]
                view_touches(w.den(), b) ==> b == BufferId(w.cells@[0].buffer.0 as nat)
            &&& cells_in(w.den().write_units, BufferId(w.cells@[0].buffer.0 as nat))
        }),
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
    let (rv, wv) = (e.reads@[0].den(), e.writes@[0].den());
    assert(view_word_free(rv) && view_in(rv, src) && wv == write_of(rv, buf, sh));
    lemma_moved_block(e, src, buf, sh);
    assert(rv.cells.len() == 1 && rv.cells[0] == e.reads@[0].cells@[0].den() && wv.cells.len() == 1
        && wv.cells[0] == e.writes@[0].cells@[0].den()) by {
        reveal(ViewData::den);
    }
    assert(rv.cells[0].buffer == src && wv.cells[0].buffer == buf);
    lemma_moved_touches(rv, src, buf, sh);
    assert(wv.write_units == wv.cells);
}

/// A block of one cell without words, moved into a buffer, touches that buffer alone.
proof fn lemma_moved_touches(
    rv: coral_spec::execution::memory::View,
    src: BufferId,
    buf: BufferId,
    sh: Linear,
)
    requires
        view_word_free(rv) && view_in(rv, src) && rv.cells.len() == 1,
    ensures
        forall|b: BufferId| #[trigger] view_touches(write_of(rv, buf, sh), b) ==> b == buf,
{
    let wv = write_of(rv, buf, sh);
    assert forall|b: BufferId| #[trigger] view_touches(wv, b) implies b == buf by {
        assert(wv.guards == rv.guards && wv.cells.len() == 1 && wv.write_units == wv.cells);
        assert(wv.cells[0].buffer == buf && wv.cells[0].offset.words == rv.cells[0].offset.words);
    }
}

/// Where buffer `b` lies, by the frame's own numbers.
proof fn lemma_end_device(f: FrameData, b: u64)
    requires
        b < f.buffers@.len() && f.buffers@[b as int].alloc < f.allocs@.len(),
    ensures
        buffer_device(f.den(), BufferId(b as nat)) == DeviceId(
            f.allocs@[f.buffers@[b as int].alloc as int].device as nat,
        ),
{
    reveal(FrameData::den);
}

/// A block moved into a buffer is one cell and one write unit there.
proof fn lemma_moved_block(e: EventData, src: BufferId, buf: BufferId, sh: Linear)
    requires
        e.reads@.len() == 1 && e.writes@.len() == 1 && block_read(e.reads@[0]) && moves_at(
            e,
            src,
            buf,
            sh,
        ),
    ensures
        e.writes@[0].cells@.len() == 1 && e.writes@[0].write_units@.len() == 1,
        e.writes@[0].write_units@[0].buffer == e.writes@[0].cells@[0].buffer,
{
    let (rv, wv) = (e.reads@[0].den(), e.writes@[0].den());
    assert(wv == write_of(rv, buf, sh));
    reveal(ViewData::den);
    assert(wv.cells.len() == 1 && wv.write_units.len() == 1 && wv.write_units[0].buffer == buf
        && wv.cells[0].buffer == buf);
    assert(wv.cells[0] == e.writes@[0].cells@[0].den());
    assert(wv.write_units[0] == e.writes@[0].write_units@[0].den());
}

/// **A copy reads and writes one cell a side**, and an upload's is on no host.
pub proof fn lemma_upload_off_host(d: DeploymentData, p: int, u: int)
    requires
        copies_ok(d),
        0 <= p < d.plans@.len(),
        0 <= u < d.plans@[p].units@.len(),
        d.plans@[p].units@[u].contract.0 < d.contracts@.len(),
        d.contracts@[d.plans@[p].units@[u].contract.0 as int].events@.len() > 0,
        d.contracts@[d.plans@[p].units@[u].contract.0 as int].events@[0].launches@.len() > 0,
        d.contracts@[d.plans@[p].units@[u].contract.0 as int].events@[0].launches@[0].peer is Some,
    ensures
        ({
            let (f, k) = (d.plans@[p].frame, d.contracts@[d.plans@[p].units@[u].contract.0 as int]);
            let e = k.events@[0];
            &&& e.reads@.len() == 1 && e.reads@[0].cells@.len() == 1 && e.writes@.len() == 1
                && e.writes@[0].cells@.len() == 1
            &&& upload_in(d.devices@, f, k) ==> !(
            d.devices@[f.allocs@[f.buffers@[e.writes@[0].cells@[0].buffer.0 as int].alloc as int].device as int].kind is Host)
        }),
{
    let (f, k) = (d.plans@[p].frame, d.contracts@[d.plans@[p].units@[u].contract.0 as int]);
    lemma_peer_copy_in(d, p, u, 0, 0);
    let e = k.events@[0];
    assert(copy_form(k));
    let (src, buf, sh) = choose|src: BufferId, buf: BufferId, sh: Linear|
        param_shift(sh) && moves_at(e, src, buf, sh) && ports_move(k, src, buf, sh) && args_name(
            e.launches@[0],
            e.reads@[0],
            src,
            buf,
            sh,
        );
    lemma_moved_block(e, src, buf, sh);
    if upload_in(d.devices@, f, k) {
        let (w, c) = choose|w: int, c: int|
            0 <= w < e.writes@.len() && 0 <= c < e.writes@[w].write_units@.len() && cell_off_host(
                d.devices@,
                f,
                #[trigger] e.writes@[w].write_units@[c],
            );
        assert(w == 0 && c == 0);
    }
}

/// A contract with a launch that names a peer has one event.
pub proof fn lemma_peer_one_event(d: DeploymentData, n: int, j: int, l: int)
    requires
        copies_ok(d),
        0 <= n < d.contracts@.len(),
        0 <= j < d.contracts@[n].events@.len(),
        0 <= l < d.contracts@[n].events@[j].launches@.len(),
        d.contracts@[n].events@[j].launches@[l].peer is Some,
    ensures
        d.contracts@[n].events@.len() == 1 && j == 0,
{
    let k = d.contracts@[n];
    assert(names_peer(k));
    assert(is_copy(d.devices@, k));
    assert(copy_form(k));
}

/// An event with a launch that names a peer has that launch only.
pub proof fn lemma_peer_one_launch(d: DeploymentData, n: int, j: int, l: int)
    requires
        copies_ok(d),
        0 <= n < d.contracts@.len(),
        0 <= j < d.contracts@[n].events@.len(),
        0 <= l < d.contracts@[n].events@[j].launches@.len(),
        d.contracts@[n].events@[j].launches@[l].peer is Some,
    ensures
        d.contracts@[n].events@[j].launches@.len() == 1 && l == 0,
{
    let k = d.contracts@[n];
    assert(names_peer(k));
    assert(is_copy(d.devices@, k));
    assert(copy_form(k));
}

/// **A copy writes exactly the range that its call names**, at event `j` of contract `id`, whose
/// launch `l` names a peer.
pub proof fn lemma_peer_writes_named(
    d: DeploymentData,
    id: ContractId,
    jl: (int, int),
    args: Args,
    m: Mem,
    to: (Addr, nat),
)
    requires
        copies_ok(d),
        d.den().contracts.contains_key(id),
        0 <= jl.0 < d.den().contracts[id].events.len(),
        0 <= jl.1 < d.den().contracts[id].events[jl.0].launches.len(),
        d.den().contracts[id].events[jl.0].launches[jl.1].peer is Some,
        names_range(d.contracts@[id.0 as int], args, m, to.0, to.1 as int),
    ensures
        jl == (0int, 0int),
        views_write_bytes(m, args, d.den().contracts[id].events[jl.0].writes) == byte_range(
            to.0,
            to.1,
        ),
{
    let (j, l) = jl;
    let k = d.contracts@[id.0 as int];
    lemma_contract_den(k);
    lemma_event_den(k.events@[j]);
    lemma_launch_den(k.events@[j].launches@[l]);
    assert(k.events@[j].launches@[l].peer is Some);
    assert(names_peer(k));
    assert(is_copy(d.devices@, k));
    assert(copy_form(k));
    lemma_copy_writes_named(k, args, m, to.0, to.1 as int);
}

} // verus!
