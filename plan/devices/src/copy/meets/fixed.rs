//! **A copy's bytes are the same at every memory**: a copy's views load no word (`copy_form`: no
//! guard or offset loads one, and the move adds parameters only), so the bytes it reads and the
//! bytes it may store do not depend on memory. One named static fact, `copies_fixed`, which the
//! copy check gives (`copies_ok`). With it a copy's write bytes at its record's memory are those at
//! the trace op's (`lemma_peer_writes_fixed`).
#[cfg(verus_keep_ghost)]
use {
    crate::copy::{
        copies_ok, copy_form, is_copy, moved_cell, moved_cells, moved_view, moves_at,
        view_word_free, write_of,
    },
    coral_plan_ir::data::{ContractData, DeploymentData, views_den},
    crate::devices::lemma_contract_den,
    coral_plan_ir::facts::{lemma_event_den, lemma_launch_den},
    coral_spec::execution::plan_verifier::view_loads,
    coral_spec::execution::kernel_contract::{
        ContractId, KernelContract, views_footprint, views_index_words, views_write_bytes,
    },
    coral_spec::execution::memory::{*, View},
};
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::plan_verifier::lemma_no_index_words;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::memory::*;
use vstd::prelude::*;
use vstd::view::View as _; // the trait behind `@`, which `execution::memory::View` hides

verus! {

/// The guards hold alike at two memories when no guard loads a word.
proof fn lemma_guards_fixed(v: View, args: Args, m0: Mem, m1: Mem, pt: Point)
    requires
        view_word_free(v),
    ensures
        guards_hold(m0, args, pt, v.guards) == guards_hold(m1, args, pt, v.guards),
{
    assert forall|g: int| 0 <= g < v.guards.len() implies #[trigger] eval_affine(
        m0,
        args,
        pt,
        v.guards[g],
    ) == eval_affine(m1, args, pt, v.guards[g]) by {
        lemma_affine_no_words(m0, m1, args, pt, v.guards[g]);
    }
    if guards_hold(m0, args, pt, v.guards) {
        assert forall|g: int| 0 <= g < v.guards.len() implies match #[trigger] eval_affine(
            m1,
            args,
            pt,
            v.guards[g],
        ) {
            Some(x) => x >= 0,
            None => false,
        } by {
            assert(eval_affine(m0, args, pt, v.guards[g]) == eval_affine(
                m1,
                args,
                pt,
                v.guards[g],
            ));
        }
    }
    if guards_hold(m1, args, pt, v.guards) {
        assert forall|g: int| 0 <= g < v.guards.len() implies match #[trigger] eval_affine(
            m0,
            args,
            pt,
            v.guards[g],
        ) {
            Some(x) => x >= 0,
            None => false,
        } by {
            assert(eval_affine(m0, args, pt, v.guards[g]) == eval_affine(
                m1,
                args,
                pt,
                v.guards[g],
            ));
        }
    }
}

/// The guards hold, and the cells lie, alike at two memories when no guard or cell offset loads a
/// word.
proof fn lemma_point_fixed(v: View, args: Args, m0: Mem, m1: Mem, pt: Point)
    requires
        view_word_free(v),
    ensures
        guards_hold(m0, args, pt, v.guards) == guards_hold(m1, args, pt, v.guards),
        cells_bytes(m0, args, pt, v.cells) == cells_bytes(m1, args, pt, v.cells),
        cells_bytes(m0, args, pt, v.write_units) == cells_bytes(m1, args, pt, v.write_units),
{
    lemma_guards_fixed(v, args, m0, m1, pt);
    assert forall|c: int| 0 <= c < v.cells.len() implies #[trigger] cell_bytes(
        m0,
        args,
        pt,
        v.cells[c],
    ) == cell_bytes(m1, args, pt, v.cells[c]) by {
        lemma_affine_no_words(m0, m1, args, pt, v.cells[c].offset);
    }
    assert forall|c: int| 0 <= c < v.write_units.len() implies #[trigger] cell_bytes(
        m0,
        args,
        pt,
        v.write_units[c],
    ) == cell_bytes(m1, args, pt, v.write_units[c]) by {
        lemma_affine_no_words(m0, m1, args, pt, v.write_units[c].offset);
    }
    lemma_cells_same(m0, m1, args, pt, v.cells);
    lemma_cells_same(m0, m1, args, pt, v.write_units);
}

/// Cells that lie alike at two memories cover the same bytes there.
proof fn lemma_cells_same(m0: Mem, m1: Mem, args: Args, pt: Point, cs: Seq<Cell>)
    requires
        forall|c: int|
            0 <= c < cs.len() ==> #[trigger] cell_bytes(m0, args, pt, cs[c]) == cell_bytes(
                m1,
                args,
                pt,
                cs[c],
            ),
    ensures
        cells_bytes(m0, args, pt, cs) == cells_bytes(m1, args, pt, cs),
{
    assert forall|x: Addr| #[trigger]
        cells_bytes(m0, args, pt, cs).contains(x) == cells_bytes(m1, args, pt, cs).contains(x) by {
        if cells_bytes(m0, args, pt, cs).contains(x) {
            let k = choose|k: int|
                0 <= k < cs.len() && #[trigger] cell_bytes(m0, args, pt, cs[k]).contains(x);
            assert(cell_bytes(m1, args, pt, cs[k]).contains(x));
        }
        if cells_bytes(m1, args, pt, cs).contains(x) {
            let k = choose|k: int|
                0 <= k < cs.len() && #[trigger] cell_bytes(m1, args, pt, cs[k]).contains(x);
            assert(cell_bytes(m0, args, pt, cs[k]).contains(x));
        }
    }
    assert(cells_bytes(m0, args, pt, cs) =~= cells_bytes(m1, args, pt, cs));
}

/// Views that read and may store alike at two memories cover the same bytes there.
proof fn lemma_views_same(m0: Mem, m1: Mem, args: Args, rs: Seq<View>, ws: Seq<View>)
    requires
        forall|i: int|
            0 <= i < rs.len() ==> #[trigger] view_footprint(m0, args, rs[i]) == view_footprint(
                m1,
                args,
                rs[i],
            ),
        forall|i: int|
            0 <= i < ws.len() ==> #[trigger] view_write_bytes(m0, args, ws[i]) == view_write_bytes(
                m1,
                args,
                ws[i],
            ),
    ensures
        views_footprint(m0, args, rs) == views_footprint(m1, args, rs),
        views_write_bytes(m0, args, ws) == views_write_bytes(m1, args, ws),
{
    assert forall|x: Addr| #[trigger]
        views_footprint(m0, args, rs).contains(x) == views_footprint(m1, args, rs).contains(x) by {
        if views_footprint(m0, args, rs).contains(x) {
            let k = choose|k: int|
                0 <= k < rs.len() && #[trigger] view_footprint(m0, args, rs[k]).contains(x);
            assert(view_footprint(m1, args, rs[k]).contains(x));
        }
        if views_footprint(m1, args, rs).contains(x) {
            let k = choose|k: int|
                0 <= k < rs.len() && #[trigger] view_footprint(m1, args, rs[k]).contains(x);
            assert(view_footprint(m0, args, rs[k]).contains(x));
        }
    }
    assert forall|x: Addr| #[trigger]
        views_write_bytes(m0, args, ws).contains(x) == views_write_bytes(m1, args, ws).contains(
            x,
        ) by {
        if views_write_bytes(m0, args, ws).contains(x) {
            let k = choose|k: int|
                0 <= k < ws.len() && #[trigger] view_write_bytes(m0, args, ws[k]).contains(x);
            assert(view_write_bytes(m1, args, ws[k]).contains(x));
        }
        if views_write_bytes(m1, args, ws).contains(x) {
            let k = choose|k: int|
                0 <= k < ws.len() && #[trigger] view_write_bytes(m1, args, ws[k]).contains(x);
            assert(view_write_bytes(m0, args, ws[k]).contains(x));
        }
    }
    assert(views_footprint(m0, args, rs) =~= views_footprint(m1, args, rs));
    assert(views_write_bytes(m0, args, ws) =~= views_write_bytes(m1, args, ws));
}

/// A view whose guards, cells and write units load no word is `view_word_free` (for a check outside
/// the copy check: that of `host_writes_fixed`).
pub proof fn lemma_word_free_intro(v: View)
    requires
        forall|g: int| 0 <= g < v.guards.len() ==> (#[trigger] v.guards[g]).words.len() == 0,
        forall|c: int| 0 <= c < v.cells.len() ==> (#[trigger] v.cells[c]).offset.words.len() == 0,
        forall|c: int|
            0 <= c < v.write_units.len() ==> (#[trigger] v.write_units[c]).offset.words.len() == 0,
    ensures
        view_word_free(v),
{
}

/// **A view that loads no word reads and may store the same bytes at every memory.**
pub proof fn lemma_view_fixed(v: View, args: Args, m0: Mem, m1: Mem)
    requires
        view_word_free(v),
    ensures
        view_write_bytes(m0, args, v) == view_write_bytes(m1, args, v),
        view_footprint(m0, args, v) == view_footprint(m1, args, v),
{
    assert forall|x: Addr| view_write_bytes(m0, args, v).contains(x) implies view_write_bytes(
        m1,
        args,
        v,
    ).contains(x) by {
        let pt = choose|pt: Point| #[trigger]
            point_ok(m0, args, v, pt) && cells_bytes(m0, args, pt, v.write_units).contains(x);
        lemma_point_fixed(v, args, m0, m1, pt);
        assert(point_ok(m1, args, v, pt));
    }
    assert forall|x: Addr| view_write_bytes(m1, args, v).contains(x) implies view_write_bytes(
        m0,
        args,
        v,
    ).contains(x) by {
        let pt = choose|pt: Point| #[trigger]
            point_ok(m1, args, v, pt) && cells_bytes(m1, args, pt, v.write_units).contains(x);
        lemma_point_fixed(v, args, m0, m1, pt);
        assert(point_ok(m0, args, v, pt));
    }
    assert forall|x: Addr| view_footprint(m0, args, v).contains(x) implies view_footprint(
        m1,
        args,
        v,
    ).contains(x) by {
        let pt = choose|pt: Point| #[trigger]
            in_box(args, pt, v.rank, v.bounds) && (guards_reads(args, pt, v.guards).contains(x)
                || cells_reads(args, pt, v.cells).contains(x) || cells_reads(
                args,
                pt,
                v.write_units,
            ).contains(x) || (guards_hold(m0, args, pt, v.guards) && cells_bytes(
                m0,
                args,
                pt,
                v.cells,
            ).contains(x)));
        lemma_point_fixed(v, args, m0, m1, pt);
    }
    assert forall|x: Addr| view_footprint(m1, args, v).contains(x) implies view_footprint(
        m0,
        args,
        v,
    ).contains(x) by {
        let pt = choose|pt: Point| #[trigger]
            in_box(args, pt, v.rank, v.bounds) && (guards_reads(args, pt, v.guards).contains(x)
                || cells_reads(args, pt, v.cells).contains(x) || cells_reads(
                args,
                pt,
                v.write_units,
            ).contains(x) || (guards_hold(m1, args, pt, v.guards) && cells_bytes(
                m1,
                args,
                pt,
                v.cells,
            ).contains(x)));
        lemma_point_fixed(v, args, m0, m1, pt);
    }
    assert(view_write_bytes(m0, args, v) =~= view_write_bytes(m1, args, v));
    assert(view_footprint(m0, args, v) =~= view_footprint(m1, args, v));
}

/// What a copy writes loads no word when what it reads loads none: moving a cell keeps its words.
proof fn lemma_write_of_free(r: View, buf: BufferId, sh: Linear)
    requires
        view_word_free(r),
    ensures
        view_word_free(write_of(r, buf, sh)),
{
    let w = write_of(r, buf, sh);
    assert forall|c: int| 0 <= c < w.cells.len() implies (#[trigger] w.cells[c]).offset.words.len()
        == 0 by {
        assert(w.cells[c] == moved_cell(r.cells[c], buf, sh));
    }
    assert forall|c: int| 0 <= c < w.write_units.len() implies (
    #[trigger] w.write_units[c]).offset.words.len() == 0 by {
        assert(w.write_units[c] == moved_cell(r.cells[c], buf, sh));
    }
}

/// **A copy's event reads and may store the same bytes at every memory**: its reads load no word,
/// and each write is a read moved.
pub proof fn lemma_copy_fixed(kd: ContractData, args: Args, m0: Mem, m1: Mem)
    requires
        copy_form(kd),
    ensures
        views_write_bytes(m0, args, kd.den().events[0].writes) == views_write_bytes(
            m1,
            args,
            kd.den().events[0].writes,
        ),
        views_footprint(m0, args, kd.den().events[0].reads) == views_footprint(
            m1,
            args,
            kd.den().events[0].reads,
        ),
{
    let e = kd.events@[0];
    let (src, buf, sh) = choose|src: BufferId, buf: BufferId, sh: Linear|
        crate::copy::param_shift(sh) && moves_at(e, src, buf, sh) && crate::copy::ports_move(
            kd,
            src,
            buf,
            sh,
        ) && crate::copy::args_name(e.launches@[0], e.reads@[0], src, buf, sh);
    lemma_contract_den(kd);
    lemma_event_den(e);
    let (rs, ws) = (kd.den().events[0].reads, kd.den().events[0].writes);
    assert(rs == views_den(e.reads@) && ws == views_den(e.writes@));
    assert forall|i: int| 0 <= i < rs.len() implies #[trigger] view_footprint(m0, args, rs[i])
        == view_footprint(m1, args, rs[i]) by {
        assert(view_word_free(e.reads@[i].den()));
        lemma_view_fixed(rs[i], args, m0, m1);
    }
    assert forall|i: int| 0 <= i < ws.len() implies #[trigger] view_write_bytes(m0, args, ws[i])
        == view_write_bytes(m1, args, ws[i]) by {
        assert(view_word_free(e.reads@[i].den()));
        lemma_write_of_free(e.reads@[i].den(), buf, sh);
        lemma_view_fixed(ws[i], args, m0, m1);
    }
    lemma_views_same(m0, m1, args, rs, ws);
}

/// Contract `k`'s event reads and may store the same bytes at every memory.
pub closed spec fn bytes_fixed(k: KernelContract) -> bool {
    &&& forall|args: Args, m0: Mem, m1: Mem|
        #![trigger views_write_bytes(m0, args, k.events[0].writes), views_write_bytes(m1, args, k.events[0].writes)]
        views_write_bytes(m0, args, k.events[0].writes) == views_write_bytes(
            m1,
            args,
            k.events[0].writes,
        )
    &&& forall|args: Args, m0: Mem, m1: Mem|
        #![trigger views_footprint(m0, args, k.events[0].reads), views_footprint(m1, args, k.events[0].reads)]
        views_footprint(m0, args, k.events[0].reads) == views_footprint(m1, args, k.events[0].reads)
}

/// **Every copy of the deployment reads and may store the same bytes at every memory**: an upload's
/// write bytes at the record's memory are those at the trace op's.
pub closed spec fn copies_fixed(d: DeploymentData) -> bool {
    forall|c: int|
        0 <= c < d.contracts@.len() && #[trigger] is_copy(d.devices@, d.contracts@[c])
            ==> bytes_fixed(d.contracts@[c].den())
}

/// **What `copies_fixed` says of copy `c`**: its event's write bytes and footprint at `m0` are
/// those at `m1`.
pub proof fn lemma_copies_fixed_at(d: DeploymentData, c: int, args: Args, m0: Mem, m1: Mem)
    requires
        copies_fixed(d),
        0 <= c < d.contracts@.len(),
        is_copy(d.devices@, d.contracts@[c]),
    ensures
        views_write_bytes(m0, args, d.contracts@[c].den().events[0].writes) == views_write_bytes(
            m1,
            args,
            d.contracts@[c].den().events[0].writes,
        ),
        views_footprint(m0, args, d.contracts@[c].den().events[0].reads) == views_footprint(
            m1,
            args,
            d.contracts@[c].den().events[0].reads,
        ),
{
    let k = d.contracts@[c].den();
    assert(bytes_fixed(k));
    assert(views_write_bytes(m0, args, k.events[0].writes) == views_write_bytes(
        m1,
        args,
        k.events[0].writes,
    ));
    assert(views_footprint(m0, args, k.events[0].reads) == views_footprint(
        m1,
        args,
        k.events[0].reads,
    ));
}

/// The copy check gives it.
pub proof fn lemma_copies_fixed(d: DeploymentData)
    requires
        copies_ok(d),
    ensures
        copies_fixed(d),
{
    assert forall|c: int|
        0 <= c < d.contracts@.len() && #[trigger] is_copy(
            d.devices@,
            d.contracts@[c],
        ) implies bytes_fixed(d.contracts@[c].den()) by {
        let kd = d.contracts@[c];
        assert(copy_form(kd));
        assert forall|args: Args, m0: Mem, m1: Mem|
            #![trigger views_write_bytes(m0, args, kd.den().events[0].writes), views_write_bytes(m1, args, kd.den().events[0].writes)]
            true implies views_write_bytes(m0, args, kd.den().events[0].writes)
            == views_write_bytes(m1, args, kd.den().events[0].writes) by {
            lemma_copy_fixed(kd, args, m0, m1);
        }
        assert forall|args: Args, m0: Mem, m1: Mem|
            #![trigger views_footprint(m0, args, kd.den().events[0].reads), views_footprint(m1, args, kd.den().events[0].reads)]
            true implies views_footprint(m0, args, kd.den().events[0].reads) == views_footprint(
            m1,
            args,
            kd.den().events[0].reads,
        ) by {
            lemma_copy_fixed(kd, args, m0, m1);
        }
    }
}

/// **A contract with a launch that names a peer may store the same bytes at every memory**, in the
/// core's words: at event `j` of contract `id` of a deployment whose copies the check passed.
pub proof fn lemma_peer_writes_fixed(
    d: DeploymentData,
    id: ContractId,
    jl: (int, int),
    args: Args,
    ms: (Mem, Mem),
)
    requires
        copies_ok(d),
        d.den().contracts.contains_key(id),
        0 <= jl.0 < d.den().contracts[id].events.len(),
        0 <= jl.1 < d.den().contracts[id].events[jl.0].launches.len(),
        d.den().contracts[id].events[jl.0].launches[jl.1].peer is Some,
    ensures
        views_write_bytes(ms.0, args, d.den().contracts[id].events[jl.0].writes)
            == views_write_bytes(ms.1, args, d.den().contracts[id].events[jl.0].writes),
{
    let (j, l) = jl;
    let k = d.contracts@[id.0 as int];
    lemma_contract_den(k);
    lemma_event_den(k.events@[j]);
    lemma_launch_den(k.events@[j].launches@[l]);
    assert(k.events@[j].launches@[l].peer is Some);
    assert(crate::copy::names_peer(k));
    assert(is_copy(d.devices@, k));
    assert(copy_form(k));
    assert(j == 0);
    lemma_copies_fixed(d);
    lemma_copies_fixed_at(d, id.0 as int, args, ms.0, ms.1);
}

/// **Which bytes a copy names takes no word of memory**, in the core's words: at event `jl.0` of
/// contract `c`, whose launch `jl.1` names a peer, no view loads an index word at any arguments.
pub proof fn lemma_peer_no_index_words(d: DeploymentData, c: int, jl: (int, int), args: Args)
    requires
        copies_ok(d),
        0 <= c < d.contracts@.len(),
        0 <= jl.0 < d.contracts@[c].events@.len() && 0 <= jl.1
            < d.contracts@[c].events@[jl.0].launches@.len(),
        d.contracts@[c].events@[jl.0].launches@[jl.1].peer is Some,
    ensures
        views_index_words(args, d.contracts@[c].den().events[jl.0].reads) == ISet::<Addr>::empty(),
        views_index_words(args, d.contracts@[c].den().events[jl.0].writes) == ISet::<Addr>::empty(),
{
    let kd = d.contracts@[c];
    crate::copy::peer_writes::lemma_peer_one_event(d, c, jl.0, jl.1);
    assert(crate::copy::names_peer(kd));
    assert(is_copy(d.devices@, kd));
    assert(copy_form(kd));
    let e = kd.events@[0];
    let (src, buf, sh) = choose|src: BufferId, buf: BufferId, sh: Linear|
        crate::copy::param_shift(sh) && moves_at(e, src, buf, sh) && crate::copy::ports_move(
            kd,
            src,
            buf,
            sh,
        ) && crate::copy::args_name(e.launches@[0], e.reads@[0], src, buf, sh);
    lemma_contract_den(kd);
    lemma_event_den(e);
    let (rs, ws) = (kd.den().events[0].reads, kd.den().events[0].writes);
    assert(rs == views_den(e.reads@) && ws == views_den(e.writes@));
    assert forall|i: int| 0 <= i < rs.len() implies view_word_free(#[trigger] rs[i]) by {
        assert(view_word_free(e.reads@[i].den()));
    }
    assert forall|i: int| 0 <= i < ws.len() implies view_word_free(#[trigger] ws[i]) by {
        assert(view_word_free(e.reads@[i].den()));
        lemma_write_of_free(e.reads@[i].den(), buf, sh);
    }
    lemma_free_reads_none(rs, args);
    lemma_free_reads_none(ws, args);
}

/// Views that load no word have no index words.
proof fn lemma_free_reads_none(vs: Seq<View>, args: Args)
    requires
        forall|i: int| 0 <= i < vs.len() ==> view_word_free(#[trigger] vs[i]),
    ensures
        views_index_words(args, vs) == ISet::<Addr>::empty(),
{
    assert forall|i: int, b: BufferId| 0 <= i < vs.len() implies !#[trigger] view_loads(
        vs[i],
        b,
    ) by {
        assert(view_word_free(vs[i]));
    }
    lemma_no_index_words(vs);
    assert(views_index_words(args, vs) =~= ISet::<Addr>::empty());
}

} // verus!
