//! **A buffer that an event accesses is named whole by lists that name all the event touches**
//! (`lemma_access_listed`): the way from the core's words about buffers (`event_accesses`,
//! `event_writes_buffer`) to the tiles that the plan's checks compare. The other way, a list cut to
//! the buffers that the event accesses, is in `meet_tiles`.
use crate::tiles::*;
use crate::touch::*;
use coral_plan_ir::data::*;
use coral_spec::execution::kernel_contract::*;
use coral_spec::execution::memory::*;
use coral_spec::execution::memory::View;
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::event_writes_buffer;
use vstd::prelude::*;
use vstd::view::View as _; // the trait behind `@`, which `execution::memory::View` hides

verus! {

proof fn lemma_term_listed(f: FrameData, ts: Seq<usize>, a: AffineData, b: BufferId)
    requires
        words_listed(f, ts, a),
        affine_uses_buffer(a.den(), b),
    ensures
        run_listed(f, ts, b.0 as int),
{
    reveal(words_listed);
    let k = choose|k: int|
        0 <= k < a.den().words.len() && (#[trigger] a.den().words[k]).1.buffer == b;
    assert(a.den().words[k].1 == a.words@[k].1.den());
}

proof fn lemma_offset_listed(f: FrameData, ts: Seq<usize>, cs: Seq<CellData>, k: int, b: BufferId)
    requires
        offsets_listed(f, ts, cs),
        0 <= k < cs.len(),
        affine_uses_buffer(cells_den(cs)[k].offset, b),
    ensures
        run_listed(f, ts, b.0 as int),
{
    reveal(offsets_listed);
    assert(cells_den(cs)[k] == cs[k].den());
    assert(words_listed(f, ts, cs[k].offset));
    lemma_term_listed(f, ts, cs[k].offset, b);
}

/// A buffer that the view loads an index word from is listed.
proof fn lemma_index_listed(f: FrameData, ts: Seq<usize>, v: ViewData, b: BufferId)
    requires
        index_listed(f, ts, v),
        view_loads(v.den(), b),
    ensures
        run_listed(f, ts, b.0 as int),
{
    reveal(ViewData::den);
    let w = v.den();
    if exists|k: int| 0 <= k < w.guards.len() && affine_uses_buffer(#[trigger] w.guards[k], b) {
        let k = choose|k: int|
            0 <= k < w.guards.len() && affine_uses_buffer(#[trigger] w.guards[k], b);
        reveal(affines_listed);
        assert(w.guards[k] == v.guards@[k].den());
        assert(words_listed(f, ts, v.guards@[k]));
        lemma_term_listed(f, ts, v.guards@[k], b);
    } else if exists|k: int|
        0 <= k < w.cells.len() && affine_uses_buffer((#[trigger] w.cells[k]).offset, b) {
        let k = choose|k: int|
            0 <= k < w.cells.len() && affine_uses_buffer((#[trigger] w.cells[k]).offset, b);
        lemma_offset_listed(f, ts, v.cells@, k, b);
    } else {
        let k = choose|k: int|
            0 <= k < w.write_units.len() && affine_uses_buffer(
                (#[trigger] w.write_units[k]).offset,
                b,
            );
        lemma_offset_listed(f, ts, v.write_units@, k, b);
    }
}

proof fn lemma_cells_listed(f: FrameData, ts: Seq<usize>, cs: Seq<CellData>, b: BufferId)
    requires
        cells_listed(f, ts, cs),
        cells_in(cells_den(cs), b),
    ensures
        run_listed(f, ts, b.0 as int),
{
    reveal(cells_listed);
    let k = choose|k: int|
        0 <= k < cells_den(cs).len() && (#[trigger] cells_den(cs)[k]).buffer == b;
    assert(cells_den(cs)[k] == cs[k].den());
}

proof fn lemma_family_listed(
    f: FrameData,
    ts: Seq<usize>,
    gs: Seq<AffineData>,
    v: AffineData,
    b: BufferId,
)
    requires
        affines_listed(f, ts, gs),
        words_listed(f, ts, v),
        affine_uses_buffer(v.den(), b) || exists|k: int|
            0 <= k < affines_den(gs).len() && affine_uses_buffer(#[trigger] affines_den(gs)[k], b),
    ensures
        run_listed(f, ts, b.0 as int),
{
    if affine_uses_buffer(v.den(), b) {
        lemma_term_listed(f, ts, v, b);
    } else {
        let k = choose|k: int|
            0 <= k < affines_den(gs).len() && affine_uses_buffer(#[trigger] affines_den(gs)[k], b);
        reveal(affines_listed);
        assert(words_listed(f, ts, gs[k]));
        lemma_term_listed(f, ts, gs[k], b);
    }
}

/// A buffer that one of the facts reads a word of is listed.
proof fn lemma_fact_listed(f: FrameData, ts: Seq<usize>, s: Seq<AssertData>, k: int, b: BufferId)
    requires
        asserts_listed(f, ts, s),
        0 <= k < s.len(),
        fact_loads(asserts_den(s)[k], b),
    ensures
        run_listed(f, ts, b.0 as int),
{
    reveal(asserts_listed);
    reveal(AssertData::den);
    let a = s[k];
    assert(assert_listed(f, ts, a));
    match a {
        AssertData::Stores { .. } => {},
        AssertData::AllHold { guards, conclusion, .. } => lemma_family_listed(
            f,
            ts,
            guards@,
            conclusion,
            b,
        ),
        AssertData::Distinct { guards, value, .. } => lemma_family_listed(f, ts, guards@, value, b),
        AssertData::Apart { left, right } => {
            if affine_uses_buffer(left.value.den(), b) || exists|k: int|
                0 <= k < affines_den(left.guards@).len() && affine_uses_buffer(
                    #[trigger] affines_den(left.guards@)[k],
                    b,
                ) {
                lemma_family_listed(f, ts, left.guards@, left.value, b);
            } else {
                lemma_family_listed(f, ts, right.guards@, right.value, b);
            }
        },
    }
}

/// The list of an event names every tile of a buffer the event accesses, and names it as written if
/// the event stores there.
pub proof fn lemma_access_listed(
    f: FrameData,
    rs: Seq<usize>,
    ws: Seq<usize>,
    e: EventData,
    b: BufferId,
)
    requires
        names_all(f, rs, ws, e),
        event_accesses(e.den(), b),
    ensures
        run_listed(f, rs, b.0 as int) || run_listed(f, ws, b.0 as int),
        event_writes_buffer(e.den(), b) ==> run_listed(f, ws, b.0 as int),
{
    reveal(names_all);
    reveal(event_accesses);
    reveal(event_writes_buffer);
    reveal(ViewData::den);
    coral_plan_ir::facts::lemma_event_den(e);
    let c = e.den();
    if event_writes_buffer(c, b) {
        let k = choose|k: int|
            0 <= k < c.writes.len() && cells_in(#[trigger] c.writes[k].write_units, b);
        assert(c.writes[k] == e.writes@[k].den());
        assert(write_listed(f, rs, ws, e.writes@[k]));
        lemma_cells_listed(f, ws, e.writes@[k].write_units@, b);
    } else if exists|k: int|
        0 <= k < c.reads.len() && (cells_in((#[trigger] c.reads[k]).cells, b) || view_loads(
            c.reads[k],
            b,
        )) {
        let k = choose|k: int|
            0 <= k < c.reads.len() && (cells_in((#[trigger] c.reads[k]).cells, b) || view_loads(
                c.reads[k],
                b,
            ));
        assert(c.reads[k] == e.reads@[k].den());
        assert(read_listed(f, rs, e.reads@[k]));
        if view_loads(c.reads[k], b) {
            lemma_index_listed(f, rs, e.reads@[k], b);
        } else {
            lemma_cells_listed(f, rs, e.reads@[k].cells@, b);
        }
    } else if event_states(c, b) {
        if exists|k: int| 0 <= k < c.int_pre.len() && fact_loads(#[trigger] c.int_pre[k], b) {
            let k = choose|k: int|
                0 <= k < c.int_pre.len() && fact_loads(#[trigger] c.int_pre[k], b);
            lemma_fact_listed(f, rs, e.int_pre@, k, b);
        } else {
            let k = choose|k: int|
                0 <= k < c.int_post.len() && fact_loads(#[trigger] c.int_post[k], b);
            lemma_fact_listed(f, rs, e.int_post@, k, b);
        }
    } else {
        let k = choose|k: int| 0 <= k < c.writes.len() && view_loads(#[trigger] c.writes[k], b);
        assert(c.writes[k] == e.writes@[k].den());
        assert(write_listed(f, rs, ws, e.writes@[k]));
        lemma_index_listed(f, rs, e.writes@[k], b);
    }
}

} // verus!
