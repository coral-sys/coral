//! **The two kernels' events, for any arguments that place their buffers**: what the lookup and the
//! sampler receive, which bytes they read and write, and which buffers they name. `fits` reads them
//! at the run's arguments.
#[cfg(verus_keep_ghost)]
use {
    super::cells::*,
    super::deploy::*,
    super::plan_numbers::*,
    super::size::*,
    super::world::number_word,
    coral_spec::execution::plan_verifier::*,
    coral_spec::execution::kernel_contract::*,
    coral_spec::execution::memory::*,
    coral_spec::execution::run::*,
    crate::fits::{lemma_one_write, lemma_ones, lemma_two_reads},
    crate::world::unit_shape,
};
use vstd::prelude::*;

verus! {

/// The buffers that the two kernels name have places.
pub open spec fn kernels_placed(a: Args) -> bool {
    &&& a.base.contains_key(BufferId(TABLE as nat)) && a.base.contains_key(BufferId(BLOCK as nat))
    &&& a.base.contains_key(BufferId(LOGITS as nat)) && a.base.contains_key(BufferId(PICKED as nat))
}

/// The bytes of the value at `p`, where the arguments put its buffer.
pub open spec fn bytes_at(a: Args, p: super::data::ValuePlace) -> ISet<Addr> {
    value_bytes(a.base[BufferId(p.buffer as nat)], p)
}

/// What the lookup's call receives.
pub open spec fn look_words(a: Args) -> Seq<SlotWord> {
    seq![
        pointer_to(a, BLOCK, TOKEN_AT as int),
        pointer_to(a, TABLE, 0),
        pointer_to(a, LOGITS, 0),
        number_word(2),
        number_word(2),
        number_word(4),
    ]
}

/// What the sampler's call receives.
pub open spec fn pick_words(a: Args) -> Seq<SlotWord> {
    seq![
        pointer_to(a, LOGITS, 0),
        pointer_to(a, BLOCK, SETTINGS_AT as int),
        pointer_to(a, BLOCK, POSITION_AT as int),
        pointer_to(a, PICKED, 0),
        number_word(2),
    ]
}

/// What the lookup reads: the token and the table.
pub open spec fn look_reads(a: Args) -> ISet<Addr> {
    bytes_at(a, token_place(BLOCK)).union(bytes_at(a, table_place(TABLE)))
}

/// What the sampler reads: the position, the logits and the settings.
pub open spec fn pick_reads(a: Args) -> ISet<Addr> {
    bytes_at(a, position_place(BLOCK)).union(bytes_at(a, logits_place(LOGITS))).union(
        bytes_at(a, settings_place(BLOCK)),
    )
}

/// A kernel's one launch: on the GPU, of one thread, with no peer. The event waits for none of its
/// unit and states nothing.
pub open spec fn one_launch(e: AtomicEvent) -> bool {
    let l = e.launches[0];
    &&& e.launches.len() == 1 && l.device == DeviceId(1) && l.peer is None && l.comm is None
    &&& e.preds.len() == 0 && e.int_pre.len() == 0 && e.int_post.len() == 0 && e.writes.len() == 1
}

/// The lookup's call.
pub(crate) proof fn lemma_look_call(m: Mem, a: Args)
    requires
        kernels_placed(a),
    ensures
        one_launch(look_event()) && look_event().launches[0].digest == look_code(),
        received(look_event().launches[0], a, m) == look_words(a),
        dims_eval(m, a, look_event().launches[0].grid, unit_shape()) && dims_eval(
            m,
            a,
            look_event().launches[0].block,
            unit_shape(),
        ),
{
    let l = look_event().launches[0];
    assert(l.slots == look_slots() && l.slots.len() == 6);
    lemma_pointer_in(l, a, m, 0, BLOCK, TOKEN_AT as int);
    lemma_pointer_in(l, a, m, 1, TABLE, 0);
    lemma_pointer_in(l, a, m, 2, LOGITS, 0);
    lemma_number(l, a, m, 3, 2);
    lemma_number(l, a, m, 4, 2);
    lemma_number(l, a, m, 5, 4);
    assert(received(l, a, m).len() == 6) by {
        reveal(received);
    }
    assert(received(l, a, m) =~= look_words(a));
    lemma_ones(m, a);
}

/// The sampler's call.
pub(crate) proof fn lemma_pick_call(m: Mem, a: Args)
    requires
        kernels_placed(a),
    ensures
        one_launch(pick_event()) && pick_event().launches[0].digest == pick_code(),
        received(pick_event().launches[0], a, m) == pick_words(a),
        dims_eval(m, a, pick_event().launches[0].grid, unit_shape()) && dims_eval(
            m,
            a,
            pick_event().launches[0].block,
            unit_shape(),
        ),
{
    let l = pick_event().launches[0];
    assert(l.slots == pick_slots() && l.slots.len() == 5);
    lemma_pointer_in(l, a, m, 0, LOGITS, 0);
    lemma_pointer_in(l, a, m, 1, BLOCK, SETTINGS_AT as int);
    lemma_pointer_in(l, a, m, 2, BLOCK, POSITION_AT as int);
    lemma_pointer_in(l, a, m, 3, PICKED, 0);
    lemma_number(l, a, m, 4, 2);
    assert(received(l, a, m).len() == 5) by {
        reveal(received);
    }
    assert(received(l, a, m) =~= pick_words(a));
    lemma_ones(m, a);
}

/// The lookup's bytes.
pub(crate) proof fn lemma_look_bytes(m: Mem, a: Args)
    requires
        kernels_placed(a),
    ensures
        views_footprint(m, a, look_event().reads) == look_reads(a),
        views_write_bytes(m, a, look_event().writes) == bytes_at(a, logits_place(LOGITS)),
{
    hide(full);
    let (p, q, to) = (token_place(BLOCK), table_place(TABLE), logits_place(LOGITS));
    lemma_cells_read(m, a, p);
    lemma_cells_read(m, a, q);
    lemma_cells_read(m, a, to);
    assert(look_event().reads == seq![full(p), full(q)] && look_event().writes == seq![full(to)]);
    lemma_two_reads(m, a, full(p), full(q), bytes_at(a, p), bytes_at(a, q));
    lemma_one_write(m, a, full(to), bytes_at(a, to));
}

/// The sampler's bytes.
pub(crate) proof fn lemma_pick_bytes(m: Mem, a: Args)
    requires
        kernels_placed(a),
    ensures
        views_footprint(m, a, pick_event().reads) == pick_reads(a),
        views_write_bytes(m, a, pick_event().writes) == bytes_at(a, picked_place(PICKED)),
{
    // Hidden: 103,122 with it, 131,509 without (dearest of four seeds).
    hide(full);
    let (p, q, r, to) = (
        position_place(BLOCK),
        logits_place(LOGITS),
        settings_place(BLOCK),
        picked_place(PICKED),
    );
    lemma_cells_read(m, a, p);
    lemma_cells_read(m, a, q);
    lemma_cells_read(m, a, r);
    lemma_cells_read(m, a, to);
    let vs = seq![full(p), full(q), full(r)];
    assert(pick_event().reads == vs && pick_event().writes == seq![full(to)]);
    assert(vs.len() == 3 && vs[0] == full(p) && vs[1] == full(q) && vs[2] == full(r));
    lemma_three_reads(m, a, vs);
    lemma_one_write(m, a, full(to), bytes_at(a, to));
}

/// The lookup's buffers: block, table and logits, and it writes the logits.
pub(crate) proof fn lemma_look_buffers(b: BufferId)
    ensures
        event_touches(look_event(), b) <==> b.0 == BLOCK || b.0 == TABLE || b.0 == LOGITS,
        cells_in(look_event().writes[0].write_units, b) <==> b.0 == LOGITS,
{
    hide(full);
    let e = look_event();
    let (p, q, to) = (token_place(BLOCK), table_place(TABLE), logits_place(LOGITS));
    lemma_cells_touch(p, b);
    lemma_cells_touch(q, b);
    lemma_cells_touch(to, b);
    assert(e.reads.len() == 2 && e.reads[0] == full(p) && e.reads[1] == full(q) && e.writes.len()
        == 1 && e.writes[0] == full(to));
    if b.0 == BLOCK {
        assert(view_touches(e.reads[0], b));
    }
    if b.0 == TABLE {
        assert(view_touches(e.reads[1], b));
    }
    if b.0 == LOGITS {
        assert(view_touches(e.writes[0], b));
    }
}

/// The sampler's: logits, block and token, and it writes the token.
pub(crate) proof fn lemma_pick_buffers(b: BufferId)
    ensures
        event_touches(pick_event(), b) <==> b.0 == LOGITS || b.0 == BLOCK || b.0 == PICKED,
        cells_in(pick_event().writes[0].write_units, b) <==> b.0 == PICKED,
{
    hide(full);
    let e = pick_event();
    let (p, q, r, to) = (
        position_place(BLOCK),
        logits_place(LOGITS),
        settings_place(BLOCK),
        picked_place(PICKED),
    );
    lemma_cells_touch(p, b);
    lemma_cells_touch(q, b);
    lemma_cells_touch(r, b);
    lemma_cells_touch(to, b);
    assert(e.reads.len() == 3 && e.reads[0] == full(p) && e.reads[1] == full(q) && e.reads[2]
        == full(r) && e.writes.len() == 1 && e.writes[0] == full(to));
    if b.0 == BLOCK {
        assert(view_touches(e.reads[0], b));
    }
    if b.0 == LOGITS {
        assert(view_touches(e.reads[1], b));
    }
    if b.0 == PICKED {
        assert(view_touches(e.writes[0], b));
    }
}

} // verus!
