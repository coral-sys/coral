//! **What each of the seven calls touches**: its buffers, by number and in bytes, on which rows it
//! runs, and which two calls meet.
use crate::{data::*, views::*};
use coral_spec::execution::plan_verifier::*;
use coral_spec::execution::kernel_contract::*;
use coral_spec::execution::memory::{*, View};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::event_writes_buffer;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::meet_proof::{lemma_events_meet_sym, lemma_tile_meets};
use vstd::prelude::*;

verus! {

/// Call `c` reads buffer `b`.
pub open spec fn reads_buffer(c: nat, b: nat) -> bool {
    exists|p: nat| p < n_reads(c) && #[trigger] read_at(c, p).buf == b
}

/// Call `c` writes buffer `b`.
pub open spec fn writes_buffer(c: nat, b: nat) -> bool {
    c < 6 && output_at(c).buf == b
}

/// Call `c` uses buffer `b`.
pub open spec fn uses(c: nat, b: nat) -> bool {
    reads_buffer(c, b) || writes_buffer(c, b)
}

/// A place's view touches its buffer alone, writes it if the place is written, and loads no word.
pub proof fn lemma_view_buffer(p: TensorPlace, b: BufferId)
    ensures
        view_touches(view_of(p), b) <==> b.0 == p.buf,
        cells_in(view_of(p).cells, b) <==> b.0 == p.buf,
        cells_in(view_of(p).write_units, b) <==> p.written && b.0 == p.buf,
        !view_loads(view_of(p), b),
{
    let v = view_of(p);
    assert(!affine_uses_buffer(cell_of(p).offset, b));
    assert(v.cells[0] == cell_of(p));
    if p.written {
        assert(v.write_units[0] == cell_of(p));
    }
    if b.0 == p.buf {
        assert(BufferId(p.buf) == b);
        assert(v.cells[0].buffer == b);
        assert(cells_touch(v.cells, b));
    }
}

/// The reads of a call, one by one.
pub proof fn lemma_reads(c: nat, k: int)
    requires
        c < n_calls(),
        0 <= k < n_reads(c),
    ensures
        call(c).reads.len() == n_reads(c) && call(c).reads[k] == view_of(read_at(c, k as nat)),
{
}

/// **Which buffers a call touches**, and that it accesses each of them.
pub proof fn lemma_touches(c: nat, b: BufferId)
    requires
        c < n_calls(),
    ensures
        event_touches(call(c), b) <==> uses(c, b.0),
        event_accesses(call(c), b) <==> uses(c, b.0),
        !event_states(call(c), b),
        (exists|k: int|
            0 <= k < call(c).writes.len() && cells_in(#[trigger] call(c).writes[k].write_units, b))
            <==> writes_buffer(c, b.0),
{
    let e = call(c);
    reveal(event_accesses);
    assert forall|k: int| 0 <= k < e.reads.len() implies (view_touches(#[trigger] e.reads[k], b)
        <==> b.0 == read_at(c, k as nat).buf) && (cells_in(e.reads[k].cells, b) <==> b.0 == read_at(
        c,
        k as nat,
    ).buf) && !view_loads(e.reads[k], b) by {
        lemma_view_buffer(read_at(c, k as nat), b);
    }
    if c < 6 {
        lemma_view_buffer(output_at(c), b);
        lemma_places(c, 0);
        assert(e.writes[0] == view_of(output_at(c)));
    }
    if reads_buffer(c, b.0) {
        let p = choose|p: nat| p < n_reads(c) && #[trigger] read_at(c, p).buf == b.0;
        assert(view_touches(e.reads[p as int], b));
        assert(cells_in(e.reads[p as int].cells, b));
    }
    if writes_buffer(c, b.0) {
        assert(view_touches(e.writes[0], b));
        assert(cells_in(e.writes[0].write_units, b));
    }
}

/// A buffer that a call uses is in the frame, on the call's row or on its peer's.
pub proof fn lemma_uses(c: nat, b: nat)
    requires
        c < n_calls() && uses(c, b),
    ensures
        b < n_buffers(),
        home(b) == row_of(c) || c == 5 && home(b) == host(),
        writes_buffer(c, b) ==> !reads_buffer(c, b),
{
    if reads_buffer(c, b) {
        let p = choose|p: nat| p < n_reads(c) && #[trigger] read_at(c, p).buf == b;
        lemma_places(c, p);
    }
    if c < 6 {
        lemma_places(c, 0);
        assert forall|p: nat| p < n_reads(c) implies #[trigger] read_at(c, p).buf != output_at(
            c,
        ).buf by {}
    }
}

/// **The bytes of a call**: it writes its output's buffer, reads only the buffers it uses, and
/// loads no index word, at every memory.
pub proof fn lemma_event_bytes(c: nat, m: Mem, args: Args)
    requires
        c < n_calls() && placed(args),
    ensures
        views_write_bytes(m, args, call(c).writes) == if c < 6 {
            bytes_of(args, output_at(c).buf)
        } else {
            ISet::<Addr>::empty()
        },
        forall|x: Addr| #[trigger]
            views_footprint(m, args, call(c).reads).contains(x) <==> exists|p: nat|
                p < n_reads(c) && #[trigger] bytes_of(args, read_at(c, p).buf).contains(x),
        views_index_words(args, call(c).reads) == ISet::<Addr>::empty() && views_index_words(
            args,
            call(c).writes,
        ) == ISet::<Addr>::empty(),
        views_defined(m, args, call(c).reads) && views_defined(m, args, call(c).writes),
{
    let e = call(c);
    assert forall|k: int| 0 <= k < e.reads.len() implies {
        &&& view_footprint(m, args, #[trigger] e.reads[k]) == bytes_of(
            args,
            read_at(c, k as nat).buf,
        )
        &&& view_index_words(args, e.reads[k]) == ISet::<Addr>::empty()
        &&& view_defined(m, args, e.reads[k])
    } by {
        lemma_places(c, k as nat);
        lemma_view_bytes(m, args, read_at(c, k as nat));
    }
    if c < 6 {
        lemma_places(c, 0);
        lemma_view_bytes(m, args, output_at(c));
        assert(e.writes[0] == view_of(output_at(c)));
        assert forall|x: Addr| #[trigger]
            views_write_bytes(m, args, e.writes).contains(x) <==> bytes_of(
                args,
                output_at(c).buf,
            ).contains(x) by {
            if bytes_of(args, output_at(c).buf).contains(x) {
                assert(view_write_bytes(m, args, e.writes[0]).contains(x));
            }
        }
        assert(views_write_bytes(m, args, e.writes) =~= bytes_of(args, output_at(c).buf));
    } else {
        assert(views_write_bytes(m, args, e.writes) =~= ISet::<Addr>::empty());
    }
    assert forall|x: Addr| #[trigger]
        views_footprint(m, args, e.reads).contains(x) <==> exists|p: nat|
            p < n_reads(c) && #[trigger] bytes_of(args, read_at(c, p).buf).contains(x) by {
        if views_footprint(m, args, e.reads).contains(x) {
            let k = choose|k: int|
                0 <= k < e.reads.len() && #[trigger] view_footprint(m, args, e.reads[k]).contains(
                    x,
                );
            assert(bytes_of(args, read_at(c, k as nat).buf).contains(x));
        }
        if exists|p: nat|
            p < n_reads(c) && #[trigger] bytes_of(args, read_at(c, p).buf).contains(x) {
            let p = choose|p: nat|
                p < n_reads(c) && #[trigger] bytes_of(args, read_at(c, p).buf).contains(x);
            assert(view_footprint(m, args, e.reads[p as int]).contains(x));
        }
    }
    assert(views_index_words(args, e.reads) =~= ISet::<Addr>::empty());
    assert(views_index_words(args, e.writes) =~= ISet::<Addr>::empty());
}

/// A call states no fact and has no predecessor, so what it states reads nothing.
pub proof fn lemma_no_facts(c: nat, m: Mem, args: Args)
    ensures
        call(c).int_pre.len() == 0 && call(c).int_post.len() == 0 && call(c).preds.len() == 0,
        asserts_footprint(m, args, call(c).int_pre) == ISet::<Addr>::empty() && asserts_footprint(
            m,
            args,
            call(c).int_post,
        ) == ISet::<Addr>::empty(),
        ints_hold(call(c).int_pre, m, args) && ints_hold(call(c).int_post, m, args),
{
}

/// The one launch of a call.
pub proof fn lemma_launch(c: nat)
    requires
        c < n_calls(),
    ensures
        call(c).launches.len() == 1 && call(c).launches[0] == launch_of(c),
        forall|x: DeviceId| #[trigger] launched_on(call(c), x) <==> x == row_of(c),
        forall|x: DeviceId| #[trigger]
            may_touch(call(c), x) <==> x == row_of(c) || c == 5 && x == host(),
{
}

/// **Two calls of which one writes a buffer that the other uses meet.**
pub proof fn lemma_meet(c: nat, c2: nat, b: nat)
    requires
        c < n_calls() && c2 < n_calls() && c != c2,
        writes_buffer(c, b) && uses(c2, b),
    ensures
        events_meet(frame(), call(c), call(c2)) && events_meet(frame(), call(c2), call(c)),
{
    lemma_launch(c);
    lemma_launch(c2);
    lemma_uses(c, b);
    lemma_uses(c2, b);
    lemma_touches(c, BufferId(b));
    lemma_touches(c2, BufferId(b));
    let x = home(b);
    assert(share_card(call(c), call(c2))) by {
        reveal(share_card);
        assert((launched_on(call(c), x) && may_touch(call(c2), x)) || (launched_on(call(c2), x)
            && may_touch(call(c), x)));
    }
    assert(event_writes_buffer(call(c), BufferId(b))) by {
        reveal(event_writes_buffer);
    }
    assert(tiles_meet(frame(), BufferId(b), BufferId(b))) by {
        reveal(tiles_meet);
        assert(frame().buffers.contains_key(BufferId(b)));
    }
    lemma_tile_meets(frame(), call(c), call(c2), BufferId(b), BufferId(b));
    lemma_events_meet_sym(frame(), call(c), call(c2));
}

/// Every pointer of a call points into a buffer that it uses, and each buffer that it uses is
/// handed to it.
pub proof fn lemma_slots(c: nat)
    requires
        c < 6,
    ensures
        forall|s: int|
            0 <= s < slots_of(c).len() ==> match #[trigger] slots_of(c)[s] {
                ArgSlot::Ptr { buffer, offset } => uses(c, buffer.0) && offset == flat(
                    constant_linear(0),
                ),
                ArgSlot::Scalar { value, width } => value == flat(constant_linear(1)) && width == 8,
                ArgSlot::Null => false,
            },
        forall|b: nat| #[trigger]
            uses(c, b) ==> exists|s: int|
                0 <= s <= n_in(c) && slots_of(c)[s] == (ArgSlot::Ptr {
                    buffer: BufferId(b),
                    offset: flat(constant_linear(0)),
                }),
        slots_of(c).len() == n_in(c) + if c == 5 {
            2int
        } else {
            1
        },
{
    assert forall|s: int| 0 <= s < slots_of(c).len() implies match #[trigger] slots_of(c)[s] {
        ArgSlot::Ptr { buffer, offset } => uses(c, buffer.0) && offset == flat(constant_linear(0)),
        ArgSlot::Scalar { value, width } => value == flat(constant_linear(1)) && width == 8,
        ArgSlot::Null => false,
    } by {
        if s < n_in(c) {
            assert(read_at(c, s as nat).buf == handed(c, s as nat));
            assert(reads_buffer(c, handed(c, s as nat)));
        } else if s == n_in(c) {
            assert(writes_buffer(c, handed(c, s as nat)));
        }
    }
    assert forall|b: nat| #[trigger] uses(c, b) implies exists|s: int|
        0 <= s <= n_in(c) && slots_of(c)[s] == (ArgSlot::Ptr {
            buffer: BufferId(b),
            offset: flat(constant_linear(0)),
        }) by {
        if reads_buffer(c, b) {
            let p = choose|p: nat| p < n_reads(c) && #[trigger] read_at(c, p).buf == b;
            assert(slots_of(c)[p as int] == (ArgSlot::Ptr {
                buffer: BufferId(b),
                offset: flat(constant_linear(0)),
            }));
        } else {
            assert(slots_of(c)[n_in(c) as int] == (ArgSlot::Ptr {
                buffer: BufferId(b),
                offset: flat(constant_linear(0)),
            }));
        }
    }
}

} // verus!
