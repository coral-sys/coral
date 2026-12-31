//! **The arguments of the records**: each fits its plan's frame, its buffers lie apart in memory
//! that the GPU gave or that has a name, no two rows share an address, and each call receives words
//! that fit its slots.
use crate::model::*;
use crate::plans::*;
#[cfg(verus_keep_ghost)]
use crate::bytes::*;
#[cfg(verus_keep_ghost)]
use crate::ran::*;
use crate::run::*;
#[cfg(verus_keep_ghost)]
use crate::trace::*;
use coral_spec::execution::plan_verifier::*;
use coral_spec::execution::kernel_contract::*;
use coral_spec::execution::memory::*;
use coral_spec::execution::run::*;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- Frames
/// The plans' frames.
pub proof fn lemma_frames()
    ensures
        block_d().plans.len() == 3,
        forall|q: nat| q < 3 ==> (#[trigger] block_d().plans[q as int]).frame == frame_at(q),
{
    lemma_block_deployment();
}

/// A buffer is its whole allocation.
pub proof fn lemma_span(args: Args, q: nat, b: nat)
    requires
        b < buffers_of(q),
    ensures
        frame_at(q).buffers.contains_key(BufferId(b)) && frame_at(q).buffers[BufferId(b)] == (
        BufferFrame { alloc: AllocId(b), first: 0, count: 1 }),
        frame_at(q).allocs.contains_key(AllocId(b)) && frame_at(q).allocs[AllocId(b)].device
            == DeviceId(buffer_at(q, b).0),
        frame_at(q).allocs[AllocId(b)].tiles.len() == 1,
        buffer_span(args, frame_at(q), frame_at(q).buffers[BufferId(b)]) == Some(
            (0int, buffer_at(q, b).1),
        ),
{
    let f = frame_at(q);
    let t = f.allocs[AllocId(b)].tiles;
    assert(f.buffers[BufferId(b)].alloc == AllocId(b));
    assert(t =~= seq![num(buffer_at(q, b).1)]);
    reveal_with_fuel(tile_offset, 2);
    reveal_with_fuel(sum_terms, 1);
    reveal_with_fuel(sum_strides, 1);
    assert(eval_linear(args, Seq::empty(), t[0]) == Some(buffer_at(q, b).1));
}

/// The bytes of buffer `b` in record `k`, as numbers.
pub open spec fn in_buffer(k: nat, b: nat, x: Addr) -> bool {
    b < buffers_of(plan_of(k)) && x.device == base_at(k, b).device && base_at(k, b).offset
        <= x.offset < base_at(k, b).offset + buffer_at(plan_of(k), b).1
}

/// **The bytes of a buffer in a record.** A number that is no buffer's has none.
pub proof fn lemma_buffer(k: nat, b: BufferId, x: Addr)
    requires
        k < 3,
    ensures
        buffer_bytes(run_args(k), frame_at(plan_of(k)), b).contains(x) <==> in_buffer(k, b.0, x),
{
    let (a, f) = (run_args(k), frame_at(plan_of(k)));
    if b.0 < buffers_of(plan_of(k)) {
        lemma_span(a, plan_of(k), b.0);
        assert(b == BufferId(b.0));
        assert(a.base.contains_key(b) && a.base[b] == base_at(k, b.0));
    } else {
        assert(!a.base.contains_key(b));
    }
}

/// Two buffers of one record share no byte.
proof fn lemma_buffers_apart(k: nat, b: nat, c: nat, x: Addr)
    requires
        k < 3 && in_buffer(k, b, x) && in_buffer(k, c, x),
    ensures
        b == c,
{
}

/// **The arguments of record `k` fit its plan.**
pub proof fn lemma_args_ok(k: nat)
    requires
        k < 3,
    ensures
        args_ok(block_d(), plan_of(k), run_args(k)),
        writes_apart(block_d(), plan_of(k), run_args(k)),
{
    let (d, q, a, f) = (block_d(), plan_of(k), run_args(k), frame_at(plan_of(k)));
    lemma_frames();
    assert(d.plans[q as int].frame == f);
    assert forall|p: ParamId| #[trigger] f.params.contains_key(p) implies a.ints.contains_key(p)
        && f.params[p].lo <= a.ints[p] <= f.params[p].hi by {
        reveal(frame_at);
        reveal(run_args);
    }
    assert forall|b: BufferId| #[trigger] f.buffers.contains_key(b) implies b.0 < buffers_of(q) by {
        reveal(frame_at);
    }
    assert forall|b: BufferId| #[trigger] f.buffers.contains_key(b) implies {
        &&& f.allocs.contains_key(f.buffers[b].alloc) && f.buffers[b].first + f.buffers[b].count
            <= f.allocs[f.buffers[b].alloc].tiles.len()
        &&& a.base.contains_key(b) && a.base[b].device == f.allocs[f.buffers[b].alloc].device
        &&& buffer_span(a, f, f.buffers[b]) is Some && f.buffers[b].alloc == AllocId(b.0)
    } by {
        lemma_span(a, q, b.0);
        assert(b == BufferId(b.0));
        assert(a.base.contains_key(b) && a.base[b] == base_at(k, b.0)) by {
            reveal(run_args);
        }
    }
    assert forall|b1: BufferId, b2: BufferId| b1 != b2 implies #[trigger] buffer_bytes(
        a,
        f,
        b1,
    ).disjoint(#[trigger] buffer_bytes(a, f, b2)) by {
        assert forall|x: Addr| buffer_bytes(a, f, b1).contains(x) implies !buffer_bytes(
            a,
            f,
            b2,
        ).contains(x) by {
            lemma_buffer(k, b1, x);
            lemma_buffer(k, b2, x);
            if buffer_bytes(a, f, b2).contains(x) {
                lemma_buffers_apart(k, b1.0, b2.0, x);
            }
        }
    }
    reveal(writes_apart);
}

// ---------------------------------------------------------------- All records
/// Bytes of two rows have different addresses.
proof fn lemma_rows_apart(k: nat, b: nat, k2: nat, b2: nat, x: Addr, y: Addr)
    requires
        k < 3 && k2 < 3 && in_buffer(k, b, x) && in_buffer(k2, b2, y) && x.device != y.device,
    ensures
        x.offset != y.offset,
{
    assert(x.device == DeviceId(0) ==> 8192 <= x.offset < 8196 || 8960 <= x.offset);
    assert(x.device == DeviceId(1) ==> 4096 <= x.offset < 4632);
    assert(x.device == DeviceId(2) ==> 8448 <= x.offset < 8456);
    assert(y.device == DeviceId(0) ==> 8192 <= y.offset < 8196 || 8960 <= y.offset);
    assert(y.device == DeviceId(1) ==> 4096 <= y.offset < 4632);
    assert(y.device == DeviceId(2) ==> 8448 <= y.offset < 8456);
}

/// The memory that the GPU gave.
proof fn lemma_memory_given()
    ensures
        block_run().given == seq![
            (DeviceId(1), 4096int, 256nat),
            (DeviceId(1), 4352int, 256nat),
            (DeviceId(1), 4608int, 24nat),
        ],
{
    reveal(block_run);
}

/// A GPU buffer is one range that the GPU gave, and starts at a multiple of 256.
proof fn lemma_gpu_buffer(k: nat, b: nat)
    requires
        k < 3 && b < 3,
    ensures
        in_one_allocation(
            block_run(),
            DeviceId(1),
            base_at(k, b).offset,
            base_at(k, b).offset + buffer_at(plan_of(k), b).1,
        ),
        base_at(k, b).device == DeviceId(1) && base_at(k, b).offset % 256 == 0,
{
    reveal(in_one_allocation);
    assert(block_run().given == seq![
        (DeviceId(1), 4096int, 256nat),
        (DeviceId(1), 4352int, 256nat),
        (DeviceId(1), 4608int, 24nat),
    ]) by {
        lemma_memory_given();
    }
    assert(block_run().given[(b as int + 2) % 3].0 == DeviceId(1));
}

/// **The run's arguments are right.**
pub proof fn lemma_steps_args()
    ensures
        invocations_args_ok(block_d(), block_run()),
{
    let (d, r) = (block_d(), block_run());
    lemma_records();
    lemma_frames();
    assert forall|k: int| 0 <= k < 3 implies invocation_args_ok(d, #[trigger] r.invocations[k]) by {
        lemma_args_ok(k as nat);
        assert(r.invocations[k] == run_invocation(k as nat));
        assert forall|u: int| 0 <= u < r.invocations[k].units.len() implies (
        #[trigger] r.invocations[k].units[u]).events.len() == contract_of(
            d,
            r.invocations[k].plan,
            u,
        ).events.len() by {
            let j = lemma_in_run(k, u, 0);
            lemma_unit_contract(j);
            lemma_contract(contract_no(j));
        }
    }
    assert(addresses_apart(d, r)) by {
        reveal(addresses_apart);
        assert forall|k: int, k2: int, b: BufferId, b2: BufferId, x: Addr, y: Addr|
            0 <= k < r.invocations.len() && 0 <= k2 < r.invocations.len()
                && #[trigger] buffer_bytes(
                r.invocations[k].args,
                d.plans[r.invocations[k].plan as int].frame,
                b,
            ).contains(x) && #[trigger] buffer_bytes(
                r.invocations[k2].args,
                d.plans[r.invocations[k2].plan as int].frame,
                b2,
            ).contains(y) && x.device != y.device implies x.offset != y.offset by {
            assert(r.invocations[k] == run_invocation(k as nat) && r.invocations[k2]
                == run_invocation(k2 as nat));
            lemma_buffer(k as nat, b, x);
            lemma_buffer(k2 as nat, b2, y);
            lemma_rows_apart(k as nat, b.0, k2 as nat, b2.0, x, y);
        }
    }
    assert(buffers_aligned_in_allocations(d, r)) by {
        reveal(buffers_aligned_in_allocations);
        assert forall|k: int| 0 <= k < 3 implies bases_aligned(
            #[trigger] r.invocations[k].args,
            d.plans[r.invocations[k].plan as int].frame,
            d.devices,
        ) by {
            assert(r.invocations[k] == run_invocation(k as nat));
            lemma_aligned(k as nat);
        }
        assert forall|k: int, b: BufferId|
            0 <= k < 3 && #[trigger] is_placed_device_buffer(d, r, k, b) implies ({
            let f = d.plans[r.invocations[k].plan as int].frame;
            let args = r.invocations[k].args;
            let (a, e) = buffer_span(args, f, f.buffers[b])->Some_0;
            in_one_allocation(
                r,
                args.base[b].device,
                args.base[b].offset,
                args.base[b].offset + (e - a),
            )
        }) by {
            assert(r.invocations[k] == run_invocation(k as nat));
            lemma_given(k as nat, b);
        }
    }
}

/// The row of buffer `b` of plan `q`.
pub proof fn lemma_buffer_row(q: nat, b: nat)
    requires
        q < 3 && b < buffers_of(q),
    ensures
        buffer_device(block_d().plans[q as int].frame, BufferId(b)) == DeviceId(buffer_at(q, b).0),
{
    lemma_frames();
    lemma_span(arbitrary(), q, b);
}

/// A buffer of a record that is on no host row is one of the first three.
proof fn lemma_on_gpu(k: nat, b: BufferId)
    requires
        k < 3 && frame_at(plan_of(k)).buffers.contains_key(b),
        !is_host(
            block_d().devices,
            frame_at(plan_of(k)).allocs[frame_at(plan_of(k)).buffers[b].alloc].device,
        ),
    ensures
        b.0 < 3 && run_args(k).base.contains_key(b) && run_args(k).base[b] == base_at(k, b.0),
        buffer_span(run_args(k), frame_at(plan_of(k)), frame_at(plan_of(k)).buffers[b]) == Some(
            (0int, buffer_at(plan_of(k), b.0).1),
        ),
{
    lemma_block_deployment();
    assert(b == BufferId(b.0));
    assert(b.0 < buffers_of(plan_of(k)));
    lemma_span(run_args(k), plan_of(k), b.0);
}

proof fn lemma_aligned(k: nat)
    requires
        k < 3,
    ensures
        bases_aligned(run_args(k), frame_at(plan_of(k)), block_d().devices),
{
    reveal(bases_aligned);
    let (a, f) = (run_args(k), frame_at(plan_of(k)));
    assert forall|b: BufferId|
        #![trigger a.base[b]]
        f.buffers.contains_key(b) && f.allocs.contains_key(f.buffers[b].alloc) && !is_host(
            block_d().devices,
            f.allocs[f.buffers[b].alloc].device,
        ) && a.base.contains_key(b) implies a.base[b].offset % 256 == 0 by {
        lemma_on_gpu(k, b);
        lemma_gpu_buffer(k, b.0);
    }
}

proof fn lemma_given(k: nat, b: BufferId)
    requires
        k < 3 && frame_at(plan_of(k)).buffers.contains_key(b),
        !is_host(
            block_d().devices,
            frame_at(plan_of(k)).allocs[frame_at(plan_of(k)).buffers[b].alloc].device,
        ),
    ensures
        ({
            let (a, e) = buffer_span(
                run_args(k),
                frame_at(plan_of(k)),
                frame_at(plan_of(k)).buffers[b],
            )->Some_0;
            let base = run_args(k).base[b];
            in_one_allocation(block_run(), base.device, base.offset, base.offset + (e - a))
        }),
{
    lemma_on_gpu(k, b);
    lemma_gpu_buffer(k, b.0);
}

// ---------------------------------------------------------------- What the calls received
/// Slot `s` receives a word that fits, at the arguments of record `k`.
spec fn slot_fits(s: ArgSlot, k: nat) -> bool {
    match s {
        ArgSlot::Ptr { buffer, offset } => buffer.0 < buffers_of(plan_of(k)) && exists|
            part: BlockPart,
        | #[trigger]
            part_offset(part) == offset && (part is Whole || k > 0),
        ArgSlot::Scalar { value, width } => value.words.len() == 0
            && value.linear.stride_terms.len() == 0 && ((value.linear.terms.len() == 0 && width == 8
            && 0 <= value.linear.constant <= 24) || (k > 0 && width == 4 && (value == plain(par(1))
            || value == plain(par(2))))),
        ArgSlot::Null => true,
    }
}

spec fn part_offset(part: BlockPart) -> Affine {
    plain(lin(0, part_terms(part)))
}

proof fn lemma_ptr_fits(w: SlotWord, x: Addr)
    requires
        w == SlotWord::Ptr(Some(x)) && 0 <= x.offset <= 9984,
    ensures
        slot_word_valid(w),
{
    reveal(slot_word_valid);
}

/// A pointer to the start of a value receives the buffer's first byte.
proof fn lemma_ptr_word(k: nat, m: Mem, l: Launch, i: int, b: BufferId, part: BlockPart)
    requires
        k < 3 && b.0 < buffers_of(plan_of(k)) && (part is Whole || k > 0),
        0 <= i < l.slots.len() && l.slots[i] == (ArgSlot::Ptr {
            buffer: b,
            offset: part_offset(part),
        }),
    ensures
        received(l, run_args(k), m)[i] == SlotWord::Ptr(Some(base_at(k, b.0))),
{
    let a = run_args(k);
    reveal(received);
    assert(at_first_buffer_part(a, part));
    reveal_with_fuel(sum_terms, 1);
    let none = Seq::<(int, Var)>::empty();
    lemma_offset(m, a, Seq::empty(), none, part);
    assert(none + part_terms(part) =~= part_terms(part));
    assert(a.base.contains_key(b) && a.base[b] == base_at(k, b.0));
    assert(base_at(k, b.0) == (Addr { device: a.base[b].device, offset: a.base[b].offset + 0 }));
}

proof fn lemma_base_small(k: nat, b: nat)
    ensures
        0 <= base_at(k, b).offset <= 9984,
{
}

/// A term without words is its linear part.
proof fn lemma_plain_words(m: Mem, a: Args, x: Linear)
    ensures
        eval_affine(m, a, Seq::empty(), plain(x)) == eval_linear(a, Seq::empty(), x),
{
    reveal_with_fuel(sum_words, 1);
}

/// A number receives itself, and fits its slot.
proof fn lemma_scalar_word(k: nat, m: Mem, l: Launch, i: int, value: Affine, width: nat)
    requires
        k < 3 && 0 <= i < l.slots.len() && l.slots[i] == (ArgSlot::Scalar { value, width })
            && slot_fits(l.slots[i], k),
    ensures
        slot_word_valid(received(l, run_args(k), m)[i]),
{
    let a = run_args(k);
    lemma_plain_words(m, a, value.linear);
    assert(value.words =~= seq![] && value == plain(value.linear));
    if value.linear.terms.len() == 0 {
        reveal_with_fuel(sum_terms, 1);
        reveal_with_fuel(sum_strides, 1);
        assert(eval_linear(a, Seq::empty(), value.linear) == Some(value.linear.constant));
    } else {
        assert(a.ints.contains_key(ParamId(1)) && a.ints.contains_key(ParamId(2)));
        lemma_param_term_value(a, 1);
        lemma_param_term_value(a, 2);
        assert(eval_linear(a, Seq::empty(), value.linear) == Some(1int) || eval_linear(
            a,
            Seq::empty(),
            value.linear,
        ) == Some(0int));
    }
    assert(received(l, a, m)[i] == SlotWord::Scalar(eval_affine(m, a, Seq::empty(), value), width))
        by {
        reveal(received);
    }
    reveal(slot_word_valid);
}

proof fn lemma_slot_word(s: ArgSlot, k: nat, m: Mem, l: Launch, i: int)
    requires
        k < 3 && slot_fits(s, k) && 0 <= i < l.slots.len() && l.slots[i] == s,
    ensures
        slot_word_valid(received(l, run_args(k), m)[i]),
{
    match s {
        ArgSlot::Ptr { buffer, offset } => {
            let part = choose|part: BlockPart| #[trigger]
                part_offset(part) == offset && (part is Whole || k > 0);
            lemma_ptr_word(k, m, l, i, buffer, part);
            lemma_base_small(k, buffer.0);
            lemma_ptr_fits(received(l, run_args(k), m)[i], base_at(k, buffer.0));
        },
        ArgSlot::Scalar { value, width } => {
            lemma_scalar_word(k, m, l, i, value, width);
        },
        ArgSlot::Null => {
            reveal(received);
            reveal(slot_word_valid);
        },
    }
}

/// Dimensions that are one, evaluated.
proof fn lemma_ones(m: Mem, a: Args, dims: Seq<Affine>)
    requires
        forall|g: int| 0 <= g < dims.len() ==> #[trigger] dims[g] == plain(num(1)),
    ensures
        dims_eval(m, a, dims, ones(dims)),
{
    lemma_num(a, 1);
    assert(eval_linear(a, Seq::empty(), num(1)) == Some(1int));
    reveal_with_fuel(sum_words, 1);
}

/// A copy's slots fit: two pointers and a count of bytes.
proof fn lemma_copy_slots(j: nat)
    requires
        j < 7 && j != 4 && j != 6,
    ensures
        forall|i: int|
            0 <= i < launch_at(j).slots.len() ==> slot_fits(
                #[trigger] launch_at(j).slots[i],
                event_ref(j).step,
            ),
{
    let c = copy_at(contract_no(j));
    lemma_copy_event(c);
    lemma_copy_places(j);
    assert(part_offset(c.src.1) == plain(lin(0, part_terms(c.src.1))));
    assert(part_offset(c.dst.1) == plain(lin(0, part_terms(c.dst.1))));
    assert(0 <= c.n <= 24);
}

/// The round's slots fit; the host's read has none.
proof fn lemma_own_slots(j: nat)
    requires
        j == 4 || j == 6,
    ensures
        forall|i: int|
            0 <= i < launch_at(j).slots.len() ==> slot_fits(
                #[trigger] launch_at(j).slots[i],
                event_ref(j).step,
            ),
{
    lemma_own_calls();
    assert(part_offset(BlockPart::Whole) == plain(lin(0, part_terms(BlockPart::Whole))));
    assert(part_offset(BlockPart::RequestPart) == plain(
        lin(0, part_terms(BlockPart::RequestPart)),
    ));
}

/// The slots of event `j`'s launch.
proof fn lemma_slots(j: nat)
    requires
        j < 7,
    ensures
        forall|i: int|
            0 <= i < launch_at(j).slots.len() ==> slot_fits(
                #[trigger] launch_at(j).slots[i],
                event_ref(j).step,
            ),
        dims_one(launch_at(j)),
{
    lemma_contract(contract_no(j));
    if j == 4 || j == 6 {
        lemma_own_slots(j);
    } else {
        lemma_copy_slots(j);
    }
}

/// **The call of event `j` received what its launch gets**, and every word fits.
pub proof fn lemma_sent(j: nat)
    requires
        j < 7,
    ensures
        calls_match_launches(
            block_d(),
            block_run(),
            event_ref(j),
            DeviceId(event_row(j)),
            seq![sent_at(j)],
        ),
{
    let (d, r, e) = (block_d(), block_run(), event_ref(j));
    let (l, k) = (launch_at(j), e.step);
    lemma_event(j);
    lemma_records();
    lemma_slots(j);
    lemma_one_launch(l);
    reveal(sent_at);
    assert(run_event(j).m0 == run_mem(j)) by {
        reveal(run_event);
    }
    assert(r.invocations[k as int].units[e.unit as int].events[0].m0 == run_mem(j)) by {
        assert(run_invocation(k).units[e.unit as int].events[0] == run_event(event_no(k, e.unit)));
        assert(event_no(k, e.unit) == j);
    }
    assert(slot_words_valid(received(l, run_args(k), run_mem(j)))) by {
        reveal(slot_words_valid);
        assert(received(l, run_args(k), run_mem(j)).len() == l.slots.len()) by {
            reveal(received);
        }
        assert forall|i: int| 0 <= i < l.slots.len() implies slot_word_valid(
            #[trigger] received(l, run_args(k), run_mem(j))[i],
        ) by {
            lemma_slot_word(l.slots[i], k, run_mem(j), l, i);
        }
    }
    assert(sent_matches(d, r, e, 0, sent_at(j))) by {
        reveal(sent_matches);
        lemma_ones(run_mem(j), run_args(k), l.grid);
        lemma_ones(run_mem(j), run_args(k), l.block);
        assert(event_of(d, r, e).launches[0] == l);
    }
    reveal(calls_match_launches);
}

} // verus!
