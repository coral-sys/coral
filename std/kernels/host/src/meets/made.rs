//! **A run of a host kernel that makes bytes meets its contract.** The contract is a slice's
//! (`host_slice_spec`): one host launch that reads the whole weight and writes one run of it, a
//! byte an element. Only the body's operator is another, and the launch says behind the slice's
//! words how the bytes are made (`HostSliceSpec::more`).
//!
//! The number format says what a byte is worth. In the one that is read it is its own number or
//! none (`reads_bytes_or_none`), because a file's format may leave bytes out, and a weight with
//! such a byte has no value. In the one that is written each byte that the kernel makes of a weight
//! with a value is its own number (`reads_made`): every byte is, or the bytes are stored scales, 1
//! to 12, and the file's format has no byte that is no scale. So a card's kernel may read them in a
//! format that has those twelve alone. A slice needs no such condition: it writes the bytes that it
//! reads, in the same format, and equal bytes are equal numbers in any format.
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use {
    super::{
        dst_addr, dst_flat, dst_view, elem_cell, element_point, flat_view, host_slice_spec,
        host_touched, lemma_event, lemma_flat_cell, lemma_flat_point, lemma_inputs,
        lemma_meets_one, lemma_one_cell, lemma_one_event, lemma_run_basics, lemma_shape, src_addr,
        src_flat, src_view, Flat, HostSliceSpec,
    },
    crate::slice::{lemma_cuts_inside, HostSlice},
    coral_op_dense::sections::section_taken,
    coral_format_tensor::bounded::u8_within,
    coral_op_quant::experts::{is_scale, scales_ok, SCALES},
    coral_op_quant::humming::card_scales::{
        lemma_scales_taken_alike, scales_of, taken_scales, Fp4Scales,
    },
    coral_graph_ir::plugin::op::OpSpec,
    coral_op_quant::humming::tiled::tiles_of,
    coral_op_quant::humming::tiles::whole_tiles,
    coral_op_quant::humming::written::numbers,
    coral_spec::execution::kernel_contract::*,
    coral_spec::model::eval::{CodecId, Scalar, Sem, Tensor},
    coral_spec::execution::memory::*,
    vstd::arithmetic::{
        div_mod::lemma_fundamental_div_mod,
        mul::{lemma_mul_basics, lemma_mul_is_commutative},
    },
};

verus! {

/// The bytes of one matrix. `made` are the words of the launch: 0, rows and columns for FP4 codes
/// in tiles; 1, rows, scales a row and the shift for their scales.
// verus-lint: allow(no-new-open-spec): how a launch's words are read
pub open spec fn matrix_bytes(made: Seq<nat>) -> nat {
    if made[0] == 0 {
        made[1] * made[2] / 2
    } else {
        made[1] * made[2]
    }
}

/// The words of `coral/fp4-scales` for one matrix alone: what the operator asks of rows, scales and
/// shift it asks here.
// verus-lint: allow(no-new-open-spec): how a launch's words are read
pub open spec fn one_scales_row(made: Seq<nat>) -> Seq<nat> {
    seq![made[1], made[2], 1, 0, 1, made[3]]
}

/// **The words say how whole matrices are made**, and the slice is one run of them, a byte an
/// element.
#[verifier::opaque]
pub open spec fn made_ok(made: Seq<nat>, s: HostSlice) -> bool {
    let (one, run) = (matrix_bytes(made), s.cuts()[0]);
    &&& s.wf() && s.rows == 1 && s.width == 1 && s.runs@.len() == 1
    &&& (made.len() == 3 && made[0] == 0 && whole_tiles(made[1], made[2])) || (made.len() == 4
        && made[0] == 1 && Fp4Scales::wf(one_scales_row(made)))
    &&& one >= 1 && run.first % one == 0 && run.count % one == 0
}

/// **What the kernel makes of the weight `t`**: the matrices of the run, each as the words say.
#[verifier::opaque]
pub open spec fn made_value(made: Seq<nat>, s: HostSlice, t: Tensor) -> Tensor {
    let (one, run) = (matrix_bytes(made), s.cuts()[0]);
    let (from, count) = ((run.first / one) as int, run.count / one);
    if made[0] == 0 {
        tiles_of(t, made[1], made[2], from, count * one)
    } else {
        scales_of(t, made[1], made[2], from, made[3], count * one)
    }
}

/// **The plan's op row `u.op` means what the kernel makes**, for every weight of its size.
#[verifier::opaque]
pub open spec fn op_makes(sem: Sem, u: HostSliceSpec) -> bool {
    u.op matches Some(op) && forall|t: Tensor|
        t.len() == u.slice.whole() ==> (sem.policy.rel)(
            op,
            seq![seq![t]],
            #[trigger] made_value(u.more, u.slice, t),
        )
}

/// The number format `codec` reads a byte as its own number.
#[verifier::opaque]
pub open spec fn reads_bytes(sem: Sem, codec: CodecId) -> bool {
    forall|b: u8| #[trigger]
        (sem.codecs.decode)(codec, 0, seq![seq![b]]) == Scalar::Finite(b as real)
}

/// The number format `codec` reads a byte as its own number, or as none.
#[verifier::opaque]
pub open spec fn reads_bytes_or_none(sem: Sem, codec: CodecId) -> bool {
    forall|b: u8|
        (#[trigger] (sem.codecs.decode)(codec, 0, seq![seq![b]])) matches Scalar::Finite(x) ==> x
            == b as real
}

/// The number format `codec` reads the bytes from `least` to `most` as their own numbers, and no
/// other byte as one.
#[verifier::opaque]
pub open spec fn reads_between(sem: Sem, codec: CodecId, least: nat, most: nat) -> bool {
    forall|b: u8| #[trigger]
        (sem.codecs.decode)(codec, 0, seq![seq![b]]) == u8_within(least, most, b)
}

/// The number format `codec` has no number for a byte that is no scale (`is_scale`).
#[verifier::opaque]
pub open spec fn names_scales(sem: Sem, codec: CodecId, shift: nat) -> bool {
    forall|b: u8|
        (#[trigger] (sem.codecs.decode)(codec, 0, seq![seq![b]])) is Finite ==> is_scale(
            b as int,
            shift,
        )
}

/// The number format `codec` reads each stored scale, 1 to `SCALES`, as its own number.
#[verifier::opaque]
pub open spec fn reads_scales(sem: Sem, codec: CodecId) -> bool {
    forall|b: u8|
        1 <= b <= SCALES ==> #[trigger] (sem.codecs.decode)(codec, 0, seq![seq![b]])
            == Scalar::Finite(b as real)
}

/// **The format of the part reads each byte that the kernel makes of a weight with a value as its
/// own number**: it reads every byte so, or the kernel makes stored scales, the weight's format has
/// scales alone, and that of the part has the stored ones.
#[verifier::opaque]
pub open spec fn reads_made(sem: Sem, u: HostSliceSpec) -> bool {
    reads_bytes(sem, u.out_codec) || (u.more.len() == 4 && u.more[0] == 1 && names_scales(
        sem,
        u.codec,
        u.more[3],
    ) && reads_scales(sem, u.out_codec))
}

/// A format of the bytes between two bounds reads a byte as its own number or as none.
pub proof fn lemma_between_or_none(sem: Sem, codec: CodecId, least: nat, most: nat)
    requires
        reads_between(sem, codec, least, most),
    ensures
        reads_bytes_or_none(sem, codec),
{
    reveal(reads_between);
    reveal(reads_bytes_or_none);
}

/// **Two formats of bytes between bounds do for stored scales**: `of`, the weight's, has scales
/// alone, and `to`, the part's, has all of 1 to `SCALES`.
pub proof fn lemma_between_made(sem: Sem, u: HostSliceSpec, of: (nat, nat), to: (nat, nat))
    requires
        reads_between(sem, u.codec, of.0, of.1),
        reads_between(sem, u.out_codec, to.0, to.1),
        u.more.len() == 4 && u.more[0] == 1,
        u.more[3] < of.0 && of.1 <= u.more[3] + SCALES,
        to.0 <= 1 && SCALES <= to.1,
    ensures
        reads_made(sem, u),
{
    reveal(reads_between);
    reveal(names_scales);
    reveal(reads_scales);
    reveal(reads_made);
}

/// The bytes of the whole weight at memory `m`.
// verus-lint: allow(bytes): a weight's bytes, as the core memory model's Mem.bytes holds them
pub closed spec fn weight_bytes(u: HostSliceSpec, args: Args, m: Mem) -> Seq<u8> {
    Seq::new(u.slice.whole(), |i: int| m.bytes[src_addr(u, args, i)])
}

/// The bytes of the part at memory `m`.
// verus-lint: allow(bytes): a weight's bytes, as the core memory model's Mem.bytes holds them
pub closed spec fn part_bytes(u: HostSliceSpec, args: Args, m: Mem) -> Seq<u8> {
    Seq::new(u.slice.part(), |y: int| m.bytes[dst_addr(u, args, y)])
}

/// The body value that a run of `u` has: what the kernel makes of the decoded weight.
pub closed spec fn host_made_body(sem: Sem, u: HostSliceSpec, m0: Mem, args: Args) -> IMap<
    (int, int),
    Tensor,
> {
    match item_inputs(sem.codecs, m0, args, host_slice_spec(u), 0) {
        Some(ins) => IMap::empty().insert((0int, 0int), made_value(u.more, u.slice, ins[0][0])),
        None => IMap::empty(),
    }
}

/// **A run of unit `u`**: it touched the weight and the part alone; at exit the part's bytes are
/// there, and are the numbers that the kernel makes of the weight's.
#[verifier::opaque]
pub open spec fn host_made_run(sem: Sem, u: HostSliceSpec, ev: UnitEvent) -> bool {
    let (args, m0, m1) = (ev.args, ev.events[0].m0, ev.events[0].m1);
    &&& host_touched(u, ev)
    &&& forall|y: int|
        0 <= y < u.slice.part() ==> #[trigger] m1.bytes.contains_key(dst_addr(u, args, y))
    &&& numbers(part_bytes(u, args, m1)) == made_value(
        u.more,
        u.slice,
        numbers(weight_bytes(u, args, m0)),
    )
    &&& ev.body_values == host_made_body(sem, u, m0, args)
}

/// The run is `count` bytes of `columns`, and a whole number of matrices.
pub proof fn lemma_made_sizes(made: Seq<nat>, s: HostSlice, t: Tensor)
    requires
        made_ok(made, s),
    ensures
        ({
            let (one, run) = (matrix_bytes(made), s.cuts()[0]);
            &&& s.whole() == s.columns && s.src_len() == s.columns && s.part() == run.count
                && s.len() == run.count
            &&& run.count >= 1 && run.first + run.count <= s.columns && run.width == s.columns
            &&& run.first / one * one == run.first && run.count / one * one == run.count
                && run.count / one >= 1
            &&& (run.first / one + run.count / one) * one == run.first + run.count
            &&& made_value(made, s, t).len() == s.part()
        }),
{
    reveal(made_ok);
    reveal(made_value);
    reveal(HostSlice::kept);
    reveal(HostSlice::src_len);
    reveal(HostSlice::len);
    reveal(HostSlice::wf);
    reveal(coral_op_dense::sections::runs_fit);
    reveal_with_fuel(section_taken, 2);
    reveal_with_fuel(coral_op_dense::sections::section_start, 2);
    let (one, run) = (matrix_bytes(made), s.cuts()[0]);
    assert(run.count >= 1);
    lemma_mul_basics(s.columns as int);
    lemma_mul_basics(run.count as int);
    lemma_fundamental_div_mod(run.first as int, one as int);
    lemma_fundamental_div_mod(run.count as int, one as int);
    let (a, b) = ((run.first / one) as int, (run.count / one) as int);
    lemma_mul_is_commutative(one as int, a);
    lemma_mul_is_commutative(one as int, b);
    vstd::arithmetic::mul::lemma_mul_is_distributive_add_other_way(one as int, a, b);
    if b == 0 {
        lemma_mul_basics(one as int);
    }
    vstd::arithmetic::div_mod::lemma_div_pos_is_pos(run.count as int, one as int);
}

/// **Element `e` of a layout of bytes reads as its format says of its byte.**
proof fn lemma_byte_value(sem: Sem, m: Mem, args: Args, f: Flat, e: int)
    requires
        f.width == 1,
        args.base.contains_key(f.buffer),
        m.bytes.contains_key(addr_plus(args.base[f.buffer], f.base + e)),
    ensures
        view_scalar(sem.codecs, m, args, flat_view(f), element_point(e)) == Some(
            (sem.codecs.decode)(
                f.codec,
                0,
                seq![seq![m.bytes[addr_plus(args.base[f.buffer], f.base + e)]]],
            ),
        ),
{
    let (v, a) = (flat_view(f), addr_plus(args.base[f.buffer], f.base + e));
    lemma_flat_cell(m, args, f.buffer, f.base, f.width, element_point(e));
    lemma_mul_basics(e);
    assert(addr_plus(a, 0) == a);
    assert forall|k: int| 0 <= k < 1 implies m.bytes.contains_key(#[trigger] addr_plus(a, k)) by {}
    assert(Seq::new(1, |k: int| m.bytes[addr_plus(a, k)]) =~= seq![m.bytes[a]]);
    assert(read_bytes(m, a, 1) == Some(seq![m.bytes[a]]));
    assert(v.cells[0] == elem_cell(f.buffer, f.base, f.width));
    assert(cell_value(m, args, element_point(e), v.cells[0]) == Some(seq![m.bytes[a]]));
    lemma_one_cell(sem, m, args, v, element_point(e));
}

/// The weight, where it has a value, decodes to the numbers of its bytes.
proof fn lemma_weight_numbers(sem: Sem, u: HostSliceSpec, ev: UnitEvent) -> (t: Tensor)
    requires
        made_ok(u.more, u.slice),
        reads_bytes_or_none(sem, u.codec),
        host_touched(u, ev),
        item_inputs(sem.codecs, entry(ev), ev.args, host_slice_spec(u), 0) is Some,
    ensures
        item_inputs(sem.codecs, entry(ev), ev.args, host_slice_spec(u), 0) == Some(seq![seq![t]]),
        t == numbers(weight_bytes(u, ev.args, ev.events[0].m0)),
        t.len() == u.slice.whole(),
{
    let (m0, args) = (ev.events[0].m0, ev.args);
    lemma_run_basics(u, ev);
    lemma_made_sizes(u.more, u.slice, Seq::empty());
    let t = lemma_inputs(sem, u, ev);
    assert forall|e: int| 0 <= e < t.len() implies t[e] == numbers(
        weight_bytes(u, args, m0),
    )[e] by {
        assert(m0.bytes.contains_key(src_addr(u, args, e))) by {
            reveal(host_touched);
        }
        assert(src_flat(u).width == 1) by {
            reveal(made_ok);
        }
        lemma_byte_value(sem, m0, args, src_flat(u), e);
        assert(view_scalar(sem.codecs, m0, args, src_view(u), element_point(e)) == Some(
            Scalar::Finite(t[e]),
        ));
        assert(t[e] == m0.bytes[src_addr(u, args, e)] as real) by {
            reveal(reads_bytes_or_none);
        }
    }
    assert(t =~= numbers(weight_bytes(u, args, m0)));
    t
}

/// **A weight that has a value has scales alone**, where its format names nothing else.
proof fn lemma_weight_scales(sem: Sem, u: HostSliceSpec, ev: UnitEvent)
    requires
        made_ok(u.more, u.slice),
        names_scales(sem, u.codec, u.more[3]),
        host_touched(u, ev),
        item_inputs(sem.codecs, entry(ev), ev.args, host_slice_spec(u), 0) is Some,
    ensures
        scales_ok(numbers(weight_bytes(u, ev.args, ev.events[0].m0)), 0, u.more[3]),
{
    let (m0, args) = (ev.events[0].m0, ev.args);
    let own = numbers(weight_bytes(u, args, m0));
    lemma_run_basics(u, ev);
    lemma_made_sizes(u.more, u.slice, Seq::empty());
    let t = lemma_inputs(sem, u, ev);
    assert forall|e: int| 0 <= e < own.len() implies is_scale(
        (#[trigger] own[e]).floor() + 0,
        u.more[3],
    ) by {
        let b = m0.bytes[src_addr(u, args, e)];
        assert(m0.bytes.contains_key(src_addr(u, args, e))) by {
            reveal(host_touched);
        }
        assert(src_flat(u).width == 1) by {
            reveal(made_ok);
        }
        lemma_byte_value(sem, m0, args, src_flat(u), e);
        assert(view_scalar(sem.codecs, m0, args, src_view(u), element_point(e)) == Some(
            Scalar::Finite(t[e]),
        ));
        assert((sem.codecs.decode)(u.codec, 0, seq![seq![b]]) is Finite);
        assert(is_scale(b as int, u.more[3])) by {
            reveal(names_scales);
        }
        assert(own[e] == b as real);
    }
    reveal(scales_ok);
}

/// **What the kernel makes of scales are stored scales**, 1 to `SCALES`.
proof fn lemma_scale_made(made: Seq<nat>, s: HostSlice, t: Tensor, y: int)
    requires
        made_ok(made, s),
        made.len() == 4 && made[0] == 1,
        t.len() == s.whole(),
        scales_ok(t, 0, made[3]),
        0 <= y < s.part(),
    ensures
        1 <= made_value(made, s, t)[y].floor() <= SCALES,
{
    let (one, run) = (matrix_bytes(made), s.cuts()[0]);
    let (from, count) = (run.first / one, run.count / one);
    lemma_made_sizes(made, s, t);
    assert(one >= 1 && made[1] >= 1 && made[2] >= 1 && made[1] % 64 == 0 && one == made[1]
        * made[2]) by {
        reveal(made_ok);
    }
    vstd::arithmetic::div_mod::lemma_div_pos_is_pos(run.first as int, one as int);
    vstd::arithmetic::div_mod::lemma_div_pos_is_pos(run.count as int, one as int);
    vstd::arithmetic::mul::lemma_mul_is_distributive_add_other_way(
        one as int,
        from as int,
        count as int,
    );
    assert(scales_ok(taken_scales(t, one, from, count), 0, made[3])) by {
        vstd::arithmetic::mul::lemma_mul_nonnegative(from as int, one as int);
        vstd::arithmetic::mul::lemma_mul_nonnegative(count as int, one as int);
        reveal(scales_ok);
    }
    lemma_scales_taken_alike(t, made[1], made[2], from, count, made[3]);
    reveal(made_value);
    reveal(scales_ok);
}

/// Byte `y` of the part is there at exit, and is the number that the kernel made.
proof fn lemma_made_byte(sem: Sem, u: HostSliceSpec, ev: UnitEvent, y: int)
    requires
        host_made_run(sem, u, ev),
        0 <= y < u.slice.part(),
    ensures
        host_touched(u, ev),
        ev.events[0].m1.bytes.contains_key(dst_addr(u, ev.args, y)),
        ev.events[0].m1.bytes[dst_addr(u, ev.args, y)] as real == made_value(
            u.more,
            u.slice,
            numbers(weight_bytes(u, ev.args, ev.events[0].m0)),
        )[y],
{
    reveal(host_made_run);
    let own = part_bytes(u, ev.args, ev.events[0].m1);
    assert(own[y] == ev.events[0].m1.bytes[dst_addr(u, ev.args, y)]);
    assert(numbers(own)[y] == own[y] as real);
}

/// **A point of the part at exit holds the number that the kernel made there.**
proof fn lemma_made_point(sem: Sem, u: HostSliceSpec, ev: UnitEvent, pt: Point)
    requires
        made_ok(u.more, u.slice),
        reads_made(sem, u),
        host_made_run(sem, u, ev),
        item_inputs(sem.codecs, entry(ev), ev.args, host_slice_spec(u), 0) is Some,
        point_ok(exit(ev), ev.args, dst_view(u), pt),
    ensures
        pt.len() == 3 && pt[0] == 0 && pt[1] == 0,
        ({
            let value = made_value(
                u.more,
                u.slice,
                numbers(weight_bytes(u, ev.args, ev.events[0].m0)),
            );
            0 <= pt[2] < value.len() && view_scalar(sem.codecs, exit(ev), ev.args, dst_view(u), pt)
                == Some(Scalar::Finite(value[pt[2]]))
        }),
{
    assert(host_touched(u, ev)) by {
        reveal(host_made_run);
    }
    lemma_run_basics(u, ev);
    let (args, m1, f) = (ev.args, ev.events[0].m1, dst_flat(u));
    lemma_flat_point(exit(ev), args, f, pt);
    let e = pt[2];
    assert(pt =~= element_point(e));
    assert(f.n == u.slice.part() && 0 <= e < u.slice.part());
    lemma_made_sizes(u.more, u.slice, numbers(weight_bytes(u, args, ev.events[0].m0)));
    assert(f.width == 1) by {
        reveal(made_ok);
    }
    lemma_made_byte(sem, u, ev, e);
    assert(dst_addr(u, args, e) == addr_plus(args.base[f.buffer], f.base + e));
    lemma_byte_value(sem, m1, args, f, e);
    let b = m1.bytes[dst_addr(u, args, e)];
    assert((sem.codecs.decode)(u.out_codec, 0, seq![seq![b]]) == Scalar::Finite(b as real)) by {
        reveal(reads_made);
        if reads_bytes(sem, u.out_codec) {
            reveal(reads_bytes);
        } else {
            let own = numbers(weight_bytes(u, args, ev.events[0].m0));
            lemma_weight_scales(sem, u, ev);
            lemma_scale_made(u.more, u.slice, own, e);
            assert(made_value(u.more, u.slice, own)[e] == b as real);
            reveal(reads_scales);
        }
    }
}

/// Item 0 is correct when its input decodes.
proof fn lemma_made_item(sem: Sem, u: HostSliceSpec, ev: UnitEvent)
    requires
        made_ok(u.more, u.slice),
        op_makes(sem, u),
        reads_bytes_or_none(sem, u.codec) && reads_made(sem, u),
        host_made_run(sem, u, ev),
        item_inputs(sem.codecs, entry(ev), ev.args, host_slice_spec(u), 0) is Some,
    ensures
        item_ok(sem, host_slice_spec(u), ev, 0),
{
    let (k, args) = (host_slice_spec(u), ev.args);
    assert(host_touched(u, ev) && ev.body_values == host_made_body(sem, u, ev.events[0].m0, args))
        by {
        reveal(host_made_run);
    }
    assert(u.op is Some) by {
        reveal(op_makes);
    }
    lemma_run_basics(u, ev);
    lemma_shape(u);
    let t = lemma_weight_numbers(sem, u, ev);
    let (ins, val) = (seq![seq![t]], made_value(u.more, u.slice, t));
    lemma_made_sizes(u.more, u.slice, t);
    assert(ev.body_values == IMap::empty().insert((0int, 0int), val));
    assert(body_ins(k, ev, ins, 0, 0) =~= ins);
    assert((sem.policy.rel)(u.op.unwrap(), ins, val)) by {
        reveal(op_makes);
    }
    assert(body_len(entry(ev), args, k, 0, 0) == Some(u.slice.part() as int));
    let out = k.outputs[0];
    assert(operand_vals(k, ev, ins, 0, out.source) == seq![val]);
    assert forall|pt: Point| #[trigger]
        point_ok(exit(ev), args, out.view, pt) && pt.len() >= 3 && pt[0] == 0 implies {
        &&& 0 <= pt[1] < seq![val].len()
        &&& 0 <= pt[2] < seq![val][pt[1]].len()
        &&& view_scalar(sem.codecs, exit(ev), args, out.view, pt) == Some(
            Scalar::Finite(seq![val][pt[1]][pt[2]]),
        )
    } by {
        lemma_made_point(sem, u, ev, pt);
    }
    assert(output_stored(
        sem.codecs,
        exit(ev),
        args,
        out,
        0,
        operand_vals(k, ev, ins, 0, out.source),
    ));
}

/// **A run of a host unit that makes bytes meets its contract**, which has one item.
pub proof fn lemma_host_made_meets(sem: Sem, u: HostSliceSpec, ev: UnitEvent)
    requires
        made_ok(u.more, u.slice),
        op_makes(sem, u),
        reads_bytes_or_none(sem, u.codec) && reads_made(sem, u),
        host_made_run(sem, u, ev),
    ensures
        meets(host_slice_spec(u), sem, ev),
        item_count(entry(ev), ev.args, host_slice_spec(u)) == 1,
{
    let k = host_slice_spec(u);
    assert(host_touched(u, ev)) by {
        reveal(host_made_run);
    }
    assert(u.op is Some) by {
        reveal(op_makes);
    }
    assert(u.slice.wf()) by {
        reveal(made_ok);
    }
    lemma_one_event(u);
    lemma_cuts_inside(u.slice);
    lemma_run_basics(u, ev);
    lemma_event(u, ev);
    lemma_shape(u);
    if item_inputs(sem.codecs, entry(ev), ev.args, k, 0) is Some {
        lemma_made_item(sem, u, ev);
    }
    assert(copies_exact(sem.codecs, k, ev, 0));
    lemma_meets_one(sem, k, ev);
}

/// **It stores numbers**, of a weight that has a value.
pub proof fn lemma_host_made_numbers(sem: Sem, u: HostSliceSpec, ev: UnitEvent)
    requires
        made_ok(u.more, u.slice),
        reads_made(sem, u),
        host_made_run(sem, u, ev),
        item_inputs(sem.codecs, entry(ev), ev.args, host_slice_spec(u), 0) is Some,
    ensures
        !output_nonfinite(sem.codecs, host_slice_spec(u), ev, 0),
{
    lemma_shape(u);
    let k = host_slice_spec(u);
    if output_nonfinite(sem.codecs, k, ev, 0) {
        let (o, pt) = choose|o: int, pt: Point|
            0 <= o < k.outputs.len() && #[trigger] point_ok(
                exit(ev),
                ev.args,
                k.outputs[o].view,
                pt,
            ) && pt.len() >= 1 && pt[0] == 0 && view_scalar(
                sem.codecs,
                exit(ev),
                ev.args,
                k.outputs[o].view,
                pt,
            ) == Some(Scalar::NonFinite);
        assert(k.outputs[o].view == dst_view(u));
        lemma_made_point(sem, u, ev, pt);
        assert(false);
    }
}

/// **A run, from plain addresses**, for a caller that knows the two first bytes and the bytes at
/// them.
// verus-lint: allow(bytes): the source is host bytes
pub proof fn lemma_made_intro(
    sem: Sem,
    u: HostSliceSpec,
    ev: UnitEvent,
    from: Seq<u8>,
    after: Seq<u8>,
)
    requires
        made_ok(u.more, u.slice),
        host_touched(u, ev),
        from.len() == u.slice.whole() && after.len() == u.slice.part(),
        numbers(after) == made_value(u.more, u.slice, numbers(from)),
        forall|i: int|
            0 <= i < from.len() ==> #[trigger] ev.events[0].m0.bytes[addr_plus(
                addr_plus(ev.args.base[u.src], u.src_at as int),
                i,
            )] == from[i],
        forall|y: int|
            0 <= y < after.len() ==> #[trigger] ev.events[0].m1.bytes.contains_key(
                addr_plus(addr_plus(ev.args.base[u.dst], u.dst_at as int), y),
            ) && ev.events[0].m1.bytes[addr_plus(
                addr_plus(ev.args.base[u.dst], u.dst_at as int),
                y,
            )] == after[y],
        ev.body_values == host_made_body(sem, u, ev.events[0].m0, ev.args),
    ensures
        host_made_run(sem, u, ev),
{
    reveal(host_made_run);
    let (args, m0, m1) = (ev.args, ev.events[0].m0, ev.events[0].m1);
    let (bs, bd) = (
        addr_plus(args.base[u.src], u.src_at as int),
        addr_plus(args.base[u.dst], u.dst_at as int),
    );
    assert(weight_bytes(u, args, m0) =~= from) by {
        assert forall|i: int| 0 <= i < from.len() implies weight_bytes(u, args, m0)[i]
            == from[i] by {
            assert(src_addr(u, args, i) == addr_plus(bs, i));
        }
    }
    assert forall|y: int| 0 <= y < u.slice.part() implies #[trigger] m1.bytes.contains_key(
        dst_addr(u, args, y),
    ) && m1.bytes[dst_addr(u, args, y)] == after[y] by {
        assert(dst_addr(u, args, y) == addr_plus(bd, y));
    }
    assert(part_bytes(u, args, m1) =~= after) by {
        assert forall|y: int| 0 <= y < after.len() implies part_bytes(u, args, m1)[y]
            == after[y] by {
            assert(m1.bytes.contains_key(dst_addr(u, args, y)));
        }
    }
}

} // verus!
