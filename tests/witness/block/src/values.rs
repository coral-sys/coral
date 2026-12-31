//! **The numbers that the places hold, read through the contracts' views**: what the bytes of a
//! number mean, what a port of such a view reads and an output of it stores, and that each place
//! holds its numbers from its event on. `unit_runs` shows with these that each unit met its
//! contract.
use crate::model::*;
use crate::plans::*;
#[cfg(verus_keep_ghost)]
use crate::bytes::*;
#[cfg(verus_keep_ghost)]
use crate::round_values::*;
use crate::run::*;
#[cfg(verus_keep_ghost)]
use crate::trace::*;
#[cfg(verus_keep_ghost)]
use coral_format_tensor::numeric::{f32_layout, lemma_four_bytes, F32};
#[cfg(verus_keep_ghost)]
use coral_math::field::*;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::plugin::codec::CodecSpec;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::kernel_contract::elem_point::lemma_elem_point;
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
use coral_spec::model::graph::*;
use coral_spec::execution::memory::View;
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::power2::{lemma2_to64, lemma_pow2_adds, lemma_pow2_pos, pow2};
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- Bytes as numbers
/// The four bytes of the number `v`: in the weight's format, or as a word.
// verus-lint: allow(bytes): a number's bytes, as the core memory model holds them
pub open spec fn number_bytes(form: BlockForm, v: nat) -> Seq<u8> {
    if form is Weight {
        seq![real_byte(v, 0), real_byte(v, 1), real_byte(v, 2), real_byte(v, 3)]
    } else {
        seq![v as u8, 0u8, 0u8, 0u8]
    }
}

/// The format of a value of that form.
pub open spec fn form_codec(form: BlockForm) -> CodecId {
    if form is Weight {
        real32()
    } else {
        word32()
    }
}

/// `2^23`, `2^22` and the values of the two exponents that the weight has.
proof fn lemma_powers()
    ensures
        pow2(23) == 8388608 && pow2(22) == 4194304 && pow2(8) == 256,
        pow2_real(-23) == 1real / 8388608real && pow2_real(-22) == 1real / 4194304real,
{
    lemma2_to64();
}

/// The numbers 0, 1 and 2 in the weight's format.
proof fn lemma_real_number(v: nat)
    requires
        v <= 2,
    ensures
        F32::decode(seq![], 0, seq![number_bytes(BlockForm::Weight, v)]) == Scalar::Finite(
            (v as int) as real,
        ),
{
    let b = number_bytes(BlockForm::Weight, v);
    let l = f32_layout();
    lemma_four_bytes(b);
    lemma_powers();
    assert(seq![b][0] == b);
    if v == 0 {
        lemma_field_digits(l, 0, 0, 0, 0);
        assert(magnitude(l, 0) == 0real * pow2_real(1 - 127 - 23));
    } else if v == 1 {
        lemma_field_digits(l, 0x3F80_0000, 0, 127, 0);
        assert(magnitude(l, 0x3F80_0000) == 8388608real * (1real / 8388608real));
    } else {
        lemma_field_digits(l, 0x4000_0000, 0, 128, 0);
        assert(magnitude(l, 0x4000_0000) == 8388608real * (1real / 4194304real));
    }
}

/// **The bytes of a number mean the number.**
pub proof fn lemma_number(form: BlockForm, v: nat)
    requires
        v <= 2,
    ensures
        (block_codecs().decode)(form_codec(form), 0, seq![number_bytes(form, v)]) == Scalar::Finite(
            (v as int) as real,
        ),
{
    reveal(block_codecs);
    let b = number_bytes(form, v);
    assert(seq![b][0] == b);
    if form is Weight {
        lemma_real_number(v);
    } else {
        assert(le_u32(b) == v);
    }
}

// ---------------------------------------------------------------- A value through its view
/// Memory `m` holds the numbers `ns` from byte `a` on.
#[verifier::opaque]
pub open spec fn holds_nums(m: Mem, a: Addr, form: BlockForm, ns: Seq<nat>) -> bool {
    forall|e: int, b: int|
        0 <= e < ns.len() && 0 <= b < 4 ==> m.bytes.contains_key(
            #[trigger] addr_plus(addr_plus(a, 4 * e), b),
        ) && m.bytes[addr_plus(addr_plus(a, 4 * e), b)] == number_bytes(form, ns[e])[b]
}

/// What a value of one item needs of the arguments: its bounds, its request slot, its buffer.
pub open spec fn view_at(
    args: Args,
    b: nat,
    bounds: (Linear, Linear, int),
    counts: int,
    part: BlockPart,
) -> bool {
    &&& at_first_buffer_part(args, part) && args.base.contains_key(BufferId(b)) && 0 <= bounds.2
    &&& is_num(args, bounds.0, 1) && is_num(args, bounds.1, counts) && 0 <= counts <= 1
}

/// The points of the view: one a number of the one member.
pub proof fn lemma_points(
    args: Args,
    b: nat,
    bounds: (Linear, Linear, int),
    counts: int,
    form: BlockForm,
    part: BlockPart,
    pt: Point,
)
    requires
        view_at(args, b, bounds, counts, part),
    ensures
        in_box(args, pt, 3, words_view(b, bounds, form, part).bounds) <==> counts == 1 && pt.len()
            == 3 && pt[0] == 0 && pt[1] == 0 && 0 <= pt[2] < bounds.2,
{
    let v = words_view(b, bounds, form, part);
    lemma_num(args, bounds.2);
    assert(eval_linear(args, pt, v.bounds[0]) == Some(1int) && eval_linear(args, pt, v.bounds[1])
        == Some(counts) && eval_linear(args, pt, v.bounds[2]) == Some(bounds.2));
}

/// The cell of number `e` holds the number's bytes.
proof fn lemma_cell(
    m: Mem,
    args: Args,
    b: nat,
    bounds: (Linear, Linear, int),
    form: BlockForm,
    part: BlockPart,
    ns: Seq<nat>,
    e: int,
)
    requires
        at_first_buffer_part(args, part) && args.base.contains_key(BufferId(b)) && 0 <= e
            < ns.len(),
        holds_nums(m, args.base[BufferId(b)], form, ns),
    ensures
        cell_value(m, args, seq![0int, 0, e], words_view(b, bounds, form, part).cells[0]) == Some(
            number_bytes(form, ns[e]),
        ),
{
    let (v, pt) = (words_view(b, bounds, form, part), seq![0int, 0, e]);
    let (a, bs) = (addr_plus(args.base[BufferId(b)], 4 * e), number_bytes(form, ns[e]));
    lemma_words_offset(m, args, form, part, pt);
    assert(cell_addr(m, args, pt, v.cells[0]) == Some(a));
    reveal(holds_nums);
    assert forall|k: int| 0 <= k < 4 implies m.bytes.contains_key(#[trigger] addr_plus(a, k))
        && m.bytes[addr_plus(a, k)] == bs[k] by {
        assert(addr_plus(addr_plus(args.base[BufferId(b)], 4 * e), k) == addr_plus(a, k));
    }
    assert(Seq::new(4, |k: int| m.bytes[addr_plus(a, k)]) =~= bs);
}

/// **A number read through the view.**
pub proof fn lemma_scalar(
    m: Mem,
    args: Args,
    b: nat,
    bounds: (Linear, Linear, int),
    form: BlockForm,
    part: BlockPart,
    ns: Seq<nat>,
    e: int,
)
    requires
        view_at(args, b, bounds, 1, part) && bounds.2 == ns.len() && 0 <= e < ns.len(),
        holds_nums(m, args.base[BufferId(b)], form, ns) && ns[e] <= 2,
    ensures
        view_scalar(block_codecs(), m, args, words_view(b, bounds, form, part), seq![0int, 0, e])
            == Some(Scalar::Finite((ns[e] as int) as real)),
        view_scalar(
            block_codecs(),
            m,
            args,
            as_written(words_view(b, bounds, form, part)),
            seq![0int, 0, e],
        ) == Some(Scalar::Finite((ns[e] as int) as real)),
{
    let (v, pt) = (words_view(b, bounds, form, part), seq![0int, 0, e]);
    lemma_num(args, 0);
    lemma_number(form, ns[e]);
    lemma_cell(m, args, b, bounds, form, part, ns, e);
    let bs = number_bytes(form, ns[e]);
    assert(Seq::new(v.cells.len(), |k: int| cell_value(m, args, pt, v.cells[k]).unwrap()) =~= seq![
        bs,
    ]);
    assert(as_written(v).cells == v.cells && as_written(v).codec == v.codec && as_written(v).lane
        == v.lane);
}

/// In a view of rank 3, the element of member 0 of item 0 is read at its one point.
proof fn lemma_one_point(m: Mem, args: Args, v: View, e: int)
    requires
        v.rank == 3 && point_ok(m, args, v, seq![0int, 0, e]),
    ensures
        elem_point(m, args, v, 0, 0, e) == Some(seq![0int, 0, e]),
{
    let pt = seq![0int, 0, e];
    assert(at_ije(m, args, v, 0, 0, e, pt));
    lemma_elem_point(m, args, v, 0, 0, e);
    assert(elem_point(m, args, v, 0, 0, e)->0 =~= pt);
}

/// Element `e` of the one member.
proof fn lemma_elem(
    m: Mem,
    args: Args,
    b: nat,
    bounds: (Linear, Linear, int),
    form: BlockForm,
    part: BlockPart,
    ns: Seq<nat>,
    p: Port,
    e: int,
)
    requires
        view_at(args, b, bounds, 1, part) && bounds.2 == ns.len() && 0 <= e < ns.len() && ns[e]
            <= 2,
        holds_nums(m, args.base[BufferId(b)], form, ns),
        p.view == words_view(b, bounds, form, part) && p.zero.len() == 0,
    ensures
        elem_at(block_codecs(), m, args, p, 0, 0, e) == Some(
            Scalar::Finite((ns[e] as int) as real),
        ),
{
    let (v, pt) = (words_view(b, bounds, form, part), seq![0int, 0, e]);
    lemma_points(args, b, bounds, 1, form, part, pt);
    assert(point_ok(m, args, v, pt));
    lemma_one_point(m, args, v, e);
    lemma_scalar(m, args, b, bounds, form, part, ns, e);
}

/// The one member.
proof fn lemma_member(
    m: Mem,
    args: Args,
    b: nat,
    bounds: (Linear, Linear, int),
    form: BlockForm,
    part: BlockPart,
    ns: Seq<nat>,
    p: Port,
)
    requires
        view_at(args, b, bounds, 1, part) && bounds.2 == ns.len(),
        holds_nums(m, args.base[BufferId(b)], form, ns),
        forall|e: int| 0 <= e < ns.len() ==> #[trigger] ns[e] <= 2,
        p.view == words_view(b, bounds, form, part) && p.zero.len() == 0,
    ensures
        member_tensor(block_codecs(), m, args, p, 0, 0) == Some(tensor(ns)),
{
    lemma_num(args, bounds.2);
    assert(eval_linear(args, seq![0int, 0int], p.view.bounds[2]) == Some(bounds.2));
    assert forall|e: int| 0 <= e < ns.len() implies #[trigger] elem_at(
        block_codecs(),
        m,
        args,
        p,
        0,
        0,
        e,
    ) == Some(Scalar::Finite((ns[e] as int) as real)) by {
        assert(ns[e] <= 2);
        lemma_elem(m, args, b, bounds, form, part, ns, p, e);
    }
    assert(member_tensor(block_codecs(), m, args, p, 0, 0)->0 =~= tensor(ns));
}

/// **A port's members are the value**, or there are none.
pub proof fn lemma_port(
    m: Mem,
    args: Args,
    b: nat,
    bounds: (Linear, Linear, int),
    counts: int,
    form: BlockForm,
    part: BlockPart,
    ns: Seq<nat>,
)
    requires
        view_at(args, b, bounds, counts, part) && bounds.2 == ns.len(),
        counts == 1 ==> holds_nums(m, args.base[BufferId(b)], form, ns),
        forall|e: int| 0 <= e < ns.len() ==> #[trigger] ns[e] <= 2,
    ensures
        port_tensors(
            block_codecs(),
            m,
            args,
            port(words_view(b, bounds, form, part), plain(bounds.1)),
            0,
        ) == Some(
            if counts == 1 {
                seq![tensor(ns)]
            } else {
                seq![]
            },
        ),
        member_count(m, args, port(words_view(b, bounds, form, part), plain(bounds.1)), 0)
            == counts,
{
    let p = port(words_view(b, bounds, form, part), plain(bounds.1));
    lemma_no_pin();
    assert(eval_linear(args, seq![0int], bounds.1) == Some(counts));
    reveal_with_fuel(sum_words, 1);
    assert(member_count(m, args, p, 0) == counts);
    let want: Seq<Tensor> = if counts == 1 {
        seq![tensor(ns)]
    } else {
        seq![]
    };
    if counts == 1 {
        lemma_member(m, args, b, bounds, form, part, ns, p);
    }
    assert(port_tensors(block_codecs(), m, args, p, 0)->0 =~= want);
}

/// **An output holds the value**: every point of its view, for the one item.
pub proof fn lemma_stored(
    m: Mem,
    args: Args,
    b: nat,
    bounds: (Linear, Linear, int),
    form: BlockForm,
    part: BlockPart,
    ns: Seq<nat>,
    o: Output,
)
    requires
        view_at(args, b, bounds, 1, part) && bounds.2 == ns.len() && holds_nums(
            m,
            args.base[BufferId(b)],
            form,
            ns,
        ),
        forall|e: int| 0 <= e < ns.len() ==> #[trigger] ns[e] <= 2,
        o.view == words_view(b, bounds, form, part) || o.view == as_written(
            words_view(b, bounds, form, part),
        ),
    ensures
        output_stored(block_codecs(), m, args, o, 0, seq![tensor(ns)]),
        forall|pt: Point| #[trigger]
            point_ok(m, args, o.view, pt) ==> pt.len() == 3 && pt[0] == 0 && pt[1] == 0 && 0
                <= pt[2] < ns.len() && view_scalar(block_codecs(), m, args, o.view, pt) == Some(
                Scalar::Finite(tensor(ns)[pt[2]]),
            ),
{
    assert forall|pt: Point| #[trigger] point_ok(m, args, o.view, pt) implies pt.len() == 3 && pt[0]
        == 0 && pt[1] == 0 && 0 <= pt[2] < ns.len() && view_scalar(
        block_codecs(),
        m,
        args,
        o.view,
        pt,
    ) == Some(Scalar::Finite(tensor(ns)[pt[2]])) by {
        lemma_points(args, b, bounds, 1, form, part, pt);
        assert(pt =~= seq![0int, 0, pt[2]]);
        lemma_scalar(m, args, b, bounds, form, part, ns, pt[2]);
    }
}

// ---------------------------------------------------------------- What the places hold
/// The form of place `i`.
pub open spec fn place_form(i: nat) -> BlockForm {
    if i < 3 {
        BlockForm::Weight
    } else if i < 6 {
        BlockForm::Words
    } else {
        BlockForm::Rows
    }
}

/// **A place holds its numbers from its event on.**
pub proof fn lemma_place_holds(n: nat, i: nat)
    requires
        i < 8 && place_at(i).since <= n,
    ensures
        holds_nums(
            run_mem(n),
            Addr { device: DeviceId(place_at(i).row), offset: place_at(i).first },
            place_form(i),
            place_at(i).nums,
        ),
        forall|e: int| 0 <= e < place_at(i).nums.len() ==> #[trigger] place_at(i).nums[e] <= 2,
{
    reveal(holds_nums);
    let (p, a, m) = (
        place_at(i),
        Addr { device: DeviceId(place_at(i).row), offset: place_at(i).first },
        run_mem(n),
    );
    assert forall|e: int, b: int| 0 <= e < p.nums.len() && 0 <= b < 4 implies m.bytes.contains_key(
        #[trigger] addr_plus(addr_plus(a, 4 * e), b),
    ) && m.bytes[addr_plus(addr_plus(a, 4 * e), b)] == number_bytes(
        place_form(i),
        p.nums[e],
    )[b] by {
        let x = addr_plus(addr_plus(a, 4 * e), b);
        assert(in_place(x, i));
        lemma_run_mem(n, x);
        assert((4 * e + b) / 4 == e && (4 * e + b) % 4 == b);
        assert(x.offset - p.first == 4 * e + b);
    }
}

} // verus!
