//! **Numbers read through a port**, from what `values` says that a port gives: for records of one
//! step.
#[cfg(verus_keep_ghost)]
use super::values::*;
#[cfg(verus_keep_ghost)]
use {
    coral_runtime_table_checks::staged_facts::byte_in,
    coral_plan_ir::plugin::library::decodes_word,
    coral_spec::execution::kernel_contract::*,
    coral_spec::model::eval::*,
    coral_spec::execution::memory::{*, View},
    super::data::ValuePlace,
    super::deploy::*,
    vstd::arithmetic::mul::{
        lemma_mul_basics, lemma_mul_inequality, lemma_mul_is_commutative,
        lemma_mul_is_distributive_add_other_way,
    },
};
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::kernel_contract::elem_point::lemma_elem_point;
use vstd::prelude::*;

verus! {

/// The numbers at place `p` of block `b` are `t`.
// verus-lint: allow(bytes): the host's bytes, as the inbox holds them
pub open spec fn numbers_are(cx: CodecEnv, p: ValuePlace, b: Seq<u8>, t: Tensor) -> bool {
    &&& t.len() == p.count && 0 <= p.first && 0 < p.width && p.first + p.width * p.count <= b.len()
    &&& forall|e: int|
        #![trigger t[e]]
        0 <= e < p.count ==> (cx.decode)(
            CodecId(p.codec as nat),
            0,
            seq![b.subrange(p.first + p.width * e, p.first + p.width * e + p.width)],
        ) == Scalar::Finite(t[e])
}

/// **View `v` holds the numbers `t`** as the one member of item 0.
#[verifier::opaque]
pub open spec fn value_right(cx: CodecEnv, m: Mem, args: Args, v: View, t: Tensor) -> bool {
    &&& v.rank == 3 && v.bounds.len() == 3 && v.guards.len() == 0
    &&& forall|q: Point| #[trigger]
        in_box(args, q, v.rank, v.bounds) <==> q.len() == 3 && q[0] == 0 && q[1] == 0 && 0 <= q[2]
            < t.len()
    &&& member_len(args, v, 0, 0) == t.len()
    &&& forall|q: Point|
        q.len() == 3 && q[0] == 0 && 0 <= q[2] < t.len() ==> #[trigger] view_scalar(
            cx,
            m,
            args,
            v,
            q,
        ) == Some(Scalar::Finite(t[q[2]]))
}

/// The cell of number `q[2]` of a value holds the buffer's bytes there.
pub proof fn lemma_value_cell(m: Mem, args: Args, p: ValuePlace, q: Point, bs: Seq<u8>)
    requires
        q.len() == 3 && q[0] == 0 && 0 <= q[2] < p.count,
        0 <= p.first && 0 < p.width && p.first + p.width * p.count <= bs.len(),
        bytes_there(m, args, p.buffer as nat, bs),
    ensures
        cell_value(m, args, q, value_cell(p)) == Some(
            bs.subrange(p.first + p.width * q[2], p.first + p.width * q[2] + p.width),
        ),
{
    let (e, w) = (q[2], p.width as int);
    let o = p.first + w * e;
    if p.stride == 0 {
        lemma_term(args, q, p.first as int, w, dim(2), e);
    } else if p.count == 1 {
        lemma_term(args, q, p.first as int, p.stride as int, dim(0), 0);
        lemma_mul_basics(p.stride as int);
        lemma_mul_basics(w);
    } else {
        lemma_terms(args, q, p.first as int, p.stride as int, dim(0), 0, w, dim(2), e);
        lemma_mul_basics(p.stride as int);
    }
    lemma_plain(m, args, q, value_cell(p).offset.linear);
    assert(0 <= w * e && w * e + w <= w * p.count) by {
        lemma_mul_inequality(e + 1, p.count as int, w);
        lemma_mul_is_commutative(w, e + 1);
        lemma_mul_is_commutative(w, p.count as int);
        lemma_mul_is_commutative(w, e);
        lemma_mul_is_distributive_add_other_way(w, e, 1);
        lemma_mul_basics(w);
        lemma_mul_inequality(0, e, w);
    }
    reveal(bytes_there);
    let a = addr_plus(args.base[BufferId(p.buffer as nat)], o);
    assert(cell_addr(m, args, q, value_cell(p)) == Some(a));
    assert forall|i: int| 0 <= i < w implies #[trigger] m.bytes.contains_key(addr_plus(a, i))
        && m.bytes[addr_plus(a, i)] == bs[o + i] by {
        assert(byte_in(m, addr_plus(args.base[BufferId(p.buffer as nat)], o + i), bs[o + i]));
        assert(addr_plus(a, i) == addr_plus(args.base[BufferId(p.buffer as nat)], o + i));
    }
    let got = read_bytes(m, a, p.width as nat);
    assert(got is Some);
    assert(got->Some_0 =~= bs.subrange(o, o + w));
}

/// **A value that a buffer's bytes hold is what the view holds.**
pub proof fn lemma_value(
    cx: CodecEnv,
    m: Mem,
    args: Args,
    p: ValuePlace,
    items: Linear,
    write: bool,
    bs: Seq<u8>,
    t: Tensor,
)
    requires
        numbers_are(cx, p, bs, t),
        bytes_there(m, args, p.buffer as nat, bs),
        one_of(args, items),
    ensures
        value_right(cx, m, args, value_view(p, items, write), t),
{
    let v = value_view(p, items, write);
    lemma_mul_basics(1);
    assert forall|q: Point|
        eval_linear(args, q, #[trigger] v.bounds[0]) == Some(1int) && eval_linear(
            args,
            q,
            v.bounds[1],
        ) == Some(1int) && eval_linear(args, q, v.bounds[2]) == Some(p.count as int) by {
        lemma_num(args, q, 1);
        lemma_num(args, q, p.count as int);
        if items != num(1) {
            lemma_term(args, q, 0, 1, Var::Param(ParamId(0)), 1);
        }
    }
    assert forall|q: Point| #[trigger]
        in_box(args, q, v.rank, v.bounds) <==> q.len() == 3 && q[0] == 0 && q[1] == 0 && 0 <= q[2]
            < t.len() by {
        assert(eval_linear(args, q, v.bounds[0]) == Some(1int));
        assert(eval_linear(args, q, v.bounds[1]) == Some(1int));
        assert(eval_linear(args, q, v.bounds[2]) == Some(p.count as int));
    }
    assert(eval_linear(args, seq![0int, 0int], v.bounds[0]) == Some(1int));
    assert forall|q: Point|
        q.len() == 3 && q[0] == 0 && 0 <= q[2] < t.len() implies #[trigger] view_scalar(
        cx,
        m,
        args,
        v,
        q,
    ) == Some(Scalar::Finite(t[q[2]])) by {
        lemma_value_cell(m, args, p, q, bs);
        lemma_num(args, q, 0);
        let c = bs.subrange(p.first + p.width * q[2], p.first + p.width * q[2] + p.width);
        assert(v.cells[0] == value_cell(p));
        assert(Seq::new(v.cells.len(), |j: int| cell_value(m, args, q, v.cells[j]).unwrap())
            =~= seq![c]);
    }
    reveal(value_right);
}

/// Such a port gives its view's numbers.
pub proof fn lemma_port(cx: CodecEnv, m: Mem, args: Args, p: Port, t: Tensor)
    requires
        port_plain(p),
        value_right(cx, m, args, p.view, t),
    ensures
        member_count(m, args, p, 0) == 1,
        member_tensor(cx, m, args, p, 0, 0) == Some(t),
        port_tensors(cx, m, args, p, 0) == Some(seq![t]),
{
    reveal(value_right);
    let v = p.view;
    lemma_num(args, seq![0int], 1);
    lemma_plain(m, args, seq![0int], num(1));
    lemma_no_pin();
    assert(member_count(m, args, p, 0) == 1);
    assert(bounds_in_order(v));
    assert forall|e: int| 0 <= e < t.len() implies #[trigger] elem_at(cx, m, args, p, 0, 0, e)
        == Some(Scalar::Finite(t[e])) by {
        let q = seq![0int, 0int, e];
        assert(in_box(args, q, v.rank, v.bounds));
        assert(at_ije(m, args, v, 0, 0, e, q));
        assert(has_point(m, args, v, 0, 0, e));
        lemma_elem_point(m, args, v, 0, 0, e);
        let z = elem_point(m, args, v, 0, 0, e)->Some_0;
        assert(at_ije(m, args, v, 0, 0, e, z));
        assert(in_box(args, z, v.rank, v.bounds));
        assert(!zero_at(m, args, p, z));
        assert(view_scalar(cx, m, args, v, z) == Some(Scalar::Finite(t[z[2]])));
    }
    assert(member_len(args, v, 0, 0) == t.len());
    assert(member_tensor(cx, m, args, p, 0, 0)->Some_0 =~= t);
    assert forall|j: int| 0 <= j < 1 implies #[trigger] member_tensor(cx, m, args, p, 0, j) == Some(
        t,
    ) by {
        assert(j == 0);
    }
    assert(port_tensors(cx, m, args, p, 0)->Some_0 =~= seq![t]);
}

} // verus!
