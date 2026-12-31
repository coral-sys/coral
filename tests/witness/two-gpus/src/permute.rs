//! The head's permute on one rank: a `copy` of the logits from the rank-major view the gather
//! stored into row-major rows.
use crate::copy::*;
use crate::gather::*;
use crate::head_model::*;
use crate::head_units::*;
use crate::head_view::*;
use crate::joint::*;
use crate::local::*;
#[cfg(verus_keep_ghost)]
use crate::ranks::step_id;
use crate::tile::*;
use crate::unit::*;
use crate::units::*;
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
use coral_spec::model::graph::*;
use coral_spec::execution::memory::View;
use coral_spec::execution::memory::*;
use crate::terms::*;
use vstd::prelude::*;

verus! {

pub open spec fn permute_copy(q: nat, codec: CodecId) -> Copy {
    Copy {
        launch: rank_launch(7, q, seq![b_gather(q), b_logits(q)]),
        items: param(p_b()),
        src: rm_view(q, codec),
        dst: tile_view(t_logits(q), codec),
        read: rm_view(q, codec),
        write: tile_view(t_logits(q), codec),
    }
}

/// The permute's contract and binding are its `Copy`'s.
pub proof fn lemma_permute_copy(q: nat, codec: CodecId)
    ensures
        permute_contract(q, codec) == copy_contract(permute_copy(q, codec)),
        permute_binding() == copy_binding(item_target(n_logits())),
{
    reveal(permute_contract);
    reveal(permute_binding);
    reveal(copy_contract);
    reveal(copy_binding);
}

/// The permute's arguments: the gather's buffer on rank `q`, and packed rows of the whole logits.
pub open spec fn permute_ok(args: Args, q: nat, b: nat, s: nat, cap: nat) -> bool {
    rm_ok(args, q, b, s, cap) && tile_packed(args, t_logits(q), b, 2 * s)
}

/// Item `i` names its step's logits, which both views hold whole.
proof fn lemma_permute_item(
    w: EvaluationContext,
    q: nat,
    codec: CodecId,
    args: Args,
    names: Names,
    m: Mem,
    z: HeadSizes,
    b: nat,
    s: nat,
    cap: nat,
    i: int,
)
    requires
        permute_ok(args, q, b, s, cap),
        z.v == 2 * s,
        0 <= i < b,
        head_item(w, names, z, i),
    ensures
        copy_item(w, permute_copy(q, codec), item_target(n_logits()), args, names, m, i),
{
    reveal(copy_item);
    lemma_item_target(n_logits());
    lemma_item_key(m, args, seq![i, 0], n_logits());
    assert(member_id(m, args, names, item_target(n_logits()), i, 0) == Some(
        step_id(names, i, n_logits()),
    ));
    lemma_rank_major_row(m, args, q, codec, b, s, cap, i);
    lemma_tile_row(m, args, t_logits(q), codec, b, 2 * s, i);
}

proof fn lemma_permute_step_of(m: Mem, args: Args, names: Names, i: int)
    requires
        names.contains_key(ItemKey { group: -2, index: i }),
    ensures
        item_step(m, args, names, copy_binding(item_target(n_logits())), i) == Some(
            names[ItemKey { group: -2, index: i }],
        ),
{
    lemma_copy_bound(item_target(n_logits()));
    lemma_item_key(m, args, seq![i], n_logits());
}

/// The row-major rows are the permute's own bytes.
proof fn lemma_permute_owned(m: Mem, args: Args, q: nat, codec: CodecId, b: nat, s: nat, cap: nat)
    requires
        permute_ok(args, q, b, s, cap),
    ensures
        joint_owned(args, m, tile_view(t_logits(q), codec), b),
        eval_linear(args, Seq::empty(), param(p_b())) == Some(b as int),
{
    lemma_lin_var(args, Seq::empty(), Var::Param(p_b()), b as int);
    lemma_tile_within(m, args, t_logits(q), codec, b, 2 * s);
    lemma_tile_injective(m, args, t_logits(q), codec, b, 2 * s);
    lemma_tile_defined(m, args, t_logits(q), codec, b, 2 * s);
}

/// Everything the permute's binding needs.
pub proof fn lemma_permute_ok(
    w: EvaluationContext,
    q: nat,
    codec: CodecId,
    args: Args,
    names: Names,
    m: Mem,
    z: HeadSizes,
    b: nat,
    s: nat,
    cap: nat,
)
    requires
        permute_ok(args, q, b, s, cap),
        z.v == 2 * s,
        head_ok(w, names, z, b),
    ensures
        copy_ok(w, permute_copy(q, codec), item_target(n_logits()), args, names, m, b),
        copy_no_index_words(args, permute_copy(q, codec), item_target(n_logits())),
{
    let (c, t) = (permute_copy(q, codec), item_target(n_logits()));
    lemma_item_target(n_logits());
    lemma_rank_major_view(q, codec);
    lemma_tile_no_index_words(t_logits(q), codec);
    lemma_rank_major_words(args, q, codec, t);
    lemma_view_reads_no_index_words(args, c.dst, t);
    lemma_permute_owned(m, args, q, codec, b, s, cap);
    lemma_rank_major_single(m, args, q, codec, b, s, cap);
    assert forall|i: int| 0 <= i < b implies #[trigger] copy_item(w, c, t, args, names, m, i) by {
        assert(head_item(w, names, z, i));
        lemma_permute_item(w, q, codec, args, names, m, z, b, s, cap, i);
    }
    assert forall|i1: int, i2: int|
        0 <= i1 < b && 0 <= i2 < b && i1 != i2 implies #[trigger] item_step(
        m,
        args,
        names,
        copy_binding(t),
        i1,
    ) != #[trigger] item_step(m, args, names, copy_binding(t), i2) by {
        assert(head_item(w, names, z, i1) && head_item(w, names, z, i2));
        lemma_permute_step_of(m, args, names, i1);
        lemma_permute_step_of(m, args, names, i2);
    }
    lemma_copy_intro(w, c, t, args, names, m, b);
}

} // verus!
