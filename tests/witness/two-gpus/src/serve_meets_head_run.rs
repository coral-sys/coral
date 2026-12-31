//! Each serving record's head units (units 17 to 23) on the run, in the form `serve_witness` calls:
//! `lemma_meets_fnorm`, `lemma_meets_share`, `lemma_meets_gather`, `lemma_meets_permute`. The
//! argument is `serve_meets_head`'s; this file supplies the run's values and shows that each event
//! touched only its views.
#[cfg(verus_keep_ghost)]
use crate::buffers::{lemma_row_is_tile, t_acc};
use crate::head_model::*;
use crate::head_units::*;
#[cfg(verus_keep_ghost)]
use crate::instance::lemma_right_accepted;
use crate::local::*;
use crate::model::*;
use crate::serve_meets_head::*;
use crate::one_item::*;
use crate::serve_meets_run::*;
use crate::serve_run::*;
use crate::serve_trace::*;
use crate::units::*;
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
use coral_spec::model::graph::*;
use coral_spec::execution::memory::*;
use vstd::prelude::*;

verus! {

/// A one-element product: a row of one times a vector of one.
pub proof fn lemma_share_dot_one_element(a: Tensor, b: Tensor)
    requires
        a.len() == 1 && b.len() == 1,
    ensures
        dot(a, b) == a[0] * b[0],
{
    reveal_with_fuel(dot, 2);
}

/// The share relation at one element: the product.
pub proof fn lemma_share_product_rel(r: nat, w: Tensor, s: Tensor, y: Tensor)
    requires
        r < 2,
        w.len() == 1 && s.len() == 1 && y.len() == 1,
        y[0] == w[0] * s[0],
    ensures
        (wit_policy().rel)(op_hpart(r), one_member_each(seq![w, s]), y),
{
    lemma_witness_policy();
    let ins = one_member_each(seq![w, s]);
    assert(ins.len() == 2 && ins[0] == seq![w] && ins[1] == seq![s]);
    assert(w.subrange(0, 1) =~= w);
    lemma_share_dot_one_element(w, s);
    assert(matvec_ok(ins, y));
    lemma_right_accepted(op_hpart(r), ins, y);
}

/// The gather relation: the two shares one after the other.
pub proof fn lemma_share_concat_rel(a0: Tensor, a1: Tensor, y: Tensor)
    requires
        y == a0 + a1,
    ensures
        (wit_policy().rel)(op_concat(), one_member_each(seq![a0, a1]), y),
{
    let ins = one_member_each(seq![a0, a1]);
    assert(ins.len() == 2 && ins[0] == seq![a0] && ins[1] == seq![a1]);
    assert(concat_ok(ins, y));
    lemma_right_accepted(op_concat(), ins, y);
}

/// The final norm's relation at one element: a positive number over its own size is 1.
pub proof fn lemma_share_fnorm_rel(s: Tensor, y: Tensor)
    requires
        s.len() == 1 && y.len() == 1,
        s[0] > 0real,
        y[0] == 1real,
    ensures
        (wit_policy().rel)(op_fnorm(), one_member_each(seq![s]), y),
{
    lemma_witness_policy();
    let ins = one_member_each(seq![s]);
    assert(ins.len() == 1 && ins[0] == seq![s]);
    reveal_with_fuel(sum_sq, 2);
    assert(sum_sq(s) == s[0] * s[0]);
    assert(s[0] * s[0] * 1real == s[0] * s[0]);
    assert(scale_ok(s, y, s[0]));
    assert(rms_ok(ins, y));
    lemma_right_accepted(op_fnorm(), ins, y);
}

// ---------------------------------------------------------------- Body units 5 and 6: the final
// norms
/// Rank `r`'s final norm touched its sum and its norm row.
pub proof fn lemma_share_fnorm_touched(rec: nat, r: nat)
    requires
        rec == 1 || rec == 2,
        r < 2,
    ensures
        wh_touched(
            rec,
            local_contract(fnorm_local(r, wit_codec())),
            wit_unit(rec, (17 + r) as nat),
        ),
{
    let (l, c, m) = (
        fnorm_local(r, wit_codec()),
        wit_codec(),
        wit_mem(op_index(rec, (17 + r) as nat, 0)),
    );
    let k = local_contract(l);
    lemma_fnorm_local(r, c);
    lemma_local_event_shape(l);
    lemma_head_tiles(rec, r);
    lemma_row_is_tile(r, c);
    lemma_serving_state_reads_tile(rec, k.events[0], m, 0, t_acc(r), c);
    lemma_serving_state_writes_tile(rec, k.events[0], m, 0, t_fnorm(r), c);
    lemma_serving_state_touched(k, rec, (17 + r) as nat);
}

/// **Rank `r`'s final norm meets its contract on the run.**
pub proof fn lemma_meets_fnorm(rec: nat, r: nat)
    requires
        rec == 1 || rec == 2,
        r < 2,
    ensures
        meets(
            local_contract(fnorm_local(r, wit_codec())),
            wit_sem(),
            wit_unit(rec, (17 + r) as nat),
        ),
        no_item_faulted(
            wit_codecs(),
            local_contract(fnorm_local(r, wit_codec())),
            wit_unit(rec, (17 + r) as nat),
        ),
{
    let u = (17 + r) as nat;
    let j = op_index(rec, u, 0);
    let (s, y) = (sr_vals(j, b_acc(r).0), sr_vals(j + 1, b_fnorm(r).0));
    lemma_share_fnorm_touched(rec, r);
    lemma_witness_unit_ends(rec, u);
    lemma_witness_unit(rec, u);
    lemma_serving_state_row(rec, j, b_acc(r).0);
    lemma_serving_state_row(rec, j + 1, b_fnorm(r).0);
    reveal(sr_vals);
    assert(y =~= wit_body(j));
    if r == 0 {
        assert(s[0] == 3real && y[0] == 1real);
    } else {
        assert(r == 1);
        assert(s[0] == 3real && y[0] == 1real);
    }
    lemma_share_fnorm_rel(s, y);
    lemma_head_fnorm(rec, r, wit_codec(), wit_sem(), wit_unit(rec, u), s, y);
}

// ---------------------------------------------------------------- Body units 7 and 8: the shares
/// Rank `r`'s share touched its slice, its sum and its share row.
pub proof fn lemma_share_unit_touched(rec: nat, r: nat)
    requires
        rec == 1 || rec == 2,
        r < 2,
    ensures
        wh_touched(
            rec,
            local_contract(share_local(r, wit_codec())),
            wit_unit(rec, (19 + r) as nat),
        ),
{
    let (l, c, m) = (
        share_local(r, wit_codec()),
        wit_codec(),
        wit_mem(op_index(rec, (19 + r) as nat, 0)),
    );
    let k = local_contract(l);
    lemma_share_local(r, c);
    lemma_local_event_shape(l);
    lemma_head_tiles(rec, r);
    lemma_serving_state_reads_tile(rec, k.events[0], m, 0, t_hslice(r), c);
    lemma_serving_state_reads_tile(rec, k.events[0], m, 1, t_fnorm(r), c);
    lemma_serving_state_writes_tile(rec, k.events[0], m, 0, t_share(r), c);
    lemma_serving_state_touched(k, rec, (19 + r) as nat);
}

/// **Rank `r`'s share meets its contract on the run.**
pub proof fn lemma_meets_share(rec: nat, r: nat)
    requires
        rec == 1 || rec == 2,
        r < 2,
    ensures
        meets(
            local_contract(share_local(r, wit_codec())),
            wit_sem(),
            wit_unit(rec, (19 + r) as nat),
        ),
        no_item_faulted(
            wit_codecs(),
            local_contract(share_local(r, wit_codec())),
            wit_unit(rec, (19 + r) as nat),
        ),
{
    let u = (19 + r) as nat;
    let j = op_index(rec, u, 0);
    let (w, s, y) = (
        sr_vals(j, b_hslice(r).0),
        sr_vals(j, b_fnorm(r).0),
        sr_vals(j + 1, b_share(r).0),
    );
    lemma_share_unit_touched(rec, r);
    lemma_witness_unit_ends(rec, u);
    lemma_witness_unit(rec, u);
    lemma_serving_state_row(rec, j, b_hslice(r).0);
    lemma_serving_state_row(rec, j, b_fnorm(r).0);
    lemma_serving_state_row(rec, j + 1, b_share(r).0);
    reveal(sr_vals);
    assert(y =~= wit_body(j));
    if r == 0 {
        assert(w[0] == 1real && s[0] == 1real && y[0] == 1real);
    } else {
        assert(r == 1);
        assert(w[0] == 2real && s[0] == 1real && y[0] == 2real);
    }
    lemma_share_product_rel(r, w, s, y);
    lemma_head_share(rec, r, wit_codec(), wit_sem(), wit_unit(rec, u), w, s, y);
}

// ---------------------------------------------------------------- Body unit 9: the gather
/// The gather touched both share rows and both gather buffers.
pub proof fn lemma_share_gather_touched(rec: nat)
    requires
        rec == 1 || rec == 2,
    ensures
        wh_touched(rec, gather_contract(wit_codec()), wit_unit(rec, 21)),
{
    let (k, c, m) = (gather_contract(wit_codec()), wit_codec(), wit_mem(op_index(rec, 21, 0)));
    lemma_gather_contract(c);
    lemma_head_tiles(rec, 0);
    lemma_head_tiles(rec, 1);
    lemma_serving_state_reads_tile(rec, k.events[0], m, 0, t_share(0), c);
    lemma_serving_state_reads_tile(rec, k.events[0], m, 1, t_share(1), c);
    lemma_serving_state_writes_rm(rec, k.events[0], m, 0, 0, c);
    lemma_serving_state_writes_rm(rec, k.events[0], m, 1, 1, c);
    lemma_serving_state_touched(k, rec, 21);
}

/// **The joint gather meets its contract on the run.**
pub proof fn lemma_meets_gather(rec: nat)
    requires
        rec == 1 || rec == 2,
    ensures
        meets(gather_contract(wit_codec()), wit_sem(), wit_unit(rec, 21)),
        no_item_faulted(wit_codecs(), gather_contract(wit_codec()), wit_unit(rec, 21)),
{
    let j = op_index(rec, 21, 0);
    let (a0, a1, y) = (sr_vals(j, 34), sr_vals(j, 35), sr_vals(j + 1, 36));
    lemma_share_gather_touched(rec);
    lemma_witness_unit_ends(rec, 21);
    lemma_witness_unit(rec, 21);
    lemma_serving_state_row(rec, j, 34);
    lemma_serving_state_row(rec, j, 35);
    lemma_serving_state_row(rec, j + 1, 36);
    lemma_serving_state_row(rec, j + 1, 37);
    reveal(sr_vals);
    assert(sr_vals(j + 1, 37) =~= y);
    assert(y =~= wit_body(j));
    assert(y =~= a0 + a1);
    lemma_share_concat_rel(a0, a1, y);
    lemma_head_gather(rec, wit_codec(), wit_sem(), wit_unit(rec, 21), a0, a1, y);
}

// ---------------------------------------------------------------- Body units 10 and 11: the
// permutes
/// Rank `q`'s permute touched its gather buffer and its logits row.
pub proof fn lemma_share_permute_touched(rec: nat, q: nat)
    requires
        rec == 1 || rec == 2,
        q < 2,
    ensures
        wh_touched(rec, permute_contract(q, wit_codec()), wit_unit(rec, (22 + q) as nat)),
{
    let (k, c, m) = (
        permute_contract(q, wit_codec()),
        wit_codec(),
        wit_mem(op_index(rec, (22 + q) as nat, 0)),
    );
    lemma_permute_contract(q, c);
    lemma_head_tiles(rec, q);
    lemma_serving_state_reads_rm(rec, k.events[0], m, 0, q, c);
    lemma_serving_state_writes_tile(rec, k.events[0], m, 0, t_logits(q), c);
    lemma_serving_state_touched(k, rec, (22 + q) as nat);
}

/// **Rank `q`'s permute meets its contract on the run.**
pub proof fn lemma_meets_permute(rec: nat, q: nat)
    requires
        rec == 1 || rec == 2,
        q < 2,
    ensures
        meets(permute_contract(q, wit_codec()), wit_sem(), wit_unit(rec, (22 + q) as nat)),
        no_item_faulted(
            wit_codecs(),
            permute_contract(q, wit_codec()),
            wit_unit(rec, (22 + q) as nat),
        ),
{
    let u = (22 + q) as nat;
    let j = op_index(rec, u, 0);
    let x = sr_vals(j, b_gather(q).0);
    lemma_share_permute_touched(rec, q);
    lemma_witness_unit_ends(rec, u);
    lemma_witness_unit(rec, u);
    lemma_serving_state_row(rec, j, b_gather(q).0);
    lemma_serving_state_row(rec, j + 1, b_logits(q).0);
    reveal(sr_vals);
    assert(sr_vals(j + 1, b_logits(q).0) =~= x);
    lemma_head_permute(rec, q, wit_codec(), wit_sem(), wit_unit(rec, u), x);
}

} // verus!
