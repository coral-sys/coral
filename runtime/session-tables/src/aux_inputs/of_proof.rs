//! **The values of a prompt, found in one walk over its input tokens**
//! (`AuxiliaryInputLedger::of`). For each kind the walk keeps the place after the value that it
//! took last. The values from there on are those that the claim's `value_at` counts from the number
//! of runs begun so far ([`next_right`]). So the value that it takes at the first token of a run is
//! the one that `uses` names.
#![cfg_attr(
    not(verus_keep_ghost),
    allow(
        unused_imports,
        dead_code,
        reason = "proofs: plain cargo erases what reads them"
    )
)]
use super::*;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::aux_inputs::{
    begun, aux_inputs_fit, count_named, kind_fits, named_from, nth_named, place_at,
    GhostAuxiliaryInputKind,
};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::links::LinksV;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::request::{input_tokens, ReqInput};
#[cfg(verus_keep_ghost)]
use coral_spec::model::value::GhostNamedTensor;
use vstd::prelude::*;

verus! {

/// From place `n` on, the tensors named `name` are those after the first `c` of them.
#[verifier::opaque]
pub(super) open spec fn next_right(
    s: Seq<GhostNamedTensor>,
    name: Seq<char>,
    n: nat,
    c: nat,
) -> bool {
    forall|r: nat| #[trigger] nth_named(s, name, r, n) == nth_named(s, name, c + r, 1)
}

/// The walk is right before input token `row` and kind `k`: for the kinds before `k` it has already
/// counted input token `row`.
#[verifier::opaque]
pub(super) open spec fn all_next(
    l: LinksV,
    q: ReqInput,
    next: Seq<usize>,
    row: int,
    k: int,
) -> bool {
    forall|x: int|
        0 <= x < next.len() ==> next_right(
            q.inputs,
            l.aux_input_kinds[x].name,
            (#[trigger] next[x]) as nat,
            begun(
                l.aux_input_kinds[x],
                q,
                if x < k {
                    row
                } else {
                    row - 1
                },
            ),
        )
}

/// The list has a value of kind `k` at token index `r`.
pub(super) open spec fn listed(vs: Seq<AuxiliaryInput>, r: int, k: int) -> bool {
    exists|i: int| 0 <= i < vs.len() && (#[trigger] vs[i]).token_index == r && vs[i].kind == k
}

/// What the list says of the input tokens before `row`, and of the kinds before `k` at input token
/// `row`.
#[verifier::opaque]
pub(super) open spec fn taken(
    l: LinksV,
    at: Loc,
    q: ReqInput,
    vs: Seq<AuxiliaryInput>,
    row: int,
    k: int,
) -> bool {
    &&& forall|i: int|
        0 <= i < vs.len() ==> (#[trigger] vs[i]).value.ledger() == at && aux_input_placed_correctly(
            l,
            q,
            vs[i],
        )
    &&& forall|r: int, x: int|
        0 <= x < l.aux_input_kinds.len() && (0 <= r < row || r == row && x < k)
            && #[trigger] place_at(l.aux_input_kinds[x], q, r) == Some(0nat) ==> listed(vs, r, x)
}

/// The walk is right before the first input token.
pub(super) proof fn lemma_walk_starts(l: LinksV, at: Loc, q: ReqInput, next: Seq<usize>)
    requires
        forall|x: int| 0 <= x < next.len() ==> next[x] == 1,
    ensures
        all_next(l, q, next, 0, 0) && taken(l, at, q, Seq::empty(), 0, 0),
{
    reveal(all_next);
    reveal(next_right);
    reveal(taken);
}

/// After the last kind the walk goes on to the next input token.
pub(super) proof fn lemma_walk_row(
    l: LinksV,
    at: Loc,
    q: ReqInput,
    next: Seq<usize>,
    vs: Seq<AuxiliaryInput>,
    row: int,
)
    requires
        all_next(l, q, next, row, next.len() as int) && taken(l, at, q, vs, row, next.len() as int)
            && next.len() == l.aux_input_kinds.len(),
    ensures
        all_next(l, q, next, row + 1, 0) && taken(l, at, q, vs, row + 1, 0),
{
    reveal(all_next);
    reveal(taken);
}

/// A tensor of another name is not counted.
pub(super) proof fn lemma_walk_past(s: Seq<GhostNamedTensor>, name: Seq<char>, n: nat, c: nat)
    requires
        next_right(s, name, n, c) && n < s.len() && s[n as int].name != name,
    ensures
        next_right(s, name, n + 1, c),
{
    reveal(next_right);
    assert forall|r: nat| #[trigger]
        nth_named(s, name, r, n + 1) == nth_named(s, name, c + r, 1) by {
        assert(nth_named(s, name, r, n) == nth_named(s, name, r, n + 1));
    }
}

/// A tensor of this name is the next one.
proof fn lemma_walk_hit(s: Seq<GhostNamedTensor>, name: Seq<char>, n: nat, c: nat)
    requires
        next_right(s, name, n, c) && n < s.len() && s[n as int].name == name,
    ensures
        nth_named(s, name, c, 1) == Some(n) && next_right(s, name, n + 1, c + 1),
{
    reveal(next_right);
    assert(nth_named(s, name, 0, n) == nth_named(s, name, c + 0, 1));
    assert forall|r: nat| #[trigger]
        nth_named(s, name, r, n + 1) == nth_named(s, name, c + 1 + r, 1) by {
        assert(nth_named(s, name, r + 1, n) == nth_named(s, name, c + (r + 1), 1));
        assert(nth_named(s, name, r + 1, n) == nth_named(s, name, r, n + 1));
    }
}

/// If a name has a tensor with number `r`, counted from 0, it has more than `r` tensors.
proof fn lemma_named_many(s: Seq<GhostNamedTensor>, name: Seq<char>, r: nat, from: nat)
    requires
        nth_named(s, name, r, from) is Some,
    ensures
        r < named_from(s, name, from),
    decreases s.len() - from,
{
    if s[from as int].name != name {
        lemma_named_many(s, name, r, from + 1);
    } else if r > 0 {
        lemma_named_many(s, name, (r - 1) as nat, from + 1);
    }
}

/// A kind whose values stand for no input token begins nowhere.
proof fn lemma_none_begun(b: GhostAuxiliaryInputKind, q: ReqInput, i: int)
    requires
        b.places matches Some(p) ==> p.tokens == 0,
    ensures
        begun(b, q, i) == 0,
    decreases i + 1,
{
    if i >= 0 {
        lemma_none_begun(b, q, i - 1);
    }
}

/// Input token `row` is no first token of kind `k`: the walk goes on.
pub(super) proof fn lemma_walk_skips(
    l: LinksV,
    at: Loc,
    q: ReqInput,
    next: Seq<usize>,
    vs: Seq<AuxiliaryInput>,
    row: int,
    k: int,
)
    requires
        all_next(l, q, next, row, k) && taken(l, at, q, vs, row, k) && next.len()
            == l.aux_input_kinds.len(),
        0 <= row && 0 <= k < l.aux_input_kinds.len() && place_at(l.aux_input_kinds[k], q, row)
            != Some(0nat),
    ensures
        all_next(l, q, next, row, k + 1) && taken(l, at, q, vs, row, k + 1),
{
    reveal(all_next);
    reveal(taken);
    assert(begun(l.aux_input_kinds[k], q, row) == begun(l.aux_input_kinds[k], q, row - 1));
}

/// **At the first token of kind `k` the walk takes the value that `uses` names there**: `j` is the
/// first place from `next[k]` on with the kind's name.
pub(super) proof fn lemma_walk_takes(
    l: LinksV,
    at: Loc,
    q: ReqInput,
    next: Seq<usize>,
    vs: Seq<AuxiliaryInput>,
    v: AuxiliaryInput,
    j: usize,
)
    requires
        ({
            let (row, k) = (v.token_index as int, v.kind as int);
            let b = l.aux_input_kinds[k];
            &&& all_next(l, q, next, row, k) && taken(l, at, q, vs, row, k) && next.len()
                == l.aux_input_kinds.len()
            &&& k < l.aux_input_kinds.len() && row < input_tokens(q).len() && aux_inputs_fit(l, q)
            &&& b.places matches Some(p) && coral_spec::serving::aux_inputs::prompt_token_at(q, row)
                == p.first
            &&& 1 <= j < q.inputs.len() && j < usize::MAX && q.inputs[j as int].name == b.name
            &&& next_right(q.inputs, b.name, j as nat, begun(b, q, row - 1))
            &&& v.value.ledger() == at && v.value.spec_data() == q.inputs[j as int].data
        }),
    ensures
        all_next(
            l,
            q,
            next.update(v.kind as int, (j + 1) as usize),
            v.token_index as int,
            v.kind + 1,
        ),
        taken(l, at, q, vs.push(v), v.token_index as int, v.kind + 1),
{
    let (row, k) = (v.token_index as int, v.kind as int);
    let b = l.aux_input_kinds[k];
    let c = begun(b, q, row - 1);
    let next2 = next.update(k, (j + 1) as usize);
    let vs2 = vs.push(v);
    lemma_walk_hit(q.inputs, b.name, j as nat, c);
    assert(b.places->Some_0.tokens > 0) by {
        if b.places->Some_0.tokens == 0 {
            lemma_none_begun(b, q, row - 1);
            lemma_none_begun(b, q, input_tokens(q).len() - 1);
            lemma_named_many(q.inputs, b.name, c, 1);
            reveal(aux_inputs_fit);
            assert(kind_fits(l, b, q));
        }
    }
    assert(place_at(b, q, row) == Some(0nat));
    assert(begun(b, q, row) == c + 1);
    assert(aux_input_placed_correctly(l, q, v));
    assert(all_next(l, q, next2, row, k + 1)) by {
        reveal(all_next);
        assert forall|x: int| 0 <= x < next2.len() implies next_right(
            q.inputs,
            l.aux_input_kinds[x].name,
            (#[trigger] next2[x]) as nat,
            begun(
                l.aux_input_kinds[x],
                q,
                if x < k + 1 {
                    row
                } else {
                    row - 1
                },
            ),
        ) by {
            if x != k {
                assert(next2[x] == next[x]);
            }
        }
    }
    assert(taken(l, at, q, vs2, row, k + 1)) by {
        reveal(taken);
        assert forall|i: int| 0 <= i < vs2.len() implies (#[trigger] vs2[i]).value.ledger() == at
            && aux_input_placed_correctly(l, q, vs2[i]) by {
            if i < vs.len() {
                assert(vs2[i] == vs[i]);
            }
        }
        assert forall|r: int, x: int|
            0 <= x < l.aux_input_kinds.len() && (0 <= r < row || r == row && x < k + 1)
                && #[trigger] place_at(l.aux_input_kinds[x], q, r) == Some(0nat) implies listed(
            vs2,
            r,
            x,
        ) by {
            if r == row && x == k {
                assert(vs2[vs.len() as int] == v);
            } else {
                assert(listed(vs, r, x));
                let i = choose|i: int|
                    0 <= i < vs.len() && (#[trigger] vs[i]).token_index == r && vs[i].kind == x;
                assert(vs2[i] == vs[i]);
            }
        }
    }
}

/// After the last input token the list is that of the request's auxiliary inputs.
pub(super) proof fn lemma_walk_ends(l: LinksV, at: Loc, q: ReqInput, vs: Seq<AuxiliaryInput>)
    requires
        l.aux_input_kinds.len() > 0 && aux_inputs_fit(l, q) && taken(
            l,
            at,
            q,
            vs,
            input_tokens(q).len() as int,
            0,
        ),
    ensures
        lists_aux_inputs(l, at, q, vs),
{
    reveal(taken);
    reveal(lists_aux_inputs);
    assert forall|r: int, k: int|
        0 <= r < input_tokens(q).len() && 0 <= k < l.aux_input_kinds.len() && #[trigger] place_at(
            l.aux_input_kinds[k],
            q,
            r,
        ) == Some(0nat) implies exists|i: int|
        0 <= i < vs.len() && (#[trigger] vs[i]).token_index == r && vs[i].kind == k by {
        assert(listed(vs, r, k));
    }
}

} // verus!
