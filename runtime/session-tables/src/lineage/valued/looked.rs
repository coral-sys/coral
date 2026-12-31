//! **What one look at each input token of a piece says** (`StepSchema::plain_input_token`,
//! `Lineage::check_values`): its four bytes are its key, and the key says which value it reads and
//! at which place of the value it stands.
#![cfg_attr(not(verus_keep_ghost), allow(unused_imports, dead_code))]
use super::super::keys::read::*;
use super::*;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::{checkpoint::nats, tensor::u32_bytes};
use vstd::prelude::*;

verus! {

/// **Input token `i` of the bytes `b` has the key that its four bytes stand for**, where the schema
/// has a kind of value.
pub(super) proof fn lemma_byte_key(g: StepSchema, b: Seq<u8>, i: int, x: u32)
    requires
        value_edges_ok(g) && g.values@.len() > 0,
        0 <= i && 4 * i + 4 <= b.len(),
        u32_bytes(x) == b.subrange(4 * i, 4 * i + 4),
    ensures
        g.input_form.width == 4 && token_id_in(record::input_token_at(g, b, i)) == x,
{
    reveal(value_edges_ok);
    let r = record::input_token_at(g, b, i);
    assert(nats(g.input_form.shape@) =~= Seq::<nat>::empty());
    assert(r.bytes == b.subrange(4 * i, 4 * i + 4));
    lemma_row_key(r, x);
}

/// The first `n` input tokens of the bytes `b` are places of no value.
// verus-lint: allow(bytes): a request's rows as the lineage has them
pub(super) open spec fn tokens_without_value_below(g: StepSchema, b: Seq<u8>, n: int) -> bool {
    forall|i: int|
        0 <= i < n ==> !valued(g.links(), token_id_in(#[trigger] record::input_token_at(g, b, i)))
}

/// If all input tokens of the bytes `b` were looked at and are places of no value,
/// `plain_token_ids` holds.
pub(super) proof fn lemma_plain_all(g: StepSchema, b: Seq<u8>)
    requires
        value_edges_ok(g) && g.values@.len() > 0,
        tokens_without_value_below(g, b, b.len() as int / 4),
    ensures
        plain_token_ids(g, b),
{
    reveal(value_edges_ok);
    reveal(plain_token_ids);
}

/// What [`StepSchema::value_read_by_key`] says of key `x`: which kind its input token reads, the
/// value's number, and which place of the value it is.
// verus-lint: allow(no-new-open-spec): what read_by ensures, which its callers in other crates read
// verus-lint: allow(closed-by-default-owed): heavy, and each proof that uses it reads its body
pub open spec fn key_reads_value(vs: Seq<ValueLink>, x: nat, r: Option<(usize, u32, u32)>) -> bool {
    match r {
        None => forall|k: int| #[trigger] number_of(vs, x, k) is None,
        Some((k, n, p)) => k < vs.len() && number_of(vs, x, k as int) == Some(n as nat)
            && token_id_of(vs, x) == vs[k as int].first + p && p < vs[k as int].tokens && forall|
            j: int,
        |
            j != k ==> #[trigger] number_of(vs, x, j) is None,
    }
}

/// `low` and `high` are the least first token and the greatest end of the first `k` kinds, which
/// kinds `a` and `b` have.
pub(super) open spec fn value_token_range_below(
    g: StepSchema,
    k: int,
    low: u32,
    high: u32,
    a: int,
    b: int,
) -> bool {
    &&& forall|i: int|
        0 <= i < k ==> low <= (#[trigger] g.values@[i]).first && g.values@[i].first
            + g.values@[i].tokens <= high
    &&& k == 0 ==> low == u32::MAX && high == 0
    &&& k > 0 ==> 0 <= a < k && 0 <= b < k && g.values@[a].first == low && g.values@[b].first
        + g.values@[b].tokens == high
}

/// The range with one more kind looked at.
pub(super) proof fn lemma_range_next(g: StepSchema, k: int, low: u32, high: u32, a: int, b: int)
    requires
        value_edges_ok(g) && 0 <= k < g.values@.len() && value_token_range_below(
            g,
            k,
            low,
            high,
            a,
            b,
        ),
    ensures
        ({
            let v = g.values@[k];
            &&& v.first < u32::MAX && v.first + v.tokens <= u32::MAX && v.first + v.tokens > 0
            &&& value_token_range_below(
                g,
                k + 1,
                if v.first < low {
                    v.first
                } else {
                    low
                },
                if v.first + v.tokens > high {
                    (v.first + v.tokens) as u32
                } else {
                    high
                },
                if v.first < low {
                    k
                } else {
                    a
                },
                if v.first + v.tokens > high {
                    k
                } else {
                    b
                },
            )
        }),
{
    reveal(value_edges_ok);
    assert(kind_apart(g, g.values@[k]));
}

/// The range of all kinds is that of the keys (`keys::low` and `span`).
pub(super) proof fn lemma_range_all(g: StepSchema, low: u32, high: u32, a: int, b: int)
    requires
        value_edges_ok(g) && g.values@.len() > 0 && value_token_range_below(
            g,
            g.values@.len() as int,
            low,
            high,
            a,
            b,
        ),
    ensures
        low < high && keys::low(g.links()) == low && span(g.links()) == high - low,
{
    reveal(value_edges_ok);
    let vs = g.links();
    assert forall|i: int| 0 <= i < vs.len() implies (#[trigger] vs[i]).tokens > 0 && low
        <= vs[i].first && vs[i].first + vs[i].tokens <= high by {
        assert(kind_apart(g, g.values@[i]));
    }
    lemma_range_is(vs, low as nat, high as nat, a, b);
}

/// Key `x` is of the token `token_id`, and reads value `number` of the kind that has this token, if
/// one has.
pub(super) open spec fn key_split(g: StepSchema, x: nat, token_id: nat, number: nat) -> bool {
    token_id_of(g.links(), x) == token_id && forall|k: int| #[trigger]
        number_of(g.links(), x, k) == if 0 <= k < g.values@.len() && places(
            g.values@[k].link(),
            token_id,
        ) {
            Some(number)
        } else {
            None::<nat>
        }
}

/// **What the range of the place tokens makes of key `x`**: below the range it reads no value, and
/// from there on one division splits it.
pub(super) proof fn lemma_key_read(g: StepSchema, x: u32, low: u32, high: u32, a: int, b: int)
    requires
        schema_ok(g) && value_token_range_below(g, g.values@.len() as int, low, high, a, b),
    ensures
        x < low || high <= low ==> key_reads_value(g.links(), x as nat, None),
        x >= low && low < high ==> key_split(
            g,
            x as nat,
            (low + (x - low) % (high - low)) as nat,
            ((x - low) / (high - low)) as nat,
        ),
{
    let vs = g.links();
    if g.values@.len() == 0 {
        lemma_no_number(vs, x as nat);
    } else {
        lemma_range_all(g, low, high, a, b);
        lemma_key_split(vs, x as nat, low as nat, high as nat);
        assert forall|k: int| 0 <= k < vs.len() implies #[trigger] vs[k]
            == g.values@[k].link() by {}
    }
}

/// If kind `k` has the token of key `x` as its place `p`, no other kind has it.
pub(super) proof fn lemma_reads_kind(g: StepSchema, x: nat, k: usize, n: u32, p: u32)
    requires
        value_edges_ok(g) && k < g.values@.len(),
        token_id_of(g.links(), x) == g.values@[k as int].first + p && p
            < g.values@[k as int].tokens,
        number_of(g.links(), x, k as int) == Some(n as nat),
    ensures
        key_reads_value(g.links(), x, Some((k, n, p))),
{
    reveal(value_edges_ok);
    let vs = g.links();
    assert forall|j: int| j != k implies #[trigger] number_of(vs, x, j) is None by {
        lemma_number_place(vs, x, j);
        if 0 <= j < vs.len() {
            let (a, b) = (g.values@[j], g.values@[k as int]);
            assert(two_apart(a, b) || two_apart(b, a));
            assert(vs[j] == a.link() && vs[k as int] == b.link());
            assert(!places(vs[j], token_id_of(vs, x)));
        }
    }
}

impl Lineage {
    /// Input token `i` of the input `token_ids` may be linked, as an input token of the piece
    /// `lo..hi`: a step holds each value that it reads, and the piece neither begins nor ends
    /// inside a value.
    // verus-lint: allow(bytes): a request's rows as the lineage has them
    pub(super) open spec fn input_token_ready(
        &self,
        token_ids: Seq<u8>,
        i: int,
        lo: int,
        hi: int,
    ) -> bool {
        let (vs, x) = (
            self.schema().links(),
            token_id_in(record::input_token_at(self.schema(), token_ids, i)),
        );
        &&& forall|k: int|
            0 <= k < vs.len() ==> (#[trigger] number_of(vs, x, k) matches Some(n) ==> self.holder(
                k as nat,
                n,
            ) is Some)
        &&& i == lo ==> starts_whole(vs, x)
        &&& i + 1 == hi ==> input_tokens_computed_after(vs, x) == 0
    }

    /// One look at input token `i`, whose key is `x`, shows that it is ready.
    pub(super) proof fn lemma_row_looked(
        &self,
        token_ids: Seq<u8>,
        i: int,
        lo: int,
        hi: int,
        x: u32,
        r: Option<(usize, u32, u32)>,
    )
        requires
            value_edges_ok(self.schema()) && self.schema().values@.len() > 0,
            0 <= i && 4 * i + 4 <= token_ids.len() && u32_bytes(x) == token_ids.subrange(
                4 * i,
                4 * i + 4,
            ),
            key_reads_value(self.schema().links(), x as nat, r),
            r matches Some((k, n, p)) ==> {
                let v = self.schema().values@[k as int];
                &&& self.holder(k as nat, n as nat) is Some
                &&& !(v.together && (i == lo && p != 0 || i + 1 == hi && p + 1 != v.tokens))
            },
        ensures
            self.input_token_ready(token_ids, i, lo, hi),
    {
        let vs = self.schema().links();
        lemma_byte_key(self.schema(), token_ids, i, x);
        match r {
            None => lemma_plain_ends(vs, x as nat),
            Some((k, n, p)) => {
                assert(vs[k as int] == self.schema().values@[k as int].link());
                lemma_place_ends(vs, x as nat, k as int, p as nat);
            },
        }
    }

    /// **Each input token of the piece was looked at, so the piece is ready.**
    pub(super) proof fn lemma_ready_all(&self, l: StepsToLink, token_ids: Seq<u8>)
        requires
            l.take matches LinkInputs::Input { root, lo, hi } && {
                &&& lo < hi && self.fact_of(*root).input == token_ids
                &&& forall|i: int|
                    lo <= i < hi ==> #[trigger] self.input_token_ready(
                        token_ids,
                        i,
                        lo as int,
                        hi as int,
                    )
            },
        ensures
            self.values_ready(l),
    {
        reveal(Lineage::values_ready);
        if let LinkInputs::Input { root, lo, hi } = l.take {
            let vs = self.schema().links();
            assert forall|j: int, k: int|
                0 <= j < hi - lo && 0 <= k < self.schema().values@.len() && #[trigger] number_of(
                    vs,
                    self.key_new(l, j)->0,
                    k,
                ) is Some implies self.value_step_read_by_new(l, j, k) is Some by {
                assert(self.input_token_ready(token_ids, lo + j, lo as int, hi as int));
            }
            assert(self.input_token_ready(token_ids, lo as int, lo as int, hi as int));
            assert(self.input_token_ready(token_ids, hi - 1, lo as int, hi as int));
            assert(lo + (hi - lo - 1) == hi - 1);
        }
    }
}

} // verus!
