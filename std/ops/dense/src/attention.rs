//! Attention over the keys and values of a window of steps.
use crate::places::*;
#[cfg(verus_keep_ghost)]
use crate::witness::*;
#[cfg(verus_keep_ghost)]
use coral_math::{
    index::row,
    linalg::xdot,
    real::{lemma_root_exists, root},
    sum::sum_range,
    vector::softmax,
};
use coral_graph_ir::plugin::list::Named;
use coral_graph_ir::plugin::op::{OpClass, OpSpec, PortBound, unlimited_exec};
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::unlimited;
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::attr_words;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::Tensor;
use coral_spec::model::graph::OpKind;
use vstd::prelude::*;

pub mod examples;
pub mod window;

verus! {

/// `coral/attention`. Words: places, heads, kv_heads, dim, mask, window, skip, format. Inputs:
/// queries, `places` rows of `heads` heads of `dim`; keys and values, one member for each step that
/// the input reads, each `places` rows of `kv_heads` heads of `dim`; and, when `skip` is 1, the
/// marks, one member for each step, each `places` numbers. The key places are the places of all
/// members in window order; the queries are the last member's places. Each head is one
/// `attend_head`, over the key places that its query sees (`sees`). `heads / kv_heads` query heads
/// share a key head.
pub struct Attend;

/// Which key places a query sees.
pub ghost struct KeySight {
    /// Places in each member.
    pub places: nat,
    /// 0: every key place. 1: those up to the query's own (causal). 2: the last `window` of those.
    pub mask: nat,
    /// How many key places mask 2 lets a query see.
    pub window: nat,
    /// 1: a key place whose mark is 0 is left out.
    pub skip: nat,
}

/// The query at place `p` of the last of `m` members sees key place `t`.
// verus-lint: allow(no-new-open-spec): the meaning of `attention`'s mask words
pub open spec fn sees(r: KeySight, marks: Seq<Tensor>, m: nat, p: nat, t: nat) -> bool {
    let own = (m - 1) * r.places + p;
    &&& r.mask != 0 ==> t <= own
    &&& r.mask == 2 ==> own < t + r.window
    &&& r.skip == 1 ==> marks[t as int / r.places as int][t as int % r.places as int] != 0real
}

/// The key places that the query at place `p` sees, in order.
#[verifier::opaque]
pub open spec fn seen(r: KeySight, marks: Seq<Tensor>, m: nat, p: nat) -> Seq<nat> {
    Seq::new(m * r.places, |t: int| t as nat).filter(|t: nat| sees(r, marks, m, p, t))
}

/// Head `g` at each of the key places `at`, from members of `places` rows of `width`.
// verus-lint: allow(no-new-open-spec): what one head of `attention` reads
pub open spec fn head_rows(
    x: Seq<Tensor>,
    places: nat,
    width: nat,
    dim: nat,
    g: nat,
    at: Seq<nat>,
) -> Seq<Tensor> {
    Seq::new(
        at.len(),
        |j: int|
            row(
                row(x[at[j] as int / places as int], width, (at[j] as int % places as int) as nat),
                dim,
                g,
            ),
    )
}

/// The scores of one query head against the keys: the dot products over the square root of the
/// head's size.
// verus-lint: allow(no-new-open-spec): the meaning of `attention` at one head
pub open spec fn scores(q: Tensor, keys: Seq<Tensor>) -> Seq<real> {
    Seq::new(keys.len(), |j: int| xdot(q, keys[j]) / root(2, q.len() as real)->Some_0)
}

/// **One head**: the values, weighted by the softmax of the scores.
#[verifier::opaque]
pub open spec fn attend_head(q: Tensor, keys: Seq<Tensor>, values: Seq<Tensor>) -> Tensor {
    let p = softmax(scores(q, keys));
    Seq::new(q.len(), |e: int| sum_range(|j: int| p[j] * values[j][e], 0, keys.len() as int))
}

/// The sizes that the words give, by name.
pub ghost struct Heads {
    /// Rows in each member.
    pub places: nat,
    /// Query heads.
    pub heads: nat,
    /// Key and value heads.
    pub kv_heads: nat,
    /// Entries in each head.
    pub dim: nat,
}

/// The result at one place, all heads, where `at` are the key places that it sees. Query head `h`
/// reads key head `h / (heads / kv_heads)`.
#[verifier::opaque]
pub open spec fn attended(
    z: Heads,
    q: Tensor,
    keys: Seq<Tensor>,
    values: Seq<Tensor>,
    at: Seq<nat>,
) -> Tensor {
    let g = |h: nat| (h as int / (z.heads as int / z.kv_heads as int)) as nat;
    by_row(
        z.heads,
        z.dim,
        |h: nat|
            attend_head(
                row(q, z.dim, h),
                head_rows(keys, z.places, z.kv_heads * z.dim, z.dim, g(h), at),
                head_rows(values, z.places, z.kv_heads * z.dim, z.dim, g(h), at),
            ),
    )
}

/// There are `m` members, each of `len` entries.
#[verifier::opaque]
pub open spec fn members(x: Seq<Tensor>, m: nat, len: nat) -> bool {
    x.len() == m && forall|j: int| 0 <= j < m ==> (#[trigger] x[j]).len() == len
}

/// The sizes that the words give.
// verus-lint: allow(no-new-open-spec): the words by name
pub open spec fn heads_of(w: Seq<nat>) -> Heads {
    Heads { places: w[0], heads: w[1], kv_heads: w[2], dim: w[3] }
}

/// Which key places the words let a query see.
// verus-lint: allow(no-new-open-spec): the words by name
pub open spec fn reach_of(w: Seq<nat>) -> KeySight {
    KeySight { places: w[0], mask: w[4], window: w[5], skip: w[6] }
}

/// The marks: none when the words do not ask for them.
// verus-lint: allow(no-new-open-spec): an input by name
pub open spec fn marks_of(w: Seq<nat>, ins: Seq<Seq<Tensor>>) -> Seq<Tensor> {
    if w[6] == 1 {
        ins[3]
    } else {
        Seq::empty()
    }
}

/// The inputs have the lengths the words give.
#[verifier::opaque]
pub open spec fn attention_fits(w: Seq<nat>, ins: Seq<Seq<Tensor>>) -> bool {
    let (z, m) = (heads_of(w), ins[1].len());
    &&& ins.len() == 3 + w[6] && m >= 1
    &&& members(ins[0], 1, z.places * (z.heads * z.dim))
    &&& members(ins[1], m, z.places * (z.kv_heads * z.dim))
    &&& members(ins[2], m, z.places * (z.kv_heads * z.dim))
    &&& w[6] == 1 ==> members(ins[3], m, z.places)
}

/// Every query sees at least one key place.
#[verifier::opaque]
pub open spec fn all_see(r: KeySight, marks: Seq<Tensor>, m: nat) -> bool {
    forall|p: nat| p < r.places ==> #[trigger] seen(r, marks, m, p).len() > 0
}

/// The value of `attention`. If any query sees no key place, the whole result has no value. With a
/// causal mask and marks, that happens at a step whose first place is padding, so a graph that pads
/// on the left must use mask 0, or no marks.
#[verifier::opaque]
pub open spec fn attention_exact(w: Seq<nat>, ins: Seq<Seq<Tensor>>) -> Option<Tensor> {
    let (z, r, m, marks) = (heads_of(w), reach_of(w), ins[1].len(), marks_of(w, ins));
    if attention_fits(w, ins) && root(2, z.dim as real) is Some && all_see(r, marks, m) {
        Some(
            by_row(
                z.places,
                z.heads * z.dim,
                |p: nat|
                    attended(
                        z,
                        row(ins[0][0], z.heads * z.dim, p),
                        ins[1],
                        ins[2],
                        seen(r, marks, m, p),
                    ),
            ),
        )
    } else {
        None
    }
}

/// The words are well formed: sizes of at least 1, a known mask, a window exactly when the mask has
/// one, and key heads that divide the heads.
#[verifier::opaque]
pub open spec fn attention_wf(w: Seq<nat>) -> bool {
    &&& w.len() == 8
    &&& w[0] >= 1 && w[1] >= 1 && w[2] >= 1 && w[3] >= 1
    &&& w[1] == (w[1] as int / w[2] as int) * w[2]
    &&& w[4] <= 2 && (w[4] == 2 <==> w[5] >= 1)
    &&& w[6] <= 1 && w[7] <= 1
}

/// With a single member, a query sees its own place, unless the marks are used and that place is
/// marked 0.
proof fn lemma_sees_itself(r: KeySight, marks: Seq<Tensor>, p: nat)
    requires
        p < r.places,
        r.mask == 2 ==> r.window >= 1,
        r.skip == 1 ==> marks[0][p as int] != 0real,
    ensures
        seen(r, marks, 1, p).len() > 0,
{
    broadcast use vstd::seq_lib::group_filter_ensures;

    reveal(seen);
    let s = Seq::new(1 * r.places, |t: int| t as nat);
    let f = |t: nat| sees(r, marks, 1, p, t);
    vstd::arithmetic::div_mod::lemma_basic_div(p as int, r.places as int);
    vstd::arithmetic::div_mod::lemma_small_mod(p, r.places);
    assert(s[p as int] == p && f(p));
    assert(s.filter(f).contains(p));
}

/// **Attention has a value** on some inputs of the lengths that its words give, one member each:
/// those whose elements are all 1, so that no mark is 0.
proof fn lemma_attention_has_value(w: Seq<nat>, lens: Seq<u64>)
    requires
        w.len() == 8 && w[0] >= 1 && w[6] <= 1,
        w[4] == 2 ==> w[5] >= 1,
        lens.len() == 3 + w[6],
        lens[0] == w[0] * (w[1] * w[3]) && lens[1] == w[0] * (w[2] * w[3]) && lens[2] == w[0] * (
        w[2] * w[3]),
        w[6] == 1 ==> lens[3] == w[0],
    ensures
        attention_exact(w, inputs(lens, 1real)) is Some,
{
    lemma_root_exists(w[3] as real);
    reveal(attention_exact);
    reveal(attention_fits);
    reveal(members);
    reveal(all_see);
    let ins = inputs(lens, 1real);
    let r = reach_of(w);
    lemma_inputs(lens, 1real);
    lemma_root_exists(w[3] as real);
    assert forall|p: nat| p < r.places implies #[trigger] seen(r, marks_of(w, ins), 1, p).len()
        > 0 by {
        lemma_sees_itself(r, marks_of(w, ins), p);
    }
}

impl Named for Attend {
    open spec fn id() -> Seq<char> {
        "coral/attention"@
    }

    fn id_exec() -> (s: &'static str) {
        "coral/attention"
    }
}

impl OpSpec for Attend {
    open spec fn ports() -> (Seq<PortBound>, Option<PortBound>) {
        (unlimited(3), Some(PortBound::Unlimited))
    }

    fn ports_exec() -> (r: (Vec<PortBound>, Option<PortBound>)) {
        (unlimited_exec(3), Some(PortBound::Unlimited))
    }

    open spec fn class(w: Seq<nat>) -> OpClass {
        OpClass::Rounded
    }

    fn class_exec(_w: &[u64]) -> (r: Option<OpClass>) {
        Some(OpClass::Rounded)
    }

    fn may_hand_on(_w: &[u64]) -> (r: bool) {
        false
    }

    fn meaning_exec() -> [u8; 32] {
        [
            0x15,
            0x8d,
            0x2b,
            0x46,
            0x44,
            0xc3,
            0x53,
            0x36,
            0x6c,
            0x9a,
            0xec,
            0xe1,
            0xe6,
            0x58,
            0xa7,
            0x21,
            0xbd,
            0x50,
            0x6f,
            0xf6,
            0x83,
            0xa0,
            0xcc,
            0x27,
            0x87,
            0x00,
            0xd6,
            0x4e,
            0x45,
            0xbb,
            0x04,
            0x7d,
        ]
    }

    open spec fn wf(w: Seq<nat>) -> bool {
        attention_wf(w)
    }

    open spec fn kind(w: Seq<nat>) -> OpKind {
        OpKind::Continuous
    }

    open spec fn exact(w: Seq<nat>, ins: Seq<Seq<Tensor>>) -> Option<Tensor> {
        attention_exact(w, ins)
    }

    proof fn lemma_class(w: Seq<nat>, ins: Seq<Seq<Tensor>>, out: Tensor) {
    }

    fn out_len(w: &[u64], lens: &[u64]) -> (n: Option<u64>) {
        proof {
            lemma_by_row_lens();
        }
        if w.len() != 8 || w[0] < 1 || w[6] > 1 || w[4] == 2 && w[5] < 1 {
            return None;
        }
        let (len, keys) = (
            product(w[0], product(w[1], w[3])?),
            product(w[0], product(w[2], w[3])?),
        );
        let fits = if w[6] == 1 {
            lens_are(lens, &[len, keys, keys, Some(w[0])])
        } else {
            lens_are(lens, &[len, keys, keys])
        };
        if fits {
            proof {
                lemma_inputs(lens@, 1real);
                lemma_attention_has_value(attr_words(w@), lens@);
                reveal(attention_exact);
            }
            len
        } else {
            None
        }
    }

    fn check(w: &[u64]) -> (r: Option<OpKind>) {
        proof {
            reveal(attention_wf);
        }
        if w.len() != 8 || w[0] < 1 || w[1] < 1 || w[2] < 1 || w[3] < 1 {
            return None;
        }
        let groups = match product(w[1] / w[2], w[2]) {
            Some(n) => n == w[1],
            None => false,
        };
        if groups && w[4] <= 2 && (w[4] == 2) == (w[5] >= 1) && w[6] <= 1 && check_number_format(
            w[7],
        ) {
            Some(OpKind::Continuous)
        } else {
            None
        }
    }
}

} // verus!
