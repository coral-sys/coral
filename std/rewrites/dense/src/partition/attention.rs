//! The split of attention by heads. A part has a run of the query heads and of the key heads that
//! they read, and the same window, mask and marks as the whole, so each of its heads equals the
//! corresponding head of the whole. One unit of the axis is `n` query heads and `nk` key heads,
//! where `n` is a multiple of `nk`: a unit never cuts a group of query heads that share a key head.
//!
//! `coral/attention-scaled` is attention of the queries times one number ([`Attends`]). The number
//! is the same for every head, so cutting the scaled queries gives the scaled cut of the queries,
//! and one proof serves both ops.
#[cfg(verus_keep_ghost)]
use crate::partition::cuts::*;
#[cfg(verus_keep_ghost)]
use crate::partition::rotate::{lemma_head_bounds, lemma_head_of_run, lemma_heads_run};
use crate::partition::small_ops::*;
#[cfg(verus_keep_ghost)]
use crate::partition::runs::*;
#[cfg(verus_keep_ghost)]
use coral_math::index::{lemma_index_digits, lemma_row, lemma_shift_digits, row};
use coral_op_dense::attention::Attend;
use coral_op_dense::attention_scaled::AttendScaled;
#[cfg(verus_keep_ghost)]
use coral_op_dense::attention_scaled::{attention_scaled_exact, rescaled, rescaled_inputs};
#[cfg(verus_keep_ghost)]
use coral_op_dense::attention::*;
#[cfg(verus_keep_ghost)]
use coral_math::real::root;
#[cfg(verus_keep_ghost)]
use coral_op_dense::copy::{Concat, Slice};
#[cfg(verus_keep_ghost)]
use coral_op_dense::places::{by_row, lemma_by_row, lemma_by_row_ext, lemma_by_row_len};
use coral_graph_ir::data::PartUseData;
#[cfg(verus_keep_ghost)]
use coral_graph_ir::data::{ops_den, opt_ops};
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::law::{part_use_ok, operator_semantics_of};
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::list::ids_distinct;
use coral_graph_ir::plugin::op::OpSpec;
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::{attr_words, At};
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
#[cfg(verus_keep_ghost)]
use coral_spec::optimization::preservation::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::{OpId, PartitionOps};
use vstd::prelude::*;

verus! {

/// The words of an attention that its split by heads leaves unchanged, and the heads in one unit of
/// the axis.
#[derive(Clone, Copy)]
pub struct Reading {
    /// Places per member of the window.
    pub places: u64,
    /// Entries per head.
    pub dim: u64,
    /// The mask word.
    pub mask: u64,
    /// The window word.
    pub window: u64,
    /// The skip word: 1 when the attention has marks as a fourth input.
    pub skip: u64,
    /// Key heads per unit.
    pub keys: u64,
    /// Query heads that share a key head.
    pub share: u64,
    /// The number whose root divides the scores: `attention-scaled`'s last word. `attention` has
    /// none, and it is 0.
    pub divisor: u64,
}

impl Reading {
    /// Query heads per unit.
    // verus-lint: allow(no-new-open-spec): what an attention's split must hold; the check ensures it and the split's lemma unfolds it
    pub open spec fn heads(self) -> nat {
        self.share as nat * self.keys as nat
    }

    /// The words of an attention with `units` units of heads, in number format `f`.
    // verus-lint: allow(no-new-open-spec): what an attention's split must hold; the check ensures it and the split's lemma unfolds it
    pub open spec fn words(self, units: nat, f: nat) -> Seq<nat> {
        let reach = seq![self.mask as nat, self.window as nat, self.skip as nat, f];
        seq![self.places as nat, units * self.heads(), units * self.keys as nat, self.dim as nat]
            + reach
    }

    /// A unit has a key head, each key head is read by a query head, and the skip word is 0 or 1.
    // verus-lint: allow(no-new-open-spec): what an attention's split must hold; the check ensures it and the split's lemma unfolds it
    pub open spec fn wf(self) -> bool {
        self.keys >= 1 && self.share >= 1 && self.skip <= 1
    }
}

/// The queries with one function applied to every entry.
// verus-lint: allow(no-new-open-spec): what an attention's split must hold; the check ensures it and the split's lemma unfolds it
pub open spec fn each(g: spec_fn(real) -> real, q: Tensor) -> Tensor {
    Seq::new(q.len(), |i: int| g(q[i]))
}

/// An op that is attention of its queries with one function applied to each entry. Its words are
/// the eight of `coral/attention`, then those of its own (`more`).
pub trait Attends: OpSpec + Sized {
    /// The words after the eight of `coral/attention`.
    spec fn more(z: Reading) -> Seq<nat>;

    /// The function applied to each entry of the queries. It depends on the sizes, not on the
    /// entry's place, head or column.
    spec fn change(z: Reading) -> spec_fn(real) -> real;

    /// The change goes by the entries of a head and the divisor alone, and not by how many heads
    /// there are.
    proof fn lemma_change(z: Reading, y: Reading)
        requires
            z.dim == y.dim && z.divisor == y.divisor,
        ensures
            Self::change(z) == Self::change(y),
            Self::more(z) == Self::more(y),
    ;

    /// The op's value is that of attention on the changed queries.
    proof fn lemma_attends(z: Reading, units: nat, f: nat, ins: Seq<Seq<Tensor>>)
        ensures
            Self::exact(z.words(units, f) + Self::more(z), ins) == if reads_ok(z, ins) && heads_fit(
                z,
                units,
                ins,
            ) {
                Some(
                    attended_all(
                        z,
                        units,
                        each(Self::change(z), ins[0][0]),
                        (ins[1], ins[2]),
                        sight(z, ins),
                    ),
                )
            } else {
                None
            },
    ;

    /// Checks that op `o` has these words, with `heads` query heads and `keys` key heads.
    fn check_words(
        x: &SplitAxis,
        o: u64,
        z: Reading,
        heads: u64,
        keys: u64,
        units: Ghost<nat>,
    ) -> (r: bool)
        requires
            heads == units@ * z.heads(),
            keys == units@ * z.keys,
        ensures
            r ==> exists|f: nat|
                op_is::<Self>(
                    x.ops@,
                    OpId(o as nat),
                    #[trigger] z.words(units@, f) + Self::more(z),
                ),
    ;
}

impl Attends for Attend {
    open spec fn more(z: Reading) -> Seq<nat> {
        Seq::empty()
    }

    open spec fn change(z: Reading) -> spec_fn(real) -> real {
        |e: real| e
    }

    proof fn lemma_change(z: Reading, y: Reading) {
    }

    proof fn lemma_attends(z: Reading, units: nat, f: nat, ins: Seq<Seq<Tensor>>) {
        assert(z.words(units, f) + Self::more(z) =~= z.words(units, f));
        assert(each(Self::change(z), ins[0][0]) =~= ins[0][0]);
        lemma_attention_value(z, units, f, ins);
    }

    fn check_words(
        x: &SplitAxis,
        o: u64,
        z: Reading,
        heads: u64,
        keys: u64,
        units: Ghost<nat>,
    ) -> (r: bool) {
        let f = word_of(x.ops, o, 7);
        let words = [z.places, heads, keys, z.dim, z.mask, z.window, z.skip, f];
        let r = check_op_is::<Attend>(x.ops, o, &words);
        assert(attr_words(words@) =~= z.words(units@, f as nat) + Self::more(z));
        r
    }
}

impl Attends for AttendScaled {
    open spec fn more(z: Reading) -> Seq<nat> {
        seq![z.divisor as nat]
    }

    open spec fn change(z: Reading) -> spec_fn(real) -> real {
        |e: real|
            e * (root(2, z.dim as nat as real)->Some_0 / root(2, z.divisor as nat as real)->Some_0)
    }

    proof fn lemma_change(z: Reading, y: Reading) {
    }

    proof fn lemma_attends(z: Reading, units: nat, f: nat, ins: Seq<Seq<Tensor>>) {
        let (base, w) = (z.words(units, f), z.words(units, f) + Self::more(z));
        let other = rescaled_inputs(w, ins);
        assert(w.subrange(0, 8) =~= base);
        lemma_attention_value(z, units, f, other);
        lemma_rescaled(z, units, w, ins);
    }

    fn check_words(
        x: &SplitAxis,
        o: u64,
        z: Reading,
        heads: u64,
        keys: u64,
        units: Ghost<nat>,
    ) -> (r: bool) {
        let f = word_of(x.ops, o, 7);
        let words = [z.places, heads, keys, z.dim, z.mask, z.window, z.skip, f, z.divisor];
        let r = check_op_is::<AttendScaled>(x.ops, o, &words);
        assert(attr_words(words@) =~= z.words(units@, f as nat) + Self::more(z));
        r
    }
}

/// Rescaled inputs fit where the inputs do, each place sees the same key places, and the rescaled
/// queries are the changed queries of `AttendScaled`.
proof fn lemma_rescaled(z: Reading, units: nat, w: Seq<nat>, ins: Seq<Seq<Tensor>>)
    requires
        w.len() == 9 && w[3] == z.dim && w[8] == z.divisor,
    ensures
        reads_ok(z, rescaled_inputs(w, ins)) == reads_ok(z, ins),
        reads_ok(z, ins) ==> {
            let other = rescaled_inputs(w, ins);
            &&& heads_fit(z, units, other) == heads_fit(z, units, ins)
            &&& sight(z, other) == sight(z, ins)
            &&& other[0][0] == each(AttendScaled::change(z), ins[0][0]) && other[1] == ins[1]
                && other[2] == ins[2]
        },
{
    reveal(reads_ok);
    let (other, w1) = (rescaled_inputs(w, ins), z.words(1, 0));
    if ins.len() == 3 + z.skip {
        assert(other[0].len() == ins[0].len());
        assert(forall|i: int| 1 <= i < ins.len() ==> other[i] == ins[i]);
        assert(marks_of(w1, other) == marks_of(w1, ins));
        if ins[0].len() == 1 {
            assert(other[0][0] == rescaled(ins[0][0], w[3], w[8]));
            assert(other[0][0] =~= each(AttendScaled::change(z), ins[0][0]));
        }
    }
}

/// Op `o` is an attention of `units` units of heads, in some number format.
#[verifier::opaque]
pub open spec fn is_attention<A: Attends>(x: SplitAxis, o: OpId, z: Reading, units: nat) -> bool {
    exists|f: nat| op_is::<A>(x.ops@, o, #[trigger] z.words(units, f) + A::more(z))
}

/// Checks `is_attention` for `heads` query heads and `keys` key heads.
pub(super) fn check_attention<A: Attends>(
    x: &SplitAxis,
    o: u64,
    z: Reading,
    heads: u64,
    keys: u64,
    units: Ghost<nat>,
) -> (r: bool)
    requires
        heads == units@ * z.heads(),
        keys == units@ * z.keys,
    ensures
        r ==> is_attention::<A>(*x, OpId(o as nat), z, units@),
{
    proof {
        reveal(is_attention);
    }
    A::check_words(x, o, z, heads, keys, units)
}

/// The number of units in part `k`.
// verus-lint: allow(no-new-open-spec): what an attention's split must hold; the check ensures it and the split's lemma unfolds it
pub open spec fn units_of(x: SplitAxis, k: int) -> nat {
    (hi_of(x.parts@, k) - lo_of(x.parts@, k)) as nat
}

/// The value of such an attention, from the queries, the members of the keys and of the values, and
/// the key places that each place sees.
// verus-lint: allow(no-new-open-spec): what an attention's split must hold; the check ensures it and the split's lemma unfolds it
pub open spec fn attended_all(
    z: Reading,
    units: nat,
    q: Tensor,
    kv: (Seq<Tensor>, Seq<Tensor>),
    at: spec_fn(nat) -> Seq<nat>,
) -> Tensor {
    let h = heads_of(z.words(units, 0));
    by_row(
        h.places,
        h.heads * h.dim,
        |p: nat| attended(h, row(q, h.heads * h.dim, p), kv.0, kv.1, at(p)),
    )
}

/// The key places that each place sees.
// verus-lint: allow(no-new-open-spec): what an attention's split must hold; the check ensures it and the split's lemma unfolds it
pub open spec fn sight(z: Reading, ins: Seq<Seq<Tensor>>) -> spec_fn(nat) -> Seq<nat> {
    let w = z.words(1, 0);
    |p: nat| seen(reach_of(w), marks_of(w, ins), ins[1].len(), p)
}

/// The inputs fit the words, except for the lengths that depend on the number of heads
/// (`heads_fit`).
#[verifier::opaque]
pub open spec fn reads_ok(z: Reading, ins: Seq<Seq<Tensor>>) -> bool {
    let (w, m) = (z.words(1, 0), ins[1].len());
    &&& ins.len() == 3 + z.skip && m >= 1
    &&& ins[0].len() == 1 && ins[2].len() == m
    &&& z.skip == 1 ==> members(ins[3], m, z.places as nat)
    &&& coral_math::real::root(2, z.dim as nat as real) is Some
    &&& all_see(reach_of(w), marks_of(w, ins), m)
}

/// The input lengths that depend on the number of heads.
// verus-lint: allow(no-new-open-spec): what an attention's split must hold; the check ensures it and the split's lemma unfolds it
pub open spec fn heads_fit(z: Reading, units: nat, ins: Seq<Seq<Tensor>>) -> bool {
    let h = heads_of(z.words(units, 0));
    &&& ins[0][0].len() == h.places * (h.heads * h.dim)
    &&& members(ins[1], ins[1].len(), h.places * (h.kv_heads * h.dim))
    &&& members(ins[2], ins[1].len(), h.places * (h.kv_heads * h.dim))
}

/// What an op that `is_attention` computes.
pub(super) proof fn lemma_attention_means<O: At<A, T>, A: Attends, T>(
    x: SplitAxis,
    o: OpId,
    z: Reading,
    units: nat,
    ins: Seq<Seq<Tensor>>,
)
    requires
        ids_distinct::<O>(),
        is_attention::<A>(x, o, z, units),
    ensures
        (operator_semantics_of::<O>(x.ops@).exact)(o, ins) == if reads_ok(z, ins) && heads_fit(
            z,
            units,
            ins,
        ) {
            Some(
                attended_all(
                    z,
                    units,
                    each(A::change(z), ins[0][0]),
                    (ins[1], ins[2]),
                    sight(z, ins),
                ),
            )
        } else {
            None
        },
{
    reveal(is_attention);
    let f = choose|f: nat| op_is::<A>(x.ops@, o, #[trigger] z.words(units, f) + A::more(z));
    lemma_row_means::<O, A, T>(x.ops@, o, z.words(units, f) + A::more(z), ins);
    A::lemma_attends(z, units, f, ins);
}

/// The value of `coral/attention`, in the terms of this module.
proof fn lemma_attention_value(z: Reading, units: nat, f: nat, ins: Seq<Seq<Tensor>>)
    ensures
        attention_exact(z.words(units, f), ins) == if reads_ok(z, ins) && heads_fit(z, units, ins) {
            Some(attended_all(z, units, ins[0][0], (ins[1], ins[2]), sight(z, ins)))
        } else {
            None
        },
{
    reveal(reads_ok);
    reveal(attention_fits);
    reveal(attention_exact);
    let (w, w1) = (z.words(units, f), z.words(1, 0));
    assert(heads_of(w) == heads_of(z.words(units, 0)));
    assert(reach_of(w) == reach_of(w1) && marks_of(w, ins) == marks_of(w1, ins));
    reveal(members);
    if reads_ok(z, ins) && heads_fit(z, units, ins) {
        let (h, r, m, marks) = (heads_of(w), reach_of(w), ins[1].len(), marks_of(w, ins));
        let (a, b) = (
            |p: nat|
                attended(
                    h,
                    row(ins[0][0], h.heads * h.dim, p),
                    ins[1],
                    ins[2],
                    seen(r, marks, m, p),
                ),
            |p: nat|
                attended(h, row(ins[0][0], h.heads * h.dim, p), ins[1], ins[2], sight(z, ins)(p)),
        );
        assert forall|p: nat| p < h.places implies #[trigger] a(p) == b(p) by {}
        lemma_by_row_ext(h.places, h.heads * h.dim, a, b);
    }
}

/// The ops of the split: the whole and every part are an `A`, the queries, keys and values are cut
/// by heads, and the marks are read whole.
#[verifier::opaque]
pub open spec fn attention_ops<A: Attends>(x: SplitAxis, u: PartUseData, z: Reading) -> bool {
    &&& z.wf()
    &&& is_attention::<A>(x, OpId(u.op as nat), z, x.extent as nat)
    &&& u.ops@.len() == x.parts@.len()
    &&& forall|k: int|
        0 <= k < u.ops@.len() ==> is_attention::<A>(
            x,
            OpId(#[trigger] u.ops@[k] as nat),
            z,
            units_of(x, k),
        )
    &&& u.in_slices@.len() == 3 + z.skip
    &&& u.in_slices@[0] matches Some(l) && slices_are(
        x,
        l.ops@,
        z.places as nat,
        z.heads() * z.dim as nat,
    )
    &&& u.in_slices@[1] matches Some(l) && slices_are(
        x,
        l.ops@,
        z.places as nat,
        z.keys as nat * z.dim as nat,
    )
    &&& u.in_slices@[2] matches Some(l) && slices_are(
        x,
        l.ops@,
        z.places as nat,
        z.keys as nat * z.dim as nat,
    )
    &&& z.skip == 1 ==> u.in_slices@[3] is None
}

/// Checks that every part is an attention of its own units.
pub fn check_attention_parts<A: Attends>(
    x: &SplitAxis,
    u: &PartUseData,
    z: Reading,
    unit: u64,
) -> (r: bool)
    requires
        x.wf(),
        unit == z.heads(),
    ensures
        r ==> u.ops@.len() == x.parts@.len() && forall|k: int|
            0 <= k < u.ops@.len() ==> is_attention::<A>(
                *x,
                OpId(#[trigger] u.ops@[k] as nat),
                z,
                units_of(*x, k),
            ),
{
    let m = x.parts.len();
    if u.ops.len() != m {
        return false;
    }
    let mut k: usize = 0;
    while k < m
        invariant
            x.wf(),
            unit == z.heads(),
            m == x.parts@.len(),
            u.ops@.len() == m,
            k <= m,
            forall|i: int|
                0 <= i < k ==> is_attention::<A>(
                    *x,
                    OpId(#[trigger] u.ops@[i] as nat),
                    z,
                    units_of(*x, i),
                ),
        decreases m - k,
    {
        let (heads, keys) = match (x.run(k, unit), x.run(k, z.keys)) {
            (Some((_, h)), Some((_, g))) => (h, g),
            _ => return false,
        };
        proof {
            lemma_run_at(x.parts@, x.extent as nat, k as int);
        }
        if !check_attention::<A>(x, u.ops[k], z, heads, keys, Ghost(units_of(*x, k as int))) {
            return false;
        }
        k += 1;
    }
    true
}

/// Checks that the whole is an attention of all the units of the axis.
pub fn check_attention_whole<A: Attends>(x: &SplitAxis, o: u64, z: Reading, unit: u64) -> (r: bool)
    requires
        unit == z.heads(),
    ensures
        r ==> is_attention::<A>(*x, OpId(o as nat), z, x.extent as nat),
{
    match (product(x.extent, unit), product(x.extent, z.keys)) {
        (Some(heads), Some(keys)) => check_attention::<A>(
            x,
            o,
            z,
            heads,
            keys,
            Ghost(x.extent as nat),
        ),
        _ => false,
    }
}

// ---------------------------------------------------------------- One head
/// Every key place that a query sees is a place of the window.
proof fn lemma_seen_below(r: KeySight, marks: Seq<Tensor>, m: nat, p: nat, j: int)
    requires
        0 <= j < seen(r, marks, m, p).len(),
    ensures
        seen(r, marks, m, p)[j] < m * r.places,
{
    reveal(seen);
    let s = Seq::new(m * r.places, |t: int| t as nat);
    let f = |t: nat| sees(r, marks, m, p, t);
    s.lemma_filter_contains_rev(f, s.filter(f)[j]);
    let i = choose|i: int| 0 <= i < s.len() && s[i] == s.filter(f)[j];
    assert(s[i] == i);
}

/// Part `k` of every member.
// verus-lint: allow(no-new-open-spec): what an attention's split must hold; the check ensures it and the split's lemma unfolds it
pub open spec fn cut_all(c: Cuts, x: Seq<Tensor>, k: int) -> Seq<Tensor> {
    x.map_values(|t: Tensor| c.cut(t, k))
}

/// Key head `g` of part `k` is key head `b[k] * nk + g` of the whole, at every place that a query
/// sees.
proof fn lemma_key_heads(c: Cuts, nk: nat, dim: nat, x: Seq<Tensor>, k: int, g: nat, at: Seq<nat>)
    requires
        c.wf(),
        c.w == nk * dim,
        0 <= k < c.n(),
        g < (c.b[k + 1] - c.b[k]) * nk,
        members(x, x.len(), c.rows * c.width()),
        forall|j: int| 0 <= j < at.len() ==> #[trigger] at[j] < x.len() * c.rows,
    ensures
        head_rows(cut_all(c, x, k), c.rows, ((c.b[k + 1] - c.b[k]) * nk) as nat * dim, dim, g, at)
            == head_rows(x, c.rows, (c.extent() * nk) * dim, dim, c.b[k] * nk + g, at),
{
    let m = ((c.b[k + 1] - c.b[k]) * nk) as nat;
    let (a, b) = (
        head_rows(cut_all(c, x, k), c.rows, m * dim, dim, g, at),
        head_rows(x, c.rows, (c.extent() * nk) * dim, dim, c.b[k] * nk + g, at),
    );
    lemma_head_bounds(c, nk, dim, k);
    assert forall|j: int| 0 <= j < at.len() implies a[j] == b[j] by {
        lemma_index_digits(at[j], x.len(), c.rows);
        let (i, p) = (at[j] as int / c.rows as int, (at[j] as int % c.rows as int) as nat);
        assert(x[i].len() == c.rows * c.width()) by {
            reveal(members);
        }
        lemma_cut_row(c, x[i], k, p);
        lemma_row(x[i], c.rows, c.width(), p);
        lemma_head_of_run(row(x[i], c.width(), p), c.extent() * nk, dim, c.b[k] * nk, m, g);
        assert(cut_all(c, x, k)[i] == c.cut(x[i], k));
    }
    assert(a =~= b);
}

/// Each key head is shared by `share` query heads, whatever `units` is, so query head `h` reads key
/// head `h / share`. A query head that is `at` units further on reads the key head that is `at`
/// units further on.
proof fn lemma_share(z: Reading, units: nat, at: nat, h: nat)
    requires
        z.wf(),
        units >= 1,
        h < units * z.heads(),
    ensures
        (units * z.heads()) as int / (units * z.keys as nat) as int == z.share,
        (at * z.heads() + h) as int / z.share as int == at * z.keys + h as int / z.share as int,
        0 <= h as int / z.share as int,
        (h as int / z.share as int) < units * z.keys,
{
    let (s, g) = (z.share as nat, z.keys as nat);
    vstd::arithmetic::mul::lemma_mul_is_associative(units as int, s as int, g as int);
    vstd::arithmetic::mul::lemma_mul_is_commutative(units as int, s as int);
    vstd::arithmetic::mul::lemma_mul_is_associative(s as int, units as int, g as int);
    vstd::arithmetic::mul::lemma_mul_strictly_positive(units as int, g as int);
    assert(units * (s * g) == s * (units * g));
    vstd::arithmetic::div_mod::lemma_div_by_multiple(s as int, (units * g) as int);
    vstd::arithmetic::mul::lemma_mul_is_commutative(s as int, (units * g) as int);
    vstd::arithmetic::mul::lemma_mul_is_commutative(s as int, g as int);
    vstd::arithmetic::mul::lemma_mul_is_associative(at as int, g as int, s as int);
    assert(at * (s * g) == (at * g) * s);
    lemma_shift_digits(at * g, h, s);
    lemma_index_digits(h, units * g, s);
}

/// Head `h` of an attention of `units` units, at one place.
// verus-lint: allow(no-new-open-spec): what an attention's split must hold; the check ensures it and the split's lemma unfolds it
pub open spec fn head_at(
    z: Reading,
    units: nat,
    q: Tensor,
    kv: (Seq<Tensor>, Seq<Tensor>),
    at: Seq<nat>,
    h: nat,
) -> Tensor {
    let y = heads_of(z.words(units, 0));
    let g = (h as int / (y.heads as int / y.kv_heads as int)) as nat;
    attend_head(
        row(q, y.dim, h),
        head_rows(kv.0, y.places, y.kv_heads * y.dim, y.dim, g, at),
        head_rows(kv.1, y.places, y.kv_heads * y.dim, y.dim, g, at),
    )
}

/// Head `h` of part `k` is head `b[k] * heads + h` of the whole.
proof fn lemma_one_head(
    c: (Cuts, Cuts),
    z: Reading,
    q: Tensor,
    kv: (Seq<Tensor>, Seq<Tensor>),
    at: Seq<nat>,
    k: int,
    h: nat,
)
    requires
        cuts_fit(c, z),
        0 <= k < c.0.n(),
        c.0.b[k] < c.0.b[k + 1],
        q.len() == c.0.width(),
        members(kv.0, kv.0.len(), c.1.rows * c.1.width()) && members(
            kv.1,
            kv.0.len(),
            c.1.rows * c.1.width(),
        ),
        forall|j: int| 0 <= j < at.len() ==> #[trigger] at[j] < kv.0.len() * c.1.rows,
        h < (c.0.b[k + 1] - c.0.b[k]) * z.heads(),
    ensures
        head_at(
            z,
            (c.0.b[k + 1] - c.0.b[k]) as nat,
            q.subrange((c.0.b[k] * c.0.w) as int, (c.0.b[k + 1] * c.0.w) as int),
            (cut_all(c.1, kv.0, k), cut_all(c.1, kv.1, k)),
            at,
            h,
        ) == head_at(z, c.0.extent(), q, kv, at, c.0.b[k] * z.heads() + h),
{
    let (e, lo, units) = (c.0.extent(), c.0.b[k], (c.0.b[k + 1] - c.0.b[k]) as nat);
    let (n, nk, dim) = (z.heads(), z.keys as nat, z.dim as nat);
    let g = (h as int / z.share as int) as nat;
    lemma_head_bounds(c.0, n, dim, k);
    lemma_head_bounds(c.1, nk, dim, k);
    lemma_share(z, units, lo, h);
    lemma_share(z, e, 0, lo * n + h);
    lemma_head_of_run(q, e * n, dim, lo * n, units * n, h);
    lemma_key_heads(c.1, nk, dim, kv.0, k, g, at);
    assert(kv.1.len() == kv.0.len() && members(kv.1, kv.1.len(), c.1.rows * c.1.width())) by {
        reveal(members);
    }
    lemma_key_heads(c.1, nk, dim, kv.1, k, g, at);
}

/// **Place `p` of part `k` is that part's run of heads of place `p` of the whole.**
proof fn lemma_attention_place(
    c: (Cuts, Cuts),
    z: Reading,
    q: Tensor,
    kv: (Seq<Tensor>, Seq<Tensor>),
    at: Seq<nat>,
    k: int,
)
    requires
        cuts_fit(c, z),
        0 <= k < c.0.n(),
        c.0.b[k] < c.0.b[k + 1],
        q.len() == c.0.width(),
        members(kv.0, kv.0.len(), c.1.rows * c.1.width()) && members(
            kv.1,
            kv.0.len(),
            c.1.rows * c.1.width(),
        ),
        forall|j: int| 0 <= j < at.len() ==> #[trigger] at[j] < kv.0.len() * c.1.rows,
    ensures
        ({
            let (lo, hi) = (c.0.b[k] * c.0.w, c.0.b[k + 1] * c.0.w);
            let (whole, part) = (
                heads_of(z.words(c.0.extent(), 0)),
                heads_of(z.words((c.0.b[k + 1] - c.0.b[k]) as nat, 0)),
            );
            attended(
                part,
                q.subrange(lo as int, hi as int),
                cut_all(c.1, kv.0, k),
                cut_all(c.1, kv.1, k),
                at,
            ) == attended(whole, q, kv.0, kv.1, at).subrange(lo as int, hi as int)
        }),
{
    reveal(attended);
    let (e, lo, units) = (c.0.extent(), c.0.b[k], (c.0.b[k + 1] - c.0.b[k]) as nat);
    let (n, dim) = (z.heads(), z.dim as nat);
    let (hw, hp) = (heads_of(z.words(e, 0)), heads_of(z.words(units, 0)));
    let qp = q.subrange((lo * c.0.w) as int, (c.0.b[k + 1] * c.0.w) as int);
    let kvp = (cut_all(c.1, kv.0, k), cut_all(c.1, kv.1, k));
    lemma_head_bounds(c.0, n, dim, k);
    let gw = |h: nat| (h as int / (hw.heads as int / hw.kv_heads as int)) as nat;
    let gp = |h: nat| (h as int / (hp.heads as int / hp.kv_heads as int)) as nat;
    let whole = |h: nat|
        attend_head(
            row(q, hw.dim, h),
            head_rows(kv.0, hw.places, hw.kv_heads * hw.dim, hw.dim, gw(h), at),
            head_rows(kv.1, hw.places, hw.kv_heads * hw.dim, hw.dim, gw(h), at),
        );
    let part = |h: nat|
        attend_head(
            row(qp, hp.dim, h),
            head_rows(kvp.0, hp.places, hp.kv_heads * hp.dim, hp.dim, gp(h), at),
            head_rows(kvp.1, hp.places, hp.kv_heads * hp.dim, hp.dim, gp(h), at),
        );
    let shifted = |h: nat| whole(lo * n + h);
    assert forall|h: nat| h < units * n implies #[trigger] part(h) == shifted(h) by {
        lemma_one_head(c, z, q, kv, at, k, h);
        assert(part(h) == head_at(z, units, qp, kvp, at, h));
        assert(whole(lo * n + h) == head_at(z, e, q, kv, at, lo * n + h));
    }
    lemma_by_row_ext(units * n, dim, part, shifted);
    lemma_heads_run(e * n, dim, whole, lo * n, units * n);
}

/// The cuts of the queries (`c.0`) and of the keys and values (`c.1`) are those that the reading
/// asks for.
// verus-lint: allow(no-new-open-spec): what an attention's split must hold; the check ensures it and the split's lemma unfolds it
pub open spec fn cuts_fit(c: (Cuts, Cuts), z: Reading) -> bool {
    &&& c.0.wf() && c.1.wf() && c.0.b == c.1.b && z.wf()
    &&& c.0.rows == z.places && c.1.rows == z.places
    &&& c.0.w == z.heads() * z.dim as nat && c.1.w == z.keys as nat * z.dim as nat
}

/// **Changing the entries of a cut of the queries gives the cut of the changed queries.**
pub(super) proof fn lemma_each_cut(c: Cuts, g: spec_fn(real) -> real, q: Tensor, k: int)
    requires
        c.wf(),
        0 <= k < c.n(),
        q.len() == c.rows * c.width(),
    ensures
        each(g, c.cut(q, k)) == c.cut(each(g, q), k),
{
    let h = |a: real, b: real| g(a);
    assert(entrywise(h, q, q) =~= each(g, q));
    assert(entrywise(h, c.cut(q, k), c.cut(q, k)) =~= each(g, c.cut(q, k)));
    lemma_entrywise_part(c, h, q, q, k);
}

/// **Part `k`'s attention is cut `k` of the whole's**, for any queries as long as those of the
/// inputs.
proof fn lemma_attention_part(c: (Cuts, Cuts), z: Reading, q: Tensor, ins: Seq<Seq<Tensor>>, k: int)
    requires
        cuts_fit(c, z),
        0 <= k < c.0.n(),
        c.0.b[k] < c.0.b[k + 1],
        reads_ok(z, ins) && heads_fit(z, c.0.extent(), ins),
        q.len() == ins[0][0].len(),
    ensures
        attended_all(
            z,
            (c.0.b[k + 1] - c.0.b[k]) as nat,
            c.0.cut(q, k),
            (cut_all(c.1, ins[1], k), cut_all(c.1, ins[2], k)),
            sight(z, ins),
        ) == c.0.cut(attended_all(z, c.0.extent(), q, (ins[1], ins[2]), sight(z, ins)), k),
{
    reveal(reads_ok);
    let (kv, at) = ((ins[1], ins[2]), sight(z, ins));
    let (e, units) = (c.0.extent(), (c.0.b[k + 1] - c.0.b[k]) as nat);
    let (hw, hp) = (heads_of(z.words(e, 0)), heads_of(z.words(units, 0)));
    let y = attended_all(z, e, q, kv, at);
    lemma_head_bounds(c.0, z.heads(), z.dim as nat, k);
    lemma_head_bounds(c.1, z.keys as nat, z.dim as nat, k);
    let whole = |p: nat| attended(hw, row(q, hw.heads * hw.dim, p), kv.0, kv.1, at(p));
    let part = |p: nat|
        attended(
            hp,
            row(c.0.cut(q, k), hp.heads * hp.dim, p),
            cut_all(c.1, kv.0, k),
            cut_all(c.1, kv.1, k),
            at(p),
        );
    let piece = |p: nat| c.0.piece(y, k, p);
    assert forall|p: nat| p < c.0.rows implies #[trigger] part(p) == piece(p) by {
        lemma_cut_row(c.0, q, k, p);
        lemma_row(q, c.0.rows, c.0.width(), p);
        let w = z.words(1, 0);
        assert forall|j: int| 0 <= j < at(p).len() implies #[trigger] at(p)[j] < kv.0.len()
            * c.1.rows by {
            lemma_seen_below(reach_of(w), marks_of(w, ins), ins[1].len(), p, j);
        }
        lemma_attention_place(c, z, row(q, c.0.width(), p), kv, at(p), k);
        lemma_attended_len(hw, row(q, hw.heads * hw.dim, p), kv, at(p));
        lemma_by_row(c.0.rows, hw.heads * hw.dim, whole, p);
    }
    lemma_by_row_ext(c.0.rows, c.0.part_width(k), part, piece);
}

/// The length of the whole value.
pub(super) proof fn lemma_attended_all_len(
    z: Reading,
    units: nat,
    q: Tensor,
    kv: (Seq<Tensor>, Seq<Tensor>),
    at: spec_fn(nat) -> Seq<nat>,
)
    ensures
        attended_all(z, units, q, kv, at).len() == z.places as nat * ((units * z.heads())
            * z.dim as nat),
{
    let h = heads_of(z.words(units, 0));
    lemma_by_row_len(
        h.places,
        h.heads * h.dim,
        |p: nat| attended(h, row(q, h.heads * h.dim, p), kv.0, kv.1, at(p)),
    );
}

/// The length of one place's value.
pub(super) proof fn lemma_attended_len(
    h: Heads,
    q: Tensor,
    kv: (Seq<Tensor>, Seq<Tensor>),
    at: Seq<nat>,
)
    ensures
        attended(h, q, kv.0, kv.1, at).len() == h.heads * h.dim,
{
    reveal(attended);
    let g = |i: nat| (i as int / (h.heads as int / h.kv_heads as int)) as nat;
    lemma_by_row_len(
        h.heads,
        h.dim,
        |i: nat|
            attend_head(
                row(q, h.dim, i),
                head_rows(kv.0, h.places, h.kv_heads * h.dim, h.dim, g(i), at),
                head_rows(kv.1, h.places, h.kv_heads * h.dim, h.dim, g(i), at),
            ),
    );
}

// ---------------------------------------------------------------- The row
/// What a part reads of an input with several members: its cut of every member.
proof fn lemma_part_reads_all(
    p: OperatorSemantics,
    po: PartitionOps,
    cs: Seq<Seq<Tensor>>,
    k: int,
    i: int,
    c: Cuts,
)
    requires
        0 <= i < cs.len() && cs.len() == po.in_slices.len(),
        0 <= k < c.n(),
        po.in_slices[i] matches Some(ops) && takes_cuts(p, ops, c),
    ensures
        forall|j: int|
            #![trigger cs[i][j]]
            0 <= j < cs[i].len() ==> ((p.exact)(
                po.in_slices[i]->Some_0[k],
                seq![seq![cs[i][j]]],
            ) is Some <==> cs[i][j].len() == c.rows * c.width()),
        members(cs[i], cs[i].len(), c.rows * c.width()) ==> part_inputs(p, po, cs, k)[i] == cut_all(
            c,
            cs[i],
            k,
        ),
{
    let ops = po.in_slices[i]->Some_0;
    assert forall|j: int| #![trigger cs[i][j]] 0 <= j < cs[i].len() implies (p.exact)(
        ops[k],
        seq![seq![cs[i][j]]],
    ) == if cs[i][j].len() == c.rows * c.width() {
        Some(c.cut(cs[i][j], k))
    } else {
        None
    } by {
        lemma_takes_cut(p, ops, c, k, cs[i][j]);
    }
    if members(cs[i], cs[i].len(), c.rows * c.width()) {
        reveal(members);
        assert(part_inputs(p, po, cs, k)[i] =~= cut_all(c, cs[i], k));
    }
}

/// The cuts of a checked axis for a reading: that of the queries, and that of the keys and values.
// verus-lint: allow(no-new-open-spec): what an attention's split must hold; the check ensures it and the split's lemma unfolds it
pub open spec fn cuts_of(x: SplitAxis, z: Reading) -> (Cuts, Cuts) {
    (
        x.cuts(z.places as nat, z.heads() * z.dim as nat),
        x.cuts(z.places as nat, z.keys as nat * z.dim as nat),
    )
}

/// These cuts fit the reading, and `heads_fit` says that the inputs have their lengths.
proof fn lemma_cuts_of(x: SplitAxis, z: Reading, ins: Seq<Seq<Tensor>>)
    requires
        x.wf(),
        z.wf(),
    ensures
        cuts_fit(cuts_of(x, z), z),
        cuts_of(x, z).0.n() == x.parts@.len(),
        cuts_of(x, z).0.extent() == x.extent,
        forall|k: int|
            0 <= k < x.parts@.len() ==> cuts_of(x, z).0.b[k] < #[trigger] cuts_of(x, z).0.b[k + 1]
                && units_of(x, k) == cuts_of(x, z).0.b[k + 1] - cuts_of(x, z).0.b[k],
        heads_fit(z, x.extent as nat, ins) <==> {
            let c = cuts_of(x, z);
            &&& ins[0][0].len() == c.0.rows * c.0.width()
            &&& members(ins[1], ins[1].len(), c.1.rows * c.1.width()) && members(
                ins[2],
                ins[1].len(),
                c.1.rows * c.1.width(),
            )
        },
{
    let c = cuts_of(x, z);
    lemma_axis_cuts(x, z.places as nat, z.heads() * z.dim as nat);
    lemma_axis_cuts(x, z.places as nat, z.keys as nat * z.dim as nat);
    assert forall|k: int| 0 <= k < x.parts@.len() implies c.0.b[k] < #[trigger] c.0.b[k + 1]
        && units_of(x, k) == c.0.b[k + 1] - c.0.b[k] by {
        lemma_run_at(x.parts@, x.extent as nat, k);
    }
    lemma_head_bounds(c.0, z.heads(), z.dim as nat, 0);
    lemma_head_bounds(c.1, z.keys as nat, z.dim as nat, 0);
}

/// The slices of the queries, keys and values take these cuts, and the marks have none.
proof fn lemma_attention_slices<O: At<Slice, S>, A: Attends, S>(
    x: SplitAxis,
    u: PartUseData,
    z: Reading,
)
    requires
        x.wf(),
        ids_distinct::<O>(),
        attention_ops::<A>(x, u, z),
    ensures
        ({
            let (p, po, c) = (operator_semantics_of::<O>(x.ops@), u.den(), cuts_of(x, z));
            &&& po.in_slices.len() == 3 + z.skip
            &&& po.in_slices[0] matches Some(l) && takes_cuts(p, l, c.0)
            &&& po.in_slices[1] matches Some(l) && takes_cuts(p, l, c.1)
            &&& po.in_slices[2] matches Some(l) && takes_cuts(p, l, c.1)
            &&& z.skip == 1 ==> po.in_slices[3] is None
        }),
{
    reveal(attention_ops);
    let po = u.den();
    lemma_slices_take::<O, S>(
        x,
        u.in_slices@[0]->Some_0.ops@,
        z.places as nat,
        z.heads() * z.dim as nat,
    );
    lemma_slices_take::<O, S>(
        x,
        u.in_slices@[1]->Some_0.ops@,
        z.places as nat,
        z.keys as nat * z.dim as nat,
    );
    lemma_slices_take::<O, S>(
        x,
        u.in_slices@[2]->Some_0.ops@,
        z.places as nat,
        z.keys as nat * z.dim as nat,
    );
    assert forall|i: int| 0 <= i < u.in_slices@.len() implies #[trigger] po.in_slices[i] == opt_ops(
        u.in_slices@[i],
    ) by {}
}

/// What part `k` reads, and that its slices are defined.
proof fn lemma_attention_reads(
    p: OperatorSemantics,
    po: PartitionOps,
    c: (Cuts, Cuts),
    z: Reading,
    cs: Seq<Seq<Tensor>>,
    k: int,
)
    requires
        0 <= k < c.0.n() && c.1.n() == c.0.n(),
        cs.len() == 3 + z.skip && z.skip <= 1 && po.in_slices.len() == cs.len(),
        po.in_slices[0] matches Some(l) && takes_cuts(p, l, c.0),
        po.in_slices[1] matches Some(l) && takes_cuts(p, l, c.1),
        po.in_slices[2] matches Some(l) && takes_cuts(p, l, c.1),
        z.skip == 1 ==> po.in_slices[3] is None,
        cs[0].len() == 1 && cs[0][0].len() == c.0.rows * c.0.width(),
        members(cs[1], cs[1].len(), c.1.rows * c.1.width()) && members(
            cs[2],
            cs[1].len(),
            c.1.rows * c.1.width(),
        ),
    ensures
        slices_defined(p, po, cs, k),
        ({
            let q = part_inputs(p, po, cs, k);
            &&& q.len() == cs.len() && q[0] == seq![c.0.cut(cs[0][0], k)]
            &&& q[1] == cut_all(c.1, cs[1], k) && q[2] == cut_all(c.1, cs[2], k)
            &&& z.skip == 1 ==> q[3] == cs[3]
        }),
{
    lemma_part_reads(p, po, cs, k, 0, c.0);
    lemma_part_reads_all(p, po, cs, k, 1, c.1);
    lemma_part_reads_all(p, po, cs, k, 2, c.1);
    reveal(members);
    assert(slices_defined(p, po, cs, k)) by {
        reveal(slices_defined);
        assert forall|i: int, j: int|
            #![trigger po.in_slices[i], cs[i][j]]
            0 <= i < cs.len() && po.in_slices[i] is Some && 0 <= j < cs[i].len() implies ((p.exact)(
            po.in_slices[i]->Some_0[k],
            seq![seq![cs[i][j]]],
        )) is Some by {
            assert(i == 0 || i == 1 || i == 2);
        }
    }
}

/// Part `k`'s inputs fit its words, and its places see the same key places as the whole's.
proof fn lemma_part_fits(
    c: (Cuts, Cuts),
    z: Reading,
    cs: Seq<Seq<Tensor>>,
    q: Seq<Seq<Tensor>>,
    k: int,
)
    requires
        cuts_fit(c, z),
        0 <= k < c.0.n(),
        c.0.b[k] < c.0.b[k + 1],
        reads_ok(z, cs) && heads_fit(z, c.0.extent(), cs),
        q.len() == cs.len() && q[0] == seq![c.0.cut(cs[0][0], k)] && q[1] == cut_all(c.1, cs[1], k)
            && q[2] == cut_all(c.1, cs[2], k),
        z.skip == 1 ==> q[3] == cs[3],
    ensures
        reads_ok(z, q) && heads_fit(z, (c.0.b[k + 1] - c.0.b[k]) as nat, q),
        sight(z, q) == sight(z, cs),
{
    reveal(reads_ok);
    lemma_head_bounds(c.0, z.heads(), z.dim as nat, k);
    lemma_head_bounds(c.1, z.keys as nat, z.dim as nat, k);
    let w = z.words(1, 0);
    assert(marks_of(w, q) == marks_of(w, cs) && q[1].len() == cs[1].len());
    reveal(members);
    lemma_by_row_len(c.0.rows, c.0.part_width(k), |r: nat| c.0.piece(cs[0][0], k, r));
    assert forall|i: int, j: int| (i == 1 || i == 2) && 0 <= j < cs[1].len() implies (
    #[trigger] q[i][j]).len() == c.1.rows * c.1.part_width(k) by {
        assert(q[i][j] == c.1.cut(cs[i][j], k));
        lemma_by_row_len(c.1.rows, c.1.part_width(k), |r: nat| c.1.piece(cs[i][j], k, r));
    }
}

/// One part at one input: it is defined, and its value is its cut of the whole's.
proof fn lemma_attention_part_at<O: At<A, T> + At<Slice, S>, A: Attends, T, S>(
    x: SplitAxis,
    u: PartUseData,
    z: Reading,
    cs: Seq<Seq<Tensor>>,
    k: int,
)
    requires
        x.wf(),
        ids_distinct::<O>(),
        attention_ops::<A>(x, u, z),
        reads_ok(z, cs) && heads_fit(z, x.extent as nat, cs),
        0 <= k < u.ops@.len(),
    ensures
        part_defined(operator_semantics_of::<O>(x.ops@), u.den(), cs, k),
        part_value(operator_semantics_of::<O>(x.ops@), u.den(), cs, k) == cuts_of(x, z).0.cut(
            attended_all(
                z,
                x.extent as nat,
                each(A::change(z), cs[0][0]),
                (cs[1], cs[2]),
                sight(z, cs),
            ),
            k,
        ),
{
    reveal(reads_ok);
    let (p, po, c, units) = (
        operator_semantics_of::<O>(x.ops@),
        u.den(),
        cuts_of(x, z),
        units_of(x, k),
    );
    lemma_attention_slices::<O, A, S>(x, u, z);
    assert(z.wf() && u.ops@.len() == x.parts@.len() && is_attention::<A>(x, po.parts[k], z, units))
        by {
        reveal(attention_ops);
        assert(po.parts[k] == OpId(u.ops@[k] as nat));
    }
    lemma_cuts_of(x, z, cs);
    assert(c.0.b[k] < c.0.b[k + 1]);
    let q = part_inputs(p, po, cs, k);
    lemma_attention_reads(p, po, c, z, cs, k);
    lemma_part_fits(c, z, cs, q, k);
    lemma_attention_means::<O, A, T>(x, po.parts[k], z, units, q);
    lemma_each_cut(c.0, A::change(z), cs[0][0], k);
    lemma_attention_part(c, z, each(A::change(z), cs[0][0]), cs, k);
}

/// The split at one input: every part's value is its cut of the whole's.
proof fn lemma_attention_at<O: At<A, T> + At<Slice, S>, A: Attends, T, S>(
    x: SplitAxis,
    u: PartUseData,
    z: Reading,
    cs: Seq<Seq<Tensor>>,
)
    requires
        x.wf(),
        ids_distinct::<O>(),
        attention_ops::<A>(x, u, z),
        (operator_semantics_of::<O>(x.ops@).exact)(OpId(u.op as nat), cs) is Some,
    ensures
        cuts_at(
            operator_semantics_of::<O>(x.ops@),
            OpId(u.op as nat),
            u.den(),
            cuts_of(x, z).0,
            cs,
        ),
{
    let (p, po, op, c, e) = (
        operator_semantics_of::<O>(x.ops@),
        u.den(),
        OpId(u.op as nat),
        cuts_of(x, z).0,
        x.extent as nat,
    );
    assert(z.wf() && is_attention::<A>(x, op, z, e) && po.parts.len() == u.ops@.len()) by {
        reveal(attention_ops);
    }
    lemma_cuts_of(x, z, cs);
    lemma_attention_means::<O, A, T>(x, op, z, e, cs);
    let queries = each(A::change(z), cs[0][0]);
    let y = attended_all(z, e, queries, (cs[1], cs[2]), sight(z, cs));
    assert((p.exact)(op, cs) == Some(y));
    assert forall|k: int| 0 <= k < po.parts.len() implies #[trigger] part_defined(p, po, cs, k)
        && part_value(p, po, cs, k) == c.cut(y, k) by {
        lemma_attention_part_at::<O, A, T, S>(x, u, z, cs, k);
    }
    lemma_head_bounds(c, z.heads(), z.dim as nat, 0);
    lemma_attended_all_len(z, e, queries, (cs[1], cs[2]), sight(z, cs));
    lemma_cuts_at(p, op, po, c, cs, y);
}

/// If the slices of part 0 are defined and part 0's inputs satisfy `reads_ok`, then the inputs fit
/// the whole.
proof fn lemma_whole_fits(
    p: OperatorSemantics,
    po: PartitionOps,
    c: (Cuts, Cuts),
    z: Reading,
    cs: Seq<Seq<Tensor>>,
)
    requires
        z.wf() && c.0.n() >= 1 && c.1.n() >= 1,
        po.in_slices.len() == 3 + z.skip,
        po.in_slices[0] matches Some(l) && takes_cuts(p, l, c.0),
        po.in_slices[1] matches Some(l) && takes_cuts(p, l, c.1),
        po.in_slices[2] matches Some(l) && takes_cuts(p, l, c.1),
        z.skip == 1 ==> po.in_slices[3] is None,
        slices_defined(p, po, cs, 0),
        reads_ok(z, part_inputs(p, po, cs, 0)),
    ensures
        reads_ok(z, cs),
        cs[0][0].len() == c.0.rows * c.0.width(),
        members(cs[1], cs[1].len(), c.1.rows * c.1.width()) && members(
            cs[2],
            cs[1].len(),
            c.1.rows * c.1.width(),
        ),
{
    reveal(reads_ok);
    let (q, w) = (part_inputs(p, po, cs, 0), z.words(1, 0));
    assert(cs.len() == q.len());
    assert(q[0].len() == cs[0].len() && q[1].len() == cs[1].len() && q[2].len() == cs[2].len());
    assert(z.skip == 1 ==> q[3] == cs[3]);
    assert(marks_of(w, q) == marks_of(w, cs));
    lemma_defined_fits(p, po, cs, 0, c.0);
    lemma_defined_fits(p, po, cs, 1, c.1);
    lemma_defined_fits(p, po, cs, 2, c.1);
    assert(cs[0][0].len() == c.0.rows * c.0.width()) by {
        reveal(members);
    }
}

/// An input whose slices are defined has the shape that they cut.
proof fn lemma_defined_fits(
    p: OperatorSemantics,
    po: PartitionOps,
    cs: Seq<Seq<Tensor>>,
    i: int,
    c: Cuts,
)
    requires
        0 <= i < cs.len() && cs.len() == po.in_slices.len(),
        c.n() >= 1,
        po.in_slices[i] matches Some(ops) && takes_cuts(p, ops, c),
        slices_defined(p, po, cs, 0),
    ensures
        members(cs[i], cs[i].len(), c.rows * c.width()),
{
    lemma_part_reads_all(p, po, cs, 0, i, c);
    reveal(slices_defined);
    reveal(members);
    assert forall|j: int| 0 <= j < cs[i].len() implies (#[trigger] cs[i][j]).len() == c.rows
        * c.width() by {
        assert((p.exact)(po.in_slices[i]->Some_0[0], seq![seq![cs[i][j]]]) is Some);
    }
}

/// Wherever part 0 is defined, the whole attention is.
proof fn lemma_attention_whole<O: At<A, T> + At<Slice, S>, A: Attends, T, S>(
    x: SplitAxis,
    u: PartUseData,
    z: Reading,
    cs: Seq<Seq<Tensor>>,
)
    requires
        x.wf(),
        ids_distinct::<O>(),
        attention_ops::<A>(x, u, z),
        part_defined(operator_semantics_of::<O>(x.ops@), u.den(), cs, 0),
    ensures
        (operator_semantics_of::<O>(x.ops@).exact)(OpId(u.op as nat), cs) is Some,
{
    let (p, po, c, e) = (
        operator_semantics_of::<O>(x.ops@),
        u.den(),
        cuts_of(x, z),
        x.extent as nat,
    );
    lemma_attention_slices::<O, A, S>(x, u, z);
    assert(z.wf() && is_attention::<A>(x, OpId(u.op as nat), z, e) && po.parts.len()
        == x.parts@.len() && is_attention::<A>(x, po.parts[0], z, units_of(x, 0))) by {
        reveal(attention_ops);
        assert(po.parts[0] == OpId(u.ops@[0] as nat));
    }
    lemma_cuts_of(x, z, cs);
    let q = part_inputs(p, po, cs, 0);
    lemma_attention_means::<O, A, T>(x, po.parts[0], z, units_of(x, 0), q);
    lemma_whole_fits(p, po, c, z, cs);
    lemma_attention_means::<O, A, T>(x, OpId(u.op as nat), z, e, cs);
}

/// **The split of attention by heads is exact**: core's statement for the partition.
pub proof fn lemma_attention_split<O: At<A, T> + At<Slice, S> + At<Concat, C>, A: Attends, T, S, C>(
    x: SplitAxis,
    u: PartUseData,
    z: Reading,
)
    requires
        x.wf(),
        x.parts@ == u.parts@ && x.extent == u.extent,
        ids_distinct::<O>(),
        attention_ops::<A>(x, u, z),
        outputs_ok(x, u, z.places as nat, z.heads() * z.dim as nat),
    ensures
        part_use_ok(operator_semantics_of::<O>(x.ops@), u),
{
    let (p, po, op, c) = (
        operator_semantics_of::<O>(x.ops@),
        u.den(),
        OpId(u.op as nat),
        cuts_of(x, z),
    );
    let marks = Seq::new(z.skip as nat, |i: int| c.0);
    assert(u.ops@.len() == x.parts@.len() && z.wf()) by {
        reveal(attention_ops);
    }
    assert(parts_are_cuts_of(p, op, po, c.0)) by {
        assert forall|cs: Seq<Seq<Tensor>>| #[trigger] (p.exact)(op, cs) is Some implies cuts_at(
            p,
            op,
            po,
            c.0,
            cs,
        ) by {
            lemma_attention_at::<O, A, T, S>(x, u, z, cs);
        }
        reveal(parts_are_cuts_of);
    }
    assert(part_implies_whole(p, op, po)) by {
        assert forall|cs: Seq<Seq<Tensor>>|
            #![trigger (p.exact)(op, cs)]
            part_defined(p, po, cs, 0) implies (p.exact)(op, cs) is Some by {
            lemma_attention_whole::<O, A, T, S>(x, u, z, cs);
        }
        reveal(part_implies_whole);
    }
    let ins = seq![c.0, c.1, c.1] + marks;
    assert(slices_ok(p, po, ins, c.0, c.0.b)) by {
        lemma_attention_slices::<O, A, S>(x, u, z);
        reveal(outputs_ok);
        lemma_slices_take::<O, S>(
            x,
            u.out_slices->Some_0.ops@,
            z.places as nat,
            z.heads() * z.dim as nat,
        );
        assert(ins[0] == c.0 && ins[1] == c.1 && ins[2] == c.1);
        assert forall|i: int|
            #![trigger ins[i]]
            0 <= i < ins.len() && po.in_slices[i] is Some implies ins[i].b == c.0.b && takes_cuts(
            p,
            po.in_slices[i]->Some_0,
            ins[i],
        ) by {
            assert(i == 0 || i == 1 || i == 2);
        }
        reveal(slices_ok);
    }
    lemma_output_closes::<O, S, C>(x, u, z.places as nat, z.heads() * z.dim as nat, ins);
}

} // verus!
