//! The split by heads of the gated delta rule's two ops: the step, which updates a layer's
//! recurrent state, and the read of that state. Value head `h` of the result depends on value head
//! `h` of the state and of the gate inputs, and on the token's row `[q | k | v]`: its own value,
//! and the query and the key of the key head that it uses. So a part has a run of the key heads
//! with all their value heads. Value head `i` of part `k` is value head `b[k] * per + i` of the
//! whole, where a unit of the axis has `per` value heads.
//!
//! A part's inputs are cut in two ways ([`ByHead`]). Of the state, the gate inputs and the forget
//! gate's weights it takes one run of value heads. The token's row is cut by its three sections,
//! and the op's own words say how wide each is (`HeadUnit::sections`): slices with other sections
//! are refused here, whatever op made the row. One proof covers the step and the read ([`HeadOp`]).
#[cfg(verus_keep_ghost)]
use crate::partition::attention::units_of;
#[cfg(verus_keep_ghost)]
use crate::partition::cuts::*;
#[cfg(verus_keep_ghost)]
use crate::partition::division::*;
use crate::partition::small_ops::*;
#[cfg(verus_keep_ghost)]
use crate::partition::rotate::{lemma_head_bounds, lemma_head_of_run, lemma_heads_run};
#[cfg(verus_keep_ghost)]
use crate::partition::runs::*;
use crate::partition::section_law::SectionRefusal;
use crate::partition::section_rows::*;
#[cfg(verus_keep_ghost)]
use crate::partition::sections::*;
#[cfg(verus_keep_ghost)]
use crate::partition::sliced::*;
#[cfg(verus_keep_ghost)]
use coral_math::index::{lemma_index_digits, lemma_nat_distrib, lemma_row, lemma_shift_digits, row};
#[cfg(verus_keep_ghost)]
use coral_math::runs::lemma_scale_mono;
#[cfg(verus_keep_ghost)]
use coral_op_dense::copy::{Concat, Slice};
#[cfg(verus_keep_ghost)]
use coral_op_dense::places::{by_row, lemma_by_row, lemma_by_row_ext, lemma_by_row_lens};
#[cfg(verus_keep_ghost)]
use coral_op_dense::recurrent::holds;
#[cfg(verus_keep_ghost)]
use coral_op_dense::recurrent::delta::*;
use coral_op_dense::recurrent::delta::{GatedDelta, GatedDeltaRead};
#[cfg(verus_keep_ghost)]
use coral_op_dense::sections::{shares_before, SectionSlice};
#[cfg(verus_keep_ghost)]
use coral_graph_ir::data::{ops_den, opt_ops};
use coral_graph_ir::data::PartUseData;
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::law::{part_use_ok, operator_semantics_of};
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::list::ids_distinct;
use coral_graph_ir::plugin::op::OpSpec;
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::{attr_words, At};
use coral_spec::model::eval::Tensor;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::OpId;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::div_mod::lemma_div_by_multiple;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::mul::{
    lemma_mul_basics, lemma_mul_is_associative, lemma_mul_is_commutative,
    lemma_mul_is_distributive_add, lemma_mul_strictly_positive,
};
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- What a split leaves alone
/// The unit of a split by heads, and the op's words that the split does not change. A unit is
/// `keys` key heads, each with all its `share` value heads, so value heads that share a key head
/// stay together.
#[derive(Clone, Copy)]
pub struct HeadUnit {
    /// Query and key heads in a unit.
    pub keys: u64,
    /// Value heads that share a query and key head.
    pub share: u64,
    /// Entries of one query or key head.
    pub key: u64,
    /// Entries of one value head.
    pub value: u64,
    /// Epsilon's numerator.
    pub num: u64,
    /// Epsilon's denominator.
    pub den: u64,
    /// The read's number format. 0 for the step, which has no such word: its state is always f32.
    pub format: u64,
}

impl HeadUnit {
    /// Value heads in a unit.
    // verus-lint: allow(no-new-open-spec): what a split by heads leaves alone; the row's statement unfolds it
    pub open spec fn per(self) -> nat {
        self.keys as nat * self.share as nat
    }

    /// The sizes of an op of `units` units.
    // verus-lint: allow(no-new-open-spec): what a split by heads leaves alone; the row's statement unfolds it
    pub open spec fn sizes(self, units: nat) -> DeltaHeads {
        DeltaHeads {
            heads: units * self.keys as nat,
            v_heads: units * self.per(),
            key: self.key as nat,
            value: self.value as nat,
            epsilon: self.num as nat as real / self.den as nat as real,
        }
    }

    /// The six words that the step and the read have in common, for an op of `units` units.
    // verus-lint: allow(no-new-open-spec): what a split by heads leaves alone; the row's statement unfolds it
    pub open spec fn words(self, units: nat) -> Seq<nat> {
        let z = self.sizes(units);
        seq![z.heads, z.v_heads, z.key, z.value, self.num as nat, self.den as nat]
    }

    /// The elements that one unit has in each section of the token's row: queries, keys and values.
    // verus-lint: allow(no-new-open-spec): what a split by heads leaves alone; the row's statement unfolds it
    pub open spec fn sections(self) -> Seq<nat> {
        seq![
            self.keys as nat * self.key as nat,
            self.keys as nat * self.key as nat,
            self.per() * self.value as nat,
        ]
    }

    /// No size is 0, epsilon is a positive fraction, and the size of a head's matrix fits in a
    /// `u64`.
    // verus-lint: allow(no-new-open-spec): what a split by heads leaves alone; the row's statement unfolds it
    pub open spec fn wf(self) -> bool {
        &&& self.keys >= 1 && self.share >= 1 && self.key >= 1 && self.value >= 1 && self.num >= 1
            && self.den >= 1
        &&& self.value as nat * self.key as nat <= u64::MAX
    }
}

// ---------------------------------------------------------------- What such an op does
/// How an op that works value head by value head reads one input.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ByHead {
    /// The input has this many numbers for each value head, head after head; a value head reads its
    /// own.
    Each(u64),
    /// The input is the token's row `[q | k | v]`; a value head reads its key head's query and key,
    /// and its own value.
    Row,
}

/// The query, the key and the value that value head `h` reads from the token's row `t`.
// verus-lint: allow(no-new-open-spec): how an op that works by heads reads; its statement and every op's lemma unfold it
pub open spec fn token_at(y: DeltaHeads, t: Tensor, h: nat) -> Seq<Tensor> {
    let (m, g) = ((y.heads * y.key) as int, y.key_head(h));
    seq![
        row(t.subrange(0, m), y.key, g),
        row(t.subrange(m, m + m), y.key, g),
        row(t.skip(m + m), y.value, h),
    ]
}

impl ByHead {
    /// The input's length, for `units` units of heads.
    // verus-lint: allow(no-new-open-spec): how an op that works by heads reads; its statement and every op's lemma unfold it
    pub open spec fn len(self, z: HeadUnit, units: nat) -> nat {
        match self {
            ByHead::Each(n) => (units * z.per()) * n as nat,
            ByHead::Row => z.sizes(units).row_len(),
        }
    }

    /// What value head `h` reads of the input `t`: its numbers, or the query, the key and the
    /// value.
    // verus-lint: allow(no-new-open-spec): how an op that works by heads reads; its statement and every op's lemma unfold it
    pub open spec fn at(self, z: HeadUnit, units: nat, t: Tensor, h: nat) -> Seq<Tensor> {
        match self {
            ByHead::Each(n) => seq![row(t, n as nat, h)],
            ByHead::Row => token_at(z.sizes(units), t, h),
        }
    }

    /// How a part's slice cuts the input.
    // verus-lint: allow(no-new-open-spec): how an op that works by heads reads; its statement and every op's lemma unfold it
    pub open spec fn division(self, x: SplitAxis, z: HeadUnit) -> Division {
        match self {
            ByHead::Each(n) => one_run(x.cuts(1, z.per() * n as nat)),
            ByHead::Row => by_sections(sections_of(x, 1, z.sections())),
        }
    }

    /// The listed ops take the parts of that division: each takes one run of the value heads, or a
    /// run of every section of the token's row.
    // verus-lint: allow(no-new-open-spec): what the op table must hold; the check ensures it and the op's lemma unfolds it
    pub open spec fn sliced_by(self, x: SplitAxis, z: HeadUnit, list: Seq<u64>) -> bool {
        match self {
            ByHead::Each(n) => slices_are(x, list, 1, z.per() * n as nat),
            ByHead::Row => section_slices_are(x, list, sections_of(x, 1, z.sections())),
        }
    }
}

/// What an op computes, if it works value head by value head.
pub ghost struct HeadForm {
    /// The first input is the state after the previous step. It may have no member, which means
    /// zeros.
    pub starts: bool,
    /// How the op reads each input.
    pub reads: Seq<ByHead>,
    /// Numbers of the result for each value head.
    pub out: nat,
    /// A value head's numbers, from what it reads of each input.
    pub value: spec_fn(Seq<Seq<Tensor>>) -> Tensor,
}

impl HeadForm {
    /// The inputs' lengths, for `units` units of heads.
    // verus-lint: allow(no-new-open-spec): what an op that works by heads computes; its statement and every op's lemma unfold it
    pub open spec fn lens(self, z: HeadUnit, units: nat) -> Seq<nat> {
        Seq::new(self.reads.len(), |i: int| self.reads[i].len(z, units))
    }

    /// What value head `h` reads.
    // verus-lint: allow(no-new-open-spec): what an op that works by heads computes; its statement and every op's lemma unfold it
    pub open spec fn head(self, z: HeadUnit, units: nat, ts: Seq<Tensor>, h: nat) -> Seq<
        Seq<Tensor>,
    > {
        Seq::new(self.reads.len(), |i: int| self.reads[i].at(z, units, ts[i], h))
    }

    /// The result: every value head's numbers, head after head.
    // verus-lint: allow(no-new-open-spec): what an op that works by heads computes; its statement and every op's lemma unfold it
    pub open spec fn result(self, z: HeadUnit, units: nat, ts: Seq<Tensor>) -> Tensor {
        by_row(units * z.per(), self.out, |h: nat| (self.value)(self.head(z, units, ts, h)))
    }
}

/// **An op that works value head by value head.**
pub trait HeadOp: OpSpec + Sized {
    /// The op's words for `units` units of heads. A part's differ from the whole's only in the two
    /// counts of heads.
    spec fn head_words(z: HeadUnit, units: nat) -> Seq<nat>;

    /// What the op computes.
    spec fn form(z: HeadUnit) -> HeadForm;

    /// `form` gives the op's value, for any number of units.
    proof fn lemma_by_heads(z: HeadUnit, units: nat, ins: Seq<Seq<Tensor>>)
        requires
            z.wf(),
        ensures
            Self::form(z).reads.len() >= 1,
            Self::exact(Self::head_words(z, units), ins) == value_at(
                Self::form(z).starts,
                Self::form(z).lens(z, units),
                |ts: Seq<Tensor>| Self::form(z).result(z, units, ts),
                ins,
            ),
    ;

    /// Op `o` has these words, of `heads` key heads and `v_heads` value heads.
    fn check_words(
        x: &SplitAxis,
        o: u64,
        z: HeadUnit,
        heads: u64,
        v_heads: u64,
        units: Ghost<nat>,
    ) -> (r: bool)
        requires
            heads == units@ * z.keys,
            v_heads == units@ * z.per(),
        ensures
            r ==> op_is::<Self>(x.ops@, OpId(o as nat), Self::head_words(z, units@)),
    ;

    /// The executable form of `form`: how the op reads its inputs, and how many numbers its result
    /// has for each value head. A head's matrix has `matrix` numbers.
    fn reads(z: HeadUnit, matrix: u64) -> (r: (Vec<ByHead>, u64))
        requires
            matrix == z.value as nat * z.key as nat,
        ensures
            r.0@ == Self::form(z).reads && r.1 == Self::form(z).out,
    ;
}

/// `coral/gated-delta`: the head's matrix after the token, from the matrix before it, the head's
/// value and key, and the head's inputs of the two gates. The step always writes f32: no word of it
/// names a format.
impl HeadOp for GatedDelta {
    open spec fn head_words(z: HeadUnit, units: nat) -> Seq<nat> {
        z.words(units)
    }

    open spec fn form(z: HeadUnit) -> HeadForm {
        let y = z.sizes(1);
        HeadForm {
            starts: true,
            reads: seq![
                ByHead::Each((z.value * z.key) as u64),
                ByHead::Row,
                ByHead::Each(1),
                ByHead::Each(1),
                ByHead::Each(1),
                ByHead::Each(1),
            ],
            out: y.matrix(),
            value: |x: Seq<Seq<Tensor>>|
                delta_matrix(
                    y,
                    x[0][0],
                    x[1][2],
                    unit_length(x[1][1], y.epsilon),
                    decay(x[3][0][0], x[4][0][0], x[5][0][0]),
                    sigmoid(x[2][0][0]),
                ),
        }
    }

    proof fn lemma_by_heads(z: HeadUnit, units: nat, ins: Seq<Seq<Tensor>>) {
        reveal(gated_delta_exact);
        let (f, y, m) = (Self::form(z), z.sizes(units), z.value as nat * z.key as nat);
        let (lens, v) = (f.lens(z, units), units * z.per());
        assert(delta_heads_of(Self::head_words(z, units)) == y);
        lemma_mul_basics(v as int);
        assert(lens =~= seq![v * m, y.row_len(), v, v, v, v]);
        assert(gated_delta_fits(y, ins) <==> lens_fit(true, lens, ins)) by {
            reveal(lens_fit);
            if lens_fit(true, lens, ins) {
                assert(holds(ins[1], lens[1]) && holds(ins[2], lens[2]) && holds(ins[3], lens[3])
                    && holds(ins[4], lens[4]) && holds(ins[5], lens[5]));
                assert(ins[0].len() == 0 || holds(ins[0], lens[0]));
            }
        }
        if lens_fit(true, lens, ins) {
            let ts = values_of(lens, ins);
            let own = |h: nat|
                delta_matrix(
                    y,
                    row(ts[0], m, h),
                    y.value_of(ts[1], h),
                    y.key_of(ts[1], h),
                    decay(ts[3][h as int], ts[4][h as int], ts[5][h as int]),
                    sigmoid(ts[2][h as int]),
                );
            let by_head = |h: nat| (f.value)(f.head(z, units, ts, h));
            assert forall|h: nat| h < v implies #[trigger] own(h) == by_head(h) by {
                lemma_row(ts[2], v, 1, h);
                lemma_row(ts[3], v, 1, h);
                lemma_row(ts[4], v, 1, h);
                lemma_row(ts[5], v, 1, h);
                let x = f.head(z, units, ts, h);
                assert(x[1] == ByHead::Row.at(z, units, ts[1], h));
                lemma_same_sizes(y, z.sizes(1), x[0][0], x[1][2]);
            }
            lemma_by_row_ext(v, m, own, by_head);
            assert(Self::exact(Self::head_words(z, units), ins) == Some(by_row(v, m, own)));
        }
    }

    fn check_words(
        x: &SplitAxis,
        o: u64,
        z: HeadUnit,
        heads: u64,
        v_heads: u64,
        units: Ghost<nat>,
    ) -> (r: bool) {
        let words = [heads, v_heads, z.key, z.value, z.num, z.den];
        assert(attr_words(words@) =~= Self::head_words(z, units@));
        check_op_is::<GatedDelta>(x.ops, o, &words)
    }

    #[allow(clippy::vec_init_then_push, reason = "Verus has a specification for push")]
    fn reads(z: HeadUnit, matrix: u64) -> (r: (Vec<ByHead>, u64)) {
        let mut reads: Vec<ByHead> = Vec::new();
        reads.push(ByHead::Each(matrix));
        reads.push(ByHead::Row);
        reads.push(ByHead::Each(1));
        reads.push(ByHead::Each(1));
        reads.push(ByHead::Each(1));
        reads.push(ByHead::Each(1));
        assert(reads@ =~= Self::form(z).reads);
        (reads, matrix)
    }
}

/// `coral/gated-delta-read`: the head's matrix after the token times its query.
impl HeadOp for GatedDeltaRead {
    open spec fn head_words(z: HeadUnit, units: nat) -> Seq<nat> {
        z.words(units).push(z.format as nat)
    }

    open spec fn form(z: HeadUnit) -> HeadForm {
        let y = z.sizes(1);
        HeadForm {
            starts: false,
            reads: seq![ByHead::Each((z.value * z.key) as u64), ByHead::Row],
            out: y.value,
            value: |x: Seq<Seq<Tensor>>| delta_read(y, x[0][0], unit_length(x[1][0], y.epsilon)),
        }
    }

    proof fn lemma_by_heads(z: HeadUnit, units: nat, ins: Seq<Seq<Tensor>>) {
        reveal(gated_delta_read_exact);
        let (f, y, m) = (Self::form(z), z.sizes(units), z.value as nat * z.key as nat);
        let (lens, v) = (f.lens(z, units), units * z.per());
        assert(delta_heads_of(Self::head_words(z, units)) == y);
        assert(lens =~= seq![v * m, y.row_len()]);
        assert((ins.len() == 2 && holds(ins[0], v * m) && holds(ins[1], y.row_len())) <==> lens_fit(
            false,
            lens,
            ins,
        )) by {
            reveal(lens_fit);
            if lens_fit(false, lens, ins) {
                assert(holds(ins[0], lens[0]) && holds(ins[1], lens[1]));
            }
        }
        if lens_fit(false, lens, ins) {
            let ts = values_of(lens, ins);
            let own = |h: nat| delta_read(y, row(ts[0], m, h), y.query(ts[1], h));
            let by_head = |h: nat| (f.value)(f.head(z, units, ts, h));
            assert forall|h: nat| h < v implies #[trigger] own(h) == by_head(h) by {
                let x = f.head(z, units, ts, h);
                assert(x[1] == ByHead::Row.at(z, units, ts[1], h));
                lemma_same_sizes(y, z.sizes(1), x[0][0], y.query(ts[1], h));
            }
            lemma_by_row_ext(v, y.value, own, by_head);
            assert(Self::exact(Self::head_words(z, units), ins) == Some(by_row(v, y.value, own)));
        }
    }

    fn check_words(
        x: &SplitAxis,
        o: u64,
        z: HeadUnit,
        heads: u64,
        v_heads: u64,
        units: Ghost<nat>,
    ) -> (r: bool) {
        let words = [heads, v_heads, z.key, z.value, z.num, z.den, z.format];
        assert(attr_words(words@) =~= Self::head_words(z, units@));
        check_op_is::<GatedDeltaRead>(x.ops, o, &words)
    }

    #[allow(clippy::vec_init_then_push, reason = "Verus has a specification for push")]
    fn reads(z: HeadUnit, matrix: u64) -> (r: (Vec<ByHead>, u64)) {
        let mut reads: Vec<ByHead> = Vec::new();
        reads.push(ByHead::Each(matrix));
        reads.push(ByHead::Row);
        assert(reads@ =~= Self::form(z).reads);
        (reads, z.value)
    }
}

// ---------------------------------------------------------------- The partition
/// The split of such an op. The whole has all the axis's units of heads. Each part is the same op
/// with its own number of units and every other word the same, and it reads its part of every
/// input.
#[verifier::opaque]
pub open spec fn head_ops<A: HeadOp>(x: SplitAxis, u: PartUseData, z: HeadUnit) -> bool {
    let reads = A::form(z).reads;
    &&& z.wf()
    &&& op_is::<A>(x.ops@, OpId(u.op as nat), A::head_words(z, x.extent as nat))
    &&& u.ops@.len() == x.parts@.len()
    &&& forall|k: int|
        0 <= k < u.ops@.len() ==> op_is::<A>(
            x.ops@,
            OpId(#[trigger] u.ops@[k] as nat),
            A::head_words(z, units_of(x, k)),
        )
    &&& u.in_slices@.len() == reads.len()
    &&& forall|i: int|
        0 <= i < reads.len() ==> (#[trigger] u.in_slices@[i] matches Some(l) && reads[i].sliced_by(
            x,
            z,
            l.ops@,
        ))
}

/// The unit that op `o`'s words suggest for the axis, `None` if they name no key heads. Nothing is
/// proved of it here: `check_heads` compares it with the op's words.
fn unit_of_words(x: &SplitAxis, o: u64) -> (r: Option<HeadUnit>)
    requires
        x.extent > 0,
{
    let (heads, v_heads) = (word_of(x.ops, o, 0), word_of(x.ops, o, 1));
    if heads == 0 {
        return None;
    }
    Some(
        HeadUnit {
            keys: heads / x.extent,
            share: v_heads / heads,
            key: word_of(x.ops, o, 2),
            value: word_of(x.ops, o, 3),
            num: word_of(x.ops, o, 4),
            den: word_of(x.ops, o, 5),
            format: word_of(x.ops, o, 6),
        },
    )
}

/// The listed ops take the parts of an input that is read as `read` says. A unit has `per` value
/// heads, and `ws` elements in the sections of the token's row.
fn check_head_read(
    x: &SplitAxis,
    z: HeadUnit,
    list: &[u64],
    read: ByHead,
    per: u64,
    ws: &[u64],
) -> (r: bool)
    requires
        x.wf(),
        per == z.per(),
        attr_words(ws@) == z.sections(),
    ensures
        r ==> read.sliced_by(*x, z, list@),
{
    match read {
        ByHead::Each(n) => match product(per, n) {
            Some(w) => check_slices(x, list, 1, w),
            None => false,
        },
        ByHead::Row => check_section_slices(x, list, 1, ws),
    }
}

/// Every part is the op with its own units of heads.
fn check_head_parts<A: HeadOp>(x: &SplitAxis, u: &PartUseData, z: HeadUnit, per: u64) -> (r: bool)
    requires
        x.wf(),
        per == z.per(),
    ensures
        r ==> u.ops@.len() == x.parts@.len() && forall|k: int|
            0 <= k < u.ops@.len() ==> op_is::<A>(
                x.ops@,
                OpId(#[trigger] u.ops@[k] as nat),
                A::head_words(z, units_of(*x, k)),
            ),
{
    let n = x.parts.len();
    if u.ops.len() != n {
        return false;
    }
    let mut k: usize = 0;
    while k < n
        invariant
            x.wf(),
            per == z.per(),
            n == x.parts@.len() && n == u.ops@.len(),
            k <= n,
            forall|j: int|
                0 <= j < k ==> op_is::<A>(
                    x.ops@,
                    OpId(#[trigger] u.ops@[j] as nat),
                    A::head_words(z, units_of(*x, j)),
                ),
        decreases n - k,
    {
        proof {
            lemma_run_at(x.parts@, x.extent as nat, k as int);
        }
        match (x.run(k, z.keys), x.run(k, per)) {
            (Some((_, heads)), Some((_, v_heads))) => if !A::check_words(
                x,
                u.ops[k],
                z,
                heads,
                v_heads,
                Ghost(units_of(*x, k as int)),
            ) {
                return false;
            },
            _ => return false,
        }
        k += 1;
    }
    true
}

/// The sizes of a checked split.
pub struct HeadSplit {
    /// The unit, and the words that all parts have in common.
    pub unit: HeadUnit,
    /// Numbers of the result for each unit.
    pub width: u64,
}

/// **The partition is a split of `A` by heads**, or the first reason it is not.
pub fn check_heads<A: HeadOp>(x: &SplitAxis, u: &PartUseData) -> (r: Result<
    HeadSplit,
    SectionRefusal,
>)
    requires
        x.wf(),
        x.extent > 0,
        u.axis is Output,
    ensures
        r matches Ok(s) ==> head_ops::<A>(*x, *u, s.unit) && s.width == s.unit.per() * A::form(
            s.unit,
        ).out && outputs_ok(*x, *u, 1, s.width as nat),
{
    let z = match unit_of_words(x, u.op) {
        Some(z) => z,
        None => return Err(SectionRefusal::UnknownSplit),
    };
    if z.share == 0 || z.key == 0 || z.value == 0 || z.num == 0 || z.den == 0 {
        return Err(SectionRefusal::UnknownSplit);
    }
    if z.keys == 0 {
        return Err(SectionRefusal::Heads);
    }
    let sizes = (product(z.keys, z.share), product(z.value, z.key), product(z.keys, z.key));
    let (per, matrix, keys) = match sizes {
        (Some(per), Some(matrix), Some(keys)) => (per, matrix, keys),
        _ => return Err(SectionRefusal::UnknownSplit),
    };
    match (product(x.extent, z.keys), product(x.extent, per)) {
        (Some(heads), Some(v_heads)) => if !A::check_words(
            x,
            u.op,
            z,
            heads,
            v_heads,
            Ghost(x.extent as nat),
        ) {
            return Err(SectionRefusal::Heads);
        },
        _ => return Err(SectionRefusal::Heads),
    }
    if !check_head_parts::<A>(x, u, z, per) {
        return Err(SectionRefusal::PartOp);
    }
    let (reads, out) = A::reads(z, matrix);
    let (values, width) = match (product(per, z.value), product(per, out)) {
        (Some(values), Some(width)) => (values, width),
        _ => return Err(SectionRefusal::Sections),
    };
    let ws = [keys, keys, values];
    assert(attr_words(ws@) =~= z.sections());
    if u.in_slices.len() != reads.len() {
        return Err(SectionRefusal::InputShape);
    }
    let mut i: usize = 0;
    while i < reads.len()
        invariant
            x.wf(),
            per == z.per(),
            attr_words(ws@) == z.sections(),
            i <= reads@.len() == u.in_slices@.len(),
            forall|j: int|
                0 <= j < i ==> (#[trigger] u.in_slices@[j] matches Some(l) && reads@[j].sliced_by(
                    *x,
                    z,
                    l.ops@,
                )),
        decreases reads@.len() - i,
    {
        match &u.in_slices[i] {
            None => return Err(SectionRefusal::InputShape),
            Some(l) => if !check_head_read(x, z, &l.ops, reads[i], per, &ws) {
                return Err(SectionRefusal::InputSlices);
            },
        }
        i += 1;
    }
    match &u.out_slices {
        None => return Err(SectionRefusal::OutputSlices),
        Some(l) => if !check_slices(x, &l.ops, 1, width) {
            return Err(SectionRefusal::OutputSlices);
        },
    }
    if !check_join(x, u.combine, 1, width) {
        return Err(SectionRefusal::Join);
    }
    proof {
        reveal(outputs_ok);
        reveal(head_ops);
    }
    Ok(HeadSplit { unit: z, width })
}

// ---------------------------------------------------------------- One head, over the numbers
/// A head's matrix and its read depend only on the sizes of a head, not on how many heads there
/// are.
proof fn lemma_same_sizes(a: DeltaHeads, b: DeltaHeads, s: Tensor, v: Tensor)
    requires
        a.key == b.key && a.value == b.value,
    ensures
        forall|k: Tensor, keep: real, beta: real| #[trigger]
            delta_matrix(a, s, v, k, keep, beta) == delta_matrix(b, s, v, k, keep, beta),
        delta_read(a, s, v) == delta_read(b, s, v),
{
    reveal(delta_matrix);
    reveal(delta_read);
    assert forall|k: Tensor, keep: real, beta: real| #[trigger]
        delta_matrix(a, s, v, k, keep, beta) == delta_matrix(b, s, v, k, keep, beta) by {
        let f = |e: nat| delta_row(row(s, a.key, e), v[e as int], k, keep, beta);
        let g = |e: nat| delta_row(row(s, b.key, e), v[e as int], k, keep, beta);
        lemma_by_row_ext(a.value, a.key, f, g);
    }
    assert(delta_read(a, s, v) =~= delta_read(b, s, v));
}

/// The length of a head's new matrix.
proof fn lemma_matrix_len(y: DeltaHeads, s: Tensor, v: Tensor)
    ensures
        forall|k: Tensor, keep: real, beta: real|
            (#[trigger] delta_matrix(y, s, v, k, keep, beta)).len() == y.matrix(),
{
    reveal(delta_matrix);
    lemma_by_row_lens();
}

/// Where each section of the token's row starts, and how long it is, in entries, for `units` units.
proof fn lemma_head_sizes(z: HeadUnit, units: nat)
    ensures
        ({
            let (y, ws) = (z.sizes(units), z.sections());
            &&& y.heads * y.key == units * ws[0] && ws[1] == ws[0]
            &&& y.v_heads * y.value == units * ws[2]
            &&& units * shares_before(ws, 0) == 0
            &&& units * shares_before(ws, 1) == units * ws[0]
            &&& units * shares_before(ws, 2) == units * ws[0] + units * ws[0]
            &&& units * shares_before(ws, 3) == y.row_len()
        }),
{
    let (u, ws) = (units as int, z.sections());
    let (a, b) = (ws[0] as int, ws[2] as int);
    lemma_mul_is_associative(u, z.keys as int, z.key as int);
    lemma_mul_is_associative(u, z.per() as int, z.value as int);
    reveal_with_fuel(shares_before, 4);
    lemma_mul_basics(u);
    lemma_mul_is_distributive_add(u, a, a);
    lemma_mul_is_distributive_add(u, a + a, b);
}

/// No section of a unit is empty, and a unit has a value head.
proof fn lemma_sections_some(z: HeadUnit)
    requires
        z.wf(),
    ensures
        units_ok(z.sections()),
        z.per() >= 1,
{
    reveal(units_some);
    lemma_mul_strictly_positive(z.keys as int, z.share as int);
    lemma_mul_strictly_positive(z.keys as int, z.key as int);
    lemma_mul_strictly_positive(z.per() as int, z.value as int);
}

/// Value head `i` uses key head `i / share`, for any number of units.
proof fn lemma_key_head(z: HeadUnit, units: nat, i: nat)
    requires
        z.wf(),
        i < units * z.per(),
    ensures
        z.sizes(units).key_head(i) == i as int / z.share as int,
        0 <= i as int / z.share as int,
        (i as int / z.share as int) < units * z.keys,
{
    let (s, heads) = (z.share as nat, units * z.keys as nat);
    lemma_mul_is_associative(units as int, z.keys as int, s as int);
    lemma_index_digits(i, heads, s);
    lemma_mul_is_commutative(heads as int, s as int);
    lemma_div_by_multiple(s as int, heads as int);
}

/// Head `g` of a part's run of a section is head `c.1 * n + g` of the whole's section, if the run
/// in the part's row `p` equals the run in the whole's row `t`. `at`: where the section starts in
/// `p` and in `t`. `c`: the whole's units, the units before the part's, and the part's. A unit has
/// `n` heads of `dim` entries here.
proof fn lemma_section_heads(
    p: Tensor,
    t: Tensor,
    at: (nat, nat),
    c: (nat, nat, nat),
    n: nat,
    dim: nat,
    g: nat,
)
    requires
        c.1 + c.2 <= c.0,
        at.0 + c.2 * (n * dim) <= p.len(),
        at.1 + c.0 * (n * dim) <= t.len(),
        p.subrange(at.0 as int, (at.0 + c.2 * (n * dim)) as int) == t.subrange(
            (at.1 + c.1 * (n * dim)) as int,
            (at.1 + c.1 * (n * dim) + c.2 * (n * dim)) as int,
        ),
        g < c.2 * n,
    ensures
        row(p.subrange(at.0 as int, (at.0 + c.2 * (n * dim)) as int), dim, g) == row(
            t.subrange(at.1 as int, (at.1 + c.0 * (n * dim)) as int),
            dim,
            c.1 * n + g,
        ),
{
    let ((e, lo, m), w) = (c, n * dim);
    let v = t.subrange(at.1 as int, (at.1 + e * w) as int);
    lemma_mul_is_associative(e as int, n as int, dim as int);
    lemma_mul_is_associative(lo as int, n as int, dim as int);
    lemma_mul_is_associative(m as int, n as int, dim as int);
    lemma_nat_distrib(lo + m, lo, m, w);
    lemma_nat_distrib(lo + m, lo, m, n);
    lemma_nat_distrib(lo * n + m * n, lo * n, m * n, dim);
    lemma_scale_mono(lo + m, e, w);
    lemma_scale_mono(lo + m, e, n);
    lemma_head_of_run(v, e * n, dim, lo * n, m * n, g);
    assert(v.subrange((lo * w) as int, (lo * w + m * w) as int) =~= t.subrange(
        (at.1 + lo * w) as int,
        (at.1 + lo * w + m * w) as int,
    ));
}

/// Part `k`'s place on the axis: the whole's units, the part's first unit, and the part's number of
/// units.
// verus-lint: allow(no-new-open-spec): names a piece of the split statement; every split's lemma unfolds it
pub open spec fn axis_place(x: SplitAxis, k: int) -> (nat, nat, nat) {
    (x.extent as nat, lo_of(x.parts@, k), units_of(x, k))
}

/// A part lies inside the axis, and so do its value heads. The cuts of the axis have the part's
/// bounds.
pub proof fn lemma_place(x: SplitAxis, z: HeadUnit, w: nat, k: int)
    requires
        x.wf(),
        0 <= k < x.parts@.len(),
    ensures
        ({
            let ((e, lo, m), c) = (axis_place(x, k), x.cuts(1, w));
            &&& lo + m <= e && m >= 1 && lo * z.per() + m * z.per() <= e * z.per()
            &&& (lo + m) * z.per() == lo * z.per() + m * z.per()
            &&& c.wf() && c.n() == x.parts@.len() && c.extent() == e && c.width() == e * w
            &&& c.b[k] == lo && c.b[k + 1] == lo + m
        }),
{
    let (e, lo, m) = axis_place(x, k);
    lemma_run_at(x.parts@, x.extent as nat, k);
    lemma_axis_cuts(x, 1, w);
    lemma_cut_bounds(x.cuts(1, w), k);
    lemma_nat_distrib(lo + m, lo, m, z.per());
    lemma_scale_mono(lo + m, e, z.per());
}

/// For an input with `n` numbers for each value head, value head `i` of a part is head
/// `lo * per + i` of the whole.
pub proof fn lemma_each_same(x: SplitAxis, z: HeadUnit, n: nat, t: Tensor, k: int, i: nat)
    requires
        x.wf(),
        0 <= k < x.parts@.len(),
        t.len() == (x.extent * z.per()) * n,
        i < units_of(x, k) * z.per(),
    ensures
        row(x.cuts(1, z.per() * n).cut(t, k), n, i) == row(t, n, lo_of(x.parts@, k) * z.per() + i),
{
    let (c, per, (e, lo, m)) = (x.cuts(1, z.per() * n), z.per(), axis_place(x, k));
    lemma_place(x, z, per * n, k);
    lemma_head_bounds(c, per, n, k);
    lemma_one_row_cut(c, t, k);
    lemma_head_of_run(t, e * per, n, lo * per, m * per, i);
}

/// Value head `i` of a part and head `lo * per + i` of the whole use the same key head: the part's
/// first key head is `lo * keys` of the whole.
proof fn lemma_same_key_head(x: SplitAxis, z: HeadUnit, k: int, i: nat)
    requires
        x.wf() && z.wf(),
        0 <= k < x.parts@.len(),
        i < units_of(x, k) * z.per(),
    ensures
        z.sizes(x.extent as nat).key_head(lo_of(x.parts@, k) * z.per() + i) == lo_of(x.parts@, k)
            * z.keys + z.sizes(units_of(x, k)).key_head(i),
        z.sizes(units_of(x, k)).key_head(i) < units_of(x, k) * z.keys,
{
    let (e, lo, m) = axis_place(x, k);
    lemma_place(x, z, 1, k);
    lemma_key_head(z, m, i);
    lemma_key_head(z, e, lo * z.per() + i);
    lemma_mul_is_associative(lo as int, z.keys as int, z.share as int);
    lemma_shift_digits(lo * z.keys as nat, i, z.share as nat);
}

/// Section `s` of a part's token row is the part's units of the whole's section `s`, `w` elements
/// each.
proof fn lemma_token_run(x: SplitAxis, z: HeadUnit, t: Tensor, k: int, s: nat, w: nat)
    requires
        x.wf() && z.wf(),
        0 <= k < x.parts@.len(),
        t.len() == z.sizes(x.extent as nat).row_len(),
        s < 3 && z.sections()[s as int] == w,
    ensures
        ({
            let (p, before) = (
                sections_of(x, 1, z.sections()).cut(t, k),
                shares_before(z.sections(), s),
            );
            let (e, lo, m) = axis_place(x, k);
            &&& lo + m <= e && m * before + m * w <= p.len() && e * before + e * w <= t.len()
            &&& p.subrange((m * before) as int, (m * before + m * w) as int) == t.subrange(
                (e * before + lo * w) as int,
                (e * before + lo * w + m * w) as int,
            )
        }),
{
    let y = sections_of(x, 1, z.sections());
    lemma_sections_some(z);
    lemma_sections_of(x, 1, z.sections());
    lemma_place(x, z, y.at().w, k);
    lemma_head_sizes(z, x.extent as nat);
    lemma_part_section(y, t, k, s);
}

/// Head `g` of a part's section `s` is head `lo * n + g` of the whole's. `of`: the section's heads
/// in a unit (`n`), a head's entries, and `g`.
proof fn lemma_token_section(
    x: SplitAxis,
    z: HeadUnit,
    t: Tensor,
    k: int,
    s: nat,
    of: (nat, nat, nat),
)
    requires
        x.wf() && z.wf(),
        0 <= k < x.parts@.len(),
        t.len() == z.sizes(x.extent as nat).row_len(),
        s < 3 && z.sections()[s as int] == of.0 * of.1,
        of.2 < units_of(x, k) * of.0,
    ensures
        ({
            let (p, before) = (
                sections_of(x, 1, z.sections()).cut(t, k),
                shares_before(z.sections(), s),
            );
            let ((e, lo, m), (n, dim, g)) = (axis_place(x, k), of);
            row(p.subrange((m * before) as int, (m * before + m * (n * dim)) as int), dim, g)
                == row(
                t.subrange((e * before) as int, (e * before + e * (n * dim)) as int),
                dim,
                lo * n + g,
            )
        }),
{
    let (p, c, before) = (
        sections_of(x, 1, z.sections()).cut(t, k),
        axis_place(x, k),
        shares_before(z.sections(), s),
    );
    let (e, _, m) = c;
    lemma_token_run(x, z, t, k, s, of.0 * of.1);
    lemma_section_heads(p, t, (m * before, e * before), c, of.0, of.1, of.2);
}

/// What value head `h` reads from a token's row, with the places of the three sections written out.
proof fn lemma_token_at(z: HeadUnit, units: nat, t: Tensor, h: nat)
    requires
        t.len() == z.sizes(units).row_len(),
    ensures
        ({
            let (ws, g) = (z.sections(), z.sizes(units).key_head(h));
            let at = |s: nat|
                t.subrange(
                    (units * shares_before(ws, s)) as int,
                    (units * shares_before(ws, s) + units * ws[s as int]) as int,
                );
            ByHead::Row.at(z, units, t, h) == seq![
                row(at(0), z.key as nat, g),
                row(at(1), z.key as nat, g),
                row(at(2), z.value as nat, h),
            ]
        }),
{
    lemma_head_sizes(z, units);
    let own = units * z.sections()[0];
    assert(t.skip((own + own) as int) =~= t.subrange(
        (own + own) as int,
        (own + own + units * z.sections()[2]) as int,
    ));
}

/// Value head `i` of a part reads from the part's row the same query, key and value that head
/// `lo * per + i` reads from the whole's.
proof fn lemma_token_same(x: SplitAxis, z: HeadUnit, t: Tensor, k: int, i: nat)
    requires
        x.wf() && z.wf(),
        0 <= k < x.parts@.len(),
        t.len() == z.sizes(x.extent as nat).row_len(),
        i < units_of(x, k) * z.per(),
    ensures
        ByHead::Row.at(z, units_of(x, k), sections_of(x, 1, z.sections()).cut(t, k), i)
            == ByHead::Row.at(z, x.extent as nat, t, lo_of(x.parts@, k) * z.per() + i),
{
    let ((e, lo, m), g) = (axis_place(x, k), z.sizes(units_of(x, k)).key_head(i));
    let p = sections_of(x, 1, z.sections()).cut(t, k);
    lemma_read_division(ByHead::Row, x, z);
    assert(p.len() == z.sizes(m).row_len()) by {
        reveal(cuts_have_lens);
        lemma_place(x, z, ByHead::Row.division(x, z).at.w, k);
        assert((ByHead::Row.division(x, z).cut)(t, k).len() == ByHead::Row.division(x, z).part_len(
            k,
        ));
    }
    lemma_same_key_head(x, z, k, i);
    lemma_token_at(z, m, p, i);
    lemma_token_at(z, e, t, lo * z.per() + i);
    lemma_token_section(x, z, t, k, 0, (z.keys as nat, z.key as nat, g));
    lemma_token_section(x, z, t, k, 1, (z.keys as nat, z.key as nat, g));
    lemma_token_section(x, z, t, k, 2, (z.per(), z.value as nat, i));
}

/// The division of an input is well formed, runs over the axis, and has the input's lengths, for
/// the whole and for each part.
pub proof fn lemma_read_division(read: ByHead, x: SplitAxis, z: HeadUnit)
    requires
        x.wf() && z.wf(),
    ensures
        ({
            let d = read.division(x, z);
            &&& d.wf() && cuts_have_lens(d) && d.at.b == bounds_of(x.parts@, x.extent as nat)
            &&& d.len() == read.len(z, x.extent as nat)
            &&& forall|k: int|
                0 <= k < x.parts@.len() ==> #[trigger] d.part_len(k) == read.len(z, units_of(x, k))
        }),
{
    let (d, e, ws) = (read.division(x, z), x.extent as nat, z.sections());
    assert(d.wf() && d.len() == read.len(z, e) && d.at == x.cuts(1, d.at.w)) by {
        match read {
            ByHead::Each(n) => {
                lemma_axis_cuts(x, 1, z.per() * n as nat);
                lemma_one_run(d.at);
                lemma_mul_is_associative(e as int, z.per() as int, n as int);
            },
            ByHead::Row => {
                lemma_sections_some(z);
                lemma_sections_of(x, 1, ws);
                lemma_axis_cuts(x, 1, d.at.w);
                lemma_by_sections(sections_of(x, 1, ws));
                lemma_head_sizes(z, e);
            },
        }
        lemma_mul_basics(d.at.width() as int);
    }
    assert forall|k: int| 0 <= k < x.parts@.len() implies #[trigger] d.part_len(k) == read.len(
        z,
        units_of(x, k),
    ) by {
        lemma_place(x, z, d.at.w, k);
        lemma_mul_basics(d.at.part_width(k) as int);
        match read {
            ByHead::Each(n) => lemma_mul_is_associative(
                units_of(x, k) as int,
                z.per() as int,
                n as int,
            ),
            ByHead::Row => lemma_head_sizes(z, units_of(x, k)),
        }
    }
    assert(cuts_have_lens(d)) by {
        reveal(cuts_have_lens);
        lemma_axis_cuts(x, 1, d.at.w);
        assert forall|t: Tensor, k: int| 0 <= k < d.at.n() && t.len() == d.len() implies (
        #[trigger] (d.cut)(t, k)).len() == d.part_len(k) by {
            match read {
                ByHead::Each(n) => lemma_by_row_lens(),
                ByHead::Row => {
                    lemma_sections_some(z);
                    lemma_sections_of(x, 1, ws);
                    lemma_section_cut_len(sections_of(x, 1, ws), t, k);
                },
            }
        }
    }
}

/// Part `k` of every input's value.
// verus-lint: allow(no-new-open-spec): names a piece of the split statement; every split's lemma unfolds it
pub open spec fn own_values(f: HeadForm, x: SplitAxis, z: HeadUnit, ts: Seq<Tensor>, k: int) -> Seq<
    Tensor,
> {
    Seq::new(f.reads.len(), |i: int| (f.reads[i].division(x, z).cut)(ts[i], k))
}

/// **Value head `i` of part `k` reads what head `lo * per + i` of the whole reads.**
pub proof fn lemma_head_same(
    f: HeadForm,
    x: SplitAxis,
    z: HeadUnit,
    ts: Seq<Tensor>,
    k: int,
    i: nat,
)
    requires
        x.wf() && z.wf(),
        0 <= k < x.parts@.len(),
        has_lens(f.lens(z, x.extent as nat), ts),
        i < units_of(x, k) * z.per(),
    ensures
        f.head(z, units_of(x, k), own_values(f, x, z, ts, k), i) == f.head(
            z,
            x.extent as nat,
            ts,
            lo_of(x.parts@, k) * z.per() + i,
        ),
{
    let (m, e, h, own) = (
        units_of(x, k),
        x.extent as nat,
        lo_of(x.parts@, k) * z.per() + i,
        own_values(f, x, z, ts, k),
    );
    assert forall|j: int| 0 <= j < f.reads.len() implies f.head(z, m, own, i)[j] == f.head(
        z,
        e,
        ts,
        h,
    )[j] by {
        assert(ts[j].len() == f.reads[j].len(z, e)) by {
            reveal(has_lens);
            assert(ts[j].len() == f.lens(z, e)[j]);
        }
        match f.reads[j] {
            ByHead::Each(n) => lemma_each_same(x, z, n as nat, ts[j], k, i),
            ByHead::Row => lemma_token_same(x, z, ts[j], k, i),
        }
    }
    assert(f.head(z, m, own, i) =~= f.head(z, e, ts, h));
}

/// **A part's result is its part of the whole result.**
proof fn lemma_head_result(f: HeadForm, x: SplitAxis, z: HeadUnit, ts: Seq<Tensor>, k: int)
    requires
        x.wf() && z.wf(),
        0 <= k < x.parts@.len(),
        has_lens(f.lens(z, x.extent as nat), ts),
    ensures
        f.result(z, units_of(x, k), own_values(f, x, z, ts, k)) == x.cuts(1, z.per() * f.out).cut(
            f.result(z, x.extent as nat, ts),
            k,
        ),
        f.result(z, x.extent as nat, ts).len() == x.cuts(1, z.per() * f.out).width(),
{
    let ((e, lo, m), per, c) = (axis_place(x, k), z.per(), x.cuts(1, z.per() * f.out));
    let own = own_values(f, x, z, ts, k);
    let whole = |h: nat| (f.value)(f.head(z, e, ts, h));
    let part = |h: nat| (f.value)(f.head(z, m, own, h));
    let shifted = |h: nat| whole(lo * per + h);
    lemma_place(x, z, per * f.out, k);
    lemma_head_bounds(c, per, f.out, k);
    lemma_by_row_lens();
    assert forall|h: nat| h < m * per implies #[trigger] part(h) == shifted(h) by {
        lemma_head_same(f, x, z, ts, k, h);
    }
    lemma_by_row_ext(m * per, f.out, part, shifted);
    lemma_heads_run(e * per, f.out, whole, lo * per, m * per);
    lemma_one_row_cut(c, f.result(z, e, ts), k);
}

// ---------------------------------------------------------------- Over the op table
/// The split by heads as a [`SlicedSplit`].
// verus-lint: allow(no-new-open-spec): names a piece of the split statement; every split's lemma unfolds it
pub open spec fn head_split(f: HeadForm, x: SplitAxis, z: HeadUnit) -> SlicedSplit {
    SlicedSplit {
        starts: f.starts,
        reads: Seq::new(f.reads.len(), |i: int| f.reads[i].division(x, z)),
        out: one_run(x.cuts(1, z.per() * f.out)),
        whole: |ts: Seq<Tensor>| f.result(z, x.extent as nat, ts),
        part: |ts: Seq<Tensor>, k: int| f.result(z, units_of(x, k), ts),
    }
}

/// The lengths of `head_split` are those of the op and of the parts.
pub proof fn lemma_head_split_lens(f: HeadForm, x: SplitAxis, z: HeadUnit)
    requires
        x.wf() && z.wf(),
    ensures
        head_split(f, x, z).lens() == f.lens(z, x.extent as nat),
        forall|k: int|
            0 <= k < x.parts@.len() ==> #[trigger] head_split(f, x, z).part_lens(k) == f.lens(
                z,
                units_of(x, k),
            ),
{
    let s = head_split(f, x, z);
    assert forall|i: int| 0 <= i < f.reads.len() implies s.lens()[i] == f.lens(
        z,
        x.extent as nat,
    )[i] by {
        lemma_read_division(f.reads[i], x, z);
    }
    assert(s.lens() =~= f.lens(z, x.extent as nat));
    assert forall|k: int| 0 <= k < x.parts@.len() implies #[trigger] s.part_lens(k) == f.lens(
        z,
        units_of(x, k),
    ) by {
        assert forall|i: int| 0 <= i < f.reads.len() implies s.part_lens(k)[i] == f.lens(
            z,
            units_of(x, k),
        )[i] by {
            lemma_read_division(f.reads[i], x, z);
            assert(s.reads[i].part_len(k) == f.reads[i].len(z, units_of(x, k)));
        }
        assert(s.part_lens(k) =~= f.lens(z, units_of(x, k)));
    }
}

/// On its parts of the inputs, each part computes its part of the value.
proof fn lemma_head_splits(f: HeadForm, x: SplitAxis, z: HeadUnit)
    requires
        x.wf() && z.wf(),
    ensures
        head_split(f, x, z).splits(),
{
    let (s, c) = (head_split(f, x, z), x.cuts(1, z.per() * f.out));
    lemma_head_split_lens(f, x, z);
    lemma_axis_cuts(x, 1, c.w);
    lemma_mul_basics(c.width() as int);
    assert forall|ts: Seq<Tensor>, k: int|
        0 <= k < s.out.at.n() && has_lens(s.lens(), ts) implies #[trigger] s.split_at(ts, k) by {
        lemma_head_result(f, x, z, ts, k);
        assert(s.cuts(ts, k) =~= own_values(f, x, z, ts, k));
    }
    reveal(SlicedSplit::splits);
}

/// The checked slice ops take each input's parts.
proof fn lemma_head_slices<O: At<SectionSlice, S> + At<Slice, L>, A: HeadOp, S, L>(
    x: SplitAxis,
    u: PartUseData,
    z: HeadUnit,
)
    requires
        x.wf(),
        ids_distinct::<O>(),
        head_ops::<A>(x, u, z),
    ensures
        head_split(A::form(z), x, z).read_by(operator_semantics_of::<O>(x.ops@), u.den()),
{
    reveal(head_ops);
    let (f, p, po) = (A::form(z), operator_semantics_of::<O>(x.ops@), u.den());
    let s = head_split(f, x, z);
    lemma_axis_cuts(x, 1, z.per() * f.out);
    assert forall|i: int| 0 <= i < s.reads.len() implies {
        let d = #[trigger] s.reads[i];
        &&& d.wf() && cuts_have_lens(d) && d.at.b == s.out.at.b
        &&& po.in_slices[i] matches Some(ops) && takes_parts(p, ops, d)
    } by {
        lemma_read_division(f.reads[i], x, z);
        assert(u.in_slices@[i] is Some);
        assert(po.in_slices[i] == opt_ops(u.in_slices@[i]));
        let list = u.in_slices@[i]->Some_0.ops@;
        match f.reads[i] {
            ByHead::Each(n) => {
                lemma_slices_take::<O, L>(x, list, 1, z.per() * n as nat);
                lemma_takes_one_run(p, ops_den(list), x.cuts(1, z.per() * n as nat));
            },
            ByHead::Row => {
                lemma_sections_some(z);
                lemma_sections_of(x, 1, z.sections());
                lemma_section_slices_take::<O, S>(x, list, sections_of(x, 1, z.sections()));
            },
        }
    }
    reveal(SlicedSplit::read_by);
}

/// The checked ops compute the values that `head_split` states.
proof fn lemma_head_values<O: At<A, F>, A: HeadOp, F>(x: SplitAxis, u: PartUseData, z: HeadUnit)
    requires
        x.wf(),
        ids_distinct::<O>(),
        head_ops::<A>(x, u, z),
    ensures
        head_split(A::form(z), x, z).values_ok(
            operator_semantics_of::<O>(x.ops@),
            OpId(u.op as nat),
            u.den(),
        ),
{
    reveal(head_ops);
    let (f, p, op, po, e) = (
        A::form(z),
        operator_semantics_of::<O>(x.ops@),
        OpId(u.op as nat),
        u.den(),
        x.extent as nat,
    );
    let s = head_split(f, x, z);
    lemma_head_split_lens(f, x, z);
    lemma_axis_cuts(x, 1, z.per() * f.out);
    assert forall|ins: Seq<Seq<Tensor>>| #[trigger]
        (p.exact)(op, ins) == value_at(s.starts, s.lens(), s.whole, ins) by {
        lemma_row_means::<O, A, F>(x.ops@, op, A::head_words(z, e), ins);
        A::lemma_by_heads(z, e, ins);
    }
    assert forall|k: int, ins: Seq<Seq<Tensor>>| 0 <= k < po.parts.len() implies #[trigger] (
    p.exact)(po.parts[k], ins) == value_at(
        s.starts,
        s.part_lens(k),
        |ts: Seq<Tensor>| (s.part)(ts, k),
        ins,
    ) by {
        assert(po.parts[k] == OpId(u.ops@[k] as nat));
        lemma_row_means::<O, A, F>(x.ops@, po.parts[k], A::head_words(z, units_of(x, k)), ins);
        A::lemma_by_heads(z, units_of(x, k), ins);
    }
    reveal(SlicedSplit::values_ok);
}

/// **The split by heads of the step and of the read is exact**: core's statement for the partition.
pub proof fn lemma_heads_split<
    O: At<A, F> + At<SectionSlice, S> + At<Slice, L> + At<Concat, C>,
    A: HeadOp,
    F,
    S,
    L,
    C,
>(x: SplitAxis, u: PartUseData, z: HeadUnit)
    requires
        x.wf(),
        x.parts@ == u.parts@ && x.extent == u.extent,
        ids_distinct::<O>(),
        head_ops::<A>(x, u, z),
        outputs_ok(x, u, 1, z.per() * A::form(z).out),
    ensures
        part_use_ok(operator_semantics_of::<O>(x.ops@), u),
{
    let f = A::form(z);
    assert(z.wf()) by {
        reveal(head_ops);
    }
    lemma_head_slices::<O, A, S, L>(x, u, z);
    lemma_head_values::<O, A, F>(x, u, z);
    lemma_head_splits(f, x, z);
    lemma_sliced_closes::<O, L, C>(x, u, 1, z.per() * f.out, head_split(f, x, z));
}

} // verus!
