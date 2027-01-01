//! **What is believed of the pinned kernel of DeepSeek-V4's routed experts**: it adds up, for each
//! row, what the experts of the row make of it, by the operator's own formula. Nothing is proved
//! here of a kernel; the check of a module is to rest on it.
//!
//! The kernel takes the rows, already rounded to FP8, a list of tiles, a share for each place of
//! the list, and the experts' weights as the checkpoint has them. A tile is up to 64 places of one
//! expert, and a place names a row. The kernel sees no choice: a row in no tile gets zeros, so
//! whoever makes the list leaves out what is nobody's.
//!
//! **The rows are rounded before the kernel, and the operator takes them as they were.** So the
//! statement speaks of any row whose rounding, by the operator's rule, is the row that the kernel
//! was given. The experts' formula is then the operator's (`expert_part`), and no second one is
//! believed. That every row can be rounded so is no matter of the kernel.
//!
//! **Over the exact reals alone.** All that the kernel gives are floats, so of the bytes of a
//! launch it says nothing, and nothing has to be believed of them.
//!
//! **Of a row it asks nothing about any other row's numbers**, so a row that is no number spoils
//! itself alone.
//!
//! What a kernel would give that keeps to it is written down in [`super::tiled_known`].
//!
//! It is believed of the texts whose digests are listed, and **none is listed** (`is_listed`).
#[cfg(verus_keep_ghost)]
use crate::calls::{believed::is_listed, PinnedCall, PinnedKernel};
#[cfg(verus_keep_ghost)]
use crate::ir::Element;
use crate::meaning::ops::HloValue;
#[cfg(verus_keep_ghost)]
use crate::meaning::{num::*, ops::*, KernelResults, RunStart};
#[cfg(verus_keep_ghost)]
use crate::proofs::rows::real_of;
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::OpSpec;
#[cfg(verus_keep_ghost)]
use coral_math::sum::*;
#[cfg(verus_keep_ghost)]
use coral_op_quant::{
    experts::{
        exact_row, expert_inside, expert_part, experts_fit, fp4_at, fp4_dot, fp4_in, is_scale,
        scale_number, scale_powers, scales_ok,
    },
    experts_and_product::{experts_and_product, ExpertsAndProduct},
    mx::mx_row,
};
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::Tensor;
use vstd::prelude::*;

verus! {

/// The numbers of a row.
// verus-lint: allow(no-new-open-spec): the statement, which a reader has to see
pub open spec fn width() -> int {
    4096
}

/// The numbers inside an expert.
// verus-lint: allow(no-new-open-spec): the statement, which a reader has to see
pub open spec fn inner() -> int {
    2048
}

/// What one chip gives the kernel, in the kernel's order: the rows `[rows, 4096]`; of each place
/// the row that it names, `[places]`; of each tile its expert, its first place and how many it has,
/// `[tiles]` each; of each place the share; and of all experts of the arrays the codes of gate and
/// up `[experts, 2, 2048, 2048]`, their scales `[experts, 2, 2048, 128]`, the codes of down
/// `[experts, 4096, 1024]` and their scales `[experts, 4096, 64]`, all bytes.
pub ghost struct TiledCall {
    /// The operands.
    pub xs: Seq<HloValue>,
    /// The chip.
    pub chip: int,
}

impl TiledCall {
    /// The rows that it takes.
    // verus-lint: allow(no-new-open-spec): the statement, which a reader has to see
    pub open spec fn rows(self) -> int {
        self.xs[0].ty.shape[0] as int
    }

    /// The places of the list: six for each row.
    // verus-lint: allow(no-new-open-spec): the statement, which a reader has to see
    pub open spec fn places(self) -> int {
        self.xs[1].ty.shape[0] as int
    }

    /// The tiles of the list.
    // verus-lint: allow(no-new-open-spec): the statement, which a reader has to see
    pub open spec fn tiles(self) -> int {
        self.xs[2].ty.shape[0] as int
    }

    /// The experts of the arrays: those of one layer, or of several, one layer behind the other.
    // verus-lint: allow(no-new-open-spec): the statement, which a reader has to see
    pub open spec fn experts(self) -> int {
        self.xs[6].ty.shape[0] as int
    }

    /// An element of an operand, on the chip.
    // verus-lint: allow(no-new-open-spec): the statement, which a reader has to see
    pub open spec fn element(self, operand: int, i: HloIndex) -> HloNum {
        (self.xs[operand].at)(self.chip, i)
    }

    /// Element `n` of an operand of one dimension.
    // verus-lint: allow(no-new-open-spec): the statement, which a reader has to see
    pub open spec fn at1(self, operand: int, n: int) -> HloNum {
        self.element(operand, seq![n])
    }

    /// Element `[i, j]` of an operand of two.
    // verus-lint: allow(no-new-open-spec): the statement, which a reader has to see
    pub open spec fn at2(self, operand: int, i: int, j: int) -> HloNum {
        self.element(operand, seq![i, j])
    }

    /// Word `n` of a table.
    // verus-lint: allow(no-new-open-spec): the statement, which a reader has to see
    pub open spec fn word(self, table: int, n: int) -> int {
        self.at1(table, n)->Int_0
    }

    /// The row that a place names.
    // verus-lint: allow(no-new-open-spec): the statement, which a reader has to see
    pub open spec fn row_at(self, place: int) -> int {
        self.word(1, place)
    }

    /// The expert of a tile.
    // verus-lint: allow(no-new-open-spec): the statement, which a reader has to see
    pub open spec fn expert(self, tile: int) -> int {
        self.word(2, tile)
    }

    /// The first place of a tile.
    // verus-lint: allow(no-new-open-spec): the statement, which a reader has to see
    pub open spec fn begin(self, tile: int) -> int {
        self.word(3, tile)
    }

    /// How many places a tile has.
    // verus-lint: allow(no-new-open-spec): the statement, which a reader has to see
    pub open spec fn size(self, tile: int) -> int {
        self.word(4, tile)
    }

    // ------------------------------------------------------------ What the kernel may rest on
    /// The tables of the tiles are integers, and so is the row of each place that a tile has.
    #[verifier::opaque]
    pub open spec fn tables_known(self) -> bool {
        &&& forall|table: int, g: int|
            2 <= table < 5 && 0 <= g < self.tiles() ==> (#[trigger] self.at1(table, g)) is Int
        &&& forall|g: int, n: int|
            0 <= g < self.tiles() && 0 <= n < self.size(g) ==> (#[trigger] self.at1(
                1,
                self.begin(g) + n,
            )) is Int
    }

    /// **The list is in order**: each tile lies in the list, names an expert of the arrays and has
    /// at most 64 places; the tiles that have some stand before those that have none; and the last
    /// one has none, since the kernel looks up the expert of the tile behind the last full one.
    #[verifier::opaque]
    pub open spec fn tiles_right(self) -> bool {
        &&& self.tables_known() && 0 < self.tiles() && self.size(self.tiles() - 1) == 0
        &&& forall|g: int|
            0 <= g < self.tiles() ==> 0 <= #[trigger] self.size(g) <= 64 && 0 <= self.begin(g)
                && self.begin(g) + self.size(g) <= self.places() && 0 <= self.expert(g)
                < self.experts()
        &&& forall|g: int, h: int|
            0 <= g < h < self.tiles() && 0 < #[trigger] self.size(h) ==> 0 < #[trigger] self.size(g)
        &&& forall|g: int, n: int|
            0 <= g < self.tiles() && 0 <= n < self.size(g) ==> 0 <= #[trigger] self.row_at(
                self.begin(g) + n,
            ) < self.rows()
    }

    /// Place `n` of tile `g` names row `r`.
    // verus-lint: allow(no-new-open-spec): the statement, which a reader has to see
    pub open spec fn names(self, g: int, n: int, r: int) -> bool {
        0 <= g < self.tiles() && 0 <= n < self.size(g) && self.row_at(self.begin(g) + n) == r
    }

    // ------------------------------------------------------------ The weights
    /// The bytes that an array has of expert `q`, as the array lies.
    // verus-lint: allow(no-new-open-spec): the statement, which a reader has to see
    pub open spec fn bytes(self, operand: int, q: int) -> Tensor {
        let of_one = self.xs[operand].ty.shape.skip(1);
        Seq::new(
            volume(of_one) as nat,
            |x: int| real_of(self.element(operand, seq![q] + unflat(of_one, x))),
        )
    }

    /// The weights of expert `q` are bytes that are known, and each scale is one from 114 to 140,
    /// and one that the operator takes with this shift.
    #[verifier::opaque]
    pub open spec fn weights_right(self, q: int, shift: nat) -> bool {
        &&& forall|operand: int, i: HloIndex|
            6 <= operand < 10 && inside(self.xs[operand].ty.shape, i) && i[0] == q ==> (
            #[trigger] self.element(operand, i)) is Int
        &&& forall|operand: int, i: HloIndex|
            (operand == 7 || operand == 9) && inside(self.xs[operand].ty.shape, i) && i[0] == q
                ==> 114 <= (#[trigger] self.element(operand, i))->Int_0 <= 140
        &&& scales_ok(self.bytes(7, q), 0, shift) && scales_ok(self.bytes(9, q), 0, shift)
    }

    // ------------------------------------------------------------ The sum
    /// What the operator `coral/rounded-experts` would take in for the row `u`, if expert `q` were
    /// the only one, and the row had chosen it with this share.
    // verus-lint: allow(no-new-open-spec): the statement, which a reader has to see
    pub open spec fn alone(self, u: Tensor, q: int, share: real) -> Seq<Seq<Tensor>> {
        seq![
            seq![u],
            seq![seq![0real]],
            seq![seq![share]],
            seq![self.bytes(6, q)],
            seq![self.bytes(7, q)],
            seq![self.bytes(8, q)],
            seq![self.bytes(9, q)],
        ]
    }

    /// Number `e` of what place `n` of tile `g` adds to row `r`, of which `u` is the row as it was
    /// before it was rounded: the tile's expert's part, if the place names the row.
    // verus-lint: allow(no-new-open-spec): the statement, which a reader has to see
    pub open spec fn place_adds(
        self,
        words: Seq<nat>,
        u: Tensor,
        (r, e): (int, int),
        (g, n): (int, int),
    ) -> real {
        if self.names(g, n, r) {
            let share = real_of(self.at1(5, self.begin(g) + n));
            expert_part(of_one_expert(words), self.alone(u, self.expert(g), share), 0, e)
        } else {
            0real
        }
    }

    /// And of what all places add.
    // verus-lint: allow(no-new-open-spec): the statement, which a reader has to see
    pub open spec fn row_sum(self, words: Seq<nat>, u: Tensor, r: int, e: int) -> real {
        sum_range(
            |g: int| sum_range(|n: int| self.place_adds(words, u, (r, e), (g, n)), 0, self.size(g)),
            0,
            self.tiles(),
        )
    }

    /// **All that row `r` is computed from is known**: the row, as the rounding of `u`; the share
    /// of each place that names it; and the weights of each of those places' experts.
    #[verifier::opaque]
    pub open spec fn row_whole(self, words: Seq<nat>, u: Tensor, r: int) -> bool {
        &&& u.len() == width()
        &&& forall|x: int|
            0 <= x < width() ==> #[trigger] self.at2(0, r, x) == HloNum::Real(
                mx_row(u, words[6], 8, words[7])[x],
            )
        &&& forall|g: int, n: int| #[trigger]
            self.names(g, n, r) ==> self.at1(5, self.begin(g) + n) is Real && self.weights_right(
                self.expert(g),
                words[13],
            )
    }
}

/// The words of `coral/rounded-experts` for the first expert of the arrays alone.
// verus-lint: allow(no-new-open-spec): the statement, which a reader has to see
pub open spec fn of_one_expert(words: Seq<nat>) -> Seq<nat> {
    words.update(9, 0).update(10, 1)
}

/// **The operator's words are ones that the kernel computes by**: its two lengths, the limit 10,
/// groups of 128 numbers, a scale for 32 codes, and the bytes as a checkpoint has them. The kernel
/// knows nothing of the others: how many experts there are and how many a row takes, by what least
/// scale a row was rounded, and to what format a result goes.
// verus-lint: allow(no-new-open-spec): the statement, which a reader has to see
pub open spec fn words_fit(words: Seq<nat>) -> bool {
    &&& words.len() == 14 && words[2] == width() && words[3] == inner()
    &&& words[4] == 10 && words[5] == 1 && words[6] == 128 && words[8] == 32 && words[12] == 0
}

/// **The kernel is a listed one, and takes these operands.**
#[verifier::opaque]
pub open spec fn is_tiled(call: PinnedCall, x: TiledCall) -> bool {
    let of = |s: Seq<u64>| s.map_values(|n: u64| n as int);
    let shapes = Seq::new(x.xs.len(), |i: int| of(x.xs[i].ty.shape));
    let elements = Seq::new(x.xs.len(), |i: int| x.xs[i].ty.element);
    &&& call.role is ExpertsTiled && is_listed(call.kernel())
    &&& x.xs.len() == call.inputs@.len()
    &&& forall|i: int| 0 <= i < x.xs.len() ==> (#[trigger] x.xs[i]).ty == call.inputs@[i].spec()
    &&& 0 < x.rows() && x.places() == 6 * x.rows()
    &&& shapes == seq![
        seq![x.rows(), width()],
        seq![x.places()],
        seq![x.tiles()],
        seq![x.tiles()],
        seq![x.tiles()],
        seq![x.places()],
        seq![x.experts(), 2, inner(), width() / 2],
        seq![x.experts(), 2, inner(), width() / 32],
        seq![x.experts(), width(), inner() / 2],
        seq![x.experts(), width(), inner() / 32],
    ]
    &&& elements == seq![
        Element::Bf16,
        Element::I32,
        Element::I32,
        Element::I32,
        Element::I32,
        Element::F32,
        Element::U8,
        Element::U8,
        Element::U8,
        Element::U8,
    ]
}

/// What is asked before anything is said of number `e` of row `r`.
// verus-lint: allow(no-new-open-spec): the statement, which a reader has to see
pub open spec fn may_add(x: TiledCall, words: Seq<nat>, u: Tensor, r: int, e: int) -> bool {
    &&& words_fit(words) && x.tiles_right() && x.row_whole(words, u, r)
    &&& 0 <= r < x.rows() && 0 <= e < width()
}

/// The kernel's number is the sum.
// verus-lint: allow(no-new-open-spec): the statement, which a reader has to see
pub open spec fn adds_up(
    kernels: KernelResults,
    k: PinnedKernel,
    x: TiledCall,
    (words, u): (Seq<nat>, Tensor),
    (r, e): (int, int),
) -> bool {
    kernels(k, x.xs, 0)(x.chip, seq![r, e]) == HloNum::Real(x.row_sum(words, u, r, e))
}

/// **Believed of the pinned kernel `call`, for each run over the exact reals**: each number of each
/// row is the sum over the places that name the row, of the place's share times the number that the
/// tile's expert makes of the row.
#[verifier::opaque]
pub open spec fn kernel_adds_the_experts(w: RunStart, call: PinnedCall) -> bool {
    forall|x: TiledCall, words: Seq<nat>, u: Tensor, r: int, e: int|
        #![trigger adds_up(w.kernels, call.kernel(), x, (words, u), (r, e))]
        w.exact && is_tiled(call, x) && 0 <= x.chip < w.chips && may_add(x, words, u, r, e)
            ==> adds_up(w.kernels, call.kernel(), x, (words, u), (r, e))
}

// ---------------------------------------------------------------- The scales by the operator
/// The bytes that the operator takes for scales with DeepSeek-V4's shift, 117.
proof fn lemma_scale_bytes(bytes: Tensor, i: int)
    requires
        scales_ok(bytes, 0, 117) && 0 <= i < bytes.len(),
    ensures
        118 <= bytes[i].floor() <= 129,
{
    reveal(scales_ok);
    assert(is_scale(bytes[i].floor() + 0, 117));
}

/// **Where the contract's node has a value, each scale is one that the kernel holds.** The operator
/// `coral/rounded-experts-and-product`, of the bytes as a checkpoint has them and with the shift
/// 117, has no value if any scale that it is given is below 118 or above 129. So of such a scale
/// nothing is asked, and the kernel's own bounds, 114 and 140, are never met.
pub proof fn lemma_scales_are_held(words: Seq<nat>, ins: Seq<Seq<Tensor>>)
    requires
        words.len() == 15 && words[12] == 0 && words[13] == 117,
        ExpertsAndProduct::exact(words, ins) is Some,
    ensures
        forall|i: int| 0 <= i < ins[4][0].len() ==> 118 <= (#[trigger] ins[4][0][i]).floor() <= 129,
        forall|i: int| 0 <= i < ins[6][0].len() ==> 118 <= (#[trigger] ins[6][0][i]).floor() <= 129,
{
    let (own, first) = (words.subrange(0, 14), ins.subrange(0, 7));
    reveal(experts_and_product);
    assert(experts_fit(own, first));
    assert(own[12] == 0 && own[13] == 117 && first[4] == ins[4] && first[6] == ins[6]);
    assert(scales_ok(ins[4][0], 0, 117) && scales_ok(ins[6][0], 0, 117)) by {
        reveal(experts_fit);
    }
    assert forall|i: int| 0 <= i < ins[4][0].len() implies 118 <= (#[trigger] ins[4][0][i]).floor()
        <= 129 by {
        lemma_scale_bytes(ins[4][0], i);
    }
    assert forall|i: int| 0 <= i < ins[6][0].len() implies 118 <= (#[trigger] ins[6][0][i]).floor()
        <= 129 by {
        lemma_scale_bytes(ins[6][0], i);
    }
}

// ---------------------------------------------------------------- Another number
/// **A kernel that gives another number anywhere where the statement speaks does not keep to it**:
/// one whose tile takes the next expert, exchanges two shares or ends one place early, if the
/// numbers differ by it.
pub proof fn lemma_another_number_is_refused(
    w: RunStart,
    call: PinnedCall,
    x: TiledCall,
    (words, u): (Seq<nat>, Tensor),
    (r, e): (int, int),
)
    requires
        w.exact && is_tiled(call, x) && 0 <= x.chip < w.chips && may_add(x, words, u, r, e),
        (w.kernels)(call.kernel(), x.xs, 0)(x.chip, seq![r, e]) != HloNum::Real(
            x.row_sum(words, u, r, e),
        ),
    ensures
        !kernel_adds_the_experts(w, call),
{
    reveal(kernel_adds_the_experts);
    assert(!adds_up(w.kernels, call.kernel(), x, (words, u), (r, e)));
}

/// A row that no tile names gets zeros.
pub proof fn lemma_a_row_of_no_tile(x: TiledCall, words: Seq<nat>, u: Tensor, r: int, e: int)
    requires
        forall|g: int, n: int| !#[trigger] x.names(g, n, r),
    ensures
        x.row_sum(words, u, r, e) == 0real,
{
    let of = |g: int| sum_range(|n: int| x.place_adds(words, u, (r, e), (g, n)), 0, x.size(g));
    assert forall|g: int| 0 <= g < x.tiles() implies #[trigger] of(g) == 0real by {
        let p = |n: int| x.place_adds(words, u, (r, e), (g, n));
        assert forall|n: int| 0 <= n < x.size(g) implies #[trigger] p(n) == 0real by {
            assert(!x.names(g, n, r));
        }
        lemma_sum_range_zero(p, 0, x.size(g));
    }
    lemma_sum_range_zero(of, 0, x.tiles());
}

} // verus!
