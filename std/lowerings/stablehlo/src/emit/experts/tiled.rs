//! `coral/rounded-experts-and-product` for one chip's part: the experts by a pinned kernel, over
//! FP4 weights as their file has them, plus the shared expert's last product.
//!
//! **What the kernel does and what stands around it.** The operator rounds a row to FP8 inside; the
//! kernel takes it rounded, so the rounding is a step before. The kernel looks at no choice, only
//! at a list of tiles ([`super::tiles`]), made here in plain operations. It gives this chip's part
//! of the sum in f32; the product is added in f32, and the sum rounded once, to the format that the
//! words name. The sum over the chips is an operator of its own.
use super::{
    refuse,
    routed::near_names,
    tiles::{tiles, ExpertTiles, TileSizes},
};
use crate::builder::{copied_call, same_element, same_shape, ModuleBuilder};
use crate::calls::{believed::listed, CallRole, PinnedCall, PinnedCalls};
#[cfg(verus_keep_ghost)]
use crate::checked::note::ModuleValues;
use crate::checked::{note::LoweringNote, rounded_experts::TiledNote};
use crate::emit::{
    NormInput,
    dense::{exact_enough, format, in_format, proved},
    OperatorInput,
};
#[cfg(verus_keep_ghost)]
use crate::ir::{float_format, Ty};
use crate::ir::{BinaryOperation, Element, Type, Val};
#[cfg(verus_keep_ghost)]
use crate::meaning::{means, HloMeaning};
use crate::proofs::operators::ProvedOperator;
#[cfg(verus_keep_ghost)]
use crate::proofs::{
    elements::same_numbers,
    experts::{
        score_shares::are_near, tile_calls::*, tile_choices::*, tiled_made::*, tiled_row::*,
    },
    fronts::lines::long_of,
    rounding::row::lowers_within,
    rows::*,
};
use crate::why::EmitError;
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::attr_words;
#[cfg(verus_keep_ghost)]
use coral_op_dense::linear::Matmul;
#[cfg(verus_keep_ghost)]
use coral_op_quant::mx::QuantMx;
use vstd::prelude::*;
use vstd::slice::slice_to_vec;

#[cfg(test)]
pub(crate) mod tests;

const AT: &str = "rounded-experts-and-product";
/// How many choices of one expert the kernel takes at once.
const TILE: u64 = 64;
/// The scale bytes that the kernel holds exactly. It looks at none, so the words have to say that
/// there are no others.
const HELD: (u64, u64) = (114, 140);
/// How many scale bytes the operator takes, directly above its word `shift`: `SCALES` in
/// `coral/std/ops/quant`.
const SCALES: u64 = 12;
/// The word `form` of codes and scales in the order of the published file. Form 1 is that of the
/// tiles that an H100's kernel reads.
const PUBLISHED: u64 = 0;

verus! {

/// What the operator is given; the row as it is and rounded.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct TiledOperands {
    /// `[rows, width]`: the rows.
    pub row: Val,
    /// `[rows, width]` in bf16: each row rounded to FP8 by the operator's own rule.
    pub rounded: Val,
    /// `[rows, chosen]` in i32: the experts of each row. One of another chip, and one below 0, adds
    /// nothing.
    pub ids: Val,
    /// `[rows, chosen]`: their shares.
    pub shares: Val,
    /// `[N, 2, inner, width / 2]`: the codes of the gate of each expert, then of its up, two a
    /// byte. `N` experts are those of one layer, or of several layers behind one another.
    pub gate_up: Val,
    /// `[N, 2, inner, width / block]`: their scales.
    pub gate_up_scales: Val,
    /// `[N, width, inner / 2]`: the codes of each down.
    pub down: Val,
    /// `[N, width, inner / block]`: their scales.
    pub down_scales: Val,
    /// `[rows, of]`: what goes into the shared expert's last product, in the element of its weight.
    pub inside: Val,
    /// `[width, of]`: its weight.
    pub weight: Val,
    /// The place of this layer's first expert in the four arrays.
    pub moved: u64,
}

} // verus!
/// The operator with these words, by the kernel for its sizes, `[rows, width]`. **The words are the
/// first chip's**: the text is one for all chips, and chip `k` takes the experts from word `from`
/// plus `k` times word `count` on.
///
/// # Errors
/// Words or arrays that do not fit, scales or an order of bytes that the kernel does not take; or
/// no kernel has these sizes. There is no form in plain operations.
pub fn experts_and_product(
    b: &mut ModuleBuilder,
    words: &[u64],
    rows: u64,
    x: TiledOperands,
    calls: &PinnedCalls,
) -> Result<Val, EmitError> {
    let &[experts, chosen, width, inner, over, under, group, _, block, first, count, stored, form, shift, of] =
        words
    else {
        return refuse(AT, "not fifteen words");
    };
    if form != PUBLISHED {
        return refuse(AT, "the codes are not in the order of the file (word form)");
    }
    if shift.checked_add(1).is_none_or(|low| low < HELD.0)
        || shift.checked_add(SCALES).is_none_or(|high| high > HELD.1)
    {
        return refuse(AT, "scales that the kernel does not hold (word shift)");
    }
    // The words are the first chip's: the others' experts lie behind its own.
    let of_all = count
        .checked_mul(b.chips())
        .and_then(|n| n.checked_add(first));
    if block == 0 || of_all.is_none_or(|end| end > experts) {
        return refuse(AT, "no block, or more experts than there are");
    }
    let s = TileSizes {
        rows,
        chosen,
        first,
        count,
        tile: TILE,
        moved: x.moved,
    };
    let (Some(choices), Some(listed)) = (rows.checked_mul(chosen), s.tiles()) else {
        return refuse(AT, "more choices than a 64-bit number counts");
    };
    if !has_them(b, &x) {
        return refuse(AT, "the module has no such value");
    }
    let held = b.shape(x.gate_up).first().copied().unwrap_or(0);
    if x.moved.checked_add(count).is_none_or(|end| end > held) {
        return refuse(AT, "the arrays end before this layer's experts");
    }
    let ty = |element, shape: &[u64]| Type {
        element,
        shape: shape.to_vec(),
    };
    let tile = ty(Element::I32, &[listed]);
    let takes = [
        ty(Element::Bf16, &[rows, width]),
        ty(Element::I32, &[choices]),
        tile.clone(),
        tile.clone(),
        tile,
        ty(Element::F32, &[choices]),
        ty(Element::U8, &[held, 2, inner, width / 2]),
        ty(Element::U8, &[held, 2, inner, width / block]),
        ty(Element::U8, &[held, width, inner / 2]),
        ty(Element::U8, &[held, width, inner / block]),
    ];
    let constants = [
        ("limit", over, under),
        ("group", group, 1),
        ("scale_low", HELD.0, 1),
        ("scale_high", HELD.1, 1),
        ("tile", TILE, 1),
        // How it cuts its own work, and the least scale between the products, 10^-30: the operator
        // has no word for it, its formula says it (`exact_scale`).
        ("parts", 4, 1),
        ("pieces", 2, 1),
        ("tenths_in_least_between", 30, 1),
    ];
    let gives = [ty(Element::F32, &[rows, width])];
    let Some(call) = calls.fitting(CallRole::ExpertsTiled, &constants, &takes, &gives)? else {
        return Err(EmitError::NoKernel {
            role: CallRole::ExpertsTiled,
            inputs: takes.to_vec(),
        });
    };
    let stored = format(AT, stored)?;
    by_kernel(b, call, words, s, x, (experts, width, of), stored)
}

verus! {

/// The module has all of them. It is asked before a value is added: a number that no value had
/// would name that one.
fn has_them(b: &ModuleBuilder, x: &TiledOperands) -> (r: bool)
    ensures
        r ==> b.has(x.row) && b.has(x.rounded) && b.has(x.ids) && b.has(x.shares) && b.has(
            x.gate_up,
        ) && b.has(x.gate_up_scales) && b.has(x.down) && b.has(x.down_scales) && b.has(x.inside)
            && b.has(x.weight),
{
    b.knows(x.row) && b.knows(x.rounded) && b.knows(x.ids) && b.knows(x.shares) && b.knows(
        x.gate_up,
    ) && b.knows(x.gate_up_scales) && b.knows(x.down) && b.knows(x.down_scales) && b.knows(x.inside)
        && b.knows(x.weight)
}

/// The type is this one.
fn is_type(t: &Type, element: Element, shape: &[u64]) -> (r: bool)
    ensures
        r == (t.spec() == Ty { element, shape: shape@ }),
{
    same_element(t.element, element) && same_shape(&t.shape, shape)
}

/// Whether the words and the sizes are ones that the kernel computes by (`Handed::fits`).
fn computes_by(w: &[u64], s: &TileSizes) -> (r: bool)
    ensures
        r ==> words_and_sizes_fit(attr_words(w@), *s),
{
    w.len() == 15 && w[1] == 6 && w[2] == 4096 && w[3] == 2048 && w[4] == 10 && w[5] == 1 && w[6]
        == 128 && w[8] == 32 && w[12] == 0 && 113 <= w[13] && w[13] <= 128 && w[9] == s.first
        && w[10] == s.count && s.chosen == 6 && s.tile == 64 && 0 < s.rows && 0 < s.count && s.moved
        <= i32::MAX as u64 && s.count <= i32::MAX as u64 - s.moved
}

/// Whether the call is one of which the sum is believed, for a list of these sizes and arrays that
/// have this layer's experts.
fn takes_tiled(call: &PinnedCall, s: &TileSizes) -> (r: bool)
    ensures
        r ==> takes_these(*call, *s),
{
    if !listed(call) || !matches!(call.role, CallRole::ExpertsTiled) || call.inputs.len() != 10
        || call.outputs.len() != 1 {
        return false;
    }
    let (Some(places), Some(tiles)) = (s.rows.checked_mul(s.chosen), s.tiles()) else {
        return false;
    };
    let t = &call.inputs;
    if t[6].shape.len() != 4 {
        return false;
    }
    let held = t[6].shape[0];
    let rows: [u64; 2] = [s.rows, 4096];
    let (of_places, of_tiles): ([u64; 1], [u64; 1]) = ([places], [tiles]);
    let gate_up: [u64; 4] = [held, 2, 2048, 2048];
    let gate_up_scales: [u64; 4] = [held, 2, 2048, 128];
    let (down, down_scales): ([u64; 3], [u64; 3]) = ([held, 4096, 1024], [held, 4096, 64]);
    proof {
        assert(rows@ =~= seq![s.rows, 4096u64]);
        assert(of_places@ =~= seq![places] && of_tiles@ =~= seq![tiles]);
        assert(gate_up@ =~= seq![held, 2u64, 2048u64, 2048u64]);
        assert(gate_up_scales@ =~= seq![held, 2u64, 2048u64, 128u64]);
        assert(down@ =~= seq![held, 4096u64, 1024u64]);
        assert(down_scales@ =~= seq![held, 4096u64, 64u64]);
    }
    s.moved <= held && s.count <= held - s.moved && is_type(&t[0], Element::Bf16, &rows) && is_type(
        &t[1],
        Element::I32,
        &of_places,
    ) && is_type(&t[2], Element::I32, &of_tiles) && is_type(&t[3], Element::I32, &of_tiles)
        && is_type(&t[4], Element::I32, &of_tiles) && is_type(&t[5], Element::F32, &of_places)
        && is_type(&t[6], Element::U8, &gate_up) && is_type(&t[7], Element::U8, &gate_up_scales)
        && is_type(&t[8], Element::U8, &down) && is_type(&t[9], Element::U8, &down_scales)
        && is_type(&call.outputs[0], Element::F32, &rows)
}

/// Whether a note says that `v` is operator `of` with these words of these inputs.
#[allow(non_shorthand_field_patterns, reason = "Verus writes the fields of a pattern out")]
fn is_noted(
    b: &ModuleBuilder,
    v: Val,
    of: ProvedOperator,
    words: &[u64],
    rows: u64,
    inputs: &[OperatorInput],
) -> (r: bool)
    ensures
        r && b.wf() ==> {
            &&& b.has(v) && forall|a: int|
                0 <= a < inputs@.len() ==> b.has((#[trigger] inputs@[a]).val())
            &&& of.lowers(
                attr_words(words@),
                rows as int,
                inputs@.map_values(|x: OperatorInput| b.values().operand(x)),
                b.m(v),
            )
        },
{
    proof {
        reveal(ProvedOperator::stands);
    }
    let Some(n) = b.note_of(v, 0) else {
        return false;
    };
    let Some(LoweringNote::Made { of: own, words: by, rows: many, operands, value, .. }) =
        b.note_at(n) else {
        return false;
    };
    let same = value.0 == v.0 && *many == rows && is_operator_of(*own, of) && same_shape(by, words)
        && same_inputs(operands, inputs);
    proof {
        if same && b.wf() {
            b.lemma_noted(n as int);
            reveal(LoweringNote::holds);
            assert(operands@ == inputs@);
        }
    }
    same
}

/// Whether the two operators are the rounding, or both the product.
fn is_operator_of(own: ProvedOperator, of: ProvedOperator) -> (r: bool)
    ensures
        r ==> own == of,
{
    proof {
        reveal(ProvedOperator::stands);
    }
    matches!(
        (own, of),
        (ProvedOperator::QuantMx, ProvedOperator::QuantMx)
        | (ProvedOperator::Matmul, ProvedOperator::Matmul)
    )
}

/// Whether the inputs are the same.
fn same_inputs(a: &[OperatorInput], b: &[OperatorInput]) -> (r: bool)
    ensures
        r ==> a@ == b@,
{
    if a.len() != b.len() {
        return false;
    }
    let mut j: usize = 0;
    while j < a.len()
        invariant
            j <= a@.len() == b@.len(),
            forall|k: int| 0 <= k < j ==> a@[k] == b@[k],
        decreases a@.len() - j,
    {
        let same = match (a[j], b[j]) {
            (OperatorInput::Rows(x), OperatorInput::Rows(y)) => x.0 == y.0,
            (OperatorInput::Flat(x), OperatorInput::Flat(y)) => x.0 == y.0,
            _ => false,
        };
        if !same {
            return false;
        }
        j += 1;
    }
    assert(a@ =~= b@);
    true
}

/// What goes in and out of the kernel.
struct Kerneled {
    /// Each row's experts in i32.
    near: Val,
    /// Their shares in f32.
    weighed: Val,
    /// The list of tiles.
    list: ExpertTiles,
    /// What the kernel gives.
    made: Val,
}

impl Kerneled {
    /// The ten operands of the call.
    spec fn operands(self, x: TiledOperands) -> Seq<Val> {
        seq![
            x.rounded,
            self.list.order,
            self.list.expert,
            self.list.begin,
            self.list.size,
            self.list.share,
            x.gate_up,
            x.gate_up_scales,
            x.down,
            x.down_scales,
        ]
    }

    /// They are what the lowering promises of them, in a module with these values: `s` the sizes.
    #[verifier::opaque]
    spec fn is_made(
        self,
        x: TiledOperands,
        (call, s): (PinnedCall, TileSizes),
        b: ModuleValues,
    ) -> bool {
        let (xs, list) = (self.operands(x), self.list_in(b));
        let each = seq![s.rows, s.chosen];
        &&& b.has(self.near) && b.has(self.weighed) && b.has(self.made)
        &&& call.inputs@.len() == 10 && call.outputs@.len() == 1
        &&& forall|i: int|
            0 <= i < 10 ==> b.has(#[trigger] xs[i]) && b.ty(xs[i]) == call.inputs@[i].spec()
        &&& b.ty(self.made) == call.outputs@[0].spec()
        &&& (b.m)(self.made) == means::called(
            call.kernel(),
            meanings(xs, b),
            0,
            call.outputs@[0].spec(),
        )
        &&& are_near((b.m)(self.near), (b.m)(x.ids)) && same_numbers(
            (b.m)(self.weighed),
            (b.m)(x.shares),
        )
        &&& b.ty(x.ids).element is I32 || b.ty(x.ids).element is I64
        &&& b.ty(x.ids).shape == each && b.ty(x.shares).shape == each ==> {
            &&& makes_a_list(list, (b.m)(self.near), s, b.chips)
            &&& lists_the_choices(
                list,
                (b.m)(self.list.share),
                ((b.m)(self.near), (b.m)(self.weighed)),
                s,
                b.chips,
            )
        }
    }

    /// The list, in such a module.
    spec fn list_in(self, b: ModuleValues) -> (HloMeaning, HloMeaning, HloMeaning, HloMeaning) {
        (
            (b.m)(self.list.order),
            (b.m)(self.list.expert),
            (b.m)(self.list.begin),
            (b.m)(self.list.size),
        )
    }
}

/// What these values are in a module.
spec fn meanings(xs: Seq<Val>, b: ModuleValues) -> Seq<HloMeaning> {
    Seq::new(xs.len(), |i: int| (b.m)(xs[i]))
}

/// More values change nothing of it.
proof fn lemma_still_made(
    k: Kerneled,
    x: TiledOperands,
    of: (PinnedCall, TileSizes),
    (b, was): (ModuleBuilder, ModuleBuilder),
)
    requires
        k.is_made(x, of, was.values()) && b.keeps(was) && b.on() == was.on(),
        was.has(x.ids) && was.has(x.shares),
    ensures
        k.is_made(x, of, b.values()),
{
    reveal(ModuleBuilder::keeps);
    reveal(Kerneled::is_made);
    let (xs, old, new) = (k.operands(x), was.values(), b.values());
    assert forall|i: int| 0 <= i < 10 implies b.has(#[trigger] xs[i]) && b.m(xs[i]) == was.m(xs[i])
        && b.type_of(xs[i]) == was.type_of(xs[i]) by {
        assert(was.has(xs[i]));
    }
    assert(meanings(xs, new) =~= meanings(xs, old)) by {
        assert forall|i: int| 0 <= i < 10 implies (new.m)(#[trigger] xs[i]) == (old.m)(xs[i]) by {
            assert(b.m(xs[i]) == was.m(xs[i]));
        }
    }
    assert(old.has(k.near) && old.has(k.weighed) && old.has(k.made));
    assert(was.has(k.near) && was.has(k.weighed) && was.has(k.made));
    assert(xs[1] == k.list.order && xs[2] == k.list.expert && xs[3] == k.list.begin && xs[4]
        == k.list.size && xs[5] == k.list.share);
}

/// The choice and its shares as the list wants them, the list, and the call; `experts`: those of
/// all chips.
///
/// # Errors
/// Operands of other types than the call's.
fn by_the_call(
    b: &mut ModuleBuilder,
    call: &PinnedCall,
    s: TileSizes,
    x: TiledOperands,
    experts: u64,
) -> (r: Result<Kerneled, EmitError>)
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        old(b).wf() && old(b).has(x.ids) && old(b).has(x.shares) ==> (r matches Ok(k) ==> {
            &&& call.outputs@.len() == 1 && final(b).has(k.made)
            &&& final(b).type_of(k.made) == call.outputs@[0].spec()
            &&& k.is_made(x, (*call, s), final(b).values())
        }),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    let ghost was = *b;
    // Those of a choice are i32; the checkpoint's own table of a word's experts has 64 bits.
    let near = near_names(b, "rounded-experts-and-product", x.ids, experts)?;
    let weighed = exact_enough(b, x.shares)?;
    let list = tiles(b, near, weighed, s)?;
    let ghost before = *b;
    let handed = [
        x.rounded,
        list.order,
        list.expert,
        list.begin,
        list.size,
        list.share,
        x.gate_up,
        x.gate_up_scales,
        x.down,
        x.down_scales,
    ];
    let made = b.pinned_call(call, &handed)?;
    if made.len() != 1 {
        return refuse("rounded-experts-and-product", "a kernel that gives more than the sum");
    }
    let k = Kerneled { near, weighed, list, made: made[0] };
    proof {
        if was.wf() && was.has(x.ids) && was.has(x.shares) {
            let xs = k.operands(x);
            assert(handed@ =~= xs);
            assert forall|i: int| 0 <= i < 10 implies b.has(#[trigger] xs[i]) && b.type_of(xs[i])
                == call.inputs@[i].spec() && b.m(xs[i]) == before.m(xs[i]) by {
                assert(before.has(handed@[i]));
                assert(before.type_of(handed@[i]) == call.inputs@[i].spec());
            }
            assert(xs[1] == list.order && xs[2] == list.expert && xs[3] == list.begin && xs[4]
                == list.size && xs[5] == list.share);
            assert(meanings(xs, b.values()) =~= handed@.map_values(|v: Val| before.m(v)));
            reveal(Kerneled::is_made);
        }
    }
    Ok(k)
}

/// The note has these values, and no others.
spec fn is_note_of(n: TiledNote, k: Kerneled, x: TiledOperands) -> bool {
    &&& n.x == x.row && n.rounded == x.rounded && n.ids == x.ids && n.shares == x.shares
    &&& n.near == k.near && n.weighed == k.weighed && n.share == k.list.share
    &&& n.order == k.list.order && n.expert == k.list.expert && n.begin == k.list.begin
    &&& n.size == k.list.size && n.gate_up == x.gate_up && n.gate_up_scales == x.gate_up_scales
    &&& n.down == x.down && n.down_scales == x.down_scales && n.inside == x.inside
    &&& n.weight == x.weight
}

/// What is asked of the operands, the words and the product before a listed kernel's note is made:
/// the sizes are the kernel's, and the row's rounding and the product are what their own notes say.
/// `words`: the contract's.
#[verifier::opaque]
spec fn is_ready(
    b: ModuleBuilder,
    (call, s): (PinnedCall, TileSizes),
    words: Seq<nat>,
    x: TiledOperands,
    product: Val,
) -> bool {
    &&& words_and_sizes_fit(words, s) && takes_these(call, s)
    &&& b.has(x.row) && b.has(x.ids) && b.has(x.shares) && b.has(x.inside) && b.has(x.weight)
    &&& b.type_of(x.ids).shape == seq![s.rows, 6u64] && b.type_of(x.shares).shape == seq![
        s.rows,
        6u64,
    ]
    &&& lowers_within::<QuantMx>(
        seq![4096nat, 128nat, 8nat, words[7]],
        s.rows as int,
        seq![OperandMeaning::Rows(b.m(x.row))],
        b.m(x.rounded),
    )
    &&& b.has(product) && lowers::<Matmul>(
        seq![1nat, 4096nat, words[14], 1nat],
        s.rows as int,
        seq![OperandMeaning::Rows(b.m(x.inside)), OperandMeaning::Flat(b.m(x.weight))],
        b.m(product),
    )
}

/// Whether it is so.
fn can_be_shown(
    b: &ModuleBuilder,
    call: &PinnedCall,
    words: &[u64],
    s: &TileSizes,
    x: &TiledOperands,
    product: Val,
) -> (r: bool)
    requires
        words@.len() == 15,
    ensures
        r && b.wf() ==> is_ready(*b, (*call, *s), attr_words(words@), *x, product),
{
    if !computes_by(words, s) || !takes_tiled(call, s) || !has_them(b, x) {
        return false;
    }
    let to_fp8: [u64; 4] = [4096, 128, 8, words[7]];
    let row = [OperatorInput::Rows(x.row)];
    let by: [u64; 4] = [1, 4096, words[14], 1];
    let inputs = [OperatorInput::Rows(x.inside), OperatorInput::Flat(x.weight)];
    let each: [u64; 2] = [s.rows, 6];
    let r = is_noted(b, product, ProvedOperator::Matmul, &by, s.rows, &inputs) && is_noted(
        b,
        x.rounded,
        ProvedOperator::QuantMx,
        &to_fp8,
        s.rows,
        &row,
    ) && same_shape(b.shape(x.ids), &each) && same_shape(b.shape(x.shares), &each);
    proof {
        if r && b.wf() {
            let (w, now) = (attr_words(words@), b.values());
            assert(each@ =~= seq![s.rows, 6u64]);
            assert(attr_words(to_fp8@) =~= seq![4096nat, 128nat, 8nat, w[7]]);
            assert(attr_words(by@) =~= seq![1nat, 4096nat, w[14], 1nat]);
            assert(row@.map_values(|x: OperatorInput| now.operand(x)) =~= seq![
                OperandMeaning::Rows(b.m(x.row)),
            ]);
            assert(inputs@[0] == OperatorInput::Rows(x.inside) && inputs@[1] == OperatorInput::Flat(
                x.weight,
            ));
            assert(inputs@.map_values(|x: OperatorInput| now.operand(x)) =~= seq![
                OperandMeaning::Rows(b.m(x.inside)),
                OperandMeaning::Flat(b.m(x.weight)),
            ]);
            reveal(is_ready);
        }
    }
    r
}

/// **So the note of a listed kernel's call is true**: the list and the call as they are made, the
/// row's rounding and the product by their own notes, and the two added.
proof fn lemma_is_shown(
    n: TiledNote,
    (k, x): (Kerneled, TiledOperands),
    call: PinnedCall,
    b: ModuleBuilder,
)
    requires
        b.wf() && is_note_of(n, k, x) && k.is_made(x, (call, n.sizes), b.values()),
        n.call == call && is_ready(b, (call, n.sizes), attr_words(n.words@), x, n.product),
        b.type_of(n.product) == call.outputs@[0].spec(),
        b.has(n.value) && float_format(b.type_of(n.value).element),
        b.type_of(n.value).shape == call.outputs@[0].spec().shape,
        same_numbers(
            b.m(n.value),
            means::binary(
                BinaryOperation::Add,
                b.m(k.made),
                b.m(n.product),
                call.outputs@[0].spec(),
            ),
        ),
    ensures
        n.is_shown(b.values()),
{
    let (now, h, xs) = (b.values(), n.handed(b.values()), k.operands(x));
    reveal(is_ready);
    reveal(Kerneled::is_made);
    assert(meanings(xs, now) =~= h.operands());
    assert forall|i: int| 0 <= i < 10 implies typed_as(
        #[trigger] h.operands()[i],
        call.inputs@[i].spec(),
    ) by {
        assert(h.operands()[i] == b.m(xs[i]) && b.type_of(xs[i]) == call.inputs@[i].spec());
        b.lemma_typed_as(xs[i]);
    }
    assert(seq![n.sizes.rows, n.sizes.chosen] =~= seq![n.sizes.rows, 6u64]);
    lemma_hands_over(h, b.on() as int);
    assert(xs[0] == x.rounded && xs[1] == k.list.order && xs[2] == k.list.expert && xs[3]
        == k.list.begin && xs[4] == k.list.size && xs[5] == k.list.share && xs[6] == x.gate_up
        && xs[7] == x.gate_up_scales && xs[8] == x.down && xs[9] == x.down_scales);
    assert(b.m(k.made) == h.made());
}

/// The shared expert's product, added to what the kernel gives, `made`, in the format `stored`; and
/// the product by itself. `by`: its words.
///
/// # Errors
/// Operands of other types than the product's.
fn and_the_product(
    b: &mut ModuleBuilder,
    made: Val,
    by: &[u64],
    rows: u64,
    inputs: &[OperatorInput],
    stored: Element,
) -> (r: Result<(Val, Val), EmitError>)
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        old(b).wf() && old(b).has(made) ==> (r matches Ok((product, value)) ==> {
            let to = old(b).type_of(made);
            &&& final(b).has(product) && final(b).type_of(product) == to
            &&& final(b).has(value) && float_format(final(b).type_of(value).element)
            &&& final(b).type_of(value).shape == to.shape
            &&& same_numbers(
                final(b).m(value),
                means::binary(BinaryOperation::Add, old(b).m(made), final(b).m(product), to),
            )
        }),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    let product = proved(b, NormInput::AsStored, ProvedOperator::Matmul, by, rows, inputs)?;
    let sum = b.binary(BinaryOperation::Add, made, product)?;
    let value = in_format(b, sum, stored)?;
    Ok((product, value))
}

/// The list, the call, and the product added to what it gives; `words`: the operator's; `sizes`:
/// the experts of all chips, and the two lengths of the product's weight. **A note says what the
/// value is where the kernel is one of which the sum is believed** (`TiledNote`), and of another
/// that it was called, so that the check refuses its node by that name.
///
/// # Errors
/// Operands of other types than the call's or the product's.
fn by_kernel(
    b: &mut ModuleBuilder,
    call: &PinnedCall,
    words: &[u64],
    s: TileSizes,
    x: TiledOperands,
    sizes: (u64, u64, u64),
    stored: Element,
) -> (r: Result<Val, EmitError>)
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    b.has_right_books();
    if !has_them(b, &x) {
        return refuse("rounded-experts-and-product", "the module has no such value");
    }
    let ghost was = *b;
    if words.len() != 15 {
        return refuse("rounded-experts-and-product", "not fifteen words");
    }
    let (experts, width, of) = sizes;
    let own = copied_call(call);
    let k = by_the_call(b, &own, s, x, experts)?;
    let ghost called = *b;
    // One place a row, and the product in f32: it is rounded once, as a part of the sum.

    let by: [u64; 4] = [1, width, of, 1];
    let inputs = [OperatorInput::Rows(x.inside), OperatorInput::Flat(x.weight)];
    let (product, value) = and_the_product(b, k.made, &by, s.rows, &inputs, stored)?;
    let believed = listed(&own);
    if believed && !can_be_shown(b, &own, words, &s, &x, product) {
        return Ok(value);
    }
    let note = TiledNote {
        words: slice_to_vec(words),
        call: own,
        sizes: s,
        x: x.row,
        rounded: x.rounded,
        ids: x.ids,
        near: k.near,
        shares: x.shares,
        weighed: k.weighed,
        order: k.list.order,
        expert: k.list.expert,
        begin: k.list.begin,
        size: k.list.size,
        share: k.list.share,
        gate_up: x.gate_up,
        gate_up_scales: x.gate_up_scales,
        down: x.down,
        down_scales: x.down_scales,
        inside: x.inside,
        weight: x.weight,
        product,
        value,
    };
    proof {
        reveal(LoweringNote::holds);
        if believed {
            assert(note.words@ == words@);
            lemma_still_made(k, x, (own, s), (*b, called));
            lemma_is_shown(note, (k, x), own, *b);
        }
    }
    b.note(LoweringNote::Tiled(note));
    Ok(value)
}

} // verus!
