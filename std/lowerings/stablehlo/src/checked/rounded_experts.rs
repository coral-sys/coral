//! **A chip's experts of DeepSeek-V4 by the pinned kernel, with the shared expert's last product**
//! ([`LoweringNote::Tiled`]): its note ([`TiledNote`]), and the check that the contract's node is
//! `coral/rounded-experts-and-product` with the chip's words, of the note's operands
//! (`check_tiled`).
//!
//! The note has the values of both sides: what the contract names, and what the program made of it
//! for the kernel. What the lowering showed of them is `Handed::hands_over`, and by the rule for
//! the sum (`crate::proofs::experts::tiled_row`) the value is the operator's, in a run in which the
//! kernel does what is believed of it. What the check adds:
//! - the words are the contract's: chip `c`'s experts begin behind those of the chips before it;
//! - the four arrays are ports of bytes, and the node has its layer's run of each;
//! - **every row's experts are integers**, of a row that no item has too ([`super::known_ids`]):
//!   the list of tiles is made of all rows;
//! - of a row with a number that no float holds the statement asks nothing (`rounding_asked`).
use super::asked::{No, UNLISTED};
#[cfg(verus_keep_ghost)]
use super::blocks::{has_types, lemma_has_types};
use super::held::{NodesAsked, PortAsked};
#[cfg(verus_keep_ghost)]
use super::held::{lemma_prefix, lemma_operand_kept, lemma_unit, operand_right, read_so, HeldAgainst};
#[cfg(verus_keep_ghost)]
use super::held::{gives_on, head_right, node_right}; // the contract's own word of that name is another
use super::known_ids::check_ids;
#[cfg(verus_keep_ghost)]
use super::known_ids::{ids_right, knows_ids};
use super::nodes::{check_head, check_operand};
#[cfg(verus_keep_ghost)]
use super::nodes::lemma_all_found;
use super::note::LoweringNote;
#[cfg(verus_keep_ghost)]
use super::note::ModuleValues;
#[cfg(verus_keep_ghost)]
use super::noted::*;
use super::routed::node::check_some;
#[cfg(verus_keep_ghost)]
use super::unit::{kernels_keep, SeenAs, ValueSeen};
#[cfg(verus_keep_ghost)]
use crate::calls::believed::is_listed;
use crate::calls::{believed::listed, PinnedCall};
use crate::emit::experts::tiles::TileSizes;
use crate::emit::OperatorInput;
use crate::ir::Val;
#[cfg(verus_keep_ghost)]
use crate::ir::{float_format, Element, Ty};
#[cfg(verus_keep_ghost)]
use crate::meaning::{
    border::{world, ByteReading},
    ops::is_own,
    requests::*,
    unit::*,
    wire::*,
    RunStart,
};
use crate::proofs::operators::ProvedOperator;
#[cfg(verus_keep_ghost)]
use crate::proofs::{
    attended::decoded_by,
    compose::*,
    elements::same_numbers,
    exact_rows::some_of,
    experts::{tile_calls::ids_are_whole, tiled_call::kernel_adds_the_experts, tiled_row::*},
    operators::*,
    rounded_node::*,
    rows::*,
};
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::{attr_words, OpSpec};
#[cfg(verus_keep_ghost)]
use coral_op_quant::experts_and_product::{experts_and_product, ExpertsAndProduct};
#[cfg(verus_keep_ghost)]
use coral_spec::{execution::kernel_contract::*, model::eval::Tensor};
use vstd::prelude::*;
use vstd::slice::slice_to_vec;

verus! {

// ---------------------------------------------------------------- The note
/// `value` is what the pinned kernel `call` adds up of a chip's experts for each row, and the
/// shared expert's product added: every value that the program made on the way there.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct TiledNote {
    /// The operator's fifteen words, by the first chip.
    pub words: Vec<u64>,
    /// The kernel.
    pub call: PinnedCall,
    /// The sizes of the list.
    pub sizes: TileSizes,
    /// The rows.
    pub x: Val,
    /// The same rounded, as the kernel takes them.
    pub rounded: Val,
    /// Each row's experts.
    pub ids: Val,
    /// The same in i32.
    pub near: Val,
    /// Their shares.
    pub shares: Val,
    /// The same in f32.
    pub weighed: Val,
    /// The list: the row of each place.
    pub order: Val,
    /// Each tile's expert.
    pub expert: Val,
    /// Its first place.
    pub begin: Val,
    /// Its size.
    pub size: Val,
    /// The share of each place.
    pub share: Val,
    /// The codes of gate and up, of all experts that the array has.
    pub gate_up: Val,
    /// Their scales.
    pub gate_up_scales: Val,
    /// The codes of down.
    pub down: Val,
    /// Its scales.
    pub down_scales: Val,
    /// What goes into the shared expert's last product.
    pub inside: Val,
    /// Its weight.
    pub weight: Val,
    /// That product.
    pub product: Val,
    /// The value.
    pub value: Val,
}

impl TiledNote {
    /// Both sides of the call.
    pub(crate) open spec fn handed(self, b: ModuleValues) -> Handed {
        Handed {
            call: self.call,
            words: attr_words(self.words@),
            sizes: self.sizes,
            rows: ((b.m)(self.x), (b.m)(self.rounded)),
            ids: ((b.m)(self.ids), (b.m)(self.near)),
            shares: ((b.m)(self.shares), (b.m)(self.weighed)),
            list: ((b.m)(self.order), (b.m)(self.expert), (b.m)(self.begin), (b.m)(self.size)),
            share: (b.m)(self.share),
            arrays: (
                (b.m)(self.gate_up),
                (b.m)(self.gate_up_scales),
                (b.m)(self.down),
                (b.m)(self.down_scales),
            ),
            inside: ((b.m)(self.inside), (b.m)(self.weight)),
            product: (b.m)(self.product),
        }
    }

    /// The module has each of them.
    pub(crate) open spec fn all_there(self, b: ModuleValues) -> bool {
        &&& b.has(self.x) && b.has(self.rounded) && b.has(self.ids) && b.has(self.near)
        &&& b.has(self.shares) && b.has(self.weighed) && b.has(self.order) && b.has(self.expert)
        &&& b.has(self.begin) && b.has(self.size) && b.has(self.share) && b.has(self.gate_up)
        &&& b.has(self.gate_up_scales) && b.has(self.down) && b.has(self.down_scales)
        &&& b.has(self.inside) && b.has(self.weight) && b.has(self.product) && b.has(self.value)
    }

    /// What the lowering showed, where the kernel is a listed one.
    pub(crate) open spec fn is_shown(self, b: ModuleValues) -> bool {
        let h = self.handed(b);
        &&& self.all_there(b) && h.hands_over(b.chips)
        &&& b.ty(self.product) == h.sums() && !float_format(b.ty(self.ids).element)
        &&& same_numbers((b.m)(self.value), h.total()) && float_format(b.ty(self.value).element)
        &&& b.ty(self.value).shape == h.sums().shape
    }

    /// The note is true of a module with these values. **Of a kernel that is not listed it says
    /// nothing but that one was called here**: the check refuses its node by that name.
    pub(crate) open spec fn holds(self, b: ModuleValues) -> bool {
        b.has(self.value) && (is_listed(self.call.kernel()) ==> self.is_shown(b))
    }

    /// What it takes for granted of the kernel, in the runs that read bytes as `rd` does.
    pub(crate) open spec fn asks(self, rd: ByteReading) -> bool {
        forall|w: RunStart|
            w.kernels == rd.kernels && w.decode == decoded_by(rd)
                ==> #[trigger] kernel_adds_the_experts(w, self.call)
    }
}

// ---------------------------------------------------------------- The operator
/// It has a value of a first operand that is one tensor alone.
proof fn lemma_takes_one_row(words: Seq<nat>)
    ensures
        takes_one_row::<ExpertsAndProduct>(words),
{
    reveal(takes_one_row);
    reveal(experts_and_product);
    reveal(coral_op_quant::experts::experts_fit);
    assert forall|ins: Seq<Seq<Tensor>>| #[trigger]
        ExpertsAndProduct::exact(words, ins) is Some implies ins.len() > 0 && ins[0].len() == 1 by {
        assert(ins.subrange(0, 7)[0] == ins[0]);
    }
}

// ---------------------------------------------------------------- What was found
/// What of the node was found.
spec fn is_seen(
    x: NodesAsked<'_>,
    b: int,
    n: TiledNote,
    own: Seq<u64>,
    asks: Seq<PortAsked>,
) -> bool {
    let (h, f, node) = (x.held(), x.f.values(), x.who.nodes@[b]);
    let t = n.handed(f);
    &&& n.is_shown(f) && own == n.words@.update(9, own[9]) && n.words@.len() == 15
    &&& own[9] == n.words@[9] + node.chip * n.words@[10] && node.chip < x.f.it().chips
    &&& node.at == (ValueSeen { value: n.value, bits_of: None, of: SeenAs::Itself })
    &&& head_right(h, b, ProvedOperator::ExpertsAndProduct, own, n.sizes.rows)
    &&& x.asked.contract.body@[b].args@.len() == 9
    &&& forall|a: int| 0 <= a < 9 ==> operand_right(h, asks, b, a, #[trigger] t.given()[a])
    &&& ids_right(h, asks, b, (f.m)(n.near), (n.sizes.rows as int, n.sizes.chosen as int))
}

/// In a run, the row of an item is one of which the rule for the sum speaks.
proof fn lemma_is_asked(
    x: NodesAsked<'_>,
    u: Lowered,
    (b, n): (int, TiledNote),
    own: Seq<u64>,
    asks: Seq<PortAsked>,
    (r, i): (ProgramLaunch, int),
)
    requires
        x.right() && 0 <= b < x.who.nodes@.len() && x.held().given(u, asks, b),
        is_seen(x, b, n, own, asks) && n.asks(u.rd),
        row_fits_there(u, b, n.handed(x.f.values()), (r, i)),
        u.happened(r) && 0 <= i < n.sizes.rows,
    ensures
        n.handed(x.f.values()).is_asked(u.start(r), (u.nodes[b].chip, i)),
        u.start(r).chips == x.f.values().chips,
{
    let (h, f, w, c) = (x.held(), x.f.values(), u.start(r), u.nodes[b].chip);
    assert(h.is_unit(u)) by {
        reveal(HeldAgainst::given);
    }
    lemma_unit(h, u);
    assert(w.exact && w.chips == u.p.chips && w.kernels == u.rd.kernels && w.decode == decoded_by(
        u.rd,
    ) && w.own == r.own) by {
        reveal(world);
    }
    assert(is_own(w.own)) by {
        reveal(Lowered::happened);
    }
    assert(kernel_adds_the_experts(w, n.call));
    let near = (f.m)(n.near);
    assert(ids_are_whole(near(w), c, n.sizes)) by {
        assert(knows_ids(u, near, (n.sizes.rows as int, n.sizes.chosen as int))) by {
            reveal(ids_right);
        }
        reveal(knows_ids);
        reveal(ids_are_whole);
    }
}

/// The row of the item is one that floats hold.
spec fn row_fits_there(u: Lowered, b: int, h: Handed, (r, i): (ProgramLaunch, int)) -> bool {
    crate::proofs::rounding::row::row_fits(tensors_of(h.given(), u.start(r), u.nodes[b].chip, i))
}

/// **What was found is such a node**, in one unit.
proof fn lemma_tiled_owes(
    x: NodesAsked<'_>,
    u: Lowered,
    (b, n): (int, TiledNote),
    own: Seq<u64>,
    asks: Seq<PortAsked>,
)
    requires
        x.right() && 0 <= b < x.who.nodes@.len() && x.held().given(u, asks, b),
        is_seen(x, b, n, own, asks) && n.asks(u.rd),
        rounds_its_row(u.ops, u.k.body[b].op),
    ensures
        u.node_owed(b),
{
    reveal(ProvedOperator::stands);
    let (h, f, c) = (x.held(), x.f.values(), u.nodes[b].chip);
    let (t, rows) = (n.handed(f), n.sizes.rows as int);
    let (xs, words) = (t.given(), attr_words(own));
    lemma_all_found(h, u, asks, b, xs);
    lemma_unit(h, u);
    lemma_has_types(x.steps);
    assert(u.nodes[b].m == (f.m)(n.value));
    assert(words =~= t.words_on(c));
    reveal(head_right);
    assert(stands_for::<ExpertsAndProduct>(u.sem.policy, u.k.body[b].op, words));
    lemma_is_operator::<ExpertsAndProduct>(u.sem, u.k.body[b].op, words);
    lemma_has_shape(u, b, rows, type_seen_at(x, b));
    lemma_takes_one_row(words);
    assert forall|a: int| 0 <= a < xs.len() implies #[trigger] u.operand_is(b, a, xs[a]) by {
        reveal(all_found);
        lemma_found_one(u, b, a, xs[a]);
    }
    reveal(Lowered::node_owed);
    assert forall|r: ProgramLaunch, i: int|
        u.happened(r) && u.item(r, i) && u.sources_known(r, i, b) && #[trigger] u.nodes_known(
            r,
            i,
            b,
        ) && node_defined(u.exact(), u.k, u.unit(r), i, b) && may_be_asked(
            u.exact(),
            u.ops,
            u.k,
            u.unit(r),
            i,
            b,
        ) implies u.node_known(r, i, b) by {
        let w = u.start(r);
        lemma_row_fits::<ExpertsAndProduct>(u, b, words, xs, (r, i));
        assert(i < rows) by {
            reveal(Lowered::node_shaped);
            assert(body_len(r.m0, r.args, u.k, i, b) == Some((u.nodes[b].m)(w).ty.shape[1] as int));
        }
        lemma_is_asked(x, u, (b, n), own, asks, (r, i));
        assert((t.product)(w).ty == t.sums() && !float_format(t.ids.0(w).ty.element) && (f.m)(
            n.value,
        )(w).ty == f.ty(n.value)) by {
            reveal(has_types);
        }
        lemma_adds_the_experts(t, (f.m)(n.value), w, (c, i), f.chips);
        lemma_known_by_its_operator::<ExpertsAndProduct>(u, b, words, rows, xs, (r, i));
    }
}

/// The type of the node's value.
spec fn type_seen_at(x: NodesAsked<'_>, b: int) -> Ty {
    super::held::type_seen(x.f.values(), x.who.nodes@[b].at)
}

// ---------------------------------------------------------------- The check
/// The words of the chip's own node: its experts begin behind those of the chips before it.
fn words_on(words: &[u64], chip: u64) -> (r: Option<Vec<u64>>)
    ensures
        r matches Some(own) ==> words@.len() == 15 && own@ == words@.update(9, own@[9]) && own@[9]
            == words@[9] + chip * words@[10],
{
    if words.len() != 15 {
        return None;
    }
    let first = chip.checked_mul(words[10])?.checked_add(words[9])?;
    let mut own = slice_to_vec(words);
    assert(own@ =~= words@);
    own.set(9, first);
    Some(own)
}

/// Whether the nine operands of node `b` are those of the note: the rows, each row's experts and
/// their shares, the layer's run of each of the four arrays, and the shared expert's row and
/// weight.
#[allow(clippy::manual_range_contains, reason = "the proof has the two bounds")]
fn check_nine(x: NodesAsked<'_>, b: usize, n: &TiledNote, asks: &mut Vec<PortAsked>) -> (r: Result<
    (),
    No,
>)
    requires
        x.right() && b < x.who.nodes@.len() && n.is_shown(x.f.values()),
        x.who.nodes@[b as int].chip < x.f.it().chips,
        x.asked.contract.body@[b as int].args@.len() == 9,
    ensures
        old(asks)@.is_prefix_of(final(asks)@),
        r is Ok ==> forall|a: int|
            0 <= a < 9 ==> operand_right(
                x.held(),
                final(asks)@,
                b as int,
                a,
                #[trigger] n.handed(x.f.values()).given()[a],
            ),
{
    let (moved, count) = (n.sizes.moved, n.sizes.count);
    let runs: [(Val, u64); 4] = [
        (n.gate_up, 8388608),
        (n.gate_up_scales, 524288),
        (n.down, 4194304),
        (n.down_scales, 262144),
    ];
    let ghost (h, f) = (x.held(), x.f.values());
    let ghost xs = n.handed(f).given();
    let mut a: usize = 0;
    while a < 9
        invariant
            a <= 9 && x.right() && b < x.who.nodes@.len(),
            h == x.held() && f == x.f.values() && xs == n.handed(f).given() && n.is_shown(f),
            x.who.nodes@[b as int].chip < x.f.it().chips,
            x.asked.contract.body@[b as int].args@.len() == 9,
            moved == n.sizes.moved && count == n.sizes.count,
            runs@ == seq![
                (n.gate_up, 8388608u64),
                (n.gate_up_scales, 524288u64),
                (n.down, 4194304u64),
                (n.down_scales, 262144u64),
            ],
            old(asks)@.is_prefix_of(asks@),
            forall|k: int| 0 <= k < a ==> operand_right(h, asks@, b as int, k, #[trigger] xs[k]),
        decreases 9 - a,
    {
        let ghost was = asks@;
        let said = if 3 <= a && a < 7 {
            let (v, one) = runs[a - 3];
            let (Some(first), Some(many)) = (moved.checked_mul(one), count.checked_mul(one)) else {
                return Err("more bytes of experts than a 64-bit number counts");
            };
            check_some(x, (b, a), (v, first, many), asks)
        } else {
            let v = match a {
                0 => OperatorInput::Rows(n.x),
                1 => OperatorInput::Rows(n.ids),
                2 => OperatorInput::Rows(n.shares),
                7 => OperatorInput::Rows(n.inside),
                _ => OperatorInput::Flat(n.weight),
            };
            check_operand(x, (b, a), v, (None, None), asks)
        };
        proof {
            lemma_prefix(old(asks)@, was, asks@);
        }
        said?;
        proof {
            assert forall|k: int| 0 <= k < a implies operand_right(
                h,
                asks@,
                b as int,
                k,
                #[trigger] xs[k],
            ) by {
                lemma_operand_kept(h, was, asks@, (b as int, k), xs[k]);
            }
            assert(operand_right(h, asks@, b as int, a as int, xs[a as int]));
        }
        a += 1;
    }
    Ok(())
}

/// **Whether node `b` is the experts that its note says.**
///
/// # Errors
/// What of the node, of the text or of the contract is another, by its name.
pub(crate) fn check_tiled(
    x: NodesAsked<'_>,
    b: usize,
    note: &LoweringNote,
    asks: &mut Vec<PortAsked>,
) -> (r: Result<(), No>)
    requires
        x.right() && b < x.who.nodes@.len(),
        x.who.nodes@[b as int].note < x.f.noted().len(),
        *note == x.f.noted()[x.who.nodes@[b as int].note as int],
        note.holds(x.f.values()) && note is Tiled,
    ensures
        old(asks)@.is_prefix_of(final(asks)@),
        r is Ok ==> node_right(x.held(), final(asks)@, b as int),
{
    let LoweringNote::Tiled(n) = note else {
        return Err("a node whose note is no experts' of bytes");
    };
    if !listed(&n.call) {
        return Err(UNLISTED);
    }
    proof {
        reveal(LoweringNote::holds);
    }
    let chip = x.who.nodes[b].chip;
    let Some(own) = words_on(&n.words, chip) else {
        return Err("experts of bytes with other words than they have");
    };
    check_head(x, b, ProvedOperator::ExpertsAndProduct, &own, n.sizes.rows, n.value)?;
    if x.who.nodes[b].at.bits_of.is_some() {
        return Err("experts' sums, marked as the bits of others");
    }
    if x.asked.contract.body[b].args.len() != 9 {
        return Err("another number of operands than the node has");
    }
    let ghost (h, f) = (x.held(), x.f.values());
    check_nine(x, b, n, asks)?;
    check_ids(x, b, n.near, (n.sizes.rows, n.sizes.chosen), Ghost(asks@))?;
    proof {
        let asked = asks@;
        assert(is_seen(x, b as int, *n, own@, asked));
        reveal(node_right);
        assert forall|u: Lowered| #[trigger] h.given(u, asked, b as int) implies u.node_owed(
            b as int,
        ) && gives_on(h, u, b as int) by {
            assert(h.is_unit(u)) by {
                reveal(HeldAgainst::given);
            }
            assert(n.asks(u.rd)) by {
                reveal(HeldAgainst::is_unit);
                reveal(kernels_keep);
                assert(x.f.noted()[x.who.nodes@[b as int].note as int].asks(u.rd));
            }
            lemma_unit(h, u);
            assert(rounds_its_row(u.ops, u.k.body[b as int].op)) by {
                reveal(head_right);
            }
            lemma_tiled_owes(x, u, (b as int, *n), own@, asked);
        }
    }
    Ok(())
}

} // verus!
