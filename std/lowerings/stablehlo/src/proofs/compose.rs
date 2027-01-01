//! **From operators to the unit** (`theorem_unit`): the statement for a whole unit from what its
//! nodes, its outputs and its bytes owe, each alone. It is one proof for a body of any length: a
//! node's part speaks of its own operator and takes the nodes before it as they are, so a longer
//! body adds nodes and no work here.
//!
//! What is not proved of a unit is a condition of the theorem, by name:
//! - `node_owed`: body node `b` is right for each item once those before it are, for all rows of
//!   its request, and it is for the earlier rows. `lemma_node` has
//!   it from the operator's `lowers` and from where its operands are;
//! - `outputs_owed`: where the outputs lie, the values of their nodes are;
//! - `draws_owed`: what a node chose is what its outputs hold, allowed or not;
//! - `bytes_right`: what the program writes and copies, floats left aside.
use crate::meaning::border::{Program, ByteReading};
#[cfg(verus_keep_ghost)]
use crate::meaning::border::*;
#[cfg(verus_keep_ghost)]
use crate::meaning::ops::is_own;
#[cfg(verus_keep_ghost)]
use crate::meaning::{requests::*, unit::*};
#[cfg(verus_keep_ghost)]
use crate::proofs::cases::requests::{lemma_rows_are_of_the_step, two_rows_have_one_request};
use crate::meaning::{HloMeaning, RunsOwn};
#[cfg(verus_keep_ghost)]
use crate::meaning::RunStart;
#[cfg(verus_keep_ghost)]
use crate::proofs::rows::*;
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::{acceptable, OpClass, OpSpec};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::item_isolation::item_takes_from;
use coral_spec::execution::kernel_contract::KernelContract;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
use coral_spec::execution::memory::{Args, Mem};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
use coral_spec::model::eval::Sem;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::{CodecEnv, Tensor};
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::OpId;
use coral_plan_schema::data::RegisteredSpecWire;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::mul::{lemma_mul_inequality, lemma_mul_is_commutative, lemma_mul_nonnegative};
use vstd::prelude::*;

verus! {

/// Where a body node's value is: the program's value `m`, on chip `chip`, row `i` for item `i`. In
/// a plan that is cut over chips a node is one chip's part, and the same value of the text is a
/// node on each chip.
pub ghost struct NodePlace {
    /// The chip.
    pub chip: int,
    /// The value.
    pub m: HloMeaning,
}

/// A program for a unit, and where its nodes are: what the skeleton speaks of.
pub ghost struct Lowered {
    /// The program.
    pub p: Program,
    /// The unit's contract.
    pub k: KernelContract,
    /// The operators' served policy, and the codecs.
    pub sem: Sem,
    /// How bytes are read.
    pub rd: ByteReading,
    /// The plan's operator table.
    pub ops: Seq<RegisteredSpecWire>,
    /// Where each body node's value is.
    pub nodes: Seq<NodePlace>,
}

/// One launch of it, over the exact reals.
pub ghost struct ProgramLaunch {
    /// The arguments.
    pub args: Args,
    /// Memory before.
    pub m0: Mem,
    /// Memory after.
    pub m1: Mem,
    /// What the run has of its own.
    pub own: RunsOwn,
}

impl Lowered {
    /// The exact policy, over the same codecs.
    // verus-lint: allow(no-new-open-spec): the skeleton's words, which each piece's proof unfolds
    pub open spec fn exact(self) -> Sem {
        Sem { policy: exact_policy(self.sem.policy), codecs: self.sem.codecs }
    }

    /// What the program starts from.
    // verus-lint: allow(no-new-open-spec): the skeleton's words, which each piece's proof unfolds
    pub open spec fn start(self, r: ProgramLaunch) -> RunStart {
        world(self.p, self.rd, launch_of(self.k), r.args, r.m0, true, r.own)
    }

    /// The values of the body nodes that the program computed.
    // verus-lint: allow(no-new-open-spec): the skeleton's words, which each piece's proof unfolds
    pub open spec fn body_values(self, r: ProgramLaunch) -> IMap<(int, int), Tensor> {
        IMap::new(
            |ib: (int, int)| 0 <= ib.1 < self.k.body.len(),
            |ib: (int, int)|
                row_of((self.nodes[ib.1].m)(self.start(r)), self.nodes[ib.1].chip, ib.0),
        )
    }

    /// The run as the unit's execution.
    // verus-lint: allow(no-new-open-spec): the skeleton's words, which each piece's proof unfolds
    pub open spec fn unit(self, r: ProgramLaunch) -> UnitEvent {
        unit_of(self.p, self.k, r.args, r.m0, r.m1, self.body_values(r))
    }

    /// The run is one that the statement speaks of.
    #[verifier::opaque]
    pub open spec fn happened(self, r: ProgramLaunch) -> bool {
        &&& launched(self.p, self.k, r.args, r.m0)
        &&& is_own(r.own) && ran_by(
            self.p,
            self.rd,
            launch_of(self.k),
            r.args,
            (r.m0, r.m1),
            true,
            r.own,
        )
    }

    /// Item `i` is one of the unit's, and its inputs are numbers.
    // verus-lint: allow(no-new-open-spec): the skeleton's words, which each piece's proof unfolds
    pub open spec fn item(self, r: ProgramLaunch, i: int) -> bool {
        0 <= i < item_count(r.m0, r.args, self.k) && item_inputs(
            self.sem.codecs,
            r.m0,
            r.args,
            self.k,
            i,
        ) is Some
    }

    /// Body node `b` of item `i` is right, and the program knows each of its elements.
    // verus-lint: allow(no-new-open-spec): the skeleton's words, which each piece's proof unfolds
    pub open spec fn node_known(self, r: ProgramLaunch, i: int, b: int) -> bool {
        &&& node_right(self.exact(), self.k, self.unit(r), i, b)
        &&& is_row((self.nodes[b].m)(self.start(r)), self.nodes[b].chip, i)
    }

    /// The first `n` nodes of item `i` are.
    #[verifier::opaque]
    pub open spec fn nodes_known(self, r: ProgramLaunch, i: int, n: int) -> bool {
        forall|b: int| 0 <= b < n ==> #[trigger] self.node_known(r, i, b)
    }

    /// The first `n` nodes are of every row of `i`'s request, **and none of them was left out**:
    /// what the statement knows of a node that is asked, such as that the row which it rounds is
    /// one that floats hold, a later node may use, for each of these rows. And what the unit takes
    /// twice is the same there (`copies_agree`).
    #[verifier::opaque]
    pub open spec fn request_known(self, r: ProgramLaunch, i: int, n: int) -> bool {
        forall|j: int| #[trigger]
            rows_with(self.k, self.unit(r), i, j) ==> self.item(r, j) && self.nodes_known(r, j, n)
                && numbers_before_first(self.sem.codecs, self.k, self.unit(r), j)
                && self.copies_agree(r, j) && none_left_out(
                self.exact(),
                self.ops,
                self.k,
                self.unit(r),
                j,
                n,
            )
    }

    /// What the unit takes twice for item `i` is the same (`mirrors_agree`).
    #[verifier::opaque]
    pub open spec fn copies_agree(self, r: ProgramLaunch, i: int) -> bool {
        mirrors_agree(self.sem.codecs, self.k, self.unit(r), i)
    }

    /// **What node `b` of item `i` may rest on**: the nodes before it, of every row of the request,
    /// and node `b` itself of the rows before `i`.
    #[verifier::opaque]
    pub open spec fn sources_known(self, r: ProgramLaunch, i: int, b: int) -> bool {
        &&& self.request_known(r, i, b)
        &&& forall|h: int| #[trigger]
            rows_with(self.k, self.unit(r), i, h) && h < i ==> self.node_known(r, h, b)
    }

    /// **What body node `b` owes**: if its operator has a value for an item, and the nodes that it
    /// can read are known, then it is known too. Where it draws a token, the token has to be one
    /// that the operator accepts; where it rounds in groups, it owes nothing of a number that no
    /// float holds (`may_be_asked`).
    #[verifier::opaque]
    pub open spec fn node_owed(self, b: int) -> bool {
        forall|r: ProgramLaunch, i: int|
            self.happened(r) && self.item(r, i) && self.sources_known(r, i, b)
                && #[trigger] self.nodes_known(r, i, b) && node_defined(
                self.exact(),
                self.k,
                self.unit(r),
                i,
                b,
            ) && may_be_asked(self.exact(), self.ops, self.k, self.unit(r), i, b)
                ==> self.node_known(r, i, b)
    }

    /// **What the outputs owe**, each for itself: one that holds a node's value, and one that
    /// copies a port, are shown in different ways.
    #[verifier::opaque]
    pub open spec fn outputs_owed(self) -> bool {
        forall|o: int| 0 <= o < self.k.outputs.len() ==> #[trigger] self.output_owed(o)
    }

    /// **What output `o` owes**: if the nodes of the request are known up to the one that it
    /// stores, it holds that value. No later node is asked for. And none of these nodes was left
    /// out for the item: what the statement knows of a node that is asked, such as that the row
    /// that it rounds is one that floats hold, may be used of it here too.
    #[verifier::opaque]
    pub open spec fn output_owed(self, o: int) -> bool {
        forall|r: ProgramLaunch, i: int|
            self.happened(r) && self.item(r, i) && self.request_known(
                r,
                i,
                nodes_up_to(self.k.outputs[o].source),
            ) && none_left_out(
                self.exact(),
                self.ops,
                self.k,
                self.unit(r),
                i,
                nodes_up_to(self.k.outputs[o].source),
            ) ==> #[trigger] self.output_holds(r, i, o)
    }

    /// Node `b` chooses for no item of any run: it has one exact value, or none is accepted.
    #[verifier::opaque]
    pub open spec fn never_chooses(self, b: int) -> bool {
        forall|r: ProgramLaunch, i: int|
            !#[trigger] chooses(self.exact(), self.k, self.unit(r), i, b)
    }

    /// **What a node that chooses owes, whatever it chose**: once the nodes before it are known,
    /// its value has the contract's length, and each output that stores it holds that very value.
    #[verifier::opaque]
    pub open spec fn draw_settled(self, b: int) -> bool {
        forall|r: ProgramLaunch, i: int|
            self.happened(r) && self.item(r, i) && self.request_known(r, i, b)
                && #[trigger] chooses(self.exact(), self.k, self.unit(r), i, b) ==> has_its_length(
                self.k,
                self.unit(r),
                i,
                b,
            ) && forall|o: int|
                0 <= o < self.k.outputs.len() && self.k.outputs[o].source == Operand::Body(b as nat)
                    ==> #[trigger] self.output_holds(r, i, o)
    }

    /// The node's own chip knows item `i`'s row of node `b`, and every chip has the same one.
    #[verifier::opaque]
    pub open spec fn row_on_all(self, r: ProgramLaunch, i: int, b: int) -> bool {
        let (v, own) = ((self.nodes[b].m)(self.start(r)), self.nodes[b].chip);
        is_row(v, own, i) && forall|c: int|
            0 <= c < self.p.chips ==> #[trigger] is_row(v, c, i) && row_of(v, c, i) == row_of(
                v,
                own,
                i,
            )
    }

    /// **The program knows every row of node `b`**, of the contract's length and one on all chips,
    /// whatever the nodes before it are: a token's choice gives an integer for a row of logits that
    /// are no numbers too.
    #[verifier::opaque]
    pub open spec fn always_known(self, b: int) -> bool {
        forall|r: ProgramLaunch, i: int|
            self.happened(r) && #[trigger] self.item(r, i) ==> self.row_on_all(r, i, b)
                && has_its_length(self.k, self.unit(r), i, b)
    }

    /// **Output `o` tells what its node has**: wherever all chips know the row, the output holds
    /// it, whether the row is the operator's or not.
    #[verifier::opaque]
    pub open spec fn output_tells(self, o: int) -> bool {
        self.k.outputs[o].source matches Operand::Body(b) && forall|r: ProgramLaunch, i: int|
            self.happened(r) && self.item(r, i) && self.row_on_all(r, i, b as int)
                ==> #[trigger] self.output_holds(r, i, o)
    }

    /// Every node does.
    #[verifier::opaque]
    pub open spec fn draws_owed(self) -> bool {
        forall|b: int| 0 <= b < self.k.body.len() ==> #[trigger] self.draw_settled(b)
    }

    /// Output `o` holds item `i`'s value of its source.
    #[verifier::opaque]
    pub open spec fn output_holds(self, r: ProgramLaunch, i: int, o: int) -> bool {
        output_stored(
            self.sem.codecs,
            r.m1,
            r.args,
            self.k.outputs[o],
            i,
            operand_vals(
                self.k,
                self.unit(r),
                item_inputs(self.sem.codecs, r.m0, r.args, self.k, i)->0,
                i,
                self.k.outputs[o].source,
            ),
        )
    }
}

/// **A choice whose every row is known is settled**, where each output that stores it tells what
/// it is.
pub proof fn lemma_known_draw(u: Lowered, b: int)
    requires
        0 <= b < u.k.body.len() && u.always_known(b),
        forall|o: int|
            0 <= o < u.k.outputs.len() && u.k.outputs[o].source == Operand::Body(b as nat)
                ==> #[trigger] u.output_tells(o),
    ensures
        u.draw_settled(b),
{
    reveal(Lowered::always_known);
    reveal(Lowered::output_tells);
    reveal(Lowered::draw_settled);
    assert forall|r: ProgramLaunch, i: int|
        u.happened(r) && u.item(r, i) && u.request_known(r, i, b) && #[trigger] chooses(
            u.exact(),
            u.k,
            u.unit(r),
            i,
            b,
        ) implies has_its_length(u.k, u.unit(r), i, b) && forall|o: int|
        0 <= o < u.k.outputs.len() && u.k.outputs[o].source == Operand::Body(b as nat)
            ==> #[trigger] u.output_holds(r, i, o) by {
        assert(u.item(r, i));
        assert forall|o: int|
            0 <= o < u.k.outputs.len() && u.k.outputs[o].source == Operand::Body(
                b as nat,
            ) implies #[trigger] u.output_holds(r, i, o) by {
            assert(u.output_tells(o));
        }
    }
}

/// A row is one of its own request.
pub(crate) proof fn lemma_own_row(k: KernelContract, ev: UnitEvent, i: int)
    ensures
        rows_with(k, ev, i, i),
{
    reveal(rows_with);
}

/// **What is known of a request up to node `d`, and with it, is known of the item**, and is all
/// that node `d` rests on.
pub proof fn lemma_known_with(u: Lowered, r: ProgramLaunch, i: int, d: int)
    requires
        0 <= d,
        u.request_known(r, i, d + 1),
    ensures
        u.item(r, i) && u.nodes_known(r, i, d) && u.nodes_known(r, i, d + 1),
        u.node_known(r, i, d),
        u.sources_known(r, i, d),
{
    let ev = u.unit(r);
    lemma_own_row(u.k, ev, i);
    reveal(Lowered::request_known);
    reveal(Lowered::nodes_known);
    assert(u.nodes_known(r, i, d + 1));
    assert(u.request_known(r, i, d)) by {
        assert forall|j: int| #[trigger] rows_with(u.k, ev, i, j) implies u.item(r, j)
            && u.nodes_known(r, j, d) && none_left_out(u.exact(), u.ops, u.k, ev, j, d) by {
            assert(u.nodes_known(r, j, d + 1));
            reveal(none_left_out);
        }
    }
    reveal(Lowered::sources_known);
    assert forall|h: int| #[trigger] rows_with(u.k, ev, i, h) && h < i implies u.node_known(
        r,
        h,
        d,
    ) by {
        assert(u.nodes_known(r, h, d + 1));
    }
}

/// What a node may rest on has each earlier node of its request.
pub proof fn lemma_sources_before(u: Lowered, r: ProgramLaunch, i: int, b: int, d: int)
    requires
        0 <= d < b,
        u.sources_known(r, i, b),
    ensures
        u.request_known(r, i, d + 1),
{
    reveal(Lowered::sources_known);
    reveal(Lowered::request_known);
    assert forall|j: int| #[trigger] rows_with(u.k, u.unit(r), i, j) implies u.item(r, j)
        && u.nodes_known(r, j, d + 1) && none_left_out(
        u.exact(),
        u.ops,
        u.k,
        u.unit(r),
        j,
        d + 1,
    ) by {
        assert(u.nodes_known(r, j, b));
        reveal(none_left_out);
        reveal(Lowered::nodes_known);
    }
}

/// **The items that item `i` takes from are rows of its request.**
pub proof fn lemma_takes_from_its_request(k: KernelContract, ev: UnitEvent, i: int, h: int)
    requires
        0 <= i < item_count(entry(ev), ev.args, k),
        takes_from(k, ev, i, h),
    ensures
        rows_with(k, ev, i, h) && h < i,
{
    assert(h < i) by {
        reveal(takes_from);
        reveal(item_takes_from);
    }
    reveal(rows_with);
    reveal(holds_together);
}

/// What is known of a request is known of it from each of its rows.
pub(crate) proof fn lemma_known_of_each_row(u: Lowered, r: ProgramLaunch, i: int, n: int, j: int)
    requires
        u.request_known(r, i, n),
        rows_with(u.k, u.unit(r), i, j),
    ensures
        u.request_known(r, j, n),
{
    let ev = u.unit(r);
    reveal(Lowered::request_known);
    assert forall|y: int| #[trigger] rows_with(u.k, ev, j, y) implies u.item(r, y) && u.nodes_known(
        r,
        y,
        n,
    ) && numbers_before_first(u.sem.codecs, u.k, ev, y) && u.copies_agree(r, y) && none_left_out(
        u.exact(),
        u.ops,
        u.k,
        ev,
        y,
        n,
    ) by {
        two_rows_have_one_request(u.k, ev, i, j, y);
        assert(rows_with(u.k, ev, i, y));
    }
}

/// **A node that is right for a row and the rows before it, and was not left out, is known**: from
/// row to row, since what is known of an earlier one at the same node is what the next one rests
/// on.
proof fn lemma_row_known(u: Lowered, r: ProgramLaunch, i: int, b: int, j: int)
    requires
        0 <= b < u.k.body.len() && u.node_owed(b),
        u.happened(r),
        u.request_known(r, i, b),
        rows_with(u.k, u.unit(r), i, j),
        forall|h: int| #[trigger]
            rows_with(u.k, u.unit(r), i, h) && h <= j ==> node_right(
                u.exact(),
                u.k,
                u.unit(r),
                h,
                b,
            ) && may_be_asked(u.exact(), u.ops, u.k, u.unit(r), h, b),
    ensures
        u.node_known(r, j, b),
    decreases j,
{
    let (x, ev) = (u.exact(), u.unit(r));
    assert(u.item(r, j) && u.nodes_known(r, j, b)) by {
        reveal(Lowered::request_known);
    }
    assert(u.sources_known(r, j, b)) by {
        lemma_known_of_each_row(u, r, i, b, j);
        assert forall|h: int| #[trigger] rows_with(u.k, ev, j, h) && h < j implies u.node_known(
            r,
            h,
            b,
        ) by {
            two_rows_have_one_request(u.k, ev, i, j, h);
            assert(u.item(r, h)) by {
                reveal(Lowered::request_known);
            }
            lemma_row_known(u, r, i, b, h);
        }
        reveal(Lowered::sources_known);
    }
    assert(node_right(x, u.k, ev, j, b));
    assert(node_defined(x, u.k, ev, j, b)) by {
        reveal(node_defined);
    }
    assert(may_be_asked(x, u.ops, u.k, ev, j, b));
    reveal(Lowered::node_owed);
}

/// Before its first node the rows of a request are known, if they are whole.
proof fn lemma_request_begun(u: Lowered, r: ProgramLaunch, i: int)
    requires
        u.happened(r),
        0 <= i < item_count(r.m0, r.args, u.k),
        rows_of_request_whole(u.exact(), u.k, u.unit(r), i),
    ensures
        u.request_known(r, i, 0),
{
    let ev = u.unit(r);
    assert(entry(ev) == r.m0 && ev.args == r.args);
    reveal(Lowered::request_known);
    assert forall|j: int| #[trigger] rows_with(u.k, ev, i, j) implies u.item(r, j) && u.nodes_known(
        r,
        j,
        0,
    ) && numbers_before_first(u.sem.codecs, u.k, ev, j) && u.copies_agree(r, j) && none_left_out(
        u.exact(),
        u.ops,
        u.k,
        ev,
        j,
        0,
    ) by {
        reveal(none_left_out);
        lemma_rows_are_of_the_step(u.k, ev, i, j);
        reveal(rows_of_request_whole);
        reveal(Lowered::copies_agree);
        reveal(Lowered::nodes_known);
    }
}

/// One node more that was asked of row `j`: none up to it was left out.
proof fn lemma_none_left_out_on(u: Lowered, r: ProgramLaunch, j: int, b: int)
    requires
        0 <= b && none_left_out(u.exact(), u.ops, u.k, u.unit(r), j, b),
        may_be_asked(u.exact(), u.ops, u.k, u.unit(r), j, b),
    ensures
        none_left_out(u.exact(), u.ops, u.k, u.unit(r), j, b + 1),
{
    reveal(none_left_out);
}

/// And one that is known of it: all up to it are.
proof fn lemma_nodes_known_on(u: Lowered, r: ProgramLaunch, j: int, b: int)
    requires
        0 <= b && u.nodes_known(r, j, b) && u.node_known(r, j, b),
    ensures
        u.nodes_known(r, j, b + 1),
{
    reveal(Lowered::nodes_known);
}

/// From what is known of a request up to node `b`, and node `b` right for all its rows and left out
/// for none, to the node behind it.
proof fn lemma_request_known_on(u: Lowered, r: ProgramLaunch, i: int, b: int)
    requires
        0 <= b < u.k.body.len() && u.node_owed(b) && u.happened(r),
        u.request_known(r, i, b),
        forall|h: int| #[trigger]
            rows_with(u.k, u.unit(r), i, h) ==> node_right(u.exact(), u.k, u.unit(r), h, b)
                && may_be_asked(u.exact(), u.ops, u.k, u.unit(r), h, b),
    ensures
        u.request_known(r, i, b + 1),
{
    let ev = u.unit(r);
    assert forall|j: int| #[trigger] rows_with(u.k, ev, i, j) implies u.nodes_known(r, j, b + 1)
        && none_left_out(u.exact(), u.ops, u.k, ev, j, b + 1) by {
        lemma_row_known(u, r, i, b, j);
        assert(u.nodes_known(r, j, b) && none_left_out(u.exact(), u.ops, u.k, ev, j, b)) by {
            reveal(Lowered::request_known);
        }
        assert(node_right(u.exact(), u.k, ev, j, b) && may_be_asked(
            u.exact(),
            u.ops,
            u.k,
            ev,
            j,
            b,
        ));
        lemma_nodes_known_on(u, r, j, b);
        lemma_none_left_out_on(u, r, j, b);
    }
    reveal(Lowered::request_known);
}

/// **What is right for all rows of a request is known**, up to any node: node by node, and at each
/// from row to row.
proof fn lemma_request_known(u: Lowered, r: ProgramLaunch, i: int, n: int)
    requires
        forall|b: int| 0 <= b < u.k.body.len() ==> #[trigger] u.node_owed(b),
        u.happened(r),
        0 <= i < item_count(r.m0, r.args, u.k),
        rows_of_request_whole(u.exact(), u.k, u.unit(r), i),
        0 <= n <= u.k.body.len(),
        request_right(u.exact(), u.ops, u.k, u.unit(r), i, n),
    ensures
        u.request_known(r, i, n),
    decreases n,
{
    let (x, ev) = (u.exact(), u.unit(r));
    if n == 0 {
        lemma_request_begun(u, r, i);
        return;
    }
    let b = n - 1;
    assert(request_right(x, u.ops, u.k, ev, i, b)) by {
        reveal(request_right);
        reveal(nodes_right);
        reveal(none_left_out);
    }
    lemma_request_known(u, r, i, b);
    assert forall|h: int| #[trigger] rows_with(u.k, ev, i, h) implies node_right(x, u.k, ev, h, b)
        && may_be_asked(x, u.ops, u.k, ev, h, b) by {
        assert(nodes_right(x, u.k, ev, h, n) && none_left_out(x, u.ops, u.k, ev, h, n)) by {
            reveal(request_right);
        }
        reveal(nodes_right);
        reveal(none_left_out);
    }
    assert(u.node_owed(b));
    lemma_request_known_on(u, r, i, b);
}

/// A node that never chooses owes nothing of the kind.
pub proof fn lemma_no_choice(u: Lowered, b: int)
    requires
        u.never_chooses(b),
    ensures
        u.draw_settled(b),
{
    reveal(Lowered::never_chooses);
    reveal(Lowered::draw_settled);
}

/// An operator that is no choice never chooses: what it accepts it has an exact value for.
pub proof fn lemma_operator_is_no_choice<A: OpSpec>(u: Lowered, b: int, words: Seq<nat>)
    requires
        is_operator::<A>(u.sem, u.k.body[b].op, words),
    ensures
        u.never_chooses(b),
{
    reveal(Lowered::never_chooses);
    let op = u.k.body[b].op;
    assert forall|r: ProgramLaunch, i: int|
        !#[trigger] chooses(u.exact(), u.k, u.unit(r), i, b) by {
        reveal(chooses);
        reveal(node_defined);
        reveal(is_operator);
        let ev = u.unit(r);
        let ins = body_ins(u.k, ev, item_inputs(u.sem.codecs, entry(ev), ev.args, u.k, i)->0, i, b);
        if (u.exact().policy.exact)(op, ins) is None {
            assert((u.sem.policy.exact)(op, ins) == A::exact(words, ins));
            assert forall|t: Tensor| !#[trigger] (u.exact().policy.rel)(op, ins, t) by {
                assert((u.sem.policy.rel)(op, ins, t) == acceptable::<A>(words, ins, t));
            }
        }
    }
}

/// **The unit's statement from its pieces.**
pub proof fn theorem_unit(u: Lowered)
    requires
        one_launch(u.k),
        u.rd.codecs == u.sem.codecs,
        bytes_right(u.p, u.k, u.rd),
        forall|b: int| 0 <= b < u.k.body.len() ==> #[trigger] u.node_owed(b),
        u.outputs_owed(),
        u.draws_owed(),
    ensures
        meets_unit(u.p, u.k, u.sem, u.rd, u.ops),
{
    reveal(meets_unit);
    assert(numbers_right(u.p, u.k, u.sem, u.rd, u.ops)) by {
        reveal(numbers_right);
        assert forall|args: Args, m0: Mem, m1: Mem|
            launched(u.p, u.k, args, m0) && #[trigger] ran(
                u.p,
                u.rd,
                launch_of(u.k),
                args,
                m0,
                m1,
                true,
            ) implies exists|values: IMap<(int, int), Tensor>| #[trigger]
            items_right(u.exact(), u.ops, u.k, unit_of(u.p, u.k, args, m0, m1, values)) by {
            reveal(ran);
            let own = choose|own: RunsOwn|
                is_own(own) && #[trigger] ran_by(
                    u.p,
                    u.rd,
                    launch_of(u.k),
                    args,
                    (m0, m1),
                    true,
                    own,
                );
            let r = ProgramLaunch { args, m0, m1, own };
            assert(u.happened(r)) by {
                reveal(Lowered::happened);
            }
            lemma_items(u, r);
            assert(items_right(
                u.exact(),
                u.ops,
                u.k,
                unit_of(u.p, u.k, args, m0, m1, u.body_values(r)),
            ));
        }
    }
}

/// Every item of one run is right whose request was given numbers.
proof fn lemma_items(u: Lowered, r: ProgramLaunch)
    requires
        forall|b: int| 0 <= b < u.k.body.len() ==> #[trigger] u.node_owed(b),
        u.outputs_owed(),
        u.draws_owed(),
        u.happened(r),
    ensures
        items_right(u.exact(), u.ops, u.k, u.unit(r)),
{
    reveal(items_right);
    let (x, ev, n) = (u.exact(), u.unit(r), u.k.body.len() as int);
    assert forall|i: int|
        0 <= i < item_count(entry(ev), ev.args, u.k) && rows_of_request_whole(
            x,
            u.k,
            ev,
            i,
        ) implies #[trigger] item_right(x, u.ops, u.k, ev, i) by {
        assert forall|b: int|
            0 <= b < n && request_right(x, u.ops, u.k, ev, i, b) && earlier_right(
                x,
                u.ops,
                u.k,
                ev,
                i,
                b,
            ) && node_defined(x, u.k, ev, i, b) && may_be_asked(
                x,
                u.ops,
                u.k,
                ev,
                i,
                b,
            ) implies #[trigger] node_right(x, u.k, ev, i, b) by {
            lemma_node_from_owed(u, r, i, b);
        }
        assert forall|b: int|
            0 <= b < n && request_right(x, u.ops, u.k, ev, i, b) && chooses(
                x,
                u.k,
                ev,
                i,
                b,
            ) implies #[trigger] has_its_length(u.k, ev, i, b) by {
            lemma_draw_from_owed(u, r, i, b);
        }
        assert forall|o: int|
            0 <= o < u.k.outputs.len() && output_asked(
                x,
                u.ops,
                u.k,
                ev,
                i,
                o,
            ) implies output_stored(
            x.codecs,
            exit(ev),
            ev.args,
            #[trigger] u.k.outputs[o],
            i,
            operand_vals(
                u.k,
                ev,
                item_inputs(x.codecs, entry(ev), ev.args, u.k, i)->0,
                i,
                u.k.outputs[o].source,
            ),
        ) by {
            lemma_output_from_owed(u, r, i, o);
        }
        reveal(item_right);
    }
}

/// A node that is owed is right, once the nodes that it may rest on are.
proof fn lemma_node_from_owed(u: Lowered, r: ProgramLaunch, i: int, b: int)
    requires
        forall|d: int| 0 <= d < u.k.body.len() ==> #[trigger] u.node_owed(d),
        u.happened(r),
        0 <= i < item_count(r.m0, r.args, u.k),
        rows_of_request_whole(u.exact(), u.k, u.unit(r), i),
        0 <= b < u.k.body.len(),
        request_right(u.exact(), u.ops, u.k, u.unit(r), i, b),
        earlier_right(u.exact(), u.ops, u.k, u.unit(r), i, b),
        node_defined(u.exact(), u.k, u.unit(r), i, b),
        may_be_asked(u.exact(), u.ops, u.k, u.unit(r), i, b),
    ensures
        node_right(u.exact(), u.k, u.unit(r), i, b),
{
    let ev = u.unit(r);
    lemma_request_known(u, r, i, b);
    lemma_own_row(u.k, ev, i);
    assert(u.item(r, i) && u.nodes_known(r, i, b)) by {
        reveal(Lowered::request_known);
    }
    assert(u.node_owed(b));
    assert(u.sources_known(r, i, b)) by {
        reveal(Lowered::sources_known);
        assert forall|h: int| #[trigger] rows_with(u.k, ev, i, h) && h < i implies u.node_known(
            r,
            h,
            b,
        ) by {
            reveal(earlier_right);
            lemma_row_known(u, r, i, b, h);
        }
    }
    assert(u.node_known(r, i, b)) by {
        reveal(Lowered::node_owed);
    }
}

/// An output that is owed holds its source, once the nodes up to that source are right.
proof fn lemma_output_from_owed(u: Lowered, r: ProgramLaunch, i: int, o: int)
    requires
        forall|b: int| 0 <= b < u.k.body.len() ==> #[trigger] u.node_owed(b),
        u.outputs_owed(),
        u.happened(r),
        0 <= i < item_count(r.m0, r.args, u.k),
        rows_of_request_whole(u.exact(), u.k, u.unit(r), i),
        0 <= o < u.k.outputs.len(),
        output_asked(u.exact(), u.ops, u.k, u.unit(r), i, o),
        u.draws_owed(),
    ensures
        u.output_holds(r, i, o),
        output_stored(
            u.sem.codecs,
            r.m1,
            r.args,
            u.k.outputs[o],
            i,
            operand_vals(
                u.k,
                u.unit(r),
                item_inputs(u.sem.codecs, r.m0, r.args, u.k, i)->0,
                i,
                u.k.outputs[o].source,
            ),
        ),
{
    let (x, ev, n) = (u.exact(), u.unit(r), u.k.body.len() as int);
    let up = nodes_up_to(u.k.outputs[o].source);
    lemma_own_row(u.k, ev, i);
    reveal(Lowered::output_holds);
    if !request_right(x, u.ops, u.k, ev, i, up) {
        // What was drawn stands there, whether it is accepted or not.
        reveal(output_asked);
        let b = u.k.outputs[o].source->Body_0 as int;
        assert(u.k.outputs[o].source == Operand::Body(b as nat));
        lemma_draw_from_owed(u, r, i, b);
        return;
    }
    // The body has no node past its last one, so none is right there.

    assert(0 <= up <= n) by {
        assert(0 <= up) by {
            reveal(nodes_up_to);
        }
        if n < up {
            assert(nodes_right(x, u.k, ev, i, up)) by {
                reveal(request_right);
            }
            assert(node_right(x, u.k, ev, i, n)) by {
                reveal(nodes_right);
            }
            assert(!ev.body_values.contains_key((i, n)));
        }
    }
    lemma_request_known(u, r, i, up);
    assert(u.item(r, i)) by {
        reveal(Lowered::request_known);
    }
    assert(u.output_owed(o)) by {
        reveal(Lowered::outputs_owed);
    }
    assert(none_left_out(x, u.ops, u.k, ev, i, up)) by {
        reveal(request_right);
    }
    assert(u.output_holds(r, i, o)) by {
        reveal(Lowered::output_owed);
    }
}

/// A node that chooses is settled, once the nodes before it are right.
proof fn lemma_draw_from_owed(u: Lowered, r: ProgramLaunch, i: int, b: int)
    requires
        forall|d: int| 0 <= d < u.k.body.len() ==> #[trigger] u.node_owed(d),
        u.draws_owed(),
        u.happened(r),
        0 <= i < item_count(r.m0, r.args, u.k),
        rows_of_request_whole(u.exact(), u.k, u.unit(r), i),
        0 <= b < u.k.body.len(),
        request_right(u.exact(), u.ops, u.k, u.unit(r), i, b),
        chooses(u.exact(), u.k, u.unit(r), i, b),
    ensures
        has_its_length(u.k, u.unit(r), i, b),
        forall|o: int|
            0 <= o < u.k.outputs.len() && u.k.outputs[o].source == Operand::Body(b as nat)
                ==> #[trigger] u.output_holds(r, i, o),
{
    lemma_request_known(u, r, i, b);
    lemma_own_row(u.k, u.unit(r), i);
    assert(u.item(r, i)) by {
        reveal(Lowered::request_known);
    }
    assert(u.draw_settled(b)) by {
        reveal(Lowered::draws_owed);
    }
    reveal(Lowered::draw_settled);
}

/// Operand `o` of item `i` names a port of the contract, and no item before the unit's first one or
/// behind `i`.
#[verifier::opaque]
pub open spec fn reads_items_there(k: KernelContract, ev: UnitEvent, i: int, o: Operand) -> bool {
    match o {
        Operand::Input(_) | Operand::Body(_) => true,
        Operand::Carry { init, cont, .. } => init < k.inputs.len() && ((carry_eval(
            entry(ev),
            ev.args,
            k,
            init,
            cont,
            i,
        ) matches Some(x) && x >= 0) ==> i > 0),
        Operand::Extended { init, count, own, .. } => init < k.inputs.len() && (carry_eval(
            entry(ev),
            ev.args,
            k,
            init,
            count,
            i,
        ) matches Some(n) ==> carry_eval(entry(ev), ev.args, k, init, own.last, i) matches Some(
            last,
        ) ==> last <= i && 0 <= extended_item(
            last,
            own.every,
            n,
            member_count(entry(ev), ev.args, k.inputs[init as int], i),
        )),
    }
}

/// **`takes_from` leaves no item out**: two runs from one memory, whose body values are the same
/// for item `i` and for each item that it takes from, give each of its operands the same values. So
/// what the statement asks of those items (`rows_with` has each of them) is all that a node of
/// item `i` can hang on.
pub proof fn lemma_operand_by_sources(
    cx: CodecEnv,
    k: KernelContract,
    ev: UnitEvent,
    other: UnitEvent,
    i: int,
    at: (int, int),
)
    requires
        ev.args == other.args && entry(ev) == entry(other),
        item_inputs(cx, entry(ev), ev.args, k, i) is Some,
        0 <= at.0 < k.body.len() && 0 <= at.1 < k.body[at.0].args.len(),
        reads_items_there(k, ev, i, k.body[at.0].args[at.1]),
        forall|h: int, b: int|
            h == i || takes_from(k, ev, i, h) ==> #[trigger] ev.body_values[(h, b)]
                == other.body_values[(h, b)],
    ensures
        ({
            let (ins, o) = (item_inputs(cx, entry(ev), ev.args, k, i)->0, k.body[at.0].args[at.1]);
            operand_vals(k, ev, ins, i, o) == operand_vals(k, other, ins, i, o)
        }),
{
    reveal(extended_vals);
    let (m, args, o) = (entry(ev), ev.args, k.body[at.0].args[at.1]);
    let ins = item_inputs(cx, m, args, k, i)->0;
    reveal(reads_items_there);
    match o {
        Operand::Input(_) => {},
        Operand::Body(b) => {
            assert(ev.body_values[(i, b as int)] == other.body_values[(i, b as int)]);
        },
        Operand::Carry { init, body, cont } => {
            if carry_eval(m, args, k, init, cont, i) matches Some(x) && x >= 0 {
                assert(takes_from(k, ev, i, i - 1)) by {
                    reveal(takes_from);
                    reveal(item_takes_from);
                    assert(k.body[at.0].args[at.1] is Carry);
                }
                assert(ev.body_values[(i - 1, body as int)] == other.body_values[(
                    i - 1,
                    body as int,
                )]);
            }
        },
        Operand::Extended { init, body, count, own } => {
            let had = ins[init as int].len();
            assert(port_tensors(cx, m, args, k.inputs[init as int], i) is Some);
            assert(had == member_count(m, args, k.inputs[init as int], i));
            if let (Some(n), Some(last)) = (
                carry_eval(m, args, k, init, count, i),
                carry_eval(m, args, k, init, own.last, i),
            ) {
                let mine = extended_vals(k, ev, ins, i, o);
                let theirs = extended_vals(k, other, ins, i, o);
                assert forall|j: int| 0 <= j < mine.len() implies mine[j] == theirs[j] by {
                    if had <= j {
                        let h = extended_item(last, own.every, n, had + (j - had));
                        assert(0 <= own.every * (n - 1 - j) <= own.every * (n - 1 - had)) by {
                            let k = own.every as int;
                            lemma_mul_nonnegative(k, n - 1 - j);
                            lemma_mul_inequality(n - 1 - j, n - 1 - had, k);
                            lemma_mul_is_commutative(n - 1 - j, k);
                            lemma_mul_is_commutative(n - 1 - had, k);
                        }
                        if h != i {
                            assert(takes_from(k, ev, i, h)) by {
                                reveal(takes_from);
                                reveal(item_takes_from);
                                assert(k.body[at.0].args[at.1] is Extended);
                            }
                        }
                        assert(ev.body_values[(h, body as int)] == other.body_values[(
                            h,
                            body as int,
                        )]);
                    }
                }
                assert(mine =~= theirs);
            }
        },
    }
}

// ---------------------------------------------------------------- One node
/// Operator `op` of the policy is `A` with these words, and `A` is no choice.
#[verifier::opaque]
pub open spec fn is_operator<A: OpSpec>(sem: Sem, op: OpId, words: Seq<nat>) -> bool {
    &&& !(A::class(words) is Decision)
    &&& forall|ins: Seq<Seq<Tensor>>| #[trigger] (sem.policy.exact)(op, ins) == A::exact(words, ins)
    &&& forall|ins: Seq<Seq<Tensor>>, t: Tensor| #[trigger]
        (sem.policy.rel)(op, ins, t) == acceptable::<A>(words, ins, t)
}

impl Lowered {
    /// **Where operand `a` of node `b` is**: to every item whose earlier nodes and sources are
    /// known it is the tensors that `x` is on the node's chip. For a body node that is so by
    /// `lemma_body_operand`; for a port it is a fact about its view; for the values of earlier
    /// items behind a port's it is `lemma_extended_operand` (`lists`).
    #[verifier::opaque]
    pub open spec fn operand_is(self, b: int, a: int, x: OperandMeaning) -> bool {
        forall|r: ProgramLaunch, i: int|
            self.happened(r) && self.item(r, i) && self.sources_known(r, i, b)
                && #[trigger] self.nodes_known(r, i, b) ==> self.operand_there(
                (r, i),
                (b, a),
                x,
                self.nodes[b].chip,
            )
    }

    /// The same on chip `chip`: a node that joins the chips takes each operand from another one.
    #[verifier::opaque]
    pub open spec fn operand_on(self, b: int, a: int, x: OperandMeaning, chip: int) -> bool {
        forall|r: ProgramLaunch, i: int|
            self.happened(r) && self.item(r, i) && self.sources_known(r, i, b)
                && #[trigger] self.nodes_known(r, i, b) ==> self.operand_there(
                (r, i),
                (b, a),
                x,
                chip,
            )
    }

    /// The same for one item of one run: operand `of.1` of node `of.0`.
    // verus-lint: allow(no-new-open-spec): the skeleton's words, which each piece's proof unfolds
    pub open spec fn operand_there(
        self,
        at: (ProgramLaunch, int),
        of: (int, int),
        x: OperandMeaning,
        chip: int,
    ) -> bool {
        let (r, i) = at;
        let ins = item_inputs(self.sem.codecs, r.m0, r.args, self.k, i)->0;
        let ts = tensors_at(x, self.start(r), chip, i);
        ts is Some && operand_vals(self.k, self.unit(r), ins, i, self.k.body[of.0].args[of.1])
            == ts->0
    }

    /// The items and the element count of node `b` are those of the program's value.
    #[verifier::opaque]
    pub open spec fn node_shaped(self, b: int, rows: int) -> bool {
        &&& 0 <= self.nodes[b].chip < self.p.chips
        &&& forall|r: ProgramLaunch, i: int|
            #![trigger body_len(r.m0, r.args, self.k, i, b)]
            self.happened(r) && self.item(r, i) ==> i < rows && body_len(r.m0, r.args, self.k, i, b)
                == Some((self.nodes[b].m)(self.start(r)).ty.shape[1] as int)
    }
}

/// An operand that is an earlier node on the same chip is that node's row.
pub proof fn lemma_body_operand(u: Lowered, b: int, a: int, c: nat)
    requires
        u.k.body[b].args[a] == Operand::Body(c),
        c < b < u.k.body.len(),
        u.nodes[c as int].chip == u.nodes[b].chip,
    ensures
        u.operand_is(b, a, OperandMeaning::Rows(u.nodes[c as int].m)),
{
    reveal(tensors_at);
    reveal(Lowered::operand_is);
    reveal(Lowered::nodes_known);
    reveal(tensor_of);
    assert forall|r: ProgramLaunch, i: int| #[trigger] u.nodes_known(r, i, b) implies {
        let ins = item_inputs(u.sem.codecs, r.m0, r.args, u.k, i)->0;
        let t = tensor_of(
            OperandMeaning::Rows(u.nodes[c as int].m),
            u.start(r),
            u.nodes[b].chip,
            i,
        );
        t is Some && operand_vals(u.k, u.unit(r), ins, i, u.k.body[b].args[a]) == seq![t->0]
    } by {
        assert(u.node_known(r, i, c as int));
    }
}

/// Node `b`'s value is operator `A` of `xs` for each item of each of the unit's own runs. It is
/// less than `lowers`, which speaks of every run: what the bits of a number are is known in these
/// alone. And it is said of an item for which the node is owed: what the node may rest on is known.
#[verifier::opaque]
pub open spec fn lowers_in_runs<A: OpSpec>(
    u: Lowered,
    b: int,
    words: Seq<nat>,
    xs: Seq<OperandMeaning>,
) -> bool {
    forall|r: ProgramLaunch, i: int|
        u.happened(r) && u.item(r, i) && u.sources_known(r, i, b) && u.nodes_known(r, i, b)
            ==> #[trigger] lowers_at::<A>(words, xs, u.nodes[b].m, u.start(r), u.nodes[b].chip, i)
}

/// What node `b` takes for item `i` is what the lowering took.
pub(crate) proof fn lemma_what_it_takes(
    u: Lowered,
    b: int,
    xs: Seq<OperandMeaning>,
    (r, i): (ProgramLaunch, int),
)
    requires
        0 <= b < u.k.body.len() && xs.len() == u.k.body[b].args.len(),
        forall|a: int| 0 <= a < xs.len() ==> #[trigger] u.operand_is(b, a, xs[a]),
        u.happened(r) && u.item(r, i) && u.sources_known(r, i, b) && u.nodes_known(r, i, b),
    ensures
        all_known(xs, u.start(r), u.nodes[b].chip, i),
        body_ins(u.k, u.unit(r), item_inputs(u.sem.codecs, r.m0, r.args, u.k, i)->0, i, b)
            == tensors_of(xs, u.start(r), u.nodes[b].chip, i),
{
    reveal(tensors_at);
    let (w, c, ev) = (u.start(r), u.nodes[b].chip, u.unit(r));
    let given = body_ins(u.k, ev, item_inputs(u.sem.codecs, r.m0, r.args, u.k, i)->0, i, b);
    assert forall|a: int| 0 <= a < xs.len() implies (#[trigger] tensors_at(xs[a], w, c, i)) is Some
        && given[a] == tensors_at(xs[a], w, c, i)->0 by {
        assert(u.operand_is(b, a, xs[a]));
        reveal(Lowered::operand_is);
    }
    assert(all_known(xs, w, c, i)) by {
        reveal(all_known);
    }
    assert(given =~= tensors_of(xs, w, c, i));
}

/// A node whose operator's lowering is right for item `i` of this run is known there.
pub(crate) proof fn lemma_known_by_its_operator<A: OpSpec>(
    u: Lowered,
    b: int,
    words: Seq<nat>,
    rows: int,
    xs: Seq<OperandMeaning>,
    (r, i): (ProgramLaunch, int),
)
    requires
        0 <= b < u.k.body.len() && xs.len() == u.k.body[b].args.len(),
        is_operator::<A>(u.sem, u.k.body[b].op, words) && u.node_shaped(b, rows),
        forall|a: int| 0 <= a < xs.len() ==> #[trigger] u.operand_is(b, a, xs[a]),
        u.happened(r) && u.item(r, i) && u.sources_known(r, i, b) && u.nodes_known(r, i, b),
        node_defined(u.exact(), u.k, u.unit(r), i, b),
        lowers_at::<A>(words, xs, u.nodes[b].m, u.start(r), u.nodes[b].chip, i),
    ensures
        u.node_known(r, i, b),
{
    let (w, c, ev) = (u.start(r), u.nodes[b].chip, u.unit(r));
    let given = body_ins(u.k, ev, item_inputs(u.sem.codecs, r.m0, r.args, u.k, i)->0, i, b);
    lemma_what_it_takes(u, b, xs, (r, i));
    assert(A::exact(words, given) is Some) by {
        reveal(is_operator);
        reveal(node_defined);
        let t = choose|t: Tensor| #[trigger] (u.exact().policy.rel)(u.k.body[b].op, given, t);
        assert((u.sem.policy.exact)(u.k.body[b].op, given) == A::exact(words, given));
    }
    assert(body_len(r.m0, r.args, u.k, i, b) == Some((u.nodes[b].m)(w).ty.shape[1] as int)) by {
        reveal(Lowered::node_shaped);
    }
    reveal(lowers_at);
    assert(ev.body_values[(i, b)] == row_of((u.nodes[b].m)(w), c, i));
    assert(ev.body_values[(i, b)].len() == (u.nodes[b].m)(w).ty.shape[1]) by {
        reveal(row_of);
    }
    assert((u.sem.policy.exact)(u.k.body[b].op, given) == A::exact(words, given)) by {
        reveal(is_operator);
    }
}

/// **A node owes nothing more** once its operator's lowering is right in the unit's own runs, and
/// its operands are where the lowering took them from.
pub proof fn lemma_node_in_runs<A: OpSpec>(
    u: Lowered,
    b: int,
    words: Seq<nat>,
    rows: int,
    xs: Seq<OperandMeaning>,
)
    requires
        0 <= b < u.k.body.len(),
        is_operator::<A>(u.sem, u.k.body[b].op, words),
        lowers_in_runs::<A>(u, b, words, xs),
        u.node_shaped(b, rows),
        xs.len() == u.k.body[b].args.len(),
        forall|a: int| 0 <= a < xs.len() ==> #[trigger] u.operand_is(b, a, xs[a]),
    ensures
        u.node_owed(b),
{
    reveal(tensors_at);
    reveal(Lowered::node_owed);
    assert forall|r: ProgramLaunch, i: int|
        u.happened(r) && u.item(r, i) && u.sources_known(r, i, b) && #[trigger] u.nodes_known(
            r,
            i,
            b,
        ) && node_defined(u.exact(), u.k, u.unit(r), i, b) implies u.node_known(r, i, b) by {
        assert(lowers_at::<A>(words, xs, u.nodes[b].m, u.start(r), u.nodes[b].chip, i)) by {
            reveal(lowers_in_runs);
        }
        lemma_known_by_its_operator::<A>(u, b, words, rows, xs, (r, i));
    }
}

/// **A node owes nothing more** once its operator's lowering is right and its operands are where
/// the lowering took them from.
pub proof fn lemma_node<A: OpSpec>(
    u: Lowered,
    b: int,
    words: Seq<nat>,
    rows: int,
    xs: Seq<OperandMeaning>,
)
    requires
        0 <= b < u.k.body.len(),
        is_operator::<A>(u.sem, u.k.body[b].op, words),
        lowers::<A>(words, rows, xs, u.nodes[b].m),
        u.node_shaped(b, rows),
        xs.len() == u.k.body[b].args.len(),
        forall|a: int| 0 <= a < xs.len() ==> #[trigger] u.operand_is(b, a, xs[a]),
    ensures
        u.node_owed(b),
{
    assert(lowers_in_runs::<A>(u, b, words, xs)) by {
        reveal(lowers_in_runs);
        assert forall|r: ProgramLaunch, i: int|
            u.happened(r) && u.item(r, i) implies #[trigger] lowers_at::<A>(
            words,
            xs,
            u.nodes[b].m,
            u.start(r),
            u.nodes[b].chip,
            i,
        ) by {
            let w = u.start(r);
            assert(w.exact && w.chips == u.p.chips) by {
                reveal(world);
            }
            assert(i < rows && 0 <= u.nodes[b].chip < w.chips) by {
                reveal(Lowered::node_shaped);
                assert(body_len(r.m0, r.args, u.k, i, b) == Some(
                    (u.nodes[b].m)(w).ty.shape[1] as int,
                ));
            }
            reveal(lowers);
        }
    }
    lemma_node_in_runs::<A>(u, b, words, rows, xs);
}

} // verus!
