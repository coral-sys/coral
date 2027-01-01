//! **What a node of the body is held against, and what it is to show** (`node_right`): in every
//! unit that is this module for this contract, node `b` owes nothing, if the ports read what is
//! asked of them (`PortAsked`), and every chip has each join before it. The ports are asked
//! afterwards, once for the unit (`ports::check_port`), so what a node is and where an
//! array lies are two proofs. All nodes together are `lemma_nodes_shown`.
use super::asked::Asked;
#[cfg(verus_keep_ghost)]
use super::noted::{has_its_rows, is_found, knows_rows, names_rows, tokens_in_every_row};
use crate::builder::finished::NotedModule;
#[cfg(verus_keep_ghost)]
use super::nodes::nodes_shown;
#[cfg(verus_keep_ghost)]
use super::note::{ModuleValues, LoweringNote};
use super::origin::Steps;
#[cfg(verus_keep_ghost)]
use super::outputs::{drawn_by_note, joins_everywhere};
#[cfg(verus_keep_ghost)]
use super::parts::whole_type;
#[cfg(verus_keep_ghost)]
use super::ports::port_is;
#[cfg(verus_keep_ghost)]
use super::routed::inside_type;
#[cfg(verus_keep_ghost)]
use super::tables::{f32_is_its_format, reads_codecs, same_rows};
#[cfg(verus_keep_ghost)]
use super::unit::{
    is_joined_value, kernels_keep, lowered, node_meaning, rows_are_drawn, SeenAs, ValueSeen,
};
use super::unit::WhoHasWhat;
use crate::emit::OperatorInput;
use crate::ir::{Element, Val};
#[cfg(verus_keep_ghost)]
use crate::ir::Ty;
#[cfg(verus_keep_ghost)]
use crate::meaning::{wire::*, HloMeaning};
#[cfg(verus_keep_ghost)]
use crate::proofs::{
    across::on_every_chip,
    compose::*,
    exact_rows::{rows_of, some_of},
    feed::*,
    low_words::low_words,
    operators::*,
    recurrent_nodes::in_step_type,
    rows::*,
};
#[cfg(verus_keep_ghost)]
use coral_graph_ir::{
    data::RegisteredSpec,
    plugin::{list::Named, op::attr_words},
};
#[cfg(verus_keep_ghost)]
use coral_op_dense::sample::{lemma_sample_id, Sample};
use coral_plan_schema::data::RegisteredSpecWire;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::OpId;
use coral_plan_schema::data::ContractWire;
#[cfg(verus_keep_ghost)]
use crate::meaning::requests::token_draws;
#[cfg(verus_keep_ghost)]
use crate::proofs::rounded_node::{lemma_rounds_its_row, rounds_its_row};
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- What a node asks of a port
/// An operand of a note as a node takes it: the numbers of the value, or those that its bits are.
pub(crate) open spec fn read_so(
    f: ModuleValues,
    x: OperatorInput,
    bits_of: Option<Element>,
) -> OperandMeaning {
    let m = (ValueSeen { value: x.val(), bits_of, of: SeenAs::Itself }).meaning(f);
    match x {
        OperatorInput::Rows(_) => OperandMeaning::Rows(m),
        OperatorInput::Flat(_) => OperandMeaning::Flat(m),
    }
}

/// What a port is to read for a node.
#[derive(Clone, Copy, Debug)]
pub(crate) enum PortRead {
    /// An operand of the node's note.
    Operand {
        /// The operand.
        x: OperatorInput,
        /// The format of the numbers, where `x` has their bits.
        bits_of: Option<Element>,
    },
    /// The `count` numbers from number `first` on of an array that the program takes whole, one run
    /// for all items.
    SomeOf {
        /// The array.
        x: Val,
        /// Behind how many of its numbers.
        first: u64,
        /// How many of its numbers.
        count: u64,
    },
    /// The 64-bit numbers that an array of i32 has as pairs of words, the low one first: the whole
    /// array, one for all items.
    InWords {
        /// The array.
        x: Val,
    },
    /// The host's tokens that the first chip has, a row of one an item.
    FirstTokens {
        /// The tokens.
        leaf: Val,
    },
    /// The first chip's pick of an item, for one whose word is not 0; no member for the others.
    FirstPicks {
        /// Each item's word.
        has: Val,
        /// The pick that it names.
        picks: Val,
    },
}

impl PortRead {
    /// What it is of a module with these values.
    pub(crate) open spec fn meaning(self, f: ModuleValues) -> OperandMeaning {
        match self {
            PortRead::Operand { x, bits_of } => read_so(f, x, bits_of),
            PortRead::SomeOf { x, first, count } => OperandMeaning::Flat(
                some_of((f.m)(x), first as nat, count as nat),
            ),
            PortRead::InWords { x } => OperandMeaning::Flat(low_words((f.m)(x))),
            PortRead::FirstTokens { leaf } => OperandMeaning::Rows(
                of_first_chip(f.chips, (f.m)(leaf)),
            ),
            PortRead::FirstPicks { has, picks } => OperandMeaning::List(
                Element::I64,
                fed_members(
                    of_first_chip(f.chips, (f.m)(has)),
                    of_first_chip(f.chips, (f.m)(picks)),
                ),
            ),
        }
    }

    /// **What of it is known in every row**, of rows that no item has too: of the two ports of a
    /// fed word, which are read from arrays of the first chip, that each element is an integer.
    pub(crate) open spec fn in_every_row(self, u: Lowered, f: ModuleValues) -> bool {
        match self {
            PortRead::FirstTokens { leaf } => knows_rows(u, (f.m)(leaf), Element::I32),
            PortRead::FirstPicks { has, picks } => {
                &&& knows_rows(u, (f.m)(has), Element::I32)
                &&& knows_rows(u, (f.m)(picks), Element::I64)
            },
            _ => true,
        }
    }
}

/// **What a node takes a port for**: `read` is what the port reads on the chip.
#[derive(Clone, Copy, Debug)]
pub(crate) struct PortAsked {
    /// The node that asks.
    pub node: usize,
    /// The number of the port.
    pub port: usize,
    /// The chip that the node is on.
    pub chip: u64,
    /// What it is to read.
    pub read: PortRead,
    /// Of row numbers: how many rows the table has. Each number is to name one of them.
    pub below: Option<u64>,
}

impl PortAsked {
    /// It is so.
    pub(crate) open spec fn stands(self, u: Lowered, f: ModuleValues) -> bool {
        &&& port_is(u, self.port as int, self.chip as int, self.read.meaning(f))
        &&& self.read.in_every_row(u, f)
        &&& self.below matches Some(rows) ==> (self.read matches PortRead::Operand { x, .. }
            && names_rows(u, self.chip as int, (f.m)(x.val()), rows as int))
    }
}

/// All of them are.
#[verifier::opaque]
pub(crate) open spec fn all_stand(asks: Seq<PortAsked>, u: Lowered, f: ModuleValues) -> bool {
    forall|n: int| 0 <= n < asks.len() ==> (#[trigger] asks[n]).stands(u, f)
}

// ---------------------------------------------------------------- What is held against what
/// What the check reads: the contract with the plan's operators, the module, and the walk's word.
#[derive(Clone, Copy)]
pub(crate) struct NodesAsked<'a> {
    /// The contract.
    pub asked: Asked<'a>,
    /// The plan's table of operators.
    pub ops: &'a [RegisteredSpecWire],
    /// The module and its notes.
    pub f: &'a NotedModule,
    /// Its steps.
    pub steps: &'a Steps<'a>,
    /// Where the walk has put the nodes.
    pub who: &'a WhoHasWhat,
}

/// The same for what is said of it.
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "read by proofs alone"))]
pub(crate) ghost struct HeldAgainst {
    /// The module and its notes.
    pub f: NotedModule,
    /// The contract.
    pub c: ContractWire,
    /// The plan's table of operators.
    pub ops: Seq<RegisteredSpecWire>,
    /// And that of its codecs.
    pub codecs: Seq<RegisteredSpecWire>,
    /// Where the walk has put the nodes.
    pub who: WhoHasWhat,
}

impl NodesAsked<'_> {
    /// Its parts are of one unit.
    pub(crate) open spec fn right(self) -> bool {
        &&& self.asked.right() && self.steps.right()
        &&& self.steps.it() == self.f.it() && self.steps.values() == self.f.values()
        &&& self.who.nodes@.len() == self.asked.contract.body@.len()
    }

    /// What is said of it.
    pub(crate) open spec fn held(self) -> HeldAgainst {
        HeldAgainst {
            f: *self.f,
            c: *self.asked.contract,
            ops: self.ops@,
            codecs: self.asked.codecs@,
            who: *self.who,
        }
    }
}

impl HeldAgainst {
    /// `u` is this unit, for a model and a reading of bytes that the plan's tables stand for, and
    /// with pinned kernels that give what the notes take for granted of them. All of it stands in
    /// front of the check's promise (`unit_is_right`).
    #[verifier::opaque]
    pub(crate) open spec fn is_unit(self, u: Lowered) -> bool {
        &&& u == lowered(self.f, read_contract(self.c), u.sem, u.rd, self.ops, self.who)
        &&& forall|table: Seq<RegisteredSpec>| #[trigger]
            same_rows(self.ops, table) ==> reads_operators(u.sem.policy, table)
        &&& u.rd.codecs == u.sem.codecs && reads_codecs(u.rd, self.codecs)
        &&& kernels_keep(self.f.noted(), u.rd)
        &&& rows_are_drawn(self.f.noted()) ==> f32_is_its_format(u.rd)
    }

    /// Every chip has the value of node `j`, by its note, or as it is all chips' parts, or what all
    /// of them made together inside a group, or the join of their parts for some items.
    pub(crate) open spec fn is_everywhere(self, j: int) -> bool {
        let n = self.who.nodes@[j].note;
        ||| self.who.nodes@[j].at.everywhere()
        ||| is_joined_value(self.who, self.who.nodes@[j].at)
        ||| n < self.f.noted().len() && self.f.noted()[n as int].everywhere()
    }

    /// Node `j` is what a choice gave, by its note.
    pub(crate) open spec fn is_drawn(self, j: int) -> bool {
        drawn_by_note(self.f.noted(), self.who, j)
    }

    /// Node `j` is the tokens that the items take in, by its note: how many a vocabulary has that
    /// they are of.
    pub(crate) open spec fn tokens_of(self, j: int) -> Option<int> {
        let n = self.who.nodes@[j].note;
        if n < self.f.noted().len() {
            match self.f.noted()[n as int] {
                LoweringNote::Fed { words, .. } => Some(words@[0] as int),
                _ => None,
            }
        } else {
            None
        }
    }

    /// What node `b` may take for granted: that the ports read what is asked of them, that every
    /// chip has each node before it that its note says is on every chip, and that tokens which a
    /// node before it gives are of their vocabulary.
    #[verifier::opaque]
    pub(crate) open spec fn given(self, u: Lowered, asks: Seq<PortAsked>, b: int) -> bool {
        &&& self.is_unit(u) && all_stand(asks, u, self.f.values())
        &&& forall|j: int| 0 <= j < b && self.is_everywhere(j) ==> #[trigger] on_every_chip(u, j)
        &&& forall|j: int|
            0 <= j < b && self.tokens_of(j) is Some ==> #[trigger] are_tokens(
                u,
                j,
                self.tokens_of(j)->0,
            )
    }
}

/// On every chip the numbers of node `j` name rows of a table of so many: those of the items, and
/// those of the rows that no item has too.
#[verifier::opaque]
pub(crate) open spec fn are_tokens(u: Lowered, j: int, vocab: int) -> bool {
    &&& forall|c: int| 0 <= c < u.p.chips ==> #[trigger] names_rows(u, c, u.nodes[j].m, vocab)
    &&& forall|rows: u64|
        typed_as(u.nodes[j].m, Ty { element: Element::I32, shape: seq![rows, 1] })
            ==> #[trigger] tokens_in_every_row(u, u.nodes[j].m, vocab, rows as int)
}

/// What a node gives to those behind it, beside its value.
pub(crate) open spec fn gives_on(h: HeldAgainst, u: Lowered, b: int) -> bool {
    &&& h.is_everywhere(b) ==> on_every_chip(u, b)
    &&& h.tokens_of(b) is Some ==> are_tokens(u, b, h.tokens_of(b)->0)
    &&& h.is_drawn(b) ==> u.always_known(b)
}

/// **Node `b` is right**: it owes nothing, whatever the model and the reading of bytes, if the
/// ports read what is asked of them; and it gives on what its note says (`gives_on`).
#[verifier::opaque]
pub(crate) open spec fn node_right(h: HeldAgainst, asks: Seq<PortAsked>, b: int) -> bool {
    forall|u: Lowered| #[trigger] h.given(u, asks, b) ==> u.node_owed(b) && gives_on(h, u, b)
}

/// Operand `a` of node `b` is `x`.
#[verifier::opaque]
pub(crate) open spec fn operand_right(
    h: HeldAgainst,
    asks: Seq<PortAsked>,
    b: int,
    a: int,
    x: OperandMeaning,
) -> bool {
    forall|u: Lowered| #[trigger] h.given(u, asks, b) ==> is_found(u, b, a, x)
}

/// The numbers `x` on node `b`'s chip name rows of a table of so many.
#[verifier::opaque]
pub(crate) open spec fn numbers_right(
    h: HeldAgainst,
    asks: Seq<PortAsked>,
    b: int,
    x: HloMeaning,
    rows: int,
) -> bool {
    forall|u: Lowered| #[trigger] h.given(u, asks, b) ==> names_rows(u, u.nodes[b].chip, x, rows)
}

/// The type of a node's value: the module's, or that of the numbers that its bits are.
pub(crate) open spec fn type_seen(f: ModuleValues, at: ValueSeen) -> Ty {
    match at.of {
        SeenAs::Itself => at.own_type(f),
        SeenAs::PartsOfAll => whole_type(at.own_type(f), f.chips),
        SeenAs::InStep(part, step) => in_step_type(step.sizes(), part),
        SeenAs::InGroup(n) => inside_type(f, n),
        SeenAs::ForSome(n) => rows_of(n.items, n.long as nat),
    }
}

/// Node `b` is operator `of` with these words, and its value has a row of its length for each item.
#[verifier::opaque]
pub(crate) open spec fn head_right(
    h: HeldAgainst,
    b: int,
    of: ProvedOperator,
    words: Seq<u64>,
    rows: u64,
) -> bool {
    let to = type_seen(h.f.values(), h.who.nodes@[b].at);
    forall|u: Lowered| #[trigger]
        h.is_unit(u) ==> has_its_rows(u, b, rows as int, to) && of.stands(
            u.sem.policy,
            u.k.body[b].op,
            attr_words(words),
        ) && (of is Sample ==> token_draws(u.ops).contains(u.k.body[b].op)) && (of.rounds_a_row()
            ==> rounds_its_row(u.ops, u.k.body[b].op))
}

// ---------------------------------------------------------------- What the unit has
/// The parts of a unit are the contract's, and its nodes stand where the walk says.
pub(crate) proof fn lemma_unit(h: HeldAgainst, u: Lowered)
    requires
        h.is_unit(u),
    ensures
        u.k == read_contract(h.c) && u.k.body.len() == h.c.body@.len(),
        u.rd.codecs == u.sem.codecs && reads_codecs(u.rd, h.codecs),
        u.k.inputs.len() == h.c.inputs@.len(),
        forall|b: int|
            0 <= b < h.c.body@.len() ==> #[trigger] u.k.body[b] == read_body_node(h.c.body@[b]),
        u.p.chips == h.f.it().chips && u.nodes.len() == h.who.nodes@.len(),
        forall|b: int|
            0 <= b < u.nodes.len() ==> #[trigger] u.nodes[b] == (NodePlace {
                chip: h.who.nodes@[b].chip as int,
                m: node_meaning(h.f.values(), h.who, h.who.nodes@[b].at),
            }),
{
    reveal(read_operand);
    reveal(HeldAgainst::is_unit);
    reveal(read_contract);
}

/// The row of a table that has a known operator's id is that operator, and the statement knows the
/// one that draws a token and those that round a row.
pub(crate) proof fn lemma_row_stands(h: HeldAgainst, u: Lowered, n: int, of: ProvedOperator)
    requires
        h.is_unit(u),
        0 <= n < h.ops.len() && h.ops[n].id@ == of.id(),
    ensures
        of.stands(u.sem.policy, OpId(n as nat), attr_words(h.ops[n].attributes@)),
        of is Sample ==> token_draws(u.ops).contains(OpId(n as nat)),
        of.rounds_a_row() ==> rounds_its_row(u.ops, OpId(n as nat)),
{
    reveal(ProvedOperator::stands);
    reveal(ProvedOperator::id);
    let table = h.ops.map_values(
        |x: RegisteredSpecWire| RegisteredSpec { id: x.id, attributes: x.attributes },
    );
    assert(same_rows(h.ops, table)) by {
        reveal(same_rows);
    }
    reveal(HeldAgainst::is_unit);
    lemma_known(u.sem.policy, table, n, of);
    if of is Sample {
        assert(u.ops == h.ops);
        assert(u.ops[n].id@ == <Sample as Named>::id());
        lemma_sample_id();
    }
    if of.rounds_a_row() {
        assert(u.ops == h.ops);
        lemma_rounds_its_row(u.ops, n, of);
    }
}

/// What begins a list that begins another begins that.
pub(crate) proof fn lemma_prefix(a: Seq<PortAsked>, b: Seq<PortAsked>, c: Seq<PortAsked>)
    requires
        a.is_prefix_of(b) && b.is_prefix_of(c),
    ensures
        a.is_prefix_of(c),
{
    assert forall|n: int| 0 <= n < a.len() implies a[n] == #[trigger] c[n] by {
        assert(a[n] == b[n] && b[n] == c[n]);
    }
    assert(a =~= c.subrange(0, a.len() as int));
}

/// What is asked of more ports is asked of these.
pub(crate) proof fn lemma_given_fewer(
    h: HeldAgainst,
    u: Lowered,
    asks: Seq<PortAsked>,
    more: Seq<PortAsked>,
    b: int,
)
    requires
        asks.is_prefix_of(more),
        h.given(u, more, b),
    ensures
        h.given(u, asks, b),
{
    reveal(HeldAgainst::given);
    reveal(all_stand);
    assert forall|n: int| 0 <= n < asks.len() implies (#[trigger] asks[n]).stands(
        u,
        h.f.values(),
    ) by {
        assert(more[n] == asks[n]);
    }
}

/// A node that is right stays so when more ports are asked.
pub(crate) proof fn lemma_right_kept(
    h: HeldAgainst,
    asks: Seq<PortAsked>,
    more: Seq<PortAsked>,
    b: int,
)
    requires
        asks.is_prefix_of(more),
        node_right(h, asks, b),
    ensures
        node_right(h, more, b),
{
    reveal(node_right);
    assert forall|u: Lowered| #[trigger] h.given(u, more, b) implies u.node_owed(b) && gives_on(
        h,
        u,
        b,
    ) by {
        lemma_given_fewer(h, u, asks, more, b);
    }
}

/// So does what was found of an operand.
pub(crate) proof fn lemma_operand_kept(
    h: HeldAgainst,
    asks: Seq<PortAsked>,
    more: Seq<PortAsked>,
    (b, a): (int, int),
    x: OperandMeaning,
)
    requires
        asks.is_prefix_of(more),
        operand_right(h, asks, b, a, x),
    ensures
        operand_right(h, more, b, a, x),
{
    reveal(operand_right);
    assert forall|u: Lowered| #[trigger] h.given(u, more, b) implies is_found(u, b, a, x) by {
        lemma_given_fewer(h, u, asks, more, b);
    }
}

/// And of row numbers.
pub(crate) proof fn lemma_numbers_kept(
    h: HeldAgainst,
    asks: Seq<PortAsked>,
    more: Seq<PortAsked>,
    b: int,
    (x, rows): (HloMeaning, int),
)
    requires
        asks.is_prefix_of(more),
        numbers_right(h, asks, b, x, rows),
    ensures
        numbers_right(h, more, b, x, rows),
{
    reveal(numbers_right);
    assert forall|u: Lowered| #[trigger] h.given(u, more, b) implies names_rows(
        u,
        u.nodes[b].chip,
        x,
        rows,
    ) by {
        lemma_given_fewer(h, u, asks, more, b);
    }
}

/// **All nodes that are right owe nothing**, and every chip has what the notes say that it has.
pub(crate) proof fn lemma_nodes_shown(h: HeldAgainst, u: Lowered, asks: Seq<PortAsked>)
    requires
        h.is_unit(u) && all_stand(asks, u, h.f.values()),
        h.who.nodes@.len() == h.c.body@.len(),
        forall|b: int| 0 <= b < h.c.body@.len() ==> #[trigger] node_right(h, asks, b),
    ensures
        nodes_shown(u),
        joins_everywhere(u, h.f.noted(), h.who),
        forall|b: int| 0 <= b < h.c.body@.len() && h.is_drawn(b) ==> #[trigger] u.always_known(b),
{
    lemma_unit(h, u);
    lemma_first_nodes(h, u, asks, h.c.body@.len() as int);
    reveal(nodes_shown);
    reveal(joins_everywhere);
    assert forall|j: int|
        0 <= j < h.who.nodes@.len() && h.who.nodes@[j].note < h.f.noted().len()
            && h.f.noted()[h.who.nodes@[j].note as int].everywhere() implies #[trigger] on_every_chip(
    u, j) by {
        assert(h.is_everywhere(j));
    }
}

/// The first `n` do.
proof fn lemma_first_nodes(h: HeldAgainst, u: Lowered, asks: Seq<PortAsked>, n: int)
    requires
        h.is_unit(u) && all_stand(asks, u, h.f.values()),
        0 <= n <= h.c.body@.len(),
        forall|b: int| 0 <= b < h.c.body@.len() ==> #[trigger] node_right(h, asks, b),
    ensures
        forall|b: int| 0 <= b < n ==> #[trigger] u.node_owed(b),
        forall|j: int| 0 <= j < n && h.is_everywhere(j) ==> #[trigger] on_every_chip(u, j),
        forall|j: int|
            0 <= j < n && h.tokens_of(j) is Some ==> #[trigger] are_tokens(u, j, h.tokens_of(j)->0),
        forall|b: int| 0 <= b < n && h.is_drawn(b) ==> #[trigger] u.always_known(b),
    decreases n,
{
    if n > 0 {
        lemma_first_nodes(h, u, asks, n - 1);
        assert(h.given(u, asks, n - 1)) by {
            reveal(HeldAgainst::given);
        }
        assert(node_right(h, asks, n - 1));
        reveal(node_right);
    }
}

} // verus!
