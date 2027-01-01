//! **The parts together are the unit's statement** (`theorem_checked`), what the check promises of
//! a module that passes (`unit_is_right`), and what the walk hands over for it (`WhoHasWhat`).
#![cfg_attr(
    verus_keep_ghost,
    allow(
        missing_docs,
        reason = "Verus adds undocumented accessors for the data of each variant"
    )
)]
#[cfg(verus_keep_ghost)]
use super::bytes::*;
use super::bytes::{check_rest, copied::check_copy};
#[cfg(verus_keep_ghost)]
use super::facts::{all_facts_left, leaves_its_facts};
use crate::builder::finished::NotedModule;
#[cfg(verus_keep_ghost)]
use super::nodes::*;
use super::body::check_body;
#[cfg(verus_keep_ghost)]
use super::body::{body_right, draws_known};
#[cfg(verus_keep_ghost)]
use super::bytes::copies::copy_is_right;
use super::held::NodesAsked;
#[cfg(verus_keep_ghost)]
use super::held::HeldAgainst;
use super::origin::Steps;
#[cfg(verus_keep_ghost)]
use super::note::{all_hold, ModuleValues, LoweringNote};
#[cfg(verus_keep_ghost)]
use super::outputs::*;
use super::outputs::{check_output, results};
use super::asked::{Asked, No};
#[cfg(verus_keep_ghost)]
use super::asked::Tables;
use super::choices::{check_choices, check_settled};
use super::facts::check_facts;
#[cfg(verus_keep_ghost)]
use super::choices::{all_settled, draws_shown, lemma_draws_shown, told};
#[cfg(verus_keep_ghost)]
use super::parts::all_parts;
use super::for_some::{rows::check_some, ForSome, SomeSeen};
#[cfg(verus_keep_ghost)]
use super::for_some::{full_of, joins_of, may_be_for_some};
use super::routed::InsideGroup;
#[cfg(verus_keep_ghost)]
use super::routed::inside_group;
use super::stepped::CallSeen;
#[cfg(verus_keep_ghost)]
use super::stepped::step_arrays;
use crate::proofs::recurrent_nodes::InStep;
#[cfg(verus_keep_ghost)]
use crate::proofs::recurrent_nodes::in_step;
#[cfg(verus_keep_ghost)]
use super::tables::*;
use crate::ir::{Element, Val};
#[cfg(verus_keep_ghost)]
use crate::ir::Ty;
#[cfg(verus_keep_ghost)]
use crate::meaning::{border::*, means, unit::*, wire::*, HloMeaning};
#[cfg(verus_keep_ghost)]
use crate::proofs::{
    bytes::*,
    compose::*,
    copies::{exact_bytes, lemma_output_copied},
    rows::*,
};
use coral_plan_schema::data::{ContractWire, OperandWire, RegisteredSpecWire};
use crate::compose::formats::has_one_row_each;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::{copy_source, KernelContract, Operand};
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::Sem;
use vstd::prelude::*;

pub mod text;

verus! {

// ---------------------------------------------------------------- What the walk hands over
/// What a node's value is to the value of the module that is named for it.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum SeenAs {
    /// That value.
    Itself,
    /// Every chip's part of it, in the chips' order, and no operation makes that: the logits of a
    /// row, where only a token's choice reads them and takes the parts. A node or an output that
    /// reads it itself finds no value of the module that it is.
    PartsOfAll,
    /// This node of a recurrent layer, which lives inside the call with these operands. The value
    /// named is the call's result that it is seen in. No operation makes it either.
    InStep(InStep, CallSeen),
    /// This node of a routed sum, which no line of the text has: the value that the contract asks
    /// of it, made of what the sum is of. The value named is the sum's.
    InGroup(InsideGroup),
    /// A node whose value the text makes for some items alone: the value named has a row for each
    /// entry of a list, and the node is the contract's own value for every item. A node or an
    /// output that reads it as if it had a row for each finds no value of the module that it is.
    ForSome(SomeSeen),
}

/// A value of the module as numbers: itself, or the floats that its bits are; or one that the
/// module need not have ([`SeenAs`]).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct ValueSeen {
    /// The value.
    pub value: Val,
    /// The type of the floats whose bits it has.
    pub bits_of: Option<Element>,
    /// What the node is to it.
    pub of: SeenAs,
}

/// Where a node of the body is: a row an item of this value, on this chip, by this note. Of a node
/// that every chip has, one of them.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct NodeSeen {
    /// The chip.
    pub chip: u64,
    /// The value.
    pub at: ValueSeen,
    /// The number of the note.
    pub note: usize,
}

/// **Where the walk has put what the contract speaks of.** It is a hint: the check looks there, and
/// refuses what it does not find.
#[derive(Clone, Debug)]
pub struct WhoHasWhat {
    /// Each node of the body.
    pub nodes: Vec<NodeSeen>,
    /// The values that the text makes for some items alone, each behind those that it is made of.
    pub some: Vec<ForSome>,
}

impl ValueSeen {
    /// The node is the value itself.
    pub(crate) fn is_itself(&self) -> (r: bool)
        ensures
            r == (self.of is Itself),
    {
        matches!(self.of, SeenAs::Itself)
    }

    /// The node is all chips' parts of the value.
    pub(crate) fn is_of_all(&self) -> (r: bool)
        ensures
            r == (self.of is PartsOfAll),
    {
        matches!(self.of, SeenAs::PartsOfAll)
    }

    /// The node stands inside a routed sum.
    pub(crate) fn is_in_group(&self) -> (r: bool)
        ensures
            r == (self.of is InGroup),
    {
        matches!(self.of, SeenAs::InGroup(_))
    }

    /// Every chip has the node, as it is what all of them have or made together.
    pub(crate) open spec fn everywhere(self) -> bool {
        match self.of {
            SeenAs::Itself | SeenAs::InStep(..) | SeenAs::ForSome(_) => false,
            SeenAs::PartsOfAll => true,
            SeenAs::InGroup(n) => n.everywhere(),
        }
    }

    /// Whether it has.
    pub(crate) fn is_everywhere(&self) -> (r: bool)
        ensures
            r == self.everywhere(),
    {
        match &self.of {
            SeenAs::Itself | SeenAs::InStep(..) | SeenAs::ForSome(_) => false,
            SeenAs::PartsOfAll => true,
            SeenAs::InGroup(n) => n.is_everywhere(),
        }
    }

    /// The type of the numbers of the value itself, or of the parts of it.
    pub(crate) open spec fn own_type(self, b: ModuleValues) -> Ty {
        match self.bits_of {
            None => b.ty(self.value),
            Some(element) => Ty { element, shape: b.ty(self.value).shape },
        }
    }

    /// The numbers.
    pub(crate) open spec fn meaning(self, b: ModuleValues) -> HloMeaning {
        let own = match self.bits_of {
            None => (b.m)(self.value),
            Some(element) => means::bits_as(
                (b.m)(self.value),
                Ty { element, shape: b.ty(self.value).shape },
            ),
        };
        match self.of {
            SeenAs::Itself => own,
            SeenAs::PartsOfAll => all_parts(own, self.own_type(b), b.chips),
            SeenAs::InStep(part, step) => in_step(
                step.sizes(),
                step_arrays(b, step.operands),
                part,
            ),
            SeenAs::InGroup(n) => inside_group(b, n),
            // The value alone does not say what such a node is: the walk's list does
            // (`node_meaning`).
            SeenAs::ForSome(_) => arbitrary(),
        }
    }
}

/// The walk's list has the value that is named, in the shape that it is named with.
pub(crate) open spec fn is_listed_value(who: WhoHasWhat, n: SomeSeen) -> bool {
    &&& n.by < who.some@.len() && who.some@[n.by as int].items == n.items
    &&& who.some@[n.by as int].long == n.long && may_be_for_some(who.some@[n.by as int].of)
}

/// The node is a join of what all chips have of a value for some items, so every chip has it.
pub(crate) open spec fn is_joined_value(who: WhoHasWhat, at: ValueSeen) -> bool {
    match at.of {
        SeenAs::ForSome(n) => n.by < who.some@.len() && joins_of(who.some@[n.by as int]) is Some,
        _ => false,
    }
}

/// **What the node at `at` is**, by the module's values and the walk's word.
pub(crate) open spec fn node_meaning(
    b: ModuleValues,
    who: WhoHasWhat,
    at: ValueSeen,
) -> HloMeaning {
    match at.of {
        SeenAs::ForSome(n) => full_of(who.some@, b, n.by as int),
        _ => at.meaning(b),
    }
}

/// The module as a program for the contract, with the nodes where the walk says: what the proofs of
/// a unit speak of.
pub(crate) open spec fn lowered(
    f: NotedModule,
    k: KernelContract,
    sem: Sem,
    rd: ByteReading,
    ops: Seq<RegisteredSpecWire>,
    who: WhoHasWhat,
) -> Lowered {
    Lowered {
        p: f.it().program(),
        k,
        sem,
        rd,
        ops,
        nodes: who.nodes@.map_values(
            |n: NodeSeen| NodePlace { chip: n.chip as int, m: node_meaning(f.values(), who, n.at) },
        ),
    }
}

// ---------------------------------------------------------------- What the check promises
/// **The pinned kernels gave what their statements say.** A condition of the check's promise, one
/// statement a note that names a kernel. The attention's names one.
#[verifier::opaque]
pub(crate) open spec fn kernels_keep(notes: Seq<LoweringNote>, rd: ByteReading) -> bool {
    forall|n: int| 0 <= n < notes.len() ==> (#[trigger] notes[n]).asks(rd)
}

/// Some note says that rows are drawn.
pub(crate) open spec fn rows_are_drawn(notes: Seq<LoweringNote>) -> bool {
    exists|n: int| 0 <= n < notes.len() && (#[trigger] notes[n]).draws()
}

/// **The module meets the contract**, for each model and each reading of bytes that the plan's
/// tables stand for, if the pinned kernels keep to their statements; and, of a unit that draws
/// tokens, if an f32 is read as its format is. And the event may write every
/// byte of each new result, which the backend asks beside it. It is what [`refusals`] promises
/// where it has none.
///
/// **A program in which a node reads a token that another one draws is refused by name**: the
/// statement leaves out a token that the operator does not accept (`may_be_asked`), and so all
/// that stands behind it. What a node chose otherwise, a row's experts, has to be a choice that
/// its operator accepts, and each reader is right for it.
pub closed spec fn unit_is_right(
    f: NotedModule,
    c: ContractWire,
    ops: Seq<RegisteredSpecWire>,
    codecs: Seq<RegisteredSpecWire>,
) -> bool {
    let (p, k) = (f.it().program(), read_contract(c));
    forall|sem: Sem, rd: ByteReading| #[trigger]
        reads_the_tables(sem, rd, ops, codecs) && kernels_keep(f.noted(), rd) && (rows_are_drawn(
            f.noted(),
        ) ==> f32_is_its_format(rd)) ==> meets_unit(p, k, sem, rd, ops) && new_named_whole(p, k)
}

/// **What each part shows is enough.**
pub(crate) proof fn theorem_checked(u: Lowered)
    requires
        one_launch(u.k) && u.rd.codecs == u.sem.codecs,
        nodes_shown(u) && outputs_shown(u) && copies_shown(u) && bytes_shown(u) && draws_shown(u),
        leaves_its_facts(u.p, u.k, u.rd),
    ensures
        meets_unit(u.p, u.k, u.sem, u.rd, u.ops),
        new_named_whole(u.p, u.k),
{
    assert(new_named_whole(u.p, u.k)) by {
        reveal(bytes_shown);
        lemma_new_named_whole(any_floats(u.p, u.k, u.rd));
    }
    reveal(nodes_shown);
    assert(bytes_right(u.p, u.k, u.rd)) by {
        reveal(bytes_shown);
        theorem_bytes(any_floats(u.p, u.k, u.rd));
    }
    assert(u.outputs_owed()) by {
        reveal(Lowered::outputs_owed);
        assert forall|o: int| 0 <= o < u.k.outputs.len() implies #[trigger] u.output_owed(o) by {
            if copy_source(u.k, o) < 0 {
                reveal(outputs_shown);
            } else {
                reveal(copies_shown);
                assert(crate::proofs::copies::output_copied(u, o));
                lemma_output_copied(u, o);
            }
        }
    }
    reveal(draws_shown);
    theorem_unit(u);
}

// ---------------------------------------------------------------- The check
/// Why the check says no, and of what.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum Unchecked {
    /// Of the whole unit.
    Unit(No),
    /// Of this node of the body.
    Node(usize, No),
    /// Of this output.
    Output(usize, No),
    /// Of what this result has beside the outputs.
    Rest(usize, No),
    /// Of this fact that the contract promises of the memory afterwards.
    Fact(usize, No),
}

/// What the check has shown of output `o` once it takes it.
spec fn output_taken(
    f: NotedModule,
    c: ContractWire,
    tables: Tables,
    who: WhoHasWhat,
    o: int,
) -> bool {
    match c.outputs@[o].source {
        OperandWire::Input(p) => p < c.inputs@.len() && forall|u: UnitBytes, n: int|
            u.p == f.it().program() && u.k == read_contract(c) && 0 <= n < u.k.outputs.len()
                && #[trigger] u.k.outputs[n] == read_output(c.outputs@[o]) && copy_source(u.k, n)
                == p ==> copy_is_right(u, n),
        _ => output_right(f, c, tables, who, o),
    }
}

/// And of what result `g` has beside them.
spec fn rest_taken(f: NotedModule, c: ContractWire, g: int) -> bool {
    forall|u: UnitBytes|
        u.p == f.it().program() && u.k == read_contract(c) && kernels_keep(f.noted(), u.rd)
            ==> #[trigger] result_rests(u, g)
}

/// **Everything that the check has against a module. If that is nothing, the module meets its
/// contract** (`unit_is_right`).
#[must_use]
#[allow(clippy::ptr_arg, reason = "the statements read the list")]
pub fn refusals(
    f: &NotedModule,
    contract: &ContractWire,
    ops: &[RegisteredSpecWire],
    codecs: &Vec<RegisteredSpecWire>,
    who: &WhoHasWhat,
) -> (r: Vec<Unchecked>)
    ensures
        r@.len() == 0 ==> unit_is_right(*f, *contract, ops@, codecs@),
{
    let mut all: Vec<Unchecked> = Vec::new();
    if contract.events.len() != 1 {
        all.push(Unchecked::Unit("it is not one event"));
        return all;
    }
    let event = &contract.events[0];
    if event.launches.len() != 1 {
        all.push(Unchecked::Unit("it is not one launch"));
        return all;
    }
    if !has_one_row_each(codecs) {
        all.push(Unchecked::Unit("two rows of the table of codecs are of one format"));
        return all;
    }
    if who.nodes.len() != contract.body.len() {
        all.push(Unchecked::Unit("a walk over another number of nodes"));
        return all;
    }
    let (module, notes) = (f.module(), f.notes());
    let steps = Steps::of(module, f.types().as_slice());
    // Whatever reads a value that the text makes for some items goes by this.
    if let Err((_, why)) = check_some(f, &steps, who.some.as_slice()) {
        all.push(Unchecked::Unit(why));
        return all;
    }
    proof {
        reveal(all_some_right);
    }
    let asked = Asked { contract, launch: &event.launches[0], facts: &event.int_pre, codecs, ops };
    let nodes = NodesAsked { asked, ops, f, steps: &steps, who };
    let refused = check_body(nodes);
    let mut b: usize = 0;
    while b < refused.len()
        invariant
            b <= refused@.len() && all@.len() >= b,
        decreases refused@.len() - b,
    {
        all.push(Unchecked::Node(refused[b].0, refused[b].1));
        b += 1;
    }
    let choices = check_choices(contract, ops);
    if let Err((b, why)) = choices {
        all.push(Unchecked::Node(b, why));
    }
    let results = match results(asked, module, &steps) {
        Ok(results) => results,
        Err(why) => {
            all.push(Unchecked::Unit(why));
            return all;
        },
    };
    let ghost (it, c) = (*f, *contract);
    let mut o: usize = 0;
    while o < contract.outputs.len()
        invariant
            o <= contract.outputs@.len() && it == *f && c == *contract,
            asked.right() && asked.contract == contract && asked.codecs == codecs && asked.ops@
                == ops@,
            steps.right() && steps.it() == *module && *module == f.it() && steps.values()
                == f.values(),
            who.nodes@.len() == contract.body@.len() && all_some_right(*who, f.values()),
            are_left(steps, read_launch(*asked.launch), results@),
            all@.len() == 0 ==> refused@.len() == 0 && choices is Ok,
            all@.len() == 0 ==> forall|k: int|
                0 <= k < o ==> #[trigger] output_taken(it, c, (codecs@, ops@), *who, k),
        decreases contract.outputs@.len() - o,
    {
        let output = &contract.outputs[o];
        let shown = match &output.source {
            OperandWire::Input(p) => if *p < contract.inputs.len() as u64 {
                check_copy(asked, (module, &steps), &results, (output, *p))
            } else {
                Err("a port that the contract has not")
            },
            _ => check_output(asked, (f, &steps), who, results.as_slice(), o),
        };
        match shown {
            Ok(()) => {
                assert(output_taken(it, c, (codecs@, ops@), *who, o as int));
            },
            Err(why) => all.push(Unchecked::Output(o, why)),
        }
        o += 1;
    }
    let mut g: usize = 0;
    while g < results.len()
        invariant
            g <= results@.len() && it == *f && c == *contract,
            asked.right() && asked.contract == contract && asked.codecs == codecs && asked.ops@
                == ops@,
            steps.right() && steps.it() == *module && *module == f.it() && steps.values()
                == f.values(),
            *event == contract.events@[0],
            all_hold(notes@, f.values()) && notes@ == it.noted(),
            are_left(steps, read_launch(*asked.launch), results@),
            all@.len() == 0 ==> refused@.len() == 0 && choices is Ok,
            all@.len() == 0 ==> forall|k: int|
                0 <= k < contract.outputs@.len() ==> #[trigger] output_taken(
                    it,
                    c,
                    (codecs@, ops@),
                    *who,
                    k,
                ),
            all@.len() == 0 ==> forall|k: int| 0 <= k < g ==> #[trigger] rest_taken(it, c, k),
        decreases results@.len() - g,
    {
        match check_rest(asked, (module, &steps, notes), &event.writes, &results[g]) {
            Ok(()) => {
                proof {
                    asked.lemma_reads();
                    let left = results@[g as int];
                    assert(rest_taken(it, c, g as int)) by {
                        assert forall|u: UnitBytes|
                            u.p == it.it().program() && u.k == read_contract(c) && kernels_keep(
                                it.noted(),
                                u.rd,
                            ) implies #[trigger] result_rests(u, g as int) by {
                            assert(is_left(
                                *module,
                                steps.kept_types(),
                                launch_of(u.k),
                                g as int,
                                left,
                            ));
                        }
                    }
                }
            },
            Err(why) => all.push(Unchecked::Rest(g, why)),
        }
        g += 1;
    }
    let facts = check_facts(asked, f, &steps, &results);
    let mut k: usize = 0;
    let ghost before = all@.len();
    while k < facts.len()
        invariant
            k <= facts@.len() && all@.len() == before + k,
        decreases facts@.len() - k,
    {
        all.push(Unchecked::Fact(facts[k].0, facts[k].1));
        k += 1;
    }
    let settled = check_settled(contract, ops, f, who);
    if let Err((b, why)) = settled {
        all.push(Unchecked::Node(b, why));
    }
    proof {
        if all@.len() == 0 {
            steps.lemma_right();
            let k = read_contract(c);
            let p = it.it().program();
            assert(all_facts_left(it, c));
            assert forall|sem: Sem, rd: ByteReading| #[trigger]
                reads_the_tables(sem, rd, ops@, codecs@) && kernels_keep(it.noted(), rd) && (
                rows_are_drawn(it.noted()) ==> f32_is_its_format(rd)) implies meets_unit(
                p,
                k,
                sem,
                rd,
                ops@,
            ) && new_named_whole(p, k) by {
                assert(leaves_its_facts(p, k, rd));
                lemma_taken(nodes.held(), codecs@, results@.len() as int, sem, rd);
            }
        }
    }
    all
}

/// **All parts taken, the unit meets its contract**, for one model and one reading of bytes.
proof fn lemma_taken(
    h: HeldAgainst,
    codecs: Seq<RegisteredSpecWire>,
    results: int,
    sem: Sem,
    rd: ByteReading,
)
    requires
        h.f.it().right() && h.codecs == codecs,
        h.c.events@.len() == 1 && h.c.events@[0].launches@.len() == 1,
        h.who.nodes@.len() == h.c.body@.len(),
        body_right(h),
        all_settled(h.c, h.ops, h.f.noted(), h.who),
        results == h.f.it().gives@.len(),
        forall|o: int|
            0 <= o < h.c.outputs@.len() ==> #[trigger] output_taken(
                h.f,
                h.c,
                (codecs, h.ops),
                h.who,
                o,
            ),
        forall|g: int| 0 <= g < results ==> #[trigger] rest_taken(h.f, h.c, g),
        reads_the_tables(sem, rd, h.ops, codecs) && kernels_keep(h.f.noted(), rd),
        rows_are_drawn(h.f.noted()) ==> f32_is_its_format(rd),
        leaves_its_facts(h.f.it().program(), read_contract(h.c), rd),
    ensures
        meets_unit(h.f.it().program(), read_contract(h.c), sem, rd, h.ops),
        new_named_whole(h.f.it().program(), read_contract(h.c)),
{
    reveal(read_operand);
    let (f, c) = (h.f, h.c);
    let (p, k) = (f.it().program(), read_contract(c));
    let u = lowered(f, k, sem, rd, h.ops, h.who);
    let tables = (codecs, h.ops);
    reveal(reads_the_tables);
    assert(h.is_unit(u)) by {
        reveal(HeldAgainst::is_unit);
    }
    reveal(body_right);
    assert(nodes_shown(u) && joins_everywhere(u, f.noted(), h.who));
    assert forall|o: int|
        0 <= o < c.outputs@.len() && !((
        #[trigger] c.outputs@[o]).source is Input) implies output_right(f, c, tables, h.who, o) by {
        assert(output_taken(f, c, tables, h.who, o));
    }
    lemma_outputs_shown(f, c, tables, h.who, u);
    assert forall|b: int, o: int|
        0 <= b < c.body@.len() && drawn_by_note(f.noted(), h.who, b) && 0 <= o < u.k.outputs.len()
            && u.k.outputs[o].source == Operand::Body(b as nat) implies #[trigger] told(
        u,
        b,
        o,
    ) by {
        lemma_draw_told(f, c, tables, h.who, u, b);
        assert(u.output_tells(o));
    }
    assert forall|b: int|
        0 <= b < c.body@.len() && drawn_by_note(
            f.noted(),
            h.who,
            b,
        ) implies #[trigger] u.always_known(b) by {
        reveal(draws_known);
        assert(h.is_drawn(b));
    }
    lemma_draws_shown(u, h.c, h.ops, (f.noted(), h.who));
    reveal(read_contract);
    assert forall|g: int| 0 <= g < u.p.gives.len() implies #[trigger] result_rests(
        any_floats(u.p, u.k, u.rd),
        g,
    ) by {
        assert(rest_taken(f, c, g));
    }
    assert forall|o: int|
        0 <= o < u.k.outputs.len() && #[trigger] copy_source(u.k, o) >= 0 implies copy_source(
        u.k,
        o,
    ) < u.k.inputs.len() && copy_is_right(any_floats(u.p, u.k, u.rd), o) && copy_is_right(
        exact_bytes(u),
        o,
    ) by {
        assert(output_taken(f, c, tables, h.who, o));
        assert(u.k.outputs[o] == read_output(c.outputs@[o]));
    }
    lemma_shown(u, f.it());
    assert(one_launch(u.k)) by {
        assert(u.k.events.len() == 1 && u.k.events[0] == read_event(c.events@[0]));
        reveal(read_event);
    }
    theorem_checked(u);
}

} // verus!
