//! **The settings of a row that draws leave it a token** (`check_settings`): the contract asks of
//! each launch that the bits of every item's top-p lie from 1 to those of 1.0, and that those of
//! its min-p are at most those of 1.0. The sentence about a drawn token speaks of such rows alone
//! (`proofs::drawn`), and the operator has a token for each of them.
//!
//! A sampler whose contract lacks one of the two is refused by the name of what is missing. Where
//! nobody draws, nothing is asked of the two ([`super::cold`]).
use super::asked::{Asked, No};
use super::held::NodesAsked;
#[cfg(verus_keep_ghost)]
use super::held::lemma_unit;
use super::named::{find_words, is_said, Side};
#[cfg(verus_keep_ghost)]
use super::named::{facts_keep, is_counted, is_item_word, is_kept, lemma_number_there, ItemWords};
#[cfg(verus_keep_ghost)]
use super::tables::reads_codecs;
#[cfg(verus_keep_ghost)]
use crate::compose::dense::Columns;
use crate::ir::Element;
#[cfg(verus_keep_ghost)]
use crate::meaning::{border::*, unit::*, wire::*};
#[cfg(verus_keep_ghost)]
use crate::proofs::{chosen::leaves_a_token, compose::*};
use coral_plan_schema::data::{ContractWire, OperandWire};
#[cfg(verus_keep_ghost)]
use coral_plan_schema::data::{PortWire, RegisteredSpecWire};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
use vstd::prelude::*;

verus! {

/// How many words a row of settings has.
const WORDS: u64 = 7;

/// Which of them is top-p.
const TOP_P: i64 = 2;

/// Which of them is min-p.
const MIN_P: i64 = 3;

/// One more than the bits of the f32 1.0.
const PAST_ONE: u64 = 0x3F80_0001;

/// The settings that each item has at port `p` leave it a token.
#[verifier::opaque]
pub(crate) open spec fn all_leave_a_token(u: Lowered, p: int) -> bool {
    forall|r: ProgramLaunch, i: int|
        u.happened(r) && #[trigger] u.item(r, i) ==> {
            let ts = port_tensors(u.sem.codecs, r.m0, r.args, u.k.inputs[p], i);
            ts is Some && ts->0.len() == 1 && leaves_a_token(ts->0[0])
        }
}

/// The settings of node `b`, its second operand, are such a port.
pub(crate) open spec fn has_full_settings(u: Lowered, b: int) -> bool {
    &&& u.k.body[b].args.len() == 3
    &&& u.k.body[b].args[1] matches Operand::Input(p) && p < u.k.inputs.len() && all_leave_a_token(
        u,
        p as int,
    )
}

/// The port that node `b` takes its settings from.
pub(crate) fn settings_port(c: &ContractWire, b: usize) -> (r: Result<usize, No>)
    requires
        b < c.body@.len(),
    ensures
        r matches Ok(p) ==> p < c.inputs@.len() && c.body@[b as int].args@.len() == 3
            && c.body@[b as int].args@[1] == OperandWire::Input(p as u64),
{
    let args = &c.body[b].args;
    if args.len() != 3 {
        return Err("another number of operands than the node has");
    }
    let p = match &args[1] {
        OperandWire::Input(p) => *p,
        _ => return Err("a token's choice, and settings that are no port"),
    };
    if p >= c.inputs.len() as u64 {
        return Err("a port that the contract has not");
    }
    Ok(p as usize)
}

/// What a unit has of its contract: port `p`, the items, and what its launch is asked.
proof fn lemma_of_contract(x: NodesAsked<'_>, u: Lowered, p: int)
    requires
        x.right() && x.held().is_unit(u) && 0 <= p < x.asked.contract.inputs@.len(),
    ensures
        u.k.inputs.len() == x.asked.contract.inputs@.len(),
        u.k.inputs[p] == read_port(x.asked.contract.inputs@[p]),
        u.k.items == read_affine(x.asked.contract.items),
        u.k.events[0].int_pre == read_asserts(x.asked.contract.events@[0].int_pre@),
        u.rd.codecs == u.sem.codecs && reads_codecs(u.rd, x.asked.codecs@),
{
    lemma_unit(x.held(), u);
    x.asked.lemma_reads();
    reveal(read_contract);
}

/// **What each launch gives of an item**: the facts hold, the item is one of those that the
/// contract counts, and port `p` has numbers for it.
pub(super) proof fn lemma_item_facts(
    x: NodesAsked<'_>,
    u: Lowered,
    p: int,
    r: ProgramLaunch,
    i: int,
)
    requires
        x.right() && x.held().is_unit(u) && 0 <= p < x.asked.contract.inputs@.len(),
        x.asked.contract.items.words@.len() == 0,
        u.happened(r) && u.item(r, i),
    ensures
        u.k.inputs[p] == read_port(x.asked.contract.inputs@[p]),
        u.rd.codecs == u.sem.codecs && reads_codecs(u.rd, x.asked.codecs@),
        ints_hold(read_asserts(x.asked.contract.events@[0].int_pre@), r.m0, r.args),
        is_counted(read_linear(x.asked.contract.items.linear), r.args, i),
        port_tensors(u.rd.codecs, r.m0, r.args, u.k.inputs[p], i) is Some,
{
    lemma_of_contract(x, u, p);
    assert(ints_hold(u.k.events[0].int_pre, r.m0, r.args)) by {
        reveal(Lowered::happened);
    }
    assert(is_counted(read_linear(x.asked.contract.items.linear), r.args, i)) by {
        reveal_with_fuel(sum_words, 1);
        assert(u.k.items.words.len() == 0);
    }
}

/// Operand 1 of node `b` is port `p`, in each unit that this is.
pub(crate) proof fn lemma_settings_operand(x: NodesAsked<'_>, u: Lowered, b: int, p: u64)
    requires
        x.right() && x.held().is_unit(u) && 0 <= b < x.asked.contract.body@.len(),
        x.asked.contract.body@[b].args@.len() == 3,
        x.asked.contract.body@[b].args@[1] == OperandWire::Input(p),
        p < x.asked.contract.inputs@.len(),
    ensures
        u.k.body[b].args.len() == 3 && u.k.body[b].args[1] == Operand::Input(p as nat),
        p < u.k.inputs.len(),
{
    reveal(read_operand);
    lemma_unit(x.held(), u);
    assert(u.k.body[b] == read_body_node(x.asked.contract.body@[b]));
}

/// The numbers that the contract has of item `i` at such a port.
proof fn lemma_settings(
    c: ContractWire,
    codecs: Seq<RegisteredSpecWire>,
    p: PortWire,
    w: ItemWords,
    of: (Columns, Element),
    rd: ByteReading,
    at: (Mem, Args, int),
)
    requires
        is_item_word(c, codecs, p, w, of) && reads_codecs(rd, codecs),
        of.1 is U32 && of.0.count == WORDS && w.first + WORDS <= i64::MAX,
        facts_keep(c, w.behind(TOP_P as int), Side::Least(1)),
        facts_keep(c, w.behind(TOP_P as int), Side::Below(PAST_ONE)),
        facts_keep(c, w.behind(MIN_P as int), Side::Below(PAST_ONE)),
        ints_hold(read_asserts(c.events@[0].int_pre@), at.0, at.1),
        is_counted(read_linear(c.items.linear), at.1, at.2),
        port_tensors(rd.codecs, at.0, at.1, read_port(p), at.2) is Some,
    ensures
        ({
            let ts = port_tensors(rd.codecs, at.0, at.1, read_port(p), at.2)->0;
            ts.len() == 1 && leaves_a_token(ts[0])
        }),
{
    let ((m, args, i), items) = (at, read_linear(c.items.linear));
    let (share, least) = (w.behind(TOP_P as int), w.behind(MIN_P as int));
    assert(share.value(m, args, i) matches Some(n) && 1 <= n < PAST_ONE) by {
        assert(is_kept(share, items, Side::Least(1), m, args));
        assert(is_kept(share, items, Side::Below(PAST_ONE), m, args));
        assert(Side::Least(1).of(share.value(m, args, i)->0));
        assert(Side::Below(PAST_ONE).of(share.value(m, args, i)->0));
    }
    assert(least.value(m, args, i) matches Some(n) && n < PAST_ONE) by {
        assert(is_kept(least, items, Side::Below(PAST_ONE), m, args));
        assert(Side::Below(PAST_ONE).of(least.value(m, args, i)->0));
    }
    let ts = port_tensors(rd.codecs, m, args, read_port(p), i)->0;
    // Word 0 says that there is one row, of seven.
    lemma_number_there((c, codecs), p, w, of, rd, 0, at);
    assert forall|q: int| 0 <= q < WORDS implies 0real <= #[trigger] ts[0][q] < 4294967296real by {
        lemma_number_there((c, codecs), p, w, of, rd, q, at);
    }
    lemma_number_there((c, codecs), p, w, of, rd, TOP_P as int, at);
    lemma_number_there((c, codecs), p, w, of, rd, MIN_P as int, at);
}

/// **So each launch of the unit leaves every item a token**, by what was found of port `p`.
proof fn lemma_all_leave(
    x: NodesAsked<'_>,
    u: Lowered,
    p: int,
    w: ItemWords,
    of: (Columns, Element),
)
    requires
        x.right() && x.held().is_unit(u) && 0 <= p < x.asked.contract.inputs@.len(),
        is_item_word(*x.asked.contract, x.asked.codecs@, x.asked.contract.inputs@[p], w, of),
        of.1 is U32 && of.0.count == WORDS && w.first + WORDS <= i64::MAX,
        facts_keep(*x.asked.contract, w.behind(TOP_P as int), Side::Least(1)),
        facts_keep(*x.asked.contract, w.behind(TOP_P as int), Side::Below(PAST_ONE)),
        facts_keep(*x.asked.contract, w.behind(MIN_P as int), Side::Below(PAST_ONE)),
    ensures
        all_leave_a_token(u, p),
{
    let (c, port) = (*x.asked.contract, x.asked.contract.inputs@[p]);
    reveal(all_leave_a_token);
    assert forall|r: ProgramLaunch, i: int| u.happened(r) && #[trigger] u.item(r, i) implies {
        let ts = port_tensors(u.sem.codecs, r.m0, r.args, u.k.inputs[p], i);
        ts is Some && ts->0.len() == 1 && leaves_a_token(ts->0[0])
    } by {
        lemma_item_facts(x, u, p, r, i);
        assert(port_tensors(u.rd.codecs, r.m0, r.args, read_port(port), i) is Some);
        lemma_settings(c, x.asked.codecs@, port, w, of, u.rd, (r.m0, r.args, i));
    }
}

/// **Whether the contract asks that the settings of node `b` leave each item a token**, in each
/// launch: top-p above 0 and at most 1, and min-p at most 1.
pub(crate) fn check_settings(x: NodesAsked<'_>, b: usize) -> (r: Result<(), No>)
    requires
        x.right() && b < x.who.nodes@.len(),
    ensures
        r is Ok ==> forall|u: Lowered| #[trigger]
            x.held().is_unit(u) ==> has_full_settings(u, b as int),
{
    let asked: Asked<'_> = x.asked;
    let p = settings_port(asked.contract, b)?;
    let port = &asked.contract.inputs[p];
    let (w, c, e) = find_words(asked, port)?;
    if !matches!(e, Element::U32) || c.count != WORDS {
        return Err("a token is drawn, and its settings are not seven words of 32 bits");
    }
    let past = "a token is drawn, and its settings lie past every place";
    if w.words_behind(WORDS as i64).is_none() {
        return Err(past);
    }
    let Some(share) = w.words_behind(TOP_P) else {
        return Err(past);
    };
    let Some(least) = w.words_behind(MIN_P) else {
        return Err(past);
    };
    let items = &asked.contract.items.linear;
    if !is_said(asked.facts, &share, items, Side::Least(1)) {
        return Err("a token is drawn, and the contract does not say that top-p is above 0");
    }
    if !is_said(asked.facts, &share, items, Side::Below(PAST_ONE)) {
        return Err("a token is drawn, and the contract does not say that top-p is at most 1");
    }
    if !is_said(asked.facts, &least, items, Side::Below(PAST_ONE)) {
        return Err("a token is drawn, and the contract does not say that min-p is at most 1");
    }
    proof {
        let (h, k) = (x.held(), *asked.contract);
        assert(facts_keep(k, share, Side::Least(1)) && facts_keep(k, share, Side::Below(PAST_ONE))
            && facts_keep(k, least, Side::Below(PAST_ONE)));
        assert forall|u: Lowered| #[trigger] h.is_unit(u) implies has_full_settings(
            u,
            b as int,
        ) by {
            lemma_settings_operand(x, u, b as int, p as u64);
            lemma_all_leave(x, u, p as int, w, (c, e));
        }
    }
    Ok(())
}

} // verus!
