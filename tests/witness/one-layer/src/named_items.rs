//! **A deployment of one unit whose operand takes values of other items of its call**
//! (`operands_within` of coral-spec, where it bites).
//!
//! **The example.** The unit runs two batch tokens as items 0 and 1. Body node 1 reads as an
//! attention does: the entries that the same call made for its request, up to the reader
//! (`Operand::Extended` with `up_to_reader`). A table has an `i32` word for each item: the item at
//! which the item's request begins. The port shows no stored entry. So item `i` takes the values of
//! the items from its word on up to `i`.
//!
//! - The contract asks that no word is below 0. With that, no operand names an item that is not of
//!   the call (`lemma_items_named_well`).
//! - A call with both words 0 can happen, and in it item 1 takes the value of item 0
//!   (`lemma_takes_the_item_before`). So the clause is not true for want of a call, nor for want of
//!   another item's value.
//! - Without what the contract asks, the same deployment is refused: a call whose words are -1 can
//!   happen, and item 1 would take a value of item -1 (`lemma_control_nothing_asked`).
//!
//! It speaks of that one clause alone. Whether a GPU's kernel meets the contract, and the other
//! checks of a deployment, are not asked here. Neither the clause nor a call reads the reference
//! graph, the certificate or the port's view, so the statements hold for any (`Rest`).
#[cfg(verus_keep_ghost)]
use coral_spec::execution::item_isolation::{
    invocation_addresses_apart, item_takes_from, operand_within, operands_within, plan_runs,
    run_can_call,
};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::calls_ran::{entry_fact, entry_int_pre_holds};
use coral_spec::execution::memory::View;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::no_codecs;
use coral_spec::model::graph::OperatorGraph;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::*;
use coral_spec::optimization::rewrite::RewriteCert;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::kernel_contract::lemma_up_to_reader;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- The example
/// What a deployment has beside that which the clause and a call read.
pub ghost struct Rest {
    /// The reference graph.
    pub graph: OperatorGraph,
    /// The certificate.
    pub cert: RewriteCert,
    /// Where the port's entries lie.
    pub view: View,
}

/// `c + s * item`.
spec fn of_item(c: int, s: int) -> Linear {
    Linear { constant: c, terms: seq![(s, Var::Dim(DimId(0)))], stride_terms: Seq::empty() }
}

/// The number `c`.
spec fn number(c: int) -> Linear {
    Linear { constant: c, terms: Seq::empty(), stride_terms: Seq::empty() }
}

/// A number that reads no word of a table.
spec fn plain(l: Linear) -> Affine {
    Affine { linear: l, words: Seq::empty() }
}

/// The word of the reader: the item at which its request begins.
spec fn begins() -> Word {
    Word { buffer: BufferId(0), index: of_item(0, 1), kind: WordKind::I32 }
}

/// What the contract asks: no request begins before the call's first item.
spec fn begins_in_the_call() -> MemAssert {
    MemAssert::AllHold {
        rank: 1,
        bounds: seq![number(2)],
        guards: Seq::empty(),
        conclusion: Affine { linear: number(0), words: seq![(1int, begins())] },
    }
}

/// The entries of the reader's request, up to the reader: `item + 1 - begins` of them.
spec fn own_entries() -> Operand {
    Operand::Extended {
        init: 0,
        body: 0,
        count: Affine { linear: of_item(1, 1), words: seq![(-1int, begins())] },
        own: up_to_reader(),
    }
}

/// The unit's contract, which asks for `facts`. Body node 0 makes an entry, body node 1 reads them.
spec fn contract(view: View, facts: Seq<MemAssert>) -> KernelContract {
    KernelContract {
        events: seq![
            AtomicEvent {
                launches: Seq::empty(),
                preds: Seq::empty(),
                reads: Seq::empty(),
                writes: Seq::empty(),
                int_pre: facts,
                int_post: Seq::empty(),
            },
        ],
        items: plain(number(2)),
        inputs: seq![
            Port {
                view,
                members: plain(number(0)),
                zero: Seq::empty(),
                mirror: None,
                pin: no_pin(),
            },
        ],
        body: seq![
            BodyNode { op: OpId(0), args: Seq::empty(), len: plain(number(1)) },
            BodyNode { op: OpId(1), args: seq![own_entries()], len: plain(number(1)) },
        ],
        outputs: Seq::empty(),
    }
}

/// The plan's one buffer, the table: eight bytes of device 1.
spec fn frame() -> ArgFrame {
    ArgFrame {
        params: IMap::empty(),
        allocs: IMap::empty().insert(
            AllocId(0),
            AllocFrame { device: DeviceId(1), tiles: seq![number(8)] },
        ),
        buffers: IMap::empty().insert(
            BufferId(0),
            BufferFrame { alloc: AllocId(0), first: 0, count: 1 },
        ),
    }
}

/// The unit, bound to no node: neither the clause nor a call reads its binding.
spec fn the_unit() -> Unit {
    Unit {
        contract: ContractId(0),
        binding: Binding {
            body_nodes: Seq::empty(),
            item_group: plain(number(0)),
            item_index: plain(of_item(0, 1)),
            inputs: Seq::empty(),
            outputs: Seq::empty(),
        },
        stream: 0,
    }
}

/// **One plan with one unit**, on one device beside its host.
pub closed spec fn deployment(x: Rest, facts: Seq<MemAssert>) -> Deployment {
    Deployment {
        reference_graph: x.graph,
        cert: x.cert,
        contracts: IMap::empty().insert(ContractId(0), contract(x.view, facts)),
        plans: seq![
            ExecutionPlan {
                units: seq![the_unit()],
                streams: 1,
                sync: ISet::empty(),
                entry: Seq::empty(),
                exit: Seq::empty(),
                frame: frame(),
            },
        ],
        devices: seq![
            DeviceInfo { node: 0, kind: DeviceKind::Host, ordinal: 0 },
            DeviceInfo { node: 0, kind: DeviceKind::Device { backend: Seq::empty() }, ordinal: 0 },
        ],
    }
}

/// The example's contract asks for its bound.
pub closed spec fn bounded(x: Rest) -> Deployment {
    deployment(x, seq![begins_in_the_call()])
}

/// The call's arguments: the table lies at address 0.
spec fn args() -> Args {
    Args {
        ints: IMap::empty(),
        base: IMap::empty().insert(BufferId(0), Addr { device: DeviceId(1), offset: 0 }),
    }
}

/// A memory in which each byte is `b`.
// verus-lint: allow(bytes): the words of one table
spec fn filled(b: u8) -> Mem {
    Mem { bytes: IMap::new(|a: Addr| true, |a: Addr| b) }
}

/// The reader's word at item `i`, if it has a value that is not below 0.
spec fn begins_well(m: Mem, a: Args, i: int) -> bool {
    word_value(m, a, seq![i], begins()) matches Some(w) && w >= 0
}

/// The deployment has one plan, and it runs one contract.
proof fn lemma_shape(x: Rest, facts: Seq<MemAssert>)
    ensures
        ({
            let d = deployment(x, facts);
            &&& d.plans.len() == 1 && d.plans[0].units.len() == 1 && d.plans[0].frame == frame()
            &&& plan_unit(d, 0, 0) == the_unit()
            &&& d.contracts[ContractId(0)] == contract(x.view, facts)
            &&& forall|at: (nat, ContractId)|
                at.0 < 1 ==> #[trigger] plan_runs(d, at) == (at.1 == ContractId(0))
        }),
{
    let d = deployment(x, facts);
    assert(d.plans[0].units == seq![the_unit()]);
    assert forall|at: (nat, ContractId)| at.0 < 1 implies #[trigger] plan_runs(d, at) == (at.1
        == ContractId(0)) by {
        reveal(plan_runs);
        assert(at.0 == 0 && plan_unit(d, at.0, 0) == the_unit());
        if plan_runs(d, at) {
            let u = choose|u: int|
                0 <= u < d.plans[at.0 as int].units.len() && (#[trigger] plan_unit(
                    d,
                    at.0,
                    u,
                )).contract == at.1;
            assert(u == 0);
        }
    }
}

// ---------------------------------------------------------------- What its words are worth
/// The linear parts.
proof fn lemma_linear(a: Args, pt: Point)
    ensures
        forall|c: int| #[trigger] eval_linear(a, pt, number(c)) == Some(c),
        pt.len() > 0 ==> forall|c: int, s: int| #[trigger]
            eval_linear(a, pt, of_item(c, s)) == Some(c + s * pt[0]),
{
    reveal_with_fuel(sum_terms, 2);
    reveal_with_fuel(sum_strides, 1);
    if pt.len() > 0 {
        assert forall|c: int, s: int| #[trigger]
            eval_linear(a, pt, of_item(c, s)) == Some(c + s * pt[0]) by {
            let l = of_item(c, s);
            assert(l.terms.len() == 1 && l.terms[0] == (s, Var::Dim(DimId(0))));
            assert(sum_terms(a, pt, l.terms, 1) == Some(0 + s * pt[0]));
        }
    }
}

/// A sum of one word.
proof fn lemma_one_word(m: Mem, a: Args, pt: Point, s: int, w: Word)
    ensures
        sum_words(m, a, pt, seq![(s, w)], 1) == match word_value(m, a, pt, w) {
            Some(v) => Some(s * v),
            None => None,
        },
{
    reveal_with_fuel(sum_words, 2);
}

/// The port has one member form and no pin.
spec fn plain_port(k: KernelContract) -> bool {
    k.inputs[0].members == plain(number(0)) && k.inputs[0].pin == no_pin()
}

/// How many entries the operand has at item `i`: from the word's item up to `i`.
proof fn lemma_how_many(m: Mem, a: Args, k: KernelContract, i: int)
    requires
        plain_port(k),
    ensures
        carry_eval(m, a, k, 0, own_entries()->Extended_count, i) == match word_value(
            m,
            a,
            seq![i],
            begins(),
        ) {
            Some(w) => Some(i + 1 - w),
            None => None,
        },
{
    let (pt, c) = (seq![i], own_entries()->Extended_count);
    lemma_no_pin();
    reveal(carry_eval);
    lemma_linear(a, pt);
    assert(eval_linear(a, pt, c.linear) == Some(1 + 1 * i));
    lemma_one_word(m, a, pt, -1, begins());
    assert(c.words == seq![(-1int, begins())] && c.words.len() == 1);
}

/// The port shows nothing at item `i`, and the operand's last entry is the item's own.
proof fn lemma_numbers(m: Mem, a: Args, k: KernelContract, i: int)
    requires
        plain_port(k),
    ensures
        member_count(m, a, k.inputs[0], i) == 0,
        up_to_reader().every == 1 && carry_eval(m, a, k, 0, up_to_reader().last, i) == Some(i),
{
    lemma_no_pin();
    lemma_linear(a, seq![i]);
    assert(eval_linear(a, seq![i], plain(number(0)).linear) == Some(0int));
    reveal_with_fuel(sum_words, 1);
    lemma_up_to_reader(k, a, m, 0, i);
}

/// How many items a call has.
proof fn lemma_two_items(m: Mem, a: Args, view: View, facts: Seq<MemAssert>)
    ensures
        item_count(m, a, contract(view, facts)) == 2,
{
    lemma_linear(a, Seq::empty());
    reveal_with_fuel(sum_words, 1);
}

/// What the contract's fact says at item `i`: its word is not below 0.
proof fn lemma_fact_at(m: Mem, a: Args, i: int)
    ensures
        ({
            let f = begins_in_the_call();
            &&& in_box(a, seq![i], 1, f->AllHold_bounds) == (0 <= i < 2)
            &&& guards_defined(m, a, seq![i], f->AllHold_guards)
            &&& guards_hold(m, a, seq![i], f->AllHold_guards)
            &&& (eval_affine(m, a, seq![i], f->AllHold_conclusion) matches Some(v) && v >= 0)
                == begins_well(m, a, i)
        }),
{
    let (f, pt) = (begins_in_the_call(), seq![i]);
    let c = f->AllHold_conclusion;
    lemma_linear(a, pt);
    assert(f->AllHold_bounds == seq![number(2)]);
    assert(eval_linear(a, pt, f->AllHold_bounds[0]) == Some(2int));
    assert(eval_linear(a, pt, c.linear) == Some(0int));
    lemma_one_word(m, a, pt, 1, begins());
    assert(c.words == seq![(1int, begins())] && c.words.len() == 1);
}

/// Where the contract's fact holds, the word of each item is not below 0.
proof fn lemma_fact_known(m: Mem, a: Args, i: int)
    requires
        holds(no_codecs(), m, a, IMap::empty(), begins_in_the_call(), IMap::empty()),
        0 <= i < 2,
    ensures
        begins_well(m, a, i),
{
    let (f, pt) = (begins_in_the_call(), seq![i]);
    lemma_fact_at(m, a, i);
    assert(f->AllHold_rank == 1 && in_box(a, pt, f->AllHold_rank, f->AllHold_bounds));
    assert(eval_affine(m, a, pt, f->AllHold_conclusion) matches Some(v) && v >= 0);
}

/// The fact holds, if no item's word is below 0.
proof fn lemma_fact_holds(m: Mem, a: Args)
    requires
        begins_well(m, a, 0) && begins_well(m, a, 1),
    ensures
        holds(no_codecs(), m, a, IMap::empty(), begins_in_the_call(), IMap::empty()),
{
    let f = begins_in_the_call();
    assert forall|pt: Point| #[trigger] in_box(a, pt, 1, f->AllHold_bounds) implies guards_defined(
        m,
        a,
        pt,
        f->AllHold_guards,
    ) && (eval_affine(m, a, pt, f->AllHold_conclusion) matches Some(v) && v >= 0) by {
        assert(pt =~= seq![pt[0]]);
        lemma_fact_at(m, a, pt[0]);
        assert(pt[0] == 0 || pt[0] == 1);
    }
}

// ---------------------------------------------------------------- The clause
/// **No operand of the example names an item that is not of its call**, whatever the table says
/// beside what the contract asks.
pub proof fn lemma_items_named_well(x: Rest)
    ensures
        operands_within(bounded(x)),
{
    let d = bounded(x);
    let k = contract(x.view, seq![begins_in_the_call()]);
    lemma_shape(x, seq![begins_in_the_call()]);
    reveal(operands_within);
    assert forall|at: (nat, ContractId), a: Args, m: Mem, i: int, b: int, o: int|
        #![trigger run_can_call(d, at, a, m, i), d.contracts[at.1].body[b].args[o]]
        at.0 < d.plans.len() && run_can_call(d, at, a, m, i) && 0 <= b
            < d.contracts[at.1].body.len() && 0 <= o
            < d.contracts[at.1].body[b].args.len() implies operand_within(
        d.contracts[at.1],
        a,
        m,
        d.contracts[at.1].body[b].args[o],
        i,
    ) by {
        reveal(run_can_call);
        assert(at.0 == 0 && plan_runs(d, at));
        assert(at.1 == ContractId(0) && d.contracts[at.1] == k);
        assert(b == 1 && o == 0);
        lemma_two_items(m, a, x.view, seq![begins_in_the_call()]);
        assert(holds(no_codecs(), m, a, IMap::empty(), begins_in_the_call(), IMap::empty())) by {
            reveal(entry_int_pre_holds);
            reveal(entry_fact);
            assert(k.events[0].int_pre[0] == begins_in_the_call());
        }
        lemma_fact_known(m, a, i);
        lemma_how_many(m, a, k, i);
        lemma_numbers(m, a, k, i);
        reveal(operand_within);
    }
}

// ---------------------------------------------------------------- A call that can happen
/// A word of a filled memory: 0 of zeros, -1 of bytes that are all 255.
proof fn lemma_filled(b: u8, i: int)
    requires
        b == 0 || b == 255,
    ensures
        word_value(filled(b), args(), seq![i], begins()) == Some(
            if b == 0 {
                0int
            } else {
                -1
            },
        ),
{
    lemma_linear(args(), seq![i]);
    let at = word_addr(args(), seq![i], begins())->Some_0;
    let bs = read_bytes(filled(b), at, 4)->Some_0;
    assert(bs.len() == 4 && bs[0] == b && bs[1] == b && bs[2] == b && bs[3] == b);
}

/// A run can call the unit at either item with any filled memory in which the facts hold.
proof fn lemma_can_call(x: Rest, facts: Seq<MemAssert>, b: u8, i: int)
    requires
        0 <= i < 2,
        entry_int_pre_holds(contract(x.view, facts), args(), filled(b)),
    ensures
        run_can_call(deployment(x, facts), (0, ContractId(0)), args(), filled(b), i),
{
    let (d, a, f) = (deployment(x, facts), args(), frame());
    let at = (0nat, ContractId(0));
    lemma_shape(x, facts);
    lemma_linear(a, Seq::empty());
    reveal_with_fuel(tile_offset, 2);
    let bf = f.buffers[BufferId(0)];
    assert(buffer_span(a, f, bf) == Some((0int, 8int)));
    assert(args_ok(d, 0, a));
    assert(bases_aligned(a, f, d.devices)) by {
        reveal(bases_aligned);
    }
    assert(writes_apart(d, 0, a)) by {
        reveal(writes_apart);
        assert(contract_of(d, 0, 0).events[0].writes.len() == 0);
        assert forall|q: BufferId| !#[trigger] events_write(contract_of(d, 0, 0), q) by {}
    }
    assert(invocation_addresses_apart(d, 0, a)) by {
        reveal(invocation_addresses_apart);
    }
    lemma_two_items(filled(b), a, x.view, facts);
    reveal(run_can_call);
}

/// **A call of the example can happen in which item 1 takes the value of item 0.**
pub proof fn lemma_takes_the_item_before(x: Rest) -> (call: (Args, Mem))
    ensures
        run_can_call(bounded(x), (0, ContractId(0)), call.0, call.1, 1),
        item_takes_from(bounded(x).contracts[ContractId(0)], call.0, call.1, 1, 0),
{
    let facts = seq![begins_in_the_call()];
    let (k, a, m) = (contract(x.view, facts), args(), filled(0));
    lemma_shape(x, facts);
    lemma_filled(0, 0);
    lemma_filled(0, 1);
    lemma_fact_holds(m, a);
    assert(entry_int_pre_holds(k, a, m)) by {
        reveal(entry_int_pre_holds);
    }
    lemma_can_call(x, facts, 0, 1);
    lemma_how_many(m, a, k, 1);
    lemma_numbers(m, a, k, 1);
    assert(item_takes_from(k, a, m, 1, 0)) by {
        reveal(item_takes_from);
        let o = k.body[1].args[0];
        assert(o == own_entries());
        let (init, own) = (o->Extended_init, o->Extended_own);
        let n = carry_eval(m, a, k, init, o->Extended_count, 1)->Some_0;
        let last = carry_eval(m, a, k, init, own.last, 1)->Some_0;
        assert(n == 2 && last == 1 && own.every == 1);
        assert(member_count(m, a, k.inputs[init as int], 1) == 0);
        assert(0 == extended_item(last, own.every, n, 0));
    }
    (a, m)
}

/// **Without what the contract asks, the deployment is refused**: in a call whose words are -1,
/// item 1 would take a value of item -1.
proof fn lemma_control_nothing_asked(x: Rest)
    ensures
        !operands_within(deployment(x, Seq::empty())),
{
    let (k, a, m) = (contract(x.view, Seq::empty()), args(), filled(255));
    let d = deployment(x, Seq::empty());
    lemma_shape(x, Seq::empty());
    assert(entry_int_pre_holds(k, a, m)) by {
        reveal(entry_int_pre_holds);
    }
    lemma_can_call(x, Seq::empty(), 255, 1);
    lemma_filled(255, 1);
    lemma_how_many(m, a, k, 1);
    lemma_numbers(m, a, k, 1);
    assert(!operand_within(k, a, m, own_entries(), 1)) by {
        reveal(operand_within);
        assert(extended_item(1, 1, 3, 0) == -1);
    }
    let at = (0nat, ContractId(0));
    assert(d.contracts[at.1] == k && k.body[1].args[0] == own_entries());
    if operands_within(d) {
        reveal(operands_within);
        assert(run_can_call(d, at, a, m, 1));
        assert(operand_within(d.contracts[at.1], a, m, d.contracts[at.1].body[1].args[0], 1));
    }
}

} // verus!
