//! **The join of contracts, run** ([`Joining`]): the joined contract so far, as what its parts
//! have, by reference. Nothing is copied, and what it is, is what `joined` says of the parts.
#![allow(
    clippy::ptr_arg,
    reason = "the plan data holds Vecs, and their views are what the statements read"
)]
use super::buffer_lists::*;
#[cfg(verus_keep_ghost)]
use super::goes_on::*;
#[cfg(verus_keep_ghost)]
use super::joined::*;
use super::join_refusals::*;
#[cfg(verus_keep_ghost)]
use coral_graph_ir::data::opt_nat;
use coral_plan_ir::data::*;
use coral_plan_ir::terms::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::View;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::OpId;
use vstd::prelude::*;
use vstd::view::View as _; // the trait behind `@`

verus! {

/// An operand of the joined contract.
#[derive(Clone, Copy)]
pub(super) enum Taken<'a> {
    /// A port.
    Input(u64),
    /// A node of the body.
    Body(u64),
    /// The core's `Carry`.
    Carry {
        /// The port that a run of items starts from.
        init: u64,
        /// The node that is read at the item before.
        body: u64,
        /// Where an item goes on from the one before.
        cont: &'a AffineData,
    },
    /// The core's `Extended`, with the items that `goes_on::own_of` names: the join makes no other.
    Extended {
        /// The port that has the rows from before the step.
        init: u64,
        /// The node whose values are the step's own rows.
        body: u64,
        /// How many members there are in all.
        count: &'a AffineData,
        /// The port that is cut, and the facts that its part asks for: what they name says which
        /// items the step's own rows are of.
        of: (&'a PortData, &'a Vec<AssertData>),
    },
}

impl Taken<'_> {
    pub(super) open spec fn den(self) -> Operand {
        match self {
            Taken::Input(p) => Operand::Input(p as nat),
            Taken::Body(b) => Operand::Body(b as nat),
            Taken::Carry { init, body, cont } => Operand::Carry {
                init: init as nat,
                body: body as nat,
                cont: cont.den(),
            },
            Taken::Extended { init, body, count, of } => Operand::Extended {
                init: init as nat,
                body: body as nat,
                count: count.den(),
                own: own_of(rows_in(asserts_den(of.1@), of.0.den())),
            },
        }
    }
}

/// A port of the joined contract.
#[derive(Clone, Copy)]
pub(super) enum PortHeld<'a> {
    /// A part's port as it is, and the number of the port that it is a copy of, if it is one.
    Own(&'a PortData, Option<u64>),
    /// A part's port with the rows from before the step alone (`goes_on::cut`), and the facts that
    /// the part asks for.
    Before(&'a PortData, &'a Vec<AssertData>),
}

impl PortHeld<'_> {
    pub(super) open spec fn den(self) -> Port {
        match self {
            PortHeld::Own(q, of) => Port { mirror: opt_nat(of), ..q.den() },
            PortHeld::Before(q, fs) => cut(q.den(), rows_in(asserts_den(fs@), q.den())),
        }
    }
}

/// A node of the joined body: a part's node with its operands as they are now.
pub(super) struct NodeHeld<'a> {
    pub(super) node: &'a BodyNodeData,
    pub(super) args: Vec<Taken<'a>>,
}

impl NodeHeld<'_> {
    pub(super) open spec fn den(self) -> BodyNode {
        BodyNode { args: self.args@.map_values(|x: Taken| x.den()), ..self.node.den() }
    }
}

/// An output of the joined contract: a part's output with its source as it is now.
pub(super) struct OutputHeld<'a> {
    pub(super) output: &'a OutputData,
    pub(super) source: Taken<'a>,
}

impl OutputHeld<'_> {
    pub(super) open spec fn den(self) -> Output {
        Output { source: self.source.den(), ..self.output.den() }
    }
}

/// The buffer that the first cell of `v` lies in. Two views of one place have the same, and most
/// others have not: so a list of these numbers tells at one look which views have to be compared.
pub(super) open spec fn first_at(v: View) -> nat {
    if v.cells.len() == 0 {
        u64::MAX as nat
    } else {
        v.cells[0].buffer.0
    }
}

/// [`first_at`].
pub(super) fn first_of(v: &ViewData) -> (r: u64)
    ensures
        r as nat == first_at(v.den()),
{
    proof {
        reveal(ViewData::den);
        assert(v.den().cells.len() == v.cells@.len());
    }
    if v.cells.is_empty() {
        u64::MAX
    } else {
        assert(v.den().cells[0] == v.cells@[0].den());
        v.cells[0].buffer.0
    }
}

/// The view `v` lies in buffer `n` and no other, its cells and its write units; `u64::MAX` says
/// nothing of it.
pub(super) open spec fn lies_only(v: View, n: u64) -> bool {
    n != u64::MAX ==> forall|b: BufferId|
        #![trigger cells_in(v.cells, b)]
        #![trigger cells_in(v.write_units, b)]
        cells_in(v.cells, b) || cells_in(v.write_units, b) ==> b.0 == n as nat
}

/// Whether each of `cs` lies in buffer `n`.
fn check_all_in(cs: &Vec<CellData>, n: u64) -> (r: bool)
    ensures
        r ==> forall|b: BufferId| #[trigger] cells_in(cells_den(cs@), b) ==> b.0 == n as nat,
{
    let mut i: usize = 0;
    while i < cs.len()
        invariant
            i <= cs@.len(),
            forall|j: int| 0 <= j < i ==> (#[trigger] cells_den(cs@)[j]).buffer.0 == n as nat,
        decreases cs@.len() - i,
    {
        assert(cells_den(cs@)[i as int] == cs@[i as int].den());
        if cs[i].buffer.0 != n {
            return false;
        }
        i += 1;
    }
    true
}

/// The one buffer that `v` lies in, or `u64::MAX` ([`lies_only`]).
pub(super) fn only_of(v: &ViewData) -> (n: u64)
    ensures
        lies_only(v.den(), n),
{
    proof {
        reveal(ViewData::den);
    }
    if v.cells.is_empty() {
        return u64::MAX;
    }
    let n = v.cells[0].buffer.0;
    if check_all_in(&v.cells, n) && check_all_in(&v.write_units, n) {
        n
    } else {
        u64::MAX
    }
}

/// [`only_of`] of each of `views`, behind `to`.
pub(super) fn add_only(to: &mut Vec<u64>, views: &Vec<ViewData>)
    ensures
        final(to)@.len() == old(to)@.len() + views@.len(),
        forall|i: int| 0 <= i < old(to)@.len() ==> #[trigger] final(to)@[i] == old(to)@[i],
        forall|i: int|
            old(to)@.len() <= i < final(to)@.len() ==> lies_only(
                views@[i - old(to)@.len()].den(),
                #[trigger] final(to)@[i],
            ),
{
    let ghost was = to@;
    let mut n: usize = 0;
    while n < views.len()
        invariant
            n <= views@.len() && to@.len() == was.len() + n,
            forall|i: int| 0 <= i < was.len() ==> #[trigger] to@[i] == was[i],
            forall|i: int|
                was.len() <= i < to@.len() ==> lies_only(
                    views@[i - was.len()].den(),
                    #[trigger] to@[i],
                ),
        decreases views@.len() - n,
    {
        to.push(only_of(&views[n]));
        n += 1;
    }
}

/// [`first_of`] of each of `views`, behind `to`.
pub(super) fn add_firsts(to: &mut Vec<u64>, views: &Vec<ViewData>)
    ensures
        final(to)@.len() == old(to)@.len() + views@.len(),
        forall|i: int| 0 <= i < old(to)@.len() ==> #[trigger] final(to)@[i] == old(to)@[i],
        forall|i: int|
            old(to)@.len() <= i < final(to)@.len() ==> #[trigger] final(to)@[i] as nat == first_at(
                views@[i - old(to)@.len()].den(),
            ),
{
    let ghost was = to@;
    let mut n: usize = 0;
    while n < views.len()
        invariant
            n <= views@.len() && to@.len() == was.len() + n,
            forall|i: int| 0 <= i < was.len() ==> #[trigger] to@[i] == was[i],
            forall|i: int|
                was.len() <= i < to@.len() ==> #[trigger] to@[i] as nat == first_at(
                    views@[i - was.len()].den(),
                ),
        decreases views@.len() - n,
    {
        to.push(first_of(&views[n]));
        n += 1;
    }
}

/// The same of where each of `outs` stores.
pub(super) fn add_outputs_firsts(to: &mut Vec<u64>, outs: &Vec<OutputHeld<'_>>)
    ensures
        final(to)@.len() == old(to)@.len() + outs@.len(),
        forall|i: int| 0 <= i < old(to)@.len() ==> #[trigger] final(to)@[i] == old(to)@[i],
        forall|i: int|
            old(to)@.len() <= i < final(to)@.len() ==> #[trigger] final(to)@[i] as nat == first_at(
                outs@[i - old(to)@.len()].output.view.den(),
            ),
{
    let ghost was = to@;
    let mut n: usize = 0;
    while n < outs.len()
        invariant
            n <= outs@.len() && to@.len() == was.len() + n,
            forall|i: int| 0 <= i < was.len() ==> #[trigger] to@[i] == was[i],
            forall|i: int|
                was.len() <= i < to@.len() ==> #[trigger] to@[i] as nat == first_at(
                    outs@[i - was.len()].output.view.den(),
                ),
        decreases outs@.len() - n,
    {
        to.push(first_of(&outs[n].output.view));
        n += 1;
    }
}

/// The first parts of a unit as one contract.
pub(super) struct Joining<'a> {
    pub(super) call: &'a LaunchData,
    pub(super) items: &'a AffineData,
    /// The arguments of its one launch, one behind the other.
    pub(super) slots: Vec<&'a ArgData>,
    pub(super) reads: Vec<&'a ViewData>,
    pub(super) writes: Vec<&'a ViewData>,
    pub(super) asks: Vec<&'a AssertData>,
    pub(super) leaves: Vec<&'a AssertData>,
    pub(super) inputs: Vec<PortHeld<'a>>,
    pub(super) body: Vec<NodeHeld<'a>>,
    pub(super) outputs: Vec<OutputHeld<'a>>,
    /// Of each of its writes the buffer of the first cell ([`first_at`]).
    pub(super) writes_at: Vec<u64>,
    /// Of each of its writes the one buffer that it lies in, if it is one ([`lies_only`]).
    pub(super) writes_in: Vec<u64>,
    /// Of each of its outputs the buffer of the first cell.
    pub(super) outputs_at: Vec<u64>,
    /// The buffers that it writes, and no other.
    pub(super) written: Vec<u64>,
    /// The buffers that it goes by and for no fact about which it asks, and maybe others.
    pub(super) by: Vec<u64>,
    /// The buffers of whose words it asks for a fact, and maybe others.
    pub(super) asked: Vec<u64>,
    /// The buffers of whose words it leaves a fact, and maybe others.
    pub(super) left: Vec<u64>,
}

impl Joining<'_> {
    /// The contract that it is.
    pub(super) open spec fn den(self) -> KernelContract {
        KernelContract {
            events: seq![
                AtomicEvent {
                    launches: seq![
                        Launch {
                            slots: self.slots@.map_values(|x: &ArgData| x.den()),
                            ..self.call.den()
                        },
                    ],
                    preds: Seq::empty(),
                    reads: self.reads@.map_values(|v: &ViewData| v.den()),
                    writes: self.writes@.map_values(|v: &ViewData| v.den()),
                    int_pre: self.asks@.map_values(|a: &AssertData| a.den()),
                    int_post: self.leaves@.map_values(|a: &AssertData| a.den()),
                },
            ],
            items: self.items.den(),
            inputs: self.inputs@.map_values(|p: PortHeld| p.den()),
            body: self.body@.map_values(|n: NodeHeld| n.den()),
            outputs: self.outputs@.map_values(|o: OutputHeld| o.den()),
        }
    }

    /// Its lists of first cells are those of its writes and outputs.
    #[verifier::opaque]
    pub(super) open spec fn firsts_right(self) -> bool {
        &&& self.writes_at@.len() == self.writes@.len() && forall|i: int|
            0 <= i < self.writes_at@.len() ==> #[trigger] self.writes_at@[i] as nat == first_at(
                self.writes@[i].den(),
            )
        &&& self.writes_in@.len() == self.writes@.len() && forall|i: int|
            0 <= i < self.writes_in@.len() ==> lies_only(
                self.writes@[i].den(),
                #[trigger] self.writes_in@[i],
            )
        &&& self.outputs_at@.len() == self.outputs@.len() && forall|o: int|
            0 <= o < self.outputs_at@.len() ==> #[trigger] self.outputs_at@[o] as nat == first_at(
                self.outputs@[o].output.view.den(),
            )
    }

    /// Its lists are right.
    pub(super) open spec fn right(self) -> bool {
        &&& self.firsts_right()
        &&& forall|b: BufferId| #[trigger] lists(self.written@, b) <==> writes(self.den(), b)
        &&& forall|b: BufferId| #[trigger]
            goes_by(self.den(), b) ==> lists(self.by@, b) || lists(self.asked@, b)
        &&& forall|b: BufferId| #[trigger] asks(self.den(), b) ==> lists(self.asked@, b)
        &&& forall|b: BufferId| #[trigger]
            leaves(self.den(), b) ==> lists(
                self.left@,
                b,
            )
        // A port that was cut has a pin, so nothing hands its value on.
        &&& forall|p: int|
            0 <= p < self.inputs@.len() ==> ((#[trigger] self.inputs@[p]) matches PortHeld::Before(
                q,
                _,
            ) ==> q.pin is Some)
    }
}

/// Contract `k` is one launch of one kernel, or why not.
pub(super) fn check_one_call(k: &ContractData) -> (r: Result<(), &'static str>)
    ensures
        r is Ok ==> one_call(k.den()) && k.events@.len() == 1 && k.events@[0].launches@.len() == 1,
{
    proof {
        reveal(ContractData::den);
        reveal(EventData::den);
        reveal(LaunchData::den);
    }
    if k.events.len() != 1 {
        return Err(no_one_call());
    }
    let e = &k.events[0];
    if e.launches.len() != 1 || !e.preds.is_empty() {
        return Err(no_one_call());
    }
    if e.launches[0].peer.is_some() || e.launches[0].comm.is_some() {
        return Err(no_one_call());
    }
    proof {
        let d = k.den();
        assert(d.events[0] == e.den() && d.events[0].launches[0] == e.launches@[0].den());
    }
    Ok(())
}

/// References to the elements of `xs`, in order.
fn each<T>(xs: &Vec<T>) -> (r: Vec<&T>)
    ensures
        r@.len() == xs@.len() && forall|i: int|
            0 <= i < xs@.len() ==> *(#[trigger] r@[i]) == xs@[i],
{
    let mut r: Vec<&T> = Vec::new();
    let mut i: usize = 0;
    while i < xs.len()
        invariant
            i <= xs@.len() && r@.len() == i,
            forall|j: int| 0 <= j < i ==> *(#[trigger] r@[j]) == xs@[j],
        decreases xs@.len() - i,
    {
        r.push(&xs[i]);
        i += 1;
    }
    r
}

/// The ports of a part by itself.
fn own_ports(xs: &Vec<PortData>) -> (r: Vec<PortHeld<'_>>)
    ensures
        r@.len() == xs@.len() && forall|i: int|
            0 <= i < xs@.len() ==> (#[trigger] r@[i]) is Own && r@[i].den() == xs@[i].den(),
{
    let mut r: Vec<PortHeld<'_>> = Vec::new();
    let mut i: usize = 0;
    while i < xs.len()
        invariant
            i <= xs@.len() && r@.len() == i,
            forall|j: int| 0 <= j < i ==> (#[trigger] r@[j]) is Own && r@[j].den() == xs@[j].den(),
        decreases xs@.len() - i,
    {
        r.push(PortHeld::Own(&xs[i], xs[i].mirror));
        i += 1;
    }
    r
}

/// An operand of a part by itself; `None` where it is none that a joined contract has.
fn own(x: &OperandData) -> (r: Option<Taken<'_>>)
    ensures
        r matches Some(t) ==> t.den() == x.den(),
{
    match x {
        OperandData::Input(p) => Some(Taken::Input(*p)),
        OperandData::Body(b) => Some(Taken::Body(*b)),
        OperandData::Carry { init, body, cont } => Some(
            Taken::Carry { init: *init, body: *body, cont },
        ),
        OperandData::Extended { .. } => None,
    }
}

fn own_args(xs: &Vec<OperandData>) -> (r: Option<Vec<Taken<'_>>>)
    ensures
        r matches Some(ts) ==> ts@.map_values(|x: Taken| x.den()) == xs@.map_values(
            |x: OperandData| x.den(),
        ),
{
    let mut r: Vec<Taken<'_>> = Vec::new();
    let mut i: usize = 0;
    while i < xs.len()
        invariant
            i <= xs@.len() && r@.len() == i,
            forall|j: int| 0 <= j < i ==> (#[trigger] r@[j]).den() == xs@[j].den(),
        decreases xs@.len() - i,
    {
        r.push(own(&xs[i])?);
        i += 1;
    }
    assert(r@.map_values(|x: Taken| x.den()) =~= xs@.map_values(|x: OperandData| x.den()));
    Some(r)
}

/// **The first part by itself**, or why no unit begins with it.
pub(super) fn begin(k: &ContractData) -> (r: Result<Joining<'_>, &'static str>)
    ensures
        r matches Ok(j) ==> one_call(k.den()) && j.den() == k.den() && j.right(),
{
    check_one_call(k)?;
    let by = gone_by(k);
    let (asked, left) = match (asked_by(k), left_by(k)) {
        (Some(asked), Some(left)) => (asked, left),
        _ => return Err(asks_a_value()),
    };
    let written = written(k);
    let e = &k.events[0];
    let mut body: Vec<NodeHeld<'_>> = Vec::new();
    let mut i: usize = 0;
    while i < k.body.len()
        invariant
            i <= k.body@.len() && body@.len() == i,
            forall|j: int| 0 <= j < i ==> (#[trigger] body@[j]).den() == k.body@[j].den(),
        decreases k.body@.len() - i,
    {
        let node = &k.body[i];
        let Some(args) = own_args(&node.args) else {
            return Err(no_operand());
        };
        body.push(NodeHeld { node, args });
        i += 1;
    }
    let mut outputs: Vec<OutputHeld<'_>> = Vec::new();
    i = 0;
    while i < k.outputs.len()
        invariant
            i <= k.outputs@.len() && outputs@.len() == i,
            forall|j: int| 0 <= j < i ==> (#[trigger] outputs@[j]).den() == k.outputs@[j].den(),
        decreases k.outputs@.len() - i,
    {
        let output = &k.outputs[i];
        let Some(source) = own(&output.source) else {
            return Err(no_operand());
        };
        outputs.push(OutputHeld { output, source });
        i += 1;
    }
    let (mut writes_at, mut outputs_at): (Vec<u64>, Vec<u64>) = (Vec::new(), Vec::new());
    let mut writes_in: Vec<u64> = Vec::new();
    add_firsts(&mut writes_at, &e.writes);
    add_only(&mut writes_in, &e.writes);
    add_outputs_firsts(&mut outputs_at, &outputs);
    let j = Joining {
        call: &e.launches[0],
        items: &k.items,
        slots: each(&e.launches[0].args),
        reads: each(&e.reads),
        writes: each(&e.writes),
        asks: each(&e.int_pre),
        leaves: each(&e.int_post),
        inputs: own_ports(&k.inputs),
        body,
        outputs,
        writes_at,
        writes_in,
        outputs_at,
        written,
        by,
        asked,
        left,
    };
    proof {
        reveal(ContractData::den);
        reveal(EventData::den);
        reveal(LaunchData::den);
        reveal(Joining::firsts_right);
        let (a, b) = (j.den(), k.den());
        assert(b.events[0] == e.den() && b.events[0].launches[0] == e.launches@[0].den());
        assert(call(a).slots =~= call(b).slots);
        assert(call(a) == call(b));
        assert(event(a).launches =~= event(b).launches);
        assert(event(a).preds =~= event(b).preds && event(a).int_post =~= event(b).int_post);
        assert(event(a).reads =~= event(b).reads && event(a).writes =~= event(b).writes);
        assert(event(a).int_pre =~= event(b).int_pre);
        assert(event(a) == event(b));
        assert(a.events =~= b.events && a.inputs =~= b.inputs);
        assert(a.body =~= b.body && a.outputs =~= b.outputs);
    }
    Ok(j)
}

} // verus!
