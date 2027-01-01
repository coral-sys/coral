//! **How a unit's nodes read a port, checked against the graph**: which steps of a request's chain
//! an input edge of a node reaches (`reaches`), and that every operand which reads the port reaches
//! what the port's key stands for (`read_with`). The statements are in `key_forms`.
use crate::before_record::*;
use crate::bind_graph::*;
use crate::counted_rows::*;
#[cfg(verus_keep_ghost)]
use crate::key_forms::reaches; // `plan_verifier` has one too
use crate::key_forms::*;
use crate::port_readers::*;
use coral_graph_ir::data::*;
use coral_graph_ir::steps::count;
use coral_graph_rewrites::derived::*;
use coral_plan_ir::data::*;
use coral_plan_ir::terms::*;
use coral_spec::execution::kernel_contract::*;
use coral_spec::execution::plan_verifier::*;
use coral_spec::model::graph::*;
use vstd::prelude::*;
use vstd::view::View as _;

verus! {

/// `takes_ends`, decided.
fn check_takes_ends(p: &PickData, block: u64) -> (r: bool)
    ensures
        r == takes_ends(p.den(), block),
{
    match p {
        PickData::Each => block == 1,
        PickData::Group => false,
        PickData::Ends(k) => *k == block && block >= 1,
    }
}

/// `reaches`, soundly.
fn check_reaches(n: &KeyParts, r: &PortReach, w: &InputData) -> (ok: bool)
    ensures
        ok ==> reaches(*n, *r, w.den().window),
{
    match r {
        PortReach::Same => w.lo == 0 && w.hi == Some(1u64) && w.pick.is_each(),
        PortReach::Load => w.edge == n.load && w.lo == 1 && w.hi == Some(2u64) && w.pick.is_each(),
        PortReach::Chain { block } => w.edge == n.chain && w.lo == 0 && w.hi.is_none()
            && check_takes_ends(&w.pick, *block),
        PortReach::Window { window } => w.edge == n.chain && w.lo == 0 && w.hi == Some(*window)
            && w.pick.is_each(),
        PortReach::Group { window } | PortReach::Alone { window } => w.edge == n.chain && w.lo == 0
            && matches!(w.pick, PickData::Group) && w.hi == *window,
        PortReach::Back => w.edge == n.back.edge && w.lo == 1 && w.hi == Some(2u64)
            && w.pick.is_each(),
        PortReach::Earlier => w.edge == n.chain && w.lo == 1 && w.hi.is_none() && w.pick.is_each(),
        PortReach::Past => w.edge == n.past.edge && w.lo == 1 && w.hi.is_none() && w.pick.is_each(),
        PortReach::Feed => w.edge == n.feed && w.lo == 1 && w.hi == Some(2u64) && w.pick.is_each(),
        PortReach::Value { kind } => w.edge >= n.value && w.edge - n.value == *kind && w.lo == 1
            && w.hi == Some(2u64) && w.pick.is_each(),
        PortReach::Piece => false,
        PortReach::BeforeRecord { .. } => false,
    }
}

/// `goes_on_reach`, decided.
fn find_goes_on_reach(r: &PortReach) -> (to: PortReach)
    ensures
        to == goes_on_reach(*r),
{
    match r {
        PortReach::BeforeRecord { window: Some(window), .. } => PortReach::Window {
            window: *window,
        },
        PortReach::BeforeRecord { window: None, block } => PortReach::Chain { block: *block },
        _ => PortReach::Chain { block: 1 },
    }
}

/// `goes_on_window` for a port of reach `r`, soundly; `to_own` is `goes_on_reach(r)`. Whether the
/// unit's tokens are each alone in their group is asked where the graph reads a group alone.
fn check_goes_on_window(
    n: &KeyParts,
    b: &BindingData,
    r: &PortReach,
    to_own: &PortReach,
    w: &InputData,
) -> (ok: bool)
    requires
        *to_own == goes_on_reach(*r),
    ensures
        ok ==> goes_on_window(*n, b.den(), *r, w.den().window),
{
    if !matches!(w.pick, PickData::Group) {
        return check_reaches(n, to_own, w);
    }
    match r {
        PortReach::BeforeRecord { window, block: 1 } => check_reaches(
            n,
            &PortReach::Alone { window: *window },
            w,
        ) && check_steps_alone(b),
        _ => false,
    }
}

/// What `read_with` asks of operand `a` of node `bi`.
spec fn operand_reaches(
    ns: IMap<GraphNodeId, GraphNode>,
    n: KeyParts,
    k: KernelContract,
    b: Binding,
    at: (int, PortReach),
    bi: int,
    a: int,
) -> bool {
    let (p, r) = at;
    let (o, inputs) = (k.body[bi].args[a], ns[b.body_nodes[bi]].inputs);
    &&& o == Operand::Input(p as nat) ==> a < inputs.len() && reaches(n, r, inputs[a].window)
    &&& starts_from(o, p) ==> r is Piece && a < inputs.len() && reaches(
        n,
        PortReach::Back,
        inputs[a].window,
    ) && o->Carry_cont == later_token(b.inputs[p].index)
    &&& extends(o, p) ==> r is BeforeRecord && a < inputs.len() && goes_on_window(
        n,
        b,
        r,
        inputs[a].window,
    ) && goes_on_from(k, p, o->Extended_count, o->own)
}

/// `read_with` at port `p`: linear in the operands that read the port.
pub(crate) fn check_read_with(
    ns: &NodesData,
    n: &KeyParts,
    u: (&ContractData, &BindingData, &PortReaders),
    p: usize,
    r: PortReach,
    steps: &mut u64,
) -> (ok: bool)
    requires
        u.2.lists(u.0.den()),
    ensures
        ok ==> read_with(ns.den(), *n, u.0.den(), u.1.den(), p as int, r),
{
    let (k, b) = (u.0, u.1);
    let ghost (dk, db, dn) = (k.den(), b.den(), ns.den());
    proof {
        reveal(ContractData::den);
    }
    if b.body_nodes.len() != k.body.len() || p >= b.inputs.len() || p >= k.inputs.len() {
        return false;
    }
    let to_own = find_goes_on_reach(&r);
    let readers = u.2.of_port(p, Ghost(dk));
    let mut i: usize = 0;
    while i < readers.len()
        invariant
            i <= readers@.len(),
            k.body@.len() == b.body_nodes@.len() == dk.body.len(),
            p < b.inputs@.len(),
            p < k.inputs@.len(),
            to_own == goes_on_reach(r),
            dk == k.den(),
            db == b.den(),
            dn == ns.den(),
            readers_of(dk, readers@, p as int),
            forall|j: int|
                0 <= j < i ==> operand_reaches(
                    dn,
                    *n,
                    dk,
                    db,
                    (p as int, r),
                    (#[trigger] readers@[j]).0 as int,
                    readers@[j].1 as int,
                ),
        decreases readers@.len() - i,
    {
        proof {
            reveal(ContractData::den);
            lemma_reads(dk, readers@, p as int, i as int);
        }
        count(steps, 1);
        let (bi, a) = readers[i];
        assert(dk.body[bi as int] == k.body@[bi as int].den());
        assert(db.body_nodes[bi as int] == b.body_nodes@[bi as int].den());
        let args = &k.body[bi].args;
        assert(dk.body[bi as int].args[a as int] == args@[a as int].den());
        if let OperandData::Carry { cont, .. } = &args[a] {
            if !matches!(r, PortReach::Piece) || !later_token_x(cont, &b.inputs[p].index) {
                return false;
            }
            assert(db.inputs[p as int] == b.inputs@[p as int].den());
        }
        if let OperandData::Extended { count: all, own, .. } = &args[a] {
            if !matches!(r, PortReach::BeforeRecord { .. }) || !check_goes_on_from(
                k,
                p,
                all,
                own,
                steps,
            ) {
                return false;
            }
        }
        let Some(x) = node_at(ns, &b.body_nodes[bi]) else {
            return false;
        };
        if a >= x.inputs.len() {
            return false;
        }
        // How far back: a carry operand and an extended one have a reach of their own.

        let fits = match &args[a] {
            OperandData::Extended { .. } => check_goes_on_window(n, b, &r, &to_own, &x.inputs[a]),
            OperandData::Carry { .. } => check_reaches(n, &PortReach::Back, &x.inputs[a]),
            _ => check_reaches(n, &r, &x.inputs[a]),
        };
        if !fits {
            return false;
        }
        assert(x.den().inputs[a as int] == x.inputs@[a as int].den());
        i += 1;
    }
    proof {
        assert forall|bi: int, a: int|
            #![trigger dk.body[bi].args[a]]
            read_there(dk, bi, a, p as int) implies operand_reaches(
            dn,
            *n,
            dk,
            db,
            (p as int, r),
            bi,
            a,
        ) by {
            let j = lemma_named(dk, readers@, p as int, bi, a);
            assert(readers@[j].0 as int == bi);
        }
        reveal(read_with);
    }
    true
}

} // verus!
