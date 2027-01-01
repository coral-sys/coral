//! **The operands of a unit by the port that they read** (`PortReaders`). One pass over a unit's
//! body makes the lists, so a check of a port looks at the operands that read it and not at the
//! whole body: a unit that is a whole model has as many ports as operands.
use coral_collections::nested_lists::NestedLists;
use coral_graph_ir::steps::count;
use coral_plan_ir::data::*;
use coral_spec::execution::kernel_contract::*;
use vstd::prelude::*;
use vstd::view::View as _; // the trait behind `@`

verus! {

/// The operand takes values of port `p`.
// verus-lint: allow(no-new-open-spec): a field test, read by the checks of bindings and keys
pub open spec fn reads_port(o: Operand, p: nat) -> bool {
    o == Operand::Input(p) || (o matches Operand::Carry { init, .. } && init == p) || (
    o matches Operand::Extended { init, .. } && init == p)
}

/// Operand `a` of node `bi` is in `k`, and reads port `p`.
// verus-lint: allow(no-new-open-spec): two bounds and a field test
pub open spec fn read_there(k: KernelContract, bi: int, a: int, p: int) -> bool {
    0 <= bi < k.body.len() && 0 <= a < k.body[bi].args.len() && reads_port(
        k.body[bi].args[a],
        p as nat,
    )
}

/// `s` names operand `a` of node `bi`.
spec fn names(s: Seq<(usize, usize)>, bi: int, a: int) -> bool {
    exists|i: int| 0 <= i < s.len() && (#[trigger] s[i]).0 == bi && s[i].1 == a
}

/// `s` names the operands of `k` that read port `p`: each of them, and no other.
pub closed spec fn readers_of(k: KernelContract, s: Seq<(usize, usize)>, p: int) -> bool {
    &&& forall|i: int|
        0 <= i < s.len() ==> read_there(k, (#[trigger] s[i]).0 as int, s[i].1 as int, p)
    &&& forall|bi: int, a: int|
        #![trigger k.body[bi].args[a]]
        read_there(k, bi, a, p) ==> names(s, bi, a)
}

/// Each of the list reads the port.
pub proof fn lemma_reads(k: KernelContract, s: Seq<(usize, usize)>, p: int, i: int)
    requires
        readers_of(k, s, p),
        0 <= i < s.len(),
    ensures
        read_there(k, s[i].0 as int, s[i].1 as int, p),
{
}

/// The place in the list at which operand `a` of node `bi` stands, which reads the port.
pub proof fn lemma_named(k: KernelContract, s: Seq<(usize, usize)>, p: int, bi: int, a: int) -> (i:
    int)
    requires
        readers_of(k, s, p),
        read_there(k, bi, a, p),
    ensures
        0 <= i < s.len(),
        s[i].0 == bi && s[i].1 == a,
{
    assert(k.body[bi].args[a] == k.body[bi].args[a]);
    assert(names(s, bi, a));
    choose|i: int| 0 <= i < s.len() && (#[trigger] s[i]).0 == bi && s[i].1 == a
}

/// The list has an entry exactly if some operand reads the port.
pub proof fn lemma_some_reader(k: KernelContract, s: Seq<(usize, usize)>, p: int)
    requires
        readers_of(k, s, p),
        0 <= p,
    ensures
        s.len() > 0 <==> exists|bi: int, a: int|
            0 <= bi < k.body.len() && 0 <= a < k.body[bi].args.len() && reads_port(
                #[trigger] k.body[bi].args[a],
                p as nat,
            ),
{
    if s.len() > 0 {
        lemma_reads(k, s, p, 0);
        let (bi, a) = (s[0].0 as int, s[0].1 as int);
        assert(reads_port(k.body[bi].args[a], p as nat));
    } else {
        assert forall|bi: int, a: int|
            0 <= bi < k.body.len() && 0 <= a < k.body[bi].args.len() implies !reads_port(
            #[trigger] k.body[bi].args[a],
            p as nat,
        ) by {
            if read_there(k, bi, a, p) {
                let i = lemma_named(k, s, p, bi, a);
            }
        }
    }
}

/// The same of every list of `at`, for the operands before operand `a` of node `bi`.
spec fn listed_before(
    k: KernelContract,
    lists: NestedLists<(usize, usize)>,
    bi: int,
    a: int,
) -> bool {
    let at = lists@;
    &&& forall|p: int, i: int|
        #![trigger at[p][i]]
        0 <= p < at.len() && 0 <= i < at[p].len() ==> read_there(
            k,
            at[p][i].0 as int,
            at[p][i].1 as int,
            p,
        )
    &&& forall|p: int, x: int, y: int|
        #![trigger at[p], k.body[x].args[y]]
        0 <= p < at.len() && read_there(k, x, y, p) && (x < bi || x == bi && y < a) ==> names(
            at[p],
            x,
            y,
        )
}

/// **The operands of a unit's body by the port that they read.**
pub struct PortReaders {
    at: NestedLists<(usize, usize)>,
}

impl PortReaders {
    /// These are the lists of `k`.
    #[verifier::opaque]
    pub closed spec fn lists(self, k: KernelContract) -> bool {
        self.at@.len() == k.inputs.len() && listed_before(k, self.at, k.body.len() as int, 0)
    }

    /// The operands of `k` by port, in the order of its body: one look at each.
    pub fn of(k: &ContractData, steps: &mut u64) -> (r: PortReaders)
        ensures
            r.lists(k.den()),
    {
        proof {
            reveal(ContractData::den);
        }
        let ghost dk = k.den();
        let n = k.inputs.len();
        let mut at: NestedLists<(usize, usize)> = NestedLists::with_lists(n);
        let mut bi: usize = 0;
        while bi < k.body.len()
            invariant
                bi <= k.body@.len() == dk.body.len(),
                dk == k.den(),
                n == k.inputs@.len() == dk.inputs.len() == at@.len(),
                listed_before(dk, at, bi as int, 0),
            decreases k.body@.len() - bi,
        {
            proof {
                reveal(ContractData::den);
            }
            let args = &k.body[bi].args;
            assert(dk.body[bi as int] == k.body@[bi as int].den());
            let mut a: usize = 0;
            while a < args.len()
                invariant
                    a <= args@.len() == dk.body[bi as int].args.len(),
                    bi < dk.body.len(),
                    n == at@.len(),
                    args@ == k.body@[bi as int].args@,
                    dk.body[bi as int] == k.body@[bi as int].den(),
                    listed_before(dk, at, bi as int, a as int),
                decreases args@.len() - a,
            {
                count(steps, 1);
                assert(dk.body[bi as int].args[a as int] == args@[a as int].den());
                let port = match &args[a] {
                    OperandData::Input(q) => Some(*q),
                    OperandData::Body(_) => None,
                    OperandData::Carry { init, .. } => Some(*init),
                    OperandData::Extended { init, .. } => Some(*init),
                };
                let ghost was = at;
                if let Some(q) = port {
                    if q < n as u64 {
                        let pushed = at.push(q as usize, (bi, a));
                        assert(pushed is Ok);
                    }
                }
                proof {
                    lemma_one_more(dk, was, at, bi, a, port);
                }
                a += 1;
            }
            bi += 1;
        }
        let r = PortReaders { at };
        proof {
            reveal(PortReaders::lists);
        }
        r
    }

    /// The operands that read port `p`, in the order of the body.
    pub fn of_port(&self, p: usize, Ghost(k): Ghost<KernelContract>) -> (s: &[(usize, usize)])
        requires
            self.lists(k),
            p < k.inputs.len(),
        ensures
            readers_of(k, s@, p as int),
    {
        proof {
            reveal(PortReaders::lists);
        }
        match self.at.list(p) {
            Some(s) => s,
            None => &[],
        }
    }
}

/// The lists after operand `a` of node `bi`, which reads `port`.
proof fn lemma_one_more(
    k: KernelContract,
    was: NestedLists<(usize, usize)>,
    at: NestedLists<(usize, usize)>,
    bi: usize,
    a: usize,
    port: Option<u64>,
)
    requires
        listed_before(k, was, bi as int, a as int),
        bi < k.body.len(),
        a < k.body[bi as int].args.len(),
        forall|p: int|
            0 <= p ==> (#[trigger] reads_port(k.body[bi as int].args[a as int], p as nat) <==> port
                == Some(p as u64) && p <= u64::MAX),
        match port {
            Some(q) if q < was@.len() => at@ == was@.update(q as int, was@[q as int].push((bi, a))),
            _ => at@ == was@,
        },
    ensures
        listed_before(k, at, bi as int, a + 1),
{
    let (was, at) = (was@, at@);
    assert forall|p: int, i: int|
        #![trigger at[p][i]]
        0 <= p < at.len() && 0 <= i < at[p].len() implies read_there(
        k,
        at[p][i].0 as int,
        at[p][i].1 as int,
        p,
    ) by {
        if i < was[p].len() {
            assert(at[p][i] == was[p][i]);
        } else {
            assert(reads_port(k.body[bi as int].args[a as int], p as nat));
        }
    }
    assert forall|p: int, x: int, y: int|
        #![trigger at[p], k.body[x].args[y]]
        0 <= p < at.len() && read_there(k, x, y, p) && (x < bi || x == bi && y < a
            + 1) implies names(at[p], x, y) by {
        if x < bi || y < a {
            assert(names(was[p], x, y));
            let i = choose|i: int|
                0 <= i < was[p].len() && (#[trigger] was[p][i]).0 == x && was[p][i].1 == y;
            assert(at[p][i] == was[p][i]);
        } else {
            assert(reads_port(k.body[bi as int].args[a as int], p as nat));
            assert(at[p][was[p].len() as int] == (bi, a));
        }
    }
}

} // verus!
