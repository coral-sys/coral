//! Whether an operand of a contract takes a value of another item (`Operand::Carry`,
//! `Operand::Extended`). A check that has no rule for such an operand can refuse the contract by
//! this test, with its own cause.
use coral_plan_ir::data::*;
use coral_spec::execution::kernel_contract::*;
use coral_spec::execution::memory::*;
use vstd::prelude::*;
use vstd::view::View as _; // the trait behind `@`, which `execution::memory::View` hides

verus! {

/// No operand of the contract's body takes a value of another item: none reads the item before it,
/// and none reads the items up to its own.
#[verifier::opaque]
pub open spec fn no_other_items(k: KernelContract) -> bool {
    forall|bi: int, a: int|
        #![trigger k.body[bi].args[a]]
        0 <= bi < k.body.len() && 0 <= a < k.body[bi].args.len() ==> !takes_other_items(
            k.body[bi].args[a],
        )
}

/// The operand takes a value of another item.
// verus-lint: allow(no-new-open-spec): two field tests, read by who takes `no_other_items`
pub open spec fn takes_other_items(o: Operand) -> bool {
    o is Carry || o is Extended
}

/// So its operands load no word of their own, and none of their terms is undefined.
pub proof fn lemma_no_other_items(k: KernelContract, args: Args, m: Mem)
    requires
        no_other_items(k),
    ensures
        forall|i: int, bi: int, a: int|
            0 <= bi < k.body.len() && 0 <= a < k.body[bi].args.len() ==> #[trigger] operand_defined(
                m,
                args,
                k,
                k.body[bi].args[a],
                i,
            ),
        forall|i: int, bi: int, a: int, x: Addr|
            0 <= bi < k.body.len() && 0 <= a < k.body[bi].args.len() ==> !#[trigger] operand_words(
                args,
                k,
                k.body[bi].args[a],
                i,
            ).contains(x),
{
    reveal(operand_words);
    reveal(no_other_items);
}

/// `no_other_items`, computed. Linear in the body's operands.
pub fn check_no_other_items(k: &ContractData) -> (r: bool)
    ensures
        r == no_other_items(k.den()),
{
    proof {
        reveal(ContractData::den);
        reveal(no_other_items);
    }
    let ghost dk = k.den();
    let mut bi: usize = 0;
    while bi < k.body.len()
        invariant
            dk == k.den(),
            bi <= k.body@.len() == dk.body.len(),
            forall|x: int| 0 <= x < k.body@.len() ==> #[trigger] dk.body[x] == k.body@[x].den(),
            forall|x: int, a: int|
                #![trigger dk.body[x].args[a]]
                0 <= x < bi && 0 <= a < dk.body[x].args.len() ==> !takes_other_items(
                    dk.body[x].args[a],
                ),
        decreases k.body@.len() - bi,
    {
        let args = &k.body[bi].args;
        assert(dk.body[bi as int] == k.body@[bi as int].den());
        let mut a: usize = 0;
        while a < args.len()
            invariant
                dk == k.den(),
                bi < dk.body.len(),
                a <= args@.len() == dk.body[bi as int].args.len(),
                forall|y: int|
                    0 <= y < args@.len() ==> #[trigger] dk.body[bi as int].args[y]
                        == args@[y].den(),
                forall|y: int|
                    0 <= y < a ==> !takes_other_items(#[trigger] dk.body[bi as int].args[y]),
            decreases args@.len() - a,
        {
            assert(dk.body[bi as int].args[a as int] == args@[a as int].den());
            if matches!(args[a], OperandData::Carry { .. } | OperandData::Extended { .. }) {
                proof {
                    reveal(no_other_items);
                    assert(takes_other_items(k.den().body[bi as int].args[a as int]));
                }
                return false;
            }
            a += 1;
        }
        bi += 1;
    }
    true
}

} // verus!
