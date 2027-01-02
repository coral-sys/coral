//! **What stands beside the contracts of GPUs that are alike**: builds, buffers, operations,
//! parameters and keys. [`alike_built`] joins them beside [`alike`]'s one contract, and refuses
//! GPUs that say different things there.
#![allow(
    clippy::ptr_arg,
    reason = "the lists are held as a Vec, and its view is what the statements read"
)]
use crate::alike::*;
use crate::contract::{BufferSaid, BuiltContract, OpDoes, OpSaid};
use crate::key::PortKey;
use crate::num::{Num, WhyNot};
use coral_collections::nested_lists::NestedLists;
use coral_graph_ir::plugin::text::same_text;
use coral_plan_ir::data::*;
use coral_plan_ir::plugin::kernels::OwnRead;
use coral_plan_ir::terms::linear_eq;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
use vstd::prelude::*;

verus! {

/// The contracts of a list of finished ones.
// verus-lint: allow(no-new-open-spec): the statement of `alike_built`, read by people
pub open spec fn contracts_in(each: Seq<BuiltContract>) -> Seq<KernelContract> {
    each.map_values(|k: BuiltContract| k.contract.den())
}

/// Two operations say the same.
// verus-lint: allow(no-new-open-spec): the statement of `alike_built`, read by people
pub open spec fn same_op(a: OpSaid, b: OpSaid) -> bool {
    a.does == b.does && a.name@ == b.name@ && a.words@ == b.words@ && a.len == b.len
}

/// **What `own` says beside its contract is what `zero` says there**: a body only numbers its
/// operations, so what they are stands here. And it says nothing that the joined contract could not
/// say.
// verus-lint: allow(no-new-open-spec): the statement of `alike_built`, read by people
#[verifier::opaque]
pub open spec fn same_beside(own: BuiltContract, zero: BuiltContract) -> bool {
    &&& own.ops@.len() == zero.ops@.len() && forall|i: int|
        0 <= i < own.ops@.len() ==> same_op(#[trigger] own.ops@[i], zero.ops@[i])
    &&& own.params@.len() == zero.params@.len() && forall|i: int|
        0 <= i < own.params@.len() ==> (#[trigger] own.params@[i])@ == zero.params@[i]@
    &&& own.copies@ == zero.copies@ && own.once == zero.once
    &&& own.masked@.len() == 0 && own.places@.len() == 0 && own.keyed@.len() == 0
    &&& own.for_value@.len() == 0
}

/// The named reads `own` of GPU `g` of `w`, each at the place that its event has in the joined
/// contract.
pub closed spec fn names_on(own: Seq<OwnRead>, g: int, w: int) -> Seq<OwnRead> {
    own.map_values(|o: OwnRead| OwnRead { event: (o.event * w + g) as u64, ..o })
}

/// Those of the first `n` GPUs, GPU by GPU.
pub closed spec fn names_till(each: Seq<BuiltContract>, n: int, w: int) -> Seq<OwnRead>
    decreases n,
{
    if n <= 0 {
        Seq::empty()
    } else {
        names_till(each, n - 1, w) + names_on(each[n - 1].own_reads@, n - 1, w)
    }
}

/// Those of the first GPU are the first.
proof fn lemma_first_names(each: Seq<BuiltContract>, w: int)
    ensures
        names_till(each, 1, w) == Seq::<OwnRead>::empty() + names_on(each[0].own_reads@, 0, w),
{
    reveal_with_fuel(names_till, 2);
}

/// Puts the named reads `own` of GPU `g` of `w` behind `all`. None: an event has no number.
fn add_names(all: Vec<OwnRead>, own: Vec<OwnRead>, g: u64, w: u64) -> (r: Option<Vec<OwnRead>>)
    ensures
        r matches Some(r) ==> r@ == all@ + names_on(own@, g as int, w as int),
{
    let ghost had = all@;
    let mut all = all;
    assert(all@ =~= had + names_on(own@.take(0), g as int, w as int));
    for o in it: own
        invariant
            it.seq() == own@,
            all@ == had + names_on(own@.take(it.index@), g as int, w as int),
    {
        let OwnRead { event, view, why } = o;
        let event = event.checked_mul(w)?.checked_add(g)?;
        all.push(OwnRead { event, view, why });
        proof {
            let i = it.index@;
            assert(own@.take(i + 1) =~= own@.take(i).push(o));
            assert(all@ =~= had + names_on(own@.take(i + 1), g as int, w as int));
        }
    }
    assert(own@.take(own@.len() as int) =~= own@);
    Some(all)
}

/// The refusal of more events than can be counted.
const TOO_MANY: WhyNot = "a contract of ranks that are alike has more launches than can be counted";

/// The refusal of a question that no served contract of ranks that are alike has.
const ASKED_FOR_VALUE: WhyNot = "ranks that are alike ask nothing for the value alone";

/// Whether `a` begins with `b`.
fn begins_with(a: &Vec<Option<u64>>, b: &Vec<Option<u64>>) -> (r: bool)
    ensures
        r ==> b@.len() <= a@.len() && b@ == a@.take(b@.len() as int),
{
    if a.len() < b.len() {
        return false;
    }
    let mut i: usize = 0;
    while i < b.len()
        invariant
            i <= b@.len() <= a@.len(),
            forall|k: int| 0 <= k < i ==> #[trigger] a@[k] == b@[k],
        decreases b@.len() - i,
    {
        let same = match (a[i], b[i]) {
            (Some(x), Some(y)) => x == y,
            (None, None) => true,
            _ => false,
        };
        if !same {
            return false;
        }
        i += 1;
    }
    assert(b@ =~= a@.take(b@.len() as int));
    true
}

/// Whether two operations say the same.
fn is_op(a: &OpSaid, b: &OpSaid) -> (r: bool)
    ensures
        r ==> same_op(*a, *b),
{
    let does = match (a.does, b.does) {
        (OpDoes::Compute, OpDoes::Compute) | (OpDoes::Gather, OpDoes::Gather) => true,
        (OpDoes::Store(x), OpDoes::Store(y)) => x == y,
        _ => false,
    };
    let len = match (a.len, b.len) {
        (Some(x), Some(y)) => x == y,
        (None, None) => true,
        _ => false,
    };
    if !does || !len || !same_text(a.name, b.name) || a.words.len() != b.words.len()
        || !begins_with(&a.words, &b.words) {
        return false;
    }
    assert(a.words@.take(b.words@.len() as int) =~= a.words@);
    true
}

/// Whether two numbers of a key are the same but for the buffers of their words, which are each
/// GPU's own.
fn is_number(a: &Num, b: &Num) -> bool {
    match (a.again().data(), b.again().data()) {
        (Ok(x), Ok(y)) => linear_eq(&x.linear, &y.linear) && x.words.len() == y.words.len(),
        _ => false,
    }
}

/// Whether two lists of keys name the same ports by the same names.
fn is_keys(a: &Vec<(u64, PortKey)>, b: &Vec<(u64, PortKey)>) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut i: usize = 0;
    while i < a.len()
        invariant
            a@.len() == b@.len(),
        decreases a@.len() - i,
    {
        let (x, y) = (&a[i], &b[i]);
        let group = match (&x.1.group, &y.1.group) {
            (Some(g), Some(h)) => is_number(g, h),
            (None, None) => true,
            _ => false,
        };
        if x.0 != y.0 || !group || !is_number(&x.1.index, &y.1.index) {
            return false;
        }
        i += 1;
    }
    true
}

/// Whether two lists of operations and of names say the same.
fn is_said(a: &Vec<OpSaid>, b: &Vec<OpSaid>, x: &Vec<&'static str>, y: &Vec<&'static str>) -> (r:
    bool)
    ensures
        r ==> a@.len() == b@.len() && forall|i: int|
            0 <= i < a@.len() ==> same_op(#[trigger] a@[i], b@[i]),
        r ==> x@.len() == y@.len() && forall|i: int|
            0 <= i < x@.len() ==> (#[trigger] x@[i])@ == y@[i]@,
{
    if a.len() != b.len() || x.len() != y.len() {
        return false;
    }
    let mut i: usize = 0;
    while i < a.len()
        invariant
            i <= a@.len(),
            a@.len() == b@.len(),
            forall|k: int| 0 <= k < i ==> same_op(#[trigger] a@[k], b@[k]),
        decreases a@.len() - i,
    {
        if !is_op(&a[i], &b[i]) {
            return false;
        }
        i += 1;
    }
    let mut i: usize = 0;
    while i < x.len()
        invariant
            i <= x@.len(),
            x@.len() == y@.len(),
            forall|k: int| 0 <= k < i ==> (#[trigger] x@[k])@ == y@[k]@,
        decreases x@.len() - i,
    {
        if !same_text(x[i], y[i]) {
            return false;
        }
        i += 1;
    }
    true
}

/// GPU 0's keys for the ports of each GPU: a plan names a value once, whichever GPU reads it.
fn keys_of_all(zeros: Vec<(u64, PortKey)>, ports: usize, w: usize) -> (r: Vec<(u64, PortKey)>) {
    let mut all: Vec<(u64, PortKey)> = Vec::new();
    let mut g: usize = 0;
    let mut first: u64 = 0;
    while g < w
        decreases w - g,
    {
        let mut i: usize = 0;
        while i < zeros.len()
            decreases zeros.len() - i,
        {
            let k = &zeros[i];
            all.push((k.0.saturating_add(first), k.1.clone()));
            i += 1;
        }
        first = first.saturating_add(ports as u64);
        g += 1;
    }
    all
}

/// [`alike`] of finished contracts with what stands beside them: builds and buffers go launch by
/// launch and buffer by buffer, and of each GPU by GPU; what is said once is GPU 0's, and every
/// other GPU says the same. The first launches of each GPU run once a step, so there are as many of
/// them as GPU 0 has, times the GPUs.
///
/// # Errors
/// As [`alike`]; two GPUs whose operations, parameters, keys or launches once a step are not the
/// same; and a contract that masks a cell, places a row or names its items by a table, which no
/// equal GPUs do.
pub fn alike_built(each: Vec<BuiltContract>) -> (r: Result<BuiltContract, WhyNot>)
    ensures
        r matches Ok(k) ==> {
            let (w, zero) = (each@.len() as int, each@[0]);
            &&& 0 < w
            &&& k.contract.den() == joined(contracts_in(each@))
            &&& forall|g: int| 0 <= g < w ==> same_beside(#[trigger] each@[g], zero)
            &&& k.ops@ == zero.ops@ && k.params@ == zero.params@ && k.once == zero.once * w
            &&& k.builds@.len() == zero.builds@.len() * w && forall|n: int|
                0 <= n < k.builds@.len() ==> #[trigger] k.builds@[n] == each@[n % w].builds@[n / w]
            &&& k.buffers@.len() == zero.buffers@.len() * w && forall|n: int|
                0 <= n < k.buffers@.len() ==> #[trigger] k.buffers@[n] == each@[n % w].buffers@[n
                    / w]
            &&& k.own_reads@ == names_till(each@, w, w)
        },
{
    proof {
        reveal(same_beside);
    }
    let ghost of = each@;
    let w = each.len();
    let mut left = reversed(each);
    let Some(zero) = left.pop() else {
        return Err("a contract of ranks that are alike has no rank");
    };
    assert(zero == of[0]);
    let BuiltContract {
        contract,
        builds,
        ops,
        copies,
        buffers,
        params,
        masked,
        own_reads,
        for_value,
        places,
        keyed,
        once,
        keys,
        together: _,
        idle: _,
    } = zero;
    if masked.len() > 0 || places.len() > 0 || keyed.len() > 0 {
        return Err("ranks that are alike mask no cell, place no row and name no item by a table");
    }
    if for_value.len() > 0 {
        return Err(ASKED_FOR_VALUE);
    }
    let Some(named) = add_names(Vec::new(), own_reads, 0, w as u64) else {
        return Err(TOO_MANY);
    };
    let mut named = named;
    proof {
        lemma_first_names(of, w as int);
    }
    let (launches, many, ports) = (builds.len(), buffers.len(), contract.inputs.len());
    let mut contracts: Vec<ContractData> = Vec::new();
    contracts.push(contract);
    let (mut names, mut held): (NestedLists<&'static str>, NestedLists<BufferSaid>) = (
        NestedLists::new(),
        NestedLists::new(),
    );
    let (a, b) = (names.push_list(), held.push_list());
    names.put_list(a, reversed(builds));
    held.put_list(b, reversed(buffers));
    let copied = copies.len();
    let mut copies = copies;
    assert(copies@.take(copied as int) =~= of[0].copies@);
    let mut g: usize = 1;
    while g < w
        invariant
            1 <= g <= w,
            w == of.len(),
            left@.len() == w - g,
            forall|j: int| 0 <= j < left@.len() ==> #[trigger] left@[j] == of[w - 1 - j],
            contracts@.len() == g,
            forall|h: int| 0 <= h < g ==> #[trigger] contracts@[h] == of[h].contract,
            of[0].builds@.len() == launches,
            of[0].buffers@.len() == many,
            of[0].copies@.len() == copied <= copies@.len(),
            copies@.take(copied as int) == of[0].copies@,
            ops@ == of[0].ops@ && params@ == of[0].params@ && once == of[0].once,
            forall|h: int| 0 <= h < g ==> same_beside(#[trigger] of[h], of[0]),
            names@.len() == g,
            held@.len() == g,
            named@ == names_till(of, g as int, w as int),
            forall|h: int|
                0 <= h < g ==> (#[trigger] names@[h]).len() == launches && forall|k: int|
                    0 <= k < launches ==> #[trigger] names@[h][k] == of[h].builds@[launches - 1
                        - k],
            forall|h: int|
                0 <= h < g ==> (#[trigger] held@[h]).len() == many && forall|k: int|
                    0 <= k < many ==> #[trigger] held@[h][k] == of[h].buffers@[many - 1 - k],
        decreases w - g,
    {
        proof {
            reveal(same_beside);
        }
        let Some(own) = left.pop() else {
            return Err("a contract of ranks that are alike has no rank");
        };
        assert(own == of[g as int]);
        if own.for_value.len() > 0 {
            return Err(ASKED_FOR_VALUE);
        }
        if own.masked.len() > 0 || own.places.len() > 0 || own.keyed.len() > 0 {
            return Err(
                "ranks that are alike mask no cell, place no row and name no item by a table",
            );
        }
        if own.copies.len() != copied || !begins_with(&copies, &own.copies) || !is_said(
            &own.ops,
            &ops,
            &own.params,
            &params,
        ) {
            return Err("ranks that are alike do not compute the same");
        }
        if own.once != once || !is_keys(&own.keys, &keys) {
            return Err("ranks that are alike name not the same ports and launches once a step");
        }
        let BuiltContract { contract, builds, copies: copies_, buffers, own_reads, .. } = own;
        if builds.len() != launches || buffers.len() != many {
            return Err("ranks that are alike have not the same launches and buffers");
        }
        named =
        match add_names(named, own_reads, g as u64, w as u64) {
            Some(named) => named,
            None => return Err(TOO_MANY),
        };
        contracts.push(contract);
        let (a, b) = (names.push_list(), held.push_list());
        names.put_list(a, reversed(builds));
        held.put_list(b, reversed(buffers));
        let mut copies_ = copies_;
        let ghost had = copies@;
        copies.append(&mut copies_);
        assert(copies@.take(copied as int) =~= had.take(copied as int));
        g += 1;
    }
    assert(contracts_den(contracts@) =~= contracts_in(of));
    let ghost (names_, held_) = (names, held);
    let builds = by_turns(names, w, launches);
    let buffers = by_turns(held, w, many);
    proof {
        reveal(in_turn);
        assert forall|n: int| 0 <= n < builds@.len() implies #[trigger] builds@[n] == of[n
            % w as int].builds@[n / w as int] by {
            assert(in_turn(names_, w as int, launches as int, n, builds@[n]));
            assert(names_@[n % w as int].len() == launches);
        }
        assert forall|n: int| 0 <= n < buffers@.len() implies #[trigger] buffers@[n] == of[n
            % w as int].buffers@[n / w as int] by {
            assert(in_turn(held_, w as int, many as int, n, buffers@[n]));
            assert(held_@[n % w as int].len() == many);
        }
    }
    let contract = alike(contracts)?;
    let keys = keys_of_all(keys, ports, w);
    let Some(once) = once.checked_mul(w) else {
        return Err(
            "a contract of ranks that are alike has more launches once a step than can be counted",
        );
    };
    Ok(
        BuiltContract {
            contract,
            builds,
            ops,
            copies,
            buffers,
            params,
            masked,
            own_reads: named,
            for_value,
            places,
            keyed,
            once,
            keys,
            together: None,
            idle: Vec::new(),
        },
    )
}

} // verus!
#[cfg(test)]
#[path = "alike_tests.rs"]
mod tests;
