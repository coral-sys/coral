//! **What a contract's text declares** ([`declaration_of`]): what `Builder::finish` gave, as the
//! plain data that a card hands to a start (`DeclaredWire`). Its promise, `declares`, says each
//! field.
use crate::contract::{BufferSaid, BuiltContract, OpSaid};
use crate::buffer::Usage;
#[cfg(verus_keep_ghost)]
use crate::legal::is_legal;
use crate::legal::range_of;
#[cfg(verus_keep_ghost)]
use crate::ranks::fact_of;
use crate::ranks::is_in_fact;
use crate::wire::{asserts_back, contract_back, view_back};
use coral_plan_ir::data::*;
use coral_plan_ir::ids::BufferIx;
use coral_plan_ir::plugin::kernels::{OwnRead, OwnReadWhy};
use coral_plan_schema::binary::BinaryUse;
use coral_plan_schema::contract_data::{AssertWire, ViewWire};
use coral_plan_schema::declared::{
    DeclaredBuffer, DeclaredParam, DeclaredWire, DeclaredWords, OwnReadWhyWire, OwnReadWire,
};
#[cfg(verus_keep_ghost)]
use coral_plan_verifier::{
    from_wire::{same_assert, same_contract, same_view},
    model_wire::same_list,
    own_reads_wire::same_own_read,
};
use vstd::prelude::*;
#[allow(unused_imports)]
use vstd::view::View as _;

verus! {

// ---------------------------------------------------------------- Buffers
/// On how many GPUs the buffer `b` of `k` stands by itself: on each, of a contract that several
/// make together; one that facts alone name on the first, if they name it on no other; else on the
/// one that the contract is for.
pub closed spec fn copies(k: BuiltContract, b: BufferSaid) -> int {
    match k.together {
        None => 1,
        Some(gpus) => if b.buffer.usage is Fact && !fact_of(
            k.contract,
            (b.buffer.ix.0 + 1) as u64,
        ) {
            1
        } else {
            gpus as int
        },
    }
}

/// The GPU of its copy `q`; none where the contract is for one GPU alone.
pub closed spec fn gpu_of(k: BuiltContract, b: BufferSaid, q: int) -> Option<u64> {
    match k.together {
        None => if b.buffer.gpu.of > 1 {
            Some(b.buffer.gpu.this)
        } else {
            None
        },
        Some(_) => Some(q as u64),
    }
}

/// What the copy on `gpu` is for: scratch where the text says that the buffer is no value there.
pub closed spec fn use_of(k: BuiltContract, b: BufferSaid, gpu: Option<u64>) -> BinaryUse {
    if gpu is Some && k.idle@.contains((b.buffer.place, gpu->Some_0)) {
        BinaryUse::Scratch
    } else {
        match b.buffer.usage {
            Usage::Read => BinaryUse::Read,
            Usage::Write | Usage::Left => BinaryUse::Write,
            Usage::Both | Usage::Flag => BinaryUse::Both,
            Usage::Scratch => BinaryUse::Scratch,
            Usage::Unread => BinaryUse::Unread,
            Usage::Pool => BinaryUse::Pool,
            Usage::Fact => BinaryUse::Fact,
        }
    }
}

/// `w` is copy `q` of the buffer `b`: its name, its GPU (the first, where none is named), its bytes
/// and most rows, and what it is for.
pub closed spec fn is_copy(k: BuiltContract, b: BufferSaid, q: int, w: DeclaredBuffer) -> bool {
    let gpu = gpu_of(k, b, q);
    &&& w.name == b.name
    &&& w.rank == match gpu {
        Some(g) => g,
        None => 0,
    }
    &&& w.bytes == b.bytes
    &&& w.requests == b.most
    &&& w.usage == use_of(k, b, gpu)
}

/// Copy `q` of buffer `i` of `k` has the number `n`: numbers go on from the buffer's own, one a
/// copy.
pub closed spec fn has_number(k: BuiltContract, i: int, q: int, n: int) -> bool {
    &&& 0 <= i < k.buffers@.len() && 0 <= q < copies(k, k.buffers@[i])
    &&& n == k.buffers@[i].buffer.ix.0 + q
}

/// Entry `n` of `all` is a copy of one of the buffers of `k`, that with the number `n`.
#[verifier::opaque]
pub closed spec fn is_told(k: BuiltContract, all: Seq<DeclaredBuffer>, n: int) -> bool {
    exists|i: int, q: int| #[trigger] has_number(k, i, q, n) && is_copy(k, k.buffers@[i], q, all[n])
}

/// **`all` are the buffers of `k`, one for one**: each copy of each buffer stands at its own
/// number, and nothing else is there.
pub closed spec fn buffers_told(k: BuiltContract, all: Seq<DeclaredBuffer>) -> bool {
    &&& forall|i: int, q: int, n: int| #[trigger]
        has_number(k, i, q, n) ==> n < all.len() && is_copy(k, k.buffers@[i], q, all[n])
    &&& forall|n: int| 0 <= n < all.len() ==> #[trigger] is_told(k, all, n)
}

/// How many copies the buffer `b` has.
fn copies_of(k: &BuiltContract, b: &BufferSaid) -> (r: Option<u64>)
    ensures
        r matches Some(n) ==> n == copies(*k, *b),
{
    let gpus = match k.together {
        None => return Some(1),
        Some(gpus) => gpus,
    };
    if !matches!(b.buffer.usage, Usage::Fact) {
        return Some(gpus);
    }
    if b.buffer.ix.0 == u64::MAX {
        return None;
    }
    if is_in_fact(&k.contract, &BufferIx(b.buffer.ix.0 + 1)) {
        Some(gpus)
    } else {
        Some(1)
    }
}

/// Whether the text says that the buffer at `place` is no value on GPU `q`.
fn is_idle(idle: &Vec<(u64, u64)>, place: u64, q: u64) -> (r: bool)
    ensures
        r == idle@.contains((place, q)),
{
    for j in 0..idle.len()
        invariant
            forall|i: int| 0 <= i < j ==> #[trigger] idle@[i] != (place, q),
    {
        if idle[j].0 == place && idle[j].1 == q {
            assert(idle@[j as int] == (place, q));
            return true;
        }
    }
    false
}

/// Copy `q` of the buffer `b`.
fn copy_of(k: &BuiltContract, b: &BufferSaid, q: u64) -> (w: DeclaredBuffer)
    ensures
        is_copy(*k, *b, q as int, w),
{
    let gpu = match k.together {
        None => if b.buffer.gpu.of > 1 {
            Some(b.buffer.gpu.this)
        } else {
            None
        },
        Some(_) => Some(q),
    };
    let (rank, idle) = match gpu {
        Some(g) => (g, is_idle(&k.idle, b.buffer.place, g)),
        None => (0, false),
    };
    let usage = if idle {
        BinaryUse::Scratch
    } else {
        match b.buffer.usage {
            Usage::Read => BinaryUse::Read,
            Usage::Write | Usage::Left => BinaryUse::Write,
            Usage::Both | Usage::Flag => BinaryUse::Both,
            Usage::Scratch => BinaryUse::Scratch,
            Usage::Unread => BinaryUse::Unread,
            Usage::Pool => BinaryUse::Pool,
            Usage::Fact => BinaryUse::Fact,
        }
    };
    DeclaredBuffer { name: b.name, rank, bytes: b.bytes, requests: b.most, usage }
}

/// A place for each number, and what stands there so far.
type Places = Vec<Option<DeclaredBuffer>>;

/// Copy `q` of buffer `i` stands in its place.
spec fn stands(k: BuiltContract, all: Seq<Option<DeclaredBuffer>>, i: int, q: int, n: int) -> bool {
    n < all.len() && all[n] is Some && is_copy(k, k.buffers@[i], q, all[n]->Some_0)
}

/// So does each copy of the buffers before `i`, and each before `q` of that.
#[verifier::opaque]
spec fn all_stand(k: BuiltContract, all: Seq<Option<DeclaredBuffer>>, i: int, q: int) -> bool {
    forall|j: int, p: int, n: int| #[trigger]
        has_number(k, j, p, n) && (j < i || (j == i && p < q)) ==> stands(k, all, j, p, n)
}

/// What stands somewhere is a copy with that number.
#[verifier::opaque]
spec fn all_belong(k: BuiltContract, all: Seq<Option<DeclaredBuffer>>) -> bool {
    forall|n: int|
        0 <= n < all.len() && (#[trigger] all[n]) is Some ==> exists|j: int, p: int| #[trigger]
            has_number(k, j, p, n) && is_copy(k, k.buffers@[j], p, all[n]->Some_0)
}

/// One copy more, in a place that was free.
proof fn lemma_put(
    k: BuiltContract,
    was: Seq<Option<DeclaredBuffer>>,
    i: int,
    q: int,
    n: int,
    w: DeclaredBuffer,
)
    requires
        all_stand(k, was, i, q) && all_belong(k, was),
        has_number(k, i, q, n) && 0 <= n < was.len() && was[n] is None,
        is_copy(k, k.buffers@[i], q, w),
    ensures
        all_stand(k, was.update(n, Some(w)), i, q + 1),
        all_belong(k, was.update(n, Some(w))),
{
    reveal(all_stand);
    reveal(all_belong);
    let now = was.update(n, Some(w));
    assert forall|j: int, p: int, x: int| #[trigger]
        has_number(k, j, p, x) && (j < i || (j == i && p < q + 1)) implies stands(
        k,
        now,
        j,
        p,
        x,
    ) by {
        if j == i && p == q {
            assert(x == n);
        } else {
            assert(stands(k, was, j, p, x));
        }
    }
    assert forall|x: int| 0 <= x < now.len() && (#[trigger] now[x]) is Some implies exists|
        j: int,
        p: int,
    | #[trigger]
        has_number(k, j, p, x) && is_copy(k, k.buffers@[j], p, now[x]->Some_0) by {
        if x == n {
            assert(has_number(k, i, q, x));
        } else {
            assert(was[x] is Some);
        }
    }
}

/// After the last copy of buffer `i` comes the first of the next.
proof fn lemma_next(k: BuiltContract, all: Seq<Option<DeclaredBuffer>>, i: int)
    requires
        0 <= i < k.buffers@.len() && all_stand(k, all, i, copies(k, k.buffers@[i])),
    ensures
        all_stand(k, all, i + 1, 0),
{
    reveal(all_stand);
}

/// A free place for each copy of the buffers of `k`.
fn free_places(k: &BuiltContract) -> (r: Option<Places>)
    ensures
        r matches Some(all) ==> all_stand(*k, all@, 0, 0) && all_belong(*k, all@),
{
    let mut all: Places = Vec::new();
    for i in 0..k.buffers.len()
        invariant
            forall|n: int| 0 <= n < all@.len() ==> #[trigger] all@[n] is None,
    {
        let many = copies_of(k, &k.buffers[i])?;
        for _q in 0..many
            invariant
                forall|n: int| 0 <= n < all@.len() ==> #[trigger] all@[n] is None,
        {
            all.push(None);
        }
    }
    proof {
        reveal(all_stand);
        reveal(all_belong);
    }
    Some(all)
}

/// The buffers of `k`, each copy at its number. None: a number has no place, or two copies have it.
fn placed(k: &BuiltContract) -> (r: Option<Places>)
    ensures
        r matches Some(all) ==> all_stand(*k, all@, k.buffers@.len() as int, 0) && all_belong(
            *k,
            all@,
        ),
{
    let mut all = free_places(k)?;
    for i in 0..k.buffers.len()
        invariant
            all_stand(*k, all@, i as int, 0) && all_belong(*k, all@),
    {
        let b = &k.buffers[i];
        let many = copies_of(k, b)?;
        for q in 0..many
            invariant
                i < k.buffers@.len() && *b == k.buffers@[i as int] && many == copies(*k, *b),
                all_stand(*k, all@, i as int, q as int) && all_belong(*k, all@),
        {
            let n = b.buffer.ix.0.checked_add(q)?;
            if n >= all.len() as u64 || all[n as usize].is_some() {
                return None;
            }
            let w = copy_of(k, b, q);
            let ghost was = all@;
            proof {
                assert(has_number(*k, i as int, q as int, n as int));
                lemma_put(*k, was, i as int, q as int, n as int, w);
            }
            all.set(n as usize, Some(w));
        }
        proof {
            lemma_next(*k, all@, i as int);
        }
    }
    Some(all)
}

/// The buffers of `k`, by their numbers. None: the numbers are not 0, 1, 2 and so on, each once.
fn buffers_of(k: &BuiltContract) -> (r: Option<Vec<DeclaredBuffer>>)
    ensures
        r matches Some(all) ==> buffers_told(*k, all@),
{
    let placed = placed(k)?;
    let ghost full = placed@;
    let mut all: Vec<DeclaredBuffer> = Vec::with_capacity(placed.len());
    for w in it: placed
        invariant
            it.seq() == full,
            all@.len() == it.index@,
            forall|n: int| 0 <= n < all@.len() ==> #[trigger] full[n] == Some(all@[n]),
    {
        all.push(w?);
    }
    proof {
        let last = k.buffers@.len() as int;
        assert forall|i: int, q: int, n: int| #[trigger] has_number(*k, i, q, n) implies n
            < all@.len() && is_copy(*k, k.buffers@[i], q, all@[n]) by {
            reveal(all_stand);
            assert(stands(*k, full, i, q, n));
            assert(full[n] == Some(all@[n]));
        }
        assert forall|n: int| 0 <= n < all@.len() implies #[trigger] is_told(*k, all@, n) by {
            reveal(all_belong);
            reveal(is_told);
            assert(full[n] == Some(all@[n]));
        }
    }
    Some(all)
}

// ---------------------------------------------------------------- Number formats
/// One of the views `all` is of the format with the number `n`.
#[verifier::opaque]
pub closed spec fn one_has(all: Seq<ViewData>, n: u64) -> bool {
    exists|i: int| 0 <= i < all.len() && (#[trigger] all[i]).codec == n
}

/// A view of `c` is of the format with the number `n`: of a launch, an input or an output.
pub closed spec fn is_format(c: ContractData, n: u64) -> bool {
    ||| exists|e: int|
        0 <= e < c.events@.len() && (one_has((#[trigger] c.events@[e]).reads@, n) || one_has(
            c.events@[e].writes@,
            n,
        ))
    ||| exists|p: int| 0 <= p < c.inputs@.len() && (#[trigger] c.inputs@[p]).view.codec == n
    ||| exists|o: int| 0 <= o < c.outputs@.len() && (#[trigger] c.outputs@[o]).view.codec == n
}

/// Each number of `all` is greater than the one before it, so each is there once.
#[verifier::opaque]
pub closed spec fn rises(all: Seq<u64>) -> bool {
    forall|i: int, j: int| 0 <= i < j < all.len() ==> #[trigger] all[i] < #[trigger] all[j]
}

/// `w` has the number `n` and is that entry of the table `known`.
pub closed spec fn is_entry(
    known: Seq<(u64, DeclaredWords)>,
    n: u64,
    w: (u64, DeclaredWords),
) -> bool {
    w.0 == n && exists|j: int|
        0 <= j < known.len() && (#[trigger] known[j]).0 == n && known[j].1.0 == w.1.0
            && known[j].1.1@ == w.1.1@
}

/// **`all` are the formats of the views of `c`**, each number once, in rising order, and as the
/// table `known` has it.
pub closed spec fn formats_told(
    c: ContractData,
    known: Seq<(u64, DeclaredWords)>,
    all: Seq<(u64, DeclaredWords)>,
) -> bool {
    &&& rises(all.map_values(|w: (u64, DeclaredWords)| w.0))
    &&& forall|n: u64| #[trigger]
        is_format(c, n) ==> exists|i: int| 0 <= i < all.len() && (#[trigger] all[i]).0 == n
    &&& forall|i: int|
        0 <= i < all.len() ==> is_format(c, (#[trigger] all[i]).0) && is_entry(
            known,
            all[i].0,
            all[i],
        )
}

/// `n` put in at `at` leaves the others and adds itself.
proof fn lemma_put_in(was: Seq<u64>, at: int, n: u64, x: u64)
    requires
        0 <= at <= was.len(),
    ensures
        was.insert(at, n).contains(x) <==> was.contains(x) || x == n,
{
    let now = was.insert(at, n);
    assert(now[at] == n);
    if now.contains(x) {
        let i = choose|i: int| 0 <= i < now.len() && now[i] == x;
        if i < at {
            assert(was[i] == x);
        } else if i > at {
            assert(was[i - 1] == x);
        }
    }
    if was.contains(x) {
        let i = choose|i: int| 0 <= i < was.len() && was[i] == x;
        if i < at {
            assert(now[i] == x);
        } else {
            assert(now[i + 1] == x);
        }
    }
}

/// And they rise still, if it stands between a smaller and a larger one.
proof fn lemma_still_rises(was: Seq<u64>, at: int, n: u64)
    requires
        rises(was) && 0 <= at <= was.len(),
        at > 0 ==> was[at - 1] < n,
        at < was.len() ==> n < was[at],
    ensures
        rises(was.insert(at, n)),
{
    reveal(rises);
    let now = was.insert(at, n);
    assert forall|i: int, j: int| 0 <= i < j < now.len() implies #[trigger] now[i]
        < #[trigger] now[j] by {
        if j < at {
            assert(was[i] < was[j]);
        } else if j == at {
            assert(i == at - 1 || was[i] < was[at - 1]);
        } else if i < at {
            assert(was[i] < was[j - 1]);
        } else if i == at {
            assert(at == j - 1 || was[at] < was[j - 1]);
        } else {
            assert(was[i - 1] < was[j - 1]);
        }
    }
}

/// Puts `n` among the rising numbers `all`, if it is not there.
fn add(all: &mut Vec<u64>, n: u64)
    requires
        rises(old(all)@),
    ensures
        rises(final(all)@),
        forall|x: u64| #[trigger] final(all)@.contains(x) <==> old(all)@.contains(x) || x == n,
{
    let mut at = 0;
    while at < all.len() && all[at] < n
        invariant
            at <= all@.len() && all@ == old(all)@,
            at > 0 ==> all@[at - 1] < n,
        decreases all@.len() - at,
    {
        at += 1;
    }
    let ghost was = all@;
    if at < all.len() && all[at] == n {
        assert(was[at as int] == n);
        return;
    }
    all.insert(at, n);
    proof {
        lemma_still_rises(was, at as int, n);
        assert forall|x: u64| #[trigger] all@.contains(x) <==> was.contains(x) || x == n by {
            lemma_put_in(was, at as int, n, x);
        }
    }
}

/// One view more.
proof fn lemma_one_view(views: Seq<ViewData>, i: int, n: u64)
    requires
        0 <= i < views.len(),
    ensures
        one_has(views.take(i + 1), n) == (one_has(views.take(i), n) || views[i].codec == n),
{
    reveal(one_has);
    let (few, more) = (views.take(i), views.take(i + 1));
    if one_has(few, n) {
        let j = choose|j: int| 0 <= j < few.len() && (#[trigger] few[j]).codec == n;
        assert(more[j].codec == n);
    }
    if one_has(more, n) {
        let j = choose|j: int| 0 <= j < more.len() && (#[trigger] more[j]).codec == n;
        if j < i {
            assert(few[j].codec == n);
        }
    }
    assert(more[i].codec == views[i].codec);
}

/// Puts the formats of the views `views` among them.
fn add_all(all: &mut Vec<u64>, views: &Vec<ViewData>)
    requires
        rises(old(all)@),
    ensures
        rises(final(all)@),
        forall|x: u64| #[trigger]
            final(all)@.contains(x) <==> old(all)@.contains(x) || one_has(views@, x),
{
    proof {
        reveal(one_has);
    }
    let ghost had = all@;
    for i in 0..views.len()
        invariant
            rises(all@),
            forall|x: u64| #[trigger]
                all@.contains(x) <==> had.contains(x) || one_has(views@.take(i as int), x),
    {
        let ghost was = all@;
        add(all, views[i].codec);
        proof {
            assert forall|x: u64| #[trigger]
                all@.contains(x) <==> had.contains(x) || one_has(views@.take(i + 1), x) by {
                lemma_one_view(views@, i as int, x);
                assert(was.contains(x) <==> had.contains(x) || one_has(views@.take(i as int), x));
            }
        }
    }
    assert(views@.take(views@.len() as int) =~= views@);
}

/// The formats of the first launches, inputs and outputs of `c`.
#[verifier::opaque]
spec fn is_among(c: ContractData, e: int, p: int, o: int, n: u64) -> bool {
    ||| exists|x: int|
        0 <= x < e && (one_has((#[trigger] c.events@[x]).reads@, n) || one_has(
            c.events@[x].writes@,
            n,
        ))
    ||| exists|x: int| 0 <= x < p && (#[trigger] c.inputs@[x]).view.codec == n
    ||| exists|x: int| 0 <= x < o && (#[trigger] c.outputs@[x]).view.codec == n
}

/// One more of each.
proof fn lemma_among(c: ContractData, e: int, p: int, o: int, n: u64)
    requires
        0 <= e && 0 <= p && 0 <= o,
    ensures
        !is_among(c, 0, 0, 0, n),
        is_among(c, e + 1, p, o, n) == (is_among(c, e, p, o, n) || one_has(c.events@[e].reads@, n)
            || one_has(c.events@[e].writes@, n)),
        is_among(c, e, p + 1, o, n) == (is_among(c, e, p, o, n) || c.inputs@[p].view.codec == n),
        is_among(c, e, p, o + 1, n) == (is_among(c, e, p, o, n) || c.outputs@[o].view.codec == n),
        is_among(c, c.events@.len() as int, c.inputs@.len() as int, c.outputs@.len() as int, n)
            == is_format(c, n),
{
    reveal(is_among);
}

/// `all` are the formats of the first `e` launches, `p` inputs and `o` outputs of `c`, rising.
#[verifier::opaque]
spec fn are_among(c: ContractData, e: int, p: int, o: int, all: Seq<u64>) -> bool {
    rises(all) && forall|n: u64| #[trigger] all.contains(n) <==> is_among(c, e, p, o, n)
}

/// The formats of the launches of `c`.
fn of_events(c: &ContractData) -> (all: Vec<u64>)
    ensures
        are_among(*c, c.events@.len() as int, 0, 0, all@),
{
    let mut all: Vec<u64> = Vec::new();
    proof {
        reveal(are_among);
        reveal(rises);
        assert forall|n: u64| #[trigger] all@.contains(n) <==> is_among(*c, 0, 0, 0, n) by {
            lemma_among(*c, 0, 0, 0, n);
        }
    }
    for e in 0..c.events.len()
        invariant
            are_among(*c, e as int, 0, 0, all@),
    {
        proof {
            reveal(are_among);
        }
        let ghost was = all@;
        add_all(&mut all, &c.events[e].reads);
        let ghost then = all@;
        add_all(&mut all, &c.events[e].writes);
        proof {
            assert forall|n: u64| #[trigger] all@.contains(n) <==> is_among(*c, e + 1, 0, 0, n) by {
                lemma_among(*c, e as int, 0, 0, n);
                assert(then.contains(n) <==> was.contains(n) || one_has(
                    c.events@[e as int].reads@,
                    n,
                ));
            }
        }
    }
    all
}

/// And of its inputs.
fn with_inputs(c: &ContractData, all: &mut Vec<u64>)
    requires
        are_among(*c, c.events@.len() as int, 0, 0, old(all)@),
    ensures
        are_among(*c, c.events@.len() as int, c.inputs@.len() as int, 0, final(all)@),
{
    let ghost es = c.events@.len() as int;
    for p in 0..c.inputs.len()
        invariant
            es >= 0 && are_among(*c, es, p as int, 0, all@),
    {
        proof {
            reveal(are_among);
        }
        add(all, c.inputs[p].view.codec);
        proof {
            assert forall|n: u64| #[trigger]
                all@.contains(n) <==> is_among(*c, es, p + 1, 0, n) by {
                lemma_among(*c, es, p as int, 0, n);
            }
        }
    }
}

/// And of its outputs.
fn with_outputs(c: &ContractData, all: &mut Vec<u64>)
    requires
        are_among(*c, c.events@.len() as int, c.inputs@.len() as int, 0, old(all)@),
    ensures
        are_among(
            *c,
            c.events@.len() as int,
            c.inputs@.len() as int,
            c.outputs@.len() as int,
            final(all)@,
        ),
{
    let ghost (es, ps) = (c.events@.len() as int, c.inputs@.len() as int);
    for o in 0..c.outputs.len()
        invariant
            es >= 0 && ps >= 0 && are_among(*c, es, ps, o as int, all@),
    {
        proof {
            reveal(are_among);
        }
        add(all, c.outputs[o].view.codec);
        proof {
            assert forall|n: u64| #[trigger]
                all@.contains(n) <==> is_among(*c, es, ps, o + 1, n) by {
                lemma_among(*c, es, ps, o as int, n);
            }
        }
    }
}

/// The numbers of the formats of `c`, rising.
fn numbers_of(c: &ContractData) -> (all: Vec<u64>)
    ensures
        rises(all@) && forall|n: u64| #[trigger] all@.contains(n) <==> is_format(*c, n),
{
    let mut all = of_events(c);
    with_inputs(c, &mut all);
    with_outputs(c, &mut all);
    proof {
        reveal(are_among);
        assert forall|n: u64| #[trigger] all@.contains(n) <==> is_format(*c, n) by {
            lemma_among(
                *c,
                c.events@.len() as int,
                c.inputs@.len() as int,
                c.outputs@.len() as int,
                n,
            );
        }
    }
    all
}

/// The words `v` once more.
fn again(v: &Vec<Option<u64>>) -> (r: Vec<Option<u64>>)
    ensures
        r@ == v@,
{
    let mut r: Vec<Option<u64>> = Vec::with_capacity(v.len());
    for i in 0..v.len()
        invariant
            r@ == v@.take(i as int),
    {
        r.push(v[i]);
        assert(v@.take(i + 1) =~= v@.take(i as int).push(v@[i as int]));
    }
    assert(v@.take(v@.len() as int) =~= v@);
    r
}

/// The entry of `known` with the number `n`.
fn entry(known: &Vec<(u64, DeclaredWords)>, n: u64) -> (r: Option<(u64, DeclaredWords)>)
    ensures
        r matches Some(w) ==> is_entry(known@, n, w),
{
    for j in 0..known.len() {
        if known[j].0 == n {
            let words = again(&known[j].1.1);
            let w = (n, (known[j].1.0, words));
            assert(known@[j as int].0 == n && known@[j as int].1.0 == w.1.0 && known@[j as int].1.1@
                == w.1.1@);
            return Some(w);
        }
    }
    None
}

/// An entry for each of `numbers` is one for each number among them.
proof fn lemma_there(numbers: Seq<u64>, all: Seq<(u64, DeclaredWords)>, n: u64)
    requires
        numbers.contains(n) && all.len() == numbers.len(),
        forall|i: int| 0 <= i < all.len() ==> (#[trigger] all[i]).0 == numbers[i],
    ensures
        exists|i: int| 0 <= i < all.len() && (#[trigger] all[i]).0 == n,
{
    let i = choose|i: int| 0 <= i < numbers.len() && numbers[i] == n;
    assert(all[i].0 == n);
}

/// The formats of the views of `c`, out of the table `known`. None: it has not one of them.
fn formats_of(c: &ContractData, known: &Vec<(u64, DeclaredWords)>) -> (r: Option<
    Vec<(u64, DeclaredWords)>,
>)
    ensures
        r matches Some(all) ==> formats_told(*c, known@, all@),
{
    let numbers = numbers_of(c);
    let mut all: Vec<(u64, DeclaredWords)> = Vec::with_capacity(numbers.len());
    for i in 0..numbers.len()
        invariant
            all@.len() == i,
            forall|x: int|
                0 <= x < i ==> (#[trigger] all@[x]).0 == numbers@[x] && is_entry(
                    known@,
                    numbers@[x],
                    all@[x],
                ),
    {
        all.push(entry(known, numbers[i])?);
    }
    proof {
        let ns = all@.map_values(|w: (u64, DeclaredWords)| w.0);
        assert(ns =~= numbers@);
        assert forall|n: u64| #[trigger] is_format(*c, n) implies exists|i: int|
            0 <= i < all@.len() && (#[trigger] all@[i]).0 == n by {
            assert(numbers@.contains(n));
            lemma_there(numbers@, all@, n);
        }
        assert forall|i: int| 0 <= i < all@.len() implies is_format(*c, (#[trigger] all@[i]).0)
            && is_entry(known@, all@[i].0, all@[i]) by {
            assert(numbers@.contains(numbers@[i]));
        }
    }
    Some(all)
}

// ---------------------------------------------------------------- Counts and operations
/// **`all` are the counts of `c`**, by their numbers: each with its name and, if it has one, its
/// legal range.
pub closed spec fn counts_told(
    c: ContractData,
    names: Seq<&'static str>,
    all: Seq<DeclaredParam>,
) -> bool {
    all.len() == names.len() && forall|n: int|
        0 <= n < all.len() ==> (#[trigger] all[n]).name == names[n] && (all[n].range matches Some(r)
            ==> is_legal(c, n as u64, r))
}

fn counts_of(c: &ContractData, names: &[&'static str]) -> (all: Vec<DeclaredParam>)
    ensures
        counts_told(*c, names@, all@),
{
    let mut all: Vec<DeclaredParam> = Vec::with_capacity(names.len());
    for n in 0..names.len()
        invariant
            all@.len() == n,
            forall|i: int|
                0 <= i < n ==> (#[trigger] all@[i]).name == names@[i] && (
                all@[i].range matches Some(r) ==> is_legal(*c, i as u64, r)),
    {
        all.push(DeclaredParam { name: names[n], range: range_of(c, n as u64) });
    }
    all
}

/// **`all` are the operations `ops`**, each with its name and its words.
pub closed spec fn ops_told(ops: Seq<OpSaid>, all: Seq<DeclaredWords>) -> bool {
    all.len() == ops.len() && forall|i: int|
        0 <= i < all.len() ==> (#[trigger] all[i]).0 == ops[i].name && all[i].1@ == ops[i].words@
}

fn ops_of(ops: Vec<OpSaid>) -> (all: Vec<DeclaredWords>)
    ensures
        ops_told(ops@, all@),
{
    let mut all: Vec<DeclaredWords> = Vec::with_capacity(ops.len());
    for o in it: ops
        invariant
            it.seq() == ops@,
            all@.len() == it.index@,
            forall|i: int|
                0 <= i < all@.len() ==> (#[trigger] all@[i]).0 == ops@[i].name && all@[i].1@
                    == ops@[i].words@,
    {
        all.push((o.name, o.words));
    }
    all
}

fn views_back(m: Vec<ViewData>) -> (w: Vec<ViewWire>)
    ensures
        same_list(w@, m@, |a: ViewWire, b: ViewData| same_view(a, b)),
{
    let mut w: Vec<ViewWire> = Vec::with_capacity(m.len());
    for b in it: m
        invariant
            it.seq() == m@,
            w@.len() == it.index@,
            forall|i: int| 0 <= i < w@.len() ==> same_view(#[trigger] w@[i], #[trigger] m@[i]),
    {
        w.push(view_back(b));
    }
    proof {
        reveal(same_list);
    }
    w
}

fn own_reads_back(m: Vec<OwnRead>) -> (w: Vec<OwnReadWire>)
    ensures
        same_list(w@, m@, |a: OwnReadWire, b: OwnRead| same_own_read(a, b)),
{
    let mut w: Vec<OwnReadWire> = Vec::with_capacity(m.len());
    for b in it: m
        invariant
            it.seq() == m@,
            w@.len() == it.index@,
            forall|i: int| 0 <= i < w@.len() ==> same_own_read(#[trigger] w@[i], #[trigger] m@[i]),
    {
        reveal(same_own_read);
        let OwnRead { event, view, why } = b;
        let why = match why {
            OwnReadWhy::WrittenInside => OwnReadWhyWire::WrittenInside,
            OwnReadWhy::ChangesNothing => OwnReadWhyWire::ChangesNothing,
        };
        w.push(OwnReadWire { event, view: view_back(view), why });
    }
    proof {
        reveal(same_list);
    }
    w
}

// ---------------------------------------------------------------- The whole
/// **`w` declares what `finish` gave, `k`**: the contract with nothing changed; the build of each
/// launch; the operations; the formats of its views, by the table `known`; the counts, called
/// `names`, each in its legal range; the buffers, one for one; and as they are the inputs that
/// place other rows, the cells that count for nothing, the named reads of its own scratch, the
/// facts that are asked for the value, and how many launches run once.
pub closed spec fn declares(
    k: BuiltContract,
    names: Seq<&'static str>,
    known: Seq<(u64, DeclaredWords)>,
    w: DeclaredWire,
) -> bool {
    &&& same_contract(w.contract, k.contract)
    &&& w.builds@ == k.builds@
    &&& ops_told(k.ops@, w.ops@)
    &&& formats_told(k.contract, known, w.codecs@)
    &&& counts_told(k.contract, names, w.params@)
    &&& buffers_told(k, w.buffers@)
    &&& w.placement_ports@ == k.places@
    &&& same_list(w.masked@, k.masked@, |a: ViewWire, b: ViewData| same_view(a, b))
    &&& same_list(w.own_reads@, k.own_reads@, |a: OwnReadWire, b: OwnRead| same_own_read(a, b))
    &&& same_list(w.for_value@, k.for_value@, |a: AssertWire, b: AssertData| same_assert(a, b))
    &&& w.once_launches == k.once
}

/// **The declaration of what `finish` gave.** None: a fact is about a stored value, the buffers
/// have not the numbers 0, 1, 2 and so on, each once, or a format is not in the table.
pub fn declaration_of(
    k: BuiltContract,
    names: &[&'static str],
    known: &Vec<(u64, DeclaredWords)>,
) -> (r: Option<DeclaredWire>)
    ensures
        r matches Some(w) ==> declares(k, names@, known@, w),
{
    let buffers = buffers_of(&k)?;
    let codecs = formats_of(&k.contract, known)?;
    let params = counts_of(&k.contract, names);
    let BuiltContract { contract, builds, ops, masked, own_reads, for_value, places, once, .. } = k;
    Some(
        DeclaredWire {
            contract: contract_back(contract)?,
            builds,
            ops: ops_of(ops),
            codecs,
            params,
            buffers,
            placement_ports: places,
            masked: views_back(masked),
            own_reads: own_reads_back(own_reads),
            for_value: asserts_back(for_value)?,
            once_launches: once,
        },
    )
}

} // verus!
