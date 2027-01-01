//! The buffers that a contract goes by and those that it writes, as lists of numbers: what
//! `may_join` asks of every buffer is asked of the listed ones.
#![allow(
    clippy::ptr_arg,
    reason = "the plan data holds Vecs, and their views are what the statements read"
)]
#[cfg(verus_keep_ghost)]
use super::joined::*;
use coral_plan_ir::data::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::View;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::*;
use vstd::prelude::*;
use vstd::view::View as _; // the trait behind `@`

verus! {

/// `xs` has the number of buffer `b`.
pub(super) open spec fn lists(xs: Seq<u64>, b: BufferId) -> bool {
    exists|i: int| 0 <= i < xs.len() && #[trigger] xs[i] as nat == b.0
}

/// All that `a` has, `b` has.
pub(super) open spec fn more(a: Seq<u64>, b: Seq<u64>) -> bool {
    forall|x: BufferId| #[trigger] lists(a, x) ==> lists(b, x)
}

/// Where the list has `x`.
pub(super) proof fn lemma_listed(xs: Seq<u64>, x: BufferId) -> (i: int)
    requires
        lists(xs, x),
    ensures
        0 <= i < xs.len() && xs[i] as nat == x.0,
{
    choose|i: int| 0 <= i < xs.len() && #[trigger] xs[i] as nat == x.0
}

/// The word of `a` that lies in `b`.
proof fn lemma_word_in(a: Affine, b: BufferId) -> (k: int)
    requires
        affine_uses_buffer(a, b),
    ensures
        0 <= k < a.words.len() && a.words[k].1.buffer == b,
{
    choose|k: int| 0 <= k < a.words.len() && (#[trigger] a.words[k]).1.buffer == b
}

/// The cell of `cs` that lies in `b`.
proof fn lemma_cell_in(cs: Seq<Cell>, b: BufferId) -> (k: int)
    requires
        cells_in(cs, b),
    ensures
        0 <= k < cs.len() && cs[k].buffer == b,
{
    choose|k: int| 0 <= k < cs.len() && (#[trigger] cs[k]).buffer == b
}

/// Which of the first `n` views lies in `b`.
proof fn lemma_view_in(vs: Seq<View>, n: int, b: BufferId) -> (j: int)
    requires
        exists|j: int| 0 <= j < n && lies_in(#[trigger] vs[j], b),
    ensures
        0 <= j < n && lies_in(vs[j], b),
{
    choose|j: int| 0 <= j < n && lies_in(#[trigger] vs[j], b)
}

/// A number of the list that is not below `n`.
pub(super) proof fn lemma_not_below(xs: Seq<u64>, n: u64) -> (b: BufferId)
    requires
        exists|b: BufferId| #[trigger] lists(xs, b) && b.0 >= n,
    ensures
        lists(xs, b) && b.0 >= n,
{
    choose|b: BufferId| #[trigger] lists(xs, b) && b.0 >= n
}

/// A number that both lists have.
pub(super) proof fn lemma_in_both(xs: Seq<u64>, ys: Seq<u64>) -> (b: BufferId)
    requires
        exists|b: BufferId| #[trigger] lists(xs, b) && lists(ys, b),
    ensures
        lists(xs, b) && lists(ys, b),
{
    choose|b: BufferId| #[trigger] lists(xs, b) && lists(ys, b)
}

/// Whether `xs` has `b`.
pub(super) fn has(xs: &Vec<u64>, b: u64) -> (r: bool)
    ensures
        r == lists(xs@, BufferId(b as nat)),
{
    let mut i: usize = 0;
    while i < xs.len()
        invariant
            i <= xs@.len(),
            forall|j: int| 0 <= j < i ==> xs@[j] != b,
        decreases xs@.len() - i,
    {
        if xs[i] == b {
            assert(xs@[i as int] as nat == BufferId(b as nat).0);
            return true;
        }
        i += 1;
    }
    false
}

/// Puts `b` in, once.
pub(super) fn put(to: &mut Vec<u64>, b: u64)
    ensures
        forall|x: BufferId| #[trigger]
            lists(final(to)@, x) <==> lists(old(to)@, x) || x.0 == b as nat,
{
    if has(to, b) {
        return;
    }
    let ghost was = to@;
    to.push(b);
    proof {
        assert(to@[was.len() as int] as nat == b as nat);
        assert forall|x: BufferId| #[trigger] lists(was, x) implies lists(to@, x) by {
            let i = lemma_listed(was, x);
            assert(to@[i] == was[i]);
        }
        assert forall|x: BufferId| #[trigger] lists(to@, x) implies lists(was, x) || x.0
            == b as nat by {
            let i = lemma_listed(to@, x);
            if i < was.len() {
                assert(was[i] == to@[i]);
            }
        }
    }
}

/// The buffers of whose words `a` is made.
pub(super) fn put_words(a: &AffineData, to: &mut Vec<u64>)
    ensures
        more(old(to)@, final(to)@),
        forall|b: BufferId| #[trigger] affine_uses_buffer(a.den(), b) ==> lists(final(to)@, b),
{
    let mut i: usize = 0;
    while i < a.words.len()
        invariant
            i <= a.words@.len(),
            more(old(to)@, to@),
            forall|j: int, b: BufferId|
                0 <= j < i && b.0 == (#[trigger] a.words@[j]).1.buffer.0 as nat
                    ==> #[trigger] lists(to@, b),
        decreases a.words@.len() - i,
    {
        put(to, a.words[i].1.buffer.0);
        i += 1;
    }
    assert forall|b: BufferId| #[trigger] affine_uses_buffer(a.den(), b) implies lists(to@, b) by {
        let k = lemma_word_in(a.den(), b);
        assert(a.den().words.len() == a.words@.len());
        assert(a.den().words[k].1.buffer.0 == a.words@[k].1.buffer.0 as nat);
    }
}

/// [`put_words`] of each of `all`.
pub(super) fn put_words_of(all: &Vec<AffineData>, to: &mut Vec<u64>)
    ensures
        more(old(to)@, final(to)@),
        forall|i: int, b: BufferId|
            0 <= i < all@.len() && #[trigger] affine_uses_buffer(affines_den(all@)[i], b) ==> lists(
                final(to)@,
                b,
            ),
{
    let mut i: usize = 0;
    while i < all.len()
        invariant
            i <= all@.len(),
            more(old(to)@, to@),
            forall|j: int, b: BufferId|
                0 <= j < i && #[trigger] affine_uses_buffer(affines_den(all@)[j], b) ==> lists(
                    to@,
                    b,
                ),
        decreases all@.len() - i,
    {
        assert(affines_den(all@)[i as int] == all@[i as int].den());
        put_words(&all[i], to);
        i += 1;
    }
}

/// The buffers that `cs` lie in.
fn put_cells(cs: &Vec<CellData>, to: &mut Vec<u64>)
    ensures
        forall|b: BufferId| #[trigger]
            lists(final(to)@, b) <==> lists(old(to)@, b) || cells_in(cells_den(cs@), b),
{
    let mut i: usize = 0;
    while i < cs.len()
        invariant
            i <= cs@.len(),
            forall|b: BufferId| #[trigger]
                lists(to@, b) <==> lists(old(to)@, b) || cells_in(cells_den(cs@).take(i as int), b),
        decreases cs@.len() - i,
    {
        let ghost (all, at) = (cells_den(cs@), i as int);
        put(to, cs[i].buffer.0);
        proof {
            assert(all[at] == cs@[at].den());
            assert forall|b: BufferId| #[trigger]
                cells_in(all.take(at + 1), b) <==> cells_in(all.take(at), b) || b.0
                    == cs@[at].buffer.0 as nat by {
                if cells_in(all.take(at), b) {
                    let k = lemma_cell_in(all.take(at), b);
                    assert(all.take(at + 1)[k].buffer == b);
                }
                if b.0 == cs@[at].buffer.0 as nat {
                    assert(all.take(at + 1)[at].buffer == b);
                }
                if cells_in(all.take(at + 1), b) {
                    let k = lemma_cell_in(all.take(at + 1), b);
                    if k < at {
                        assert(all.take(at)[k].buffer == b);
                    }
                }
            }
        }
        i += 1;
    }
    assert(cells_den(cs@).take(cs@.len() as int) =~= cells_den(cs@));
}

/// The words of where `cs` lie.
fn put_cell_words(cs: &Vec<CellData>, to: &mut Vec<u64>)
    ensures
        more(old(to)@, final(to)@),
        forall|i: int, b: BufferId|
            0 <= i < cs@.len() && #[trigger] affine_uses_buffer(cells_den(cs@)[i].offset, b)
                ==> lists(final(to)@, b),
{
    let mut i: usize = 0;
    while i < cs.len()
        invariant
            i <= cs@.len(),
            more(old(to)@, to@),
            forall|j: int, b: BufferId|
                0 <= j < i && #[trigger] affine_uses_buffer(cells_den(cs@)[j].offset, b) ==> lists(
                    to@,
                    b,
                ),
        decreases cs@.len() - i,
    {
        assert(cells_den(cs@)[i as int] == cs@[i as int].den());
        put_words(&cs[i].offset, to);
        i += 1;
    }
}

/// The buffers in which cells or write units of `v` lie.
pub(super) fn put_places(v: &ViewData, to: &mut Vec<u64>)
    ensures
        forall|b: BufferId| #[trigger]
            lists(final(to)@, b) <==> lists(old(to)@, b) || lies_in(v.den(), b),
{
    proof {
        reveal(ViewData::den);
    }
    put_cells(&v.cells, to);
    put_cells(&v.write_units, to);
}

/// The buffers of whose words the guards and the places of `v` are made.
pub(super) fn put_view_words(v: &ViewData, to: &mut Vec<u64>)
    ensures
        more(old(to)@, final(to)@),
        forall|b: BufferId| #[trigger] view_loads(v.den(), b) ==> lists(final(to)@, b),
{
    proof {
        reveal(ViewData::den);
    }
    put_words_of(&v.guards, to);
    put_cell_words(&v.cells, to);
    put_cell_words(&v.write_units, to);
}

/// The buffers of whose words the pin's guards are made.
fn put_pin(p: &Option<PinData>, to: &mut Vec<u64>)
    ensures
        more(old(to)@, final(to)@),
        forall|b: BufferId| #[trigger] pin_loads(opt_pin(*p), b) ==> lists(final(to)@, b),
{
    proof {
        lemma_no_pin();
        if let Some(x) = p {
            lemma_pinned(x.den());
        }
    }
    if let Some(x) = p {
        put_words_of(&x.guards, to);
    }
}

fn put_family(x: &FamilyData, to: &mut Vec<u64>)
    ensures
        more(old(to)@, final(to)@),
        forall|b: BufferId| #[trigger]
            affine_uses_buffer(x.den().value, b) ==> lists(final(to)@, b),
        forall|i: int, b: BufferId|
            0 <= i < x.den().guards.len() && #[trigger] affine_uses_buffer(x.den().guards[i], b)
                ==> lists(final(to)@, b),
{
    put_words(&x.value, to);
    put_words_of(&x.guards, to);
}

/// The buffers of whose words the whole-number fact `a` speaks. `false`: it is a fact about a
/// value.
pub(super) fn put_fact(a: &AssertData, to: &mut Vec<u64>) -> (r: bool)
    ensures
        more(old(to)@, final(to)@),
        r ==> forall|b: BufferId| #[trigger] fact_loads(a.den(), b) ==> lists(final(to)@, b),
{
    proof {
        reveal(AssertData::den);
    }
    match a {
        AssertData::Stores { .. } => {
            return false;
        },
        AssertData::AllHold { guards, conclusion, .. } => {
            put_words(conclusion, to);
            put_words_of(guards, to);
        },
        AssertData::Distinct { guards, value, .. } => {
            put_words(value, to);
            put_words_of(guards, to);
        },
        AssertData::Apart { left, right } => {
            put_family(left, to);
            put_family(right, to);
        },
    }
    true
}

/// The buffers by whose words port `p` goes.
pub(super) fn put_port(p: &PortData, to: &mut Vec<u64>)
    ensures
        more(old(to)@, final(to)@),
        forall|b: BufferId| #[trigger] port_goes_by(p.den(), b) ==> lists(final(to)@, b),
{
    put_view_words(&p.view, to);
    put_words(&p.members, to);
    put_pin(&p.pin, to);
    put_words_of(&p.zero, to);
}

/// The buffers by whose words output `o` goes.
pub(super) fn put_output(o: &OutputData, to: &mut Vec<u64>)
    ensures
        more(old(to)@, final(to)@),
        forall|b: BufferId| #[trigger] output_loads(o.den(), b) ==> lists(final(to)@, b),
        forall|b: BufferId| #[trigger] pin_loads(o.den().pin, b) ==> lists(final(to)@, b),
{
    put_view_words(&o.view, to);
    put_words_of(&o.live, to);
    put_pin(&o.pin, to);
}

/// The buffers by whose words node `n` goes.
pub(super) fn put_node(n: &BodyNodeData, to: &mut Vec<u64>)
    ensures
        more(old(to)@, final(to)@),
        forall|b: BufferId| #[trigger] node_goes_by(n.den(), b) ==> lists(final(to)@, b),
{
    put_words(&n.len, to);
    let mut i: usize = 0;
    while i < n.args.len()
        invariant
            i <= n.args@.len(),
            more(old(to)@, to@),
            forall|b: BufferId| #[trigger] affine_uses_buffer(n.len.den(), b) ==> lists(to@, b),
            forall|j: int, b: BufferId|
                0 <= j < i && #[trigger] operand_loads(n.den().args[j], b) ==> lists(to@, b),
        decreases n.args@.len() - i,
    {
        assert(n.den().args[i as int] == n.args@[i as int].den());
        match &n.args[i] {
            OperandData::Carry { init: _, body: _, cont } => put_words(cont, to),
            OperandData::Extended { init: _, body: _, count, own } => {
                put_words(count, to);
                put_words(&own.last, to);
            },
            OperandData::Input(_) | OperandData::Body(_) => {},
        }
        i += 1;
    }
}

/// The buffers of whose words launch `l` is told.
pub(super) fn put_call(l: &LaunchData, to: &mut Vec<u64>)
    ensures
        more(old(to)@, final(to)@),
        forall|b: BufferId| #[trigger] call_loads(l.den(), b) ==> lists(final(to)@, b),
{
    proof {
        reveal(LaunchData::den);
    }
    put_words_of(&l.grid, to);
    put_words_of(&l.block, to);
    let ghost sizes = to@;
    let mut i: usize = 0;
    while i < l.args.len()
        invariant
            i <= l.args@.len(),
            more(old(to)@, sizes) && more(sizes, to@),
            forall|j: int, b: BufferId|
                0 <= j < i && #[trigger] arg_loads(l.args@[j].den(), b) ==> lists(to@, b),
        decreases l.args@.len() - i,
    {
        match &l.args[i] {
            ArgData::Ptr { offset, .. } => put_words(offset, to),
            ArgData::Scalar { value, .. } => put_words(value, to),
            ArgData::Null => {},
        }
        i += 1;
    }
    assert forall|b: BufferId| #[trigger] call_loads(l.den(), b) implies lists(to@, b) by {
        let d = l.den();
        assert(d.slots.len() == l.args@.len());
        assert(forall|i: int| 0 <= i < d.slots.len() ==> #[trigger] d.slots[i] == l.args@[i].den());
    }
}

/// The buffers that contract `k`, of one event and one launch, writes.
pub(super) fn written(k: &ContractData) -> (r: Vec<u64>)
    requires
        k.events@.len() == 1,
    ensures
        forall|b: BufferId| #[trigger] lists(r@, b) <==> writes(k.den(), b),
{
    proof {
        reveal(ContractData::den);
        reveal(EventData::den);
    }
    let all = &k.events[0].writes;
    let ghost den = event(k.den()).writes;
    let mut to: Vec<u64> = Vec::new();
    let mut i: usize = 0;
    while i < all.len()
        invariant
            i <= all@.len() && den.len() == all@.len(),
            forall|j: int| 0 <= j < den.len() ==> #[trigger] den[j] == all@[j].den(),
            forall|b: BufferId| #[trigger]
                lists(to@, b) <==> exists|j: int| 0 <= j < i && lies_in(#[trigger] den[j], b),
        decreases all@.len() - i,
    {
        let ghost was = to@;
        put_places(&all[i], &mut to);
        proof {
            let at = i as int;
            assert(den[at] == all@[at].den());
            assert forall|b: BufferId| #[trigger]
                lists(to@, b) <==> exists|j: int|
                    0 <= j < at + 1 && lies_in(#[trigger] den[j], b) by {
                if lists(was, b) {
                    let j = lemma_view_in(den, at, b);
                    assert(lies_in(den[j], b));
                }
                if exists|j: int| 0 <= j < at + 1 && lies_in(#[trigger] den[j], b) {
                    let j = lemma_view_in(den, at + 1, b);
                    if j < at {
                        assert(lists(was, b));
                    }
                }
            }
        }
        i += 1;
    }
    to
}

/// The buffers that contract `k`, of one event and one launch, goes by.
pub(super) fn gone_by(k: &ContractData) -> (r: Vec<u64>)
    requires
        k.events@.len() == 1 && k.events@[0].launches@.len() == 1,
    ensures
        forall|b: BufferId| #[trigger] goes_by(k.den(), b) ==> lists(r@, b),
{
    proof {
        reveal(ContractData::den);
        reveal(EventData::den);
    }
    let e = &k.events[0];
    let ghost kd = k.den();
    let mut to: Vec<u64> = Vec::new();
    put_words(&k.items, &mut to);
    put_call(&e.launches[0], &mut to);
    let ghost s0 = to@;
    let mut i: usize = 0;
    while i < e.reads.len()
        invariant
            i <= e.reads@.len() && more(s0, to@),
            forall|j: int, b: BufferId|
                0 <= j < i && #[trigger] view_loads(e.reads@[j].den(), b) ==> lists(to@, b),
        decreases e.reads@.len() - i,
    {
        put_view_words(&e.reads[i], &mut to);
        i += 1;
    }
    let ghost s1 = to@;
    i = 0;
    while i < e.writes.len()
        invariant
            i <= e.writes@.len() && more(s1, to@),
            forall|j: int, b: BufferId|
                0 <= j < i && #[trigger] view_loads(e.writes@[j].den(), b) ==> lists(to@, b),
        decreases e.writes@.len() - i,
    {
        put_view_words(&e.writes[i], &mut to);
        i += 1;
    }
    let ghost s3 = to@;
    i = 0;
    while i < k.inputs.len()
        invariant
            i <= k.inputs@.len() && more(s3, to@),
            forall|j: int, b: BufferId|
                0 <= j < i && #[trigger] port_goes_by(k.inputs@[j].den(), b) ==> lists(to@, b),
        decreases k.inputs@.len() - i,
    {
        put_port(&k.inputs[i], &mut to);
        i += 1;
    }
    let ghost s4 = to@;
    i = 0;
    while i < k.body.len()
        invariant
            i <= k.body@.len() && more(s4, to@),
            forall|j: int, b: BufferId|
                0 <= j < i && #[trigger] node_goes_by(k.body@[j].den(), b) ==> lists(to@, b),
        decreases k.body@.len() - i,
    {
        put_node(&k.body[i], &mut to);
        i += 1;
    }
    let ghost s5 = to@;
    i = 0;
    while i < k.outputs.len()
        invariant
            i <= k.outputs@.len() && more(s5, to@),
            forall|j: int, b: BufferId|
                0 <= j < i && #[trigger] output_loads(k.outputs@[j].den(), b) ==> lists(to@, b),
            forall|j: int, b: BufferId|
                0 <= j < i && #[trigger] pin_loads(k.outputs@[j].den().pin, b) ==> lists(to@, b),
        decreases k.outputs@.len() - i,
    {
        put_output(&k.outputs[i], &mut to);
        i += 1;
    }
    proof {
        assert(event(kd) == e.den() && call(kd) == e.launches@[0].den());
        assert(forall|j: int|
            0 <= j < e.reads@.len() ==> #[trigger] event(kd).reads[j] == e.reads@[j].den());
        assert(forall|j: int|
            0 <= j < e.writes@.len() ==> #[trigger] event(kd).writes[j] == e.writes@[j].den());
        assert(forall|j: int|
            0 <= j < k.inputs@.len() ==> #[trigger] kd.inputs[j] == k.inputs@[j].den());
        assert(forall|j: int| 0 <= j < k.body@.len() ==> #[trigger] kd.body[j] == k.body@[j].den());
        assert(forall|j: int|
            0 <= j < k.outputs@.len() ==> #[trigger] kd.outputs[j] == k.outputs@[j].den());
        assert(more(s0, to@));
        assert forall|b: BufferId| #[trigger] goes_by(kd, b) implies lists(to@, b) by {}
    }
    to
}

/// The buffers of whose words contract `k`, of one event, asks for a fact. `None`: it asks for one
/// about a value.
pub(super) fn asked_by(k: &ContractData) -> (r: Option<Vec<u64>>)
    requires
        k.events@.len() == 1,
    ensures
        r matches Some(to) ==> forall|b: BufferId| #[trigger] asks(k.den(), b) ==> lists(to@, b),
{
    proof {
        reveal(ContractData::den);
        reveal(EventData::den);
    }
    let all = &k.events[0].int_pre;
    let mut to: Vec<u64> = Vec::new();
    let mut i: usize = 0;
    while i < all.len()
        invariant
            i <= all@.len(),
            forall|j: int, b: BufferId|
                0 <= j < i && #[trigger] fact_loads(all@[j].den(), b) ==> lists(to@, b),
        decreases all@.len() - i,
    {
        if !put_fact(&all[i], &mut to) {
            return None;
        }
        i += 1;
    }
    proof {
        let e = event(k.den());
        assert(forall|j: int| 0 <= j < all@.len() ==> #[trigger] e.int_pre[j] == all@[j].den());
    }
    Some(to)
}

/// The buffers of whose words contract `k`, of one event, leaves a fact. `None`: it leaves one
/// about a value.
pub(super) fn left_by(k: &ContractData) -> (r: Option<Vec<u64>>)
    requires
        k.events@.len() == 1,
    ensures
        r matches Some(to) ==> forall|b: BufferId| #[trigger] leaves(k.den(), b) ==> lists(to@, b),
{
    proof {
        reveal(ContractData::den);
        reveal(EventData::den);
    }
    let all = &k.events[0].int_post;
    let mut to: Vec<u64> = Vec::new();
    let mut i: usize = 0;
    while i < all.len()
        invariant
            i <= all@.len(),
            forall|j: int, b: BufferId|
                0 <= j < i && #[trigger] fact_loads(all@[j].den(), b) ==> lists(to@, b),
        decreases all@.len() - i,
    {
        if !put_fact(&all[i], &mut to) {
            return None;
        }
        i += 1;
    }
    proof {
        let e = event(k.den());
        assert(forall|j: int| 0 <= j < all@.len() ==> #[trigger] e.int_post[j] == all@[j].den());
    }
    Some(to)
}

/// Whether no buffer is in both lists.
pub(super) fn disjoint(a: &Vec<u64>, b: &Vec<u64>) -> (r: bool)
    ensures
        r == forall|x: BufferId| #[trigger] lists(a@, x) ==> !lists(b@, x),
{
    let mut i: usize = 0;
    while i < a.len()
        invariant
            i <= a@.len(),
            forall|j: int| 0 <= j < i ==> !lists(b@, BufferId(#[trigger] a@[j] as nat)),
        decreases a@.len() - i,
    {
        if has(b, a[i]) {
            assert(lists(a@, BufferId(a@[i as int] as nat)));
            return false;
        }
        i += 1;
    }
    assert forall|x: BufferId| #[trigger] lists(a@, x) implies !lists(b@, x) by {
        let j = lemma_listed(a@, x);
        assert(BufferId(a@[j] as nat) == x);
    }
    true
}

/// Whether no number of `xs` is below `n`.
pub(super) fn none_below(xs: &Vec<u64>, n: u64) -> (r: bool)
    ensures
        r ==> forall|b: BufferId| #[trigger] lists(xs@, b) ==> b.0 >= n,
{
    let mut i: usize = 0;
    while i < xs.len()
        invariant
            i <= xs@.len(),
            forall|j: int| 0 <= j < i ==> #[trigger] xs@[j] >= n,
        decreases xs@.len() - i,
    {
        if xs[i] < n {
            return false;
        }
        i += 1;
    }
    assert forall|b: BufferId| #[trigger] lists(xs@, b) implies b.0 >= n by {
        let k = lemma_listed(xs@, b);
        assert(xs@[k] >= n);
    }
    true
}

/// Whether every number of `a` is below `n`.
pub(super) fn all_below(a: &Vec<u64>, n: u64) -> (r: bool)
    ensures
        r == forall|x: BufferId| #[trigger] lists(a@, x) ==> x.0 < n,
{
    let mut i: usize = 0;
    while i < a.len()
        invariant
            i <= a@.len(),
            forall|j: int| 0 <= j < i ==> #[trigger] a@[j] < n,
        decreases a@.len() - i,
    {
        if a[i] >= n {
            assert(lists(a@, BufferId(a@[i as int] as nat)));
            return false;
        }
        i += 1;
    }
    true
}

} // verus!
