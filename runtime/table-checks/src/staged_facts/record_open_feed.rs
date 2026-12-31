//! **Where a plan's feed table lies, read from the plan once at open** (`open_feed`). A port whose
//! key has group -4 reads an output that an earlier record left on the GPU. It counts its members
//! by one i32 word for each batch token, `has`, and names them by another, `src`. So the plan's own
//! ports say where the two tables are. The kernel reads them on its device. The record check judges
//! them in the inbox, at the words that the plan's copies make equal to the device's before the
//! unit starts. The plan's entry facts of that group say which parameter counts the kept outputs.
//!
//! Refused by name: a port that reads only one of the two words, tables that no copy fills from the
//! block, ranks whose tables come from two places, and a plan that has the ports without the entry
//! fact, or the entry fact without the ports.
use super::record_check::InboxPart;
use super::record_exits::index_form;
use super::record_feed::FeedAt;
#[cfg(verus_keep_ghost)]
use super::record_feed::token_word_at;
use super::copy_chains::CopyChains;
use super::record_open::{param_hi, check_is_part, check_within_pairs, PlanPlacesFault};
use super::rows_param::param_of;
use coral_plan_ir::data::{AffineData, AssertData, BindingData, ContractData, DeploymentData};
use coral_spec::model::value::WordKindData;
use coral_plan_ir::ids::BufferIx;
use coral_plan_units::key_forms::check_is_constant;
use coral_plan_units::paged_read::TableAt;
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use {
    super::cell_facts::same_place,
    super::record_open::{chain_ok, lemma_place_copied, part_of, stands_before, UploadChain},
    super::rows_param::param_term,
    coral_plan_ir::bounds::{input_bounds_ok, lemma_bounds_unit},
    coral_plan_units::key_forms::is_const,
};

verus! {

// ---------------------------------------------------------------- What a plan must say
/// Port `p` of a unit counts its members by the words `has` and names them by the words `src`.
#[verifier::opaque]
pub open spec fn feed_port(
    k: ContractData,
    b: BindingData,
    p: int,
    has: TableAt,
    src: TableAt,
) -> bool {
    &&& 0 <= p < k.inputs@.len() && p < b.inputs@.len() && k.inputs@[p].pin is None
        && b.inputs@[p].pin is None
    &&& k.inputs@[p].members.den() == token_word_at(has) && b.inputs@[p].index.den()
        == token_word_at(src)
}

/// **Table `there` holds the first `n` words of the inbox's table `x` when unit `u` starts**: it is
/// that table, or lies at the same words of a device block that the plan's copies fill from the
/// inbox, by an upload before the unit.
#[verifier::opaque]
pub open spec fn table_before(
    d: DeploymentData,
    q: int,
    x: TableAt,
    there: TableAt,
    n: int,
    u: int,
) -> bool {
    there == x || exists|c: UploadChain| #[trigger]
        chain_ok(d, q, c) && stands_before(c.by, u, 0) && same_place(
            x,
            there,
            WordKindData::I32,
            n,
            c.len as int,
        ) && x.buf == c.inbox.0 && there.buf == c.dev.0
}

/// The term loads a word of table `t`.
#[verifier::opaque]
pub open spec fn reads_table(a: AffineData, t: TableAt) -> bool {
    exists|w: int|
        0 <= w < a.words@.len() && (#[trigger] a.words@[w]).1.buffer.0 == t.buf
            && a.words@[w].1.index.constant == t.at
}

/// If a fact of one coordinate reads one of the two tables over a fixed number of rows, that number
/// is at most `rows`.
#[verifier::opaque]
pub open spec fn fact_within(a: AssertData, has: TableAt, src: TableAt, tokens: int) -> bool {
    match a {
        AssertData::AllHold { bounds, conclusion, .. } => bounds@.len() == 1
            && bounds@[0].terms@.len() == 0 && (reads_table(conclusion, has) || reads_table(
            conclusion,
            src,
        )) ==> bounds@[0].constant <= tokens,
        _ => true,
    }
}

/// **`rows` covers every row whose words the unit reads**: at least its items, whatever the
/// record's parameters are, and the rows that its entry facts speak of. A captured kernel runs over
/// all rows of its class, live or not.
#[verifier::opaque]
pub open spec fn covers_tokens(
    d: DeploymentData,
    q: int,
    k: ContractData,
    has: TableAt,
    src: TableAt,
    tokens: int,
) -> bool {
    &&& k.items.words@.len() == 0 && exists|x: u64| #[trigger]
        param_term(x as nat) == k.items.linear.den() && x < d.plans@[q].frame.params@.len()
            && d.plans@[q].frame.params@[x as int].1 <= tokens
    &&& forall|j: int, i: int|
        0 <= j < k.events@.len() && 0 <= i < k.events@[j].int_pre@.len() ==> fact_within(
            #[trigger] k.events@[j].int_pre@[i],
            has,
            src,
            tokens,
        )
}

/// Port `p` of unit `u` reads the feed table `f` when the unit starts, and no row after `f`'s last.
#[verifier::opaque]
pub open spec fn feed_read(d: DeploymentData, q: int, f: FeedAt, u: int, p: int) -> bool {
    let k = d.contracts@[d.plans@[q].units@[u].contract.0 as int];
    exists|has: TableAt, src: TableAt| #[trigger]
        feed_port(k, d.plans@[q].units@[u].binding, p, has, src) && table_before(
            d,
            q,
            f.has,
            has,
            f.tokens as int,
            u,
        ) && table_before(d, q, f.src, src, f.tokens as int, u) && covers_tokens(
            d,
            q,
            k,
            has,
            src,
            f.tokens as int,
        )
}

/// If entry fact `a` is about kept outputs (group -4), it is about as many entries as the feed's
/// parameter counts.
#[verifier::opaque]
pub open spec fn kept_counted(a: AssertData, prev: Option<u64>) -> bool {
    match a {
        AssertData::Stores { view, target } => is_const(target.group.den(), -4) ==> (
        prev matches Some(p) && view.bounds@.len() > 0 && view.bounds@[0].den() == param_term(
            p as nat,
        )),
        _ => true,
    }
}

/// **The feed table is the plan's**: every port of plan `q` that reads kept outputs reads its count
/// and its entries in `feed`, and every entry fact about kept outputs is about the entries that
/// `feed`'s parameter counts. With `None` the plan has no such port and no such fact. With a table
/// it has at least one such port, so a plan that starts from kept outputs has a unit that reads
/// them.
#[verifier::opaque]
pub open spec fn feed_opened(d: DeploymentData, q: int, feed: Option<FeedAt>) -> bool {
    &&& forall|u: int, p: int|
        0 <= u < d.plans@[q].units@.len() && 0 <= p < d.plans@[q].units@[u].binding.inputs@.len()
            && is_const((#[trigger] d.plans@[q].units@[u].binding.inputs@[p]).group.den(), -4) ==> (
        feed matches Some(f) && feed_read(d, q, f, u, p))
    &&& forall|x: int|
        0 <= x < d.plans@[q].entry@.len() ==> kept_counted(
            #[trigger] d.plans@[q].entry@[x],
            match feed {
                Some(f) => Some(f.prev),
                None => None,
            },
        )
    &&& feed is Some ==> exists|u: int, p: int|
        #![trigger d.plans@[q].units@[u].binding.inputs@[p]]
        0 <= u < d.plans@[q].units@.len() && 0 <= p < d.plans@[q].units@[u].binding.inputs@.len()
            && is_const(d.plans@[q].units@[u].binding.inputs@[p].group.den(), -4)
}

// ---------------------------------------------------------------- Finding it
/// A port that counts its members by one word a row and names them by another, with the two tables
/// where the unit reads them.
pub(super) struct TableMemberPort {
    /// The unit.
    pub unit: usize,
    /// The port.
    #[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "ghost: which port the tables are of"))]
    pub port: Ghost<usize>,
    /// The table of its counts (`has`).
    pub has: TableAt,
    /// The table of its entries (`src`).
    pub src: TableAt,
}

/// Port `x` of plan `q` reads the two tables that `x` names.
pub(super) open(super) spec fn port_found(d: DeploymentData, q: int, x: TableMemberPort) -> bool {
    &&& x.unit < d.plans@[q].units@.len()
    &&& feed_port(
        d.contracts@[d.plans@[q].units@[x.unit as int].contract.0 as int],
        d.plans@[q].units@[x.unit as int].binding,
        x.port@ as int,
        x.has,
        x.src,
    )
}

/// Port `x` of plan `q` reads kept outputs.
spec fn of_feed(d: DeploymentData, q: int, x: TableMemberPort) -> bool {
    is_const(d.plans@[q].units@[x.unit as int].binding.inputs@[x.port@ as int].group.den(), -4)
}

/// `xs` has port `p` of unit `u`.
pub(super) open(super) spec fn listed(xs: Seq<TableMemberPort>, u: int, p: int) -> bool {
    exists|i: int| 0 <= i < xs.len() && (#[trigger] xs[i]).unit == u && xs[i].port@ == p
}

/// The table of i32 words that the term reads at its own row, if the term is such a word.
pub(super) fn token_table(a: &AffineData) -> (r: Option<TableAt>)
    ensures
        r matches Some(t) ==> a.den() == token_word_at(t),
{
    match index_form(a, Some(0)) {
        Some(Some(t)) if matches!(t.kind, WordKindData::I32) => Some(t.at),
        _ => None,
    }
}

/// The two tables of port `p`.
pub(super) fn port_tables(k: &ContractData, b: &BindingData, p: usize) -> (r: Option<
    (TableAt, TableAt),
>)
    ensures
        r matches Some((has, src)) ==> feed_port(*k, *b, p as int, has, src),
{
    if p >= k.inputs.len() || p >= b.inputs.len() || k.inputs[p].pin.is_some()
        || b.inputs[p].pin.is_some() {
        return None;
    }
    let has = token_table(&k.inputs[p].members)?;
    let src = token_table(&b.inputs[p].index)?;
    proof {
        reveal(feed_port);
    }
    Some((has, src))
}

/// Lists every port of plan `q` that reads kept outputs.
fn feed_ports(d: &DeploymentData, q: usize) -> (r: Result<Vec<TableMemberPort>, PlanPlacesFault>)
    requires
        input_bounds_ok(*d),
        q < d.plans@.len(),
    ensures
        r matches Ok(xs) ==> (forall|i: int|
            0 <= i < xs@.len() ==> port_found(*d, q as int, #[trigger] xs@[i]) && of_feed(
                *d,
                q as int,
                xs@[i],
            )) && forall|u: int, p: int|
            0 <= u < d.plans@[q as int].units@.len() && 0 <= p
                < d.plans@[q as int].units@[u].binding.inputs@.len() && is_const(
                (#[trigger] d.plans@[q as int].units@[u].binding.inputs@[p]).group.den(),
                -4,
            ) ==> listed(xs@, u, p),
{
    let units = &d.plans[q].units;
    let mut xs: Vec<TableMemberPort> = Vec::new();
    let mut u: usize = 0;
    while u < units.len()
        invariant
            input_bounds_ok(*d),
            q < d.plans@.len(),
            *units == d.plans@[q as int].units,
            u <= units@.len(),
            forall|i: int|
                0 <= i < xs@.len() ==> port_found(*d, q as int, #[trigger] xs@[i]) && of_feed(
                    *d,
                    q as int,
                    xs@[i],
                ),
            forall|v: int, p: int|
                0 <= v < u && 0 <= p < d.plans@[q as int].units@[v].binding.inputs@.len()
                    && is_const(
                    (#[trigger] d.plans@[q as int].units@[v].binding.inputs@[p]).group.den(),
                    -4,
                ) ==> listed(xs@, v, p),
        decreases units@.len() - u,
    {
        proof {
            lemma_bounds_unit(*d, q as int, u as int);
        }
        let c = units[u].contract.0;
        let nk = d.contracts.len();
        assert(c < nk as u64);
        let k = &d.contracts[c as usize];
        let b = &units[u].binding;
        let mut p: usize = 0;
        while p < b.inputs.len()
            invariant
                q < d.plans@.len(),
                *units == d.plans@[q as int].units,
                u < units@.len(),
                *b == units@[u as int].binding,
                *k == d.contracts@[units@[u as int].contract.0 as int],
                p <= b.inputs@.len(),
                forall|i: int|
                    0 <= i < xs@.len() ==> port_found(*d, q as int, #[trigger] xs@[i]) && of_feed(
                        *d,
                        q as int,
                        xs@[i],
                    ),
                forall|v: int, y: int|
                    0 <= v < u && 0 <= y < d.plans@[q as int].units@[v].binding.inputs@.len()
                        && is_const(
                        (#[trigger] d.plans@[q as int].units@[v].binding.inputs@[y]).group.den(),
                        -4,
                    ) ==> listed(xs@, v, y),
                forall|y: int|
                    0 <= y < p && is_const((#[trigger] b.inputs@[y]).group.den(), -4) ==> listed(
                        xs@,
                        u as int,
                        y,
                    ),
            decreases b.inputs@.len() - p,
        {
            let kept = check_is_constant(&b.inputs[p].group, -4);
            if kept {
                let Some((has, src)) = port_tables(k, b, p) else {
                    return Err(PlanPlacesFault::FeedForm);
                };
                let ghost was = xs@;
                xs.push(TableMemberPort { unit: u, port: Ghost(p), has, src });
                proof {
                    lemma_listed_more(was, xs@[xs@.len() - 1]);
                    assert(xs@ == was.push(xs@[xs@.len() - 1]));
                }
            }
            p += 1;
        }
        u += 1;
    }
    Ok(xs)
}

/// Adding a port to the list loses none of the others.
pub(super) proof fn lemma_listed_more(xs: Seq<TableMemberPort>, x: TableMemberPort)
    ensures
        forall|u: int, p: int| listed(xs, u, p) ==> #[trigger] listed(xs.push(x), u, p),
        listed(xs.push(x), x.unit as int, x.port@ as int),
{
    let ys = xs.push(x);
    assert(ys[xs.len() as int] == x);
    assert forall|u: int, p: int| listed(xs, u, p) implies #[trigger] listed(ys, u, p) by {
        let i = choose|i: int|
            0 <= i < xs.len() && (#[trigger] xs[i]).unit == u && xs[i].port@ == p;
        assert(ys[i] == xs[i]);
    }
}

/// Decides `reads_table`.
fn check_reads_table(a: &AffineData, t: &TableAt) -> (r: bool)
    ensures
        r == reads_table(*a, *t),
{
    proof {
        reveal(reads_table);
    }
    let mut w: usize = 0;
    while w < a.words.len()
        invariant
            w <= a.words@.len(),
            forall|y: int|
                0 <= y < w ==> !((#[trigger] a.words@[y]).1.buffer.0 == t.buf
                    && a.words@[y].1.index.constant == t.at),
        decreases a.words@.len() - w,
    {
        if a.words[w].1.buffer.0 == t.buf && a.words[w].1.index.constant == t.at {
            proof {
                reveal(reads_table);
                assert(a.words@[w as int].1.buffer.0 == t.buf);
            }
            return true;
        }
        w += 1;
    }
    false
}

/// A number of rows, at least `most`, that covers every row whose words the unit with contract `k`
/// reads.
fn tokens_read(
    d: &DeploymentData,
    q: usize,
    k: &ContractData,
    x: &TableMemberPort,
    most: u32,
) -> (r: Option<u32>)
    requires
        q < d.plans@.len(),
    ensures
        r matches Some(n) ==> most <= n && covers_tokens(*d, q as int, *k, x.has, x.src, n as int),
{
    if !k.items.words.is_empty() {
        return None;
    }
    let p = param_of(&k.items.linear)?;
    let hi = param_hi(d, q, p)?;
    let mut n: u32 = if hi > most {
        hi
    } else {
        most
    };
    let mut j: usize = 0;
    while j < k.events.len()
        invariant
            j <= k.events@.len(),
            most <= n && hi <= n,
            forall|a: int, i: int|
                0 <= a < j && 0 <= i < k.events@[a].int_pre@.len() ==> fact_within(
                    #[trigger] k.events@[a].int_pre@[i],
                    x.has,
                    x.src,
                    n as int,
                ),
        decreases k.events@.len() - j,
    {
        let pre = &k.events[j].int_pre;
        let mut i: usize = 0;
        while i < pre.len()
            invariant
                j < k.events@.len(),
                *pre == k.events@[j as int].int_pre,
                i <= pre@.len(),
                most <= n && hi <= n,
                forall|a: int, y: int|
                    0 <= a < j && 0 <= y < k.events@[a].int_pre@.len() ==> fact_within(
                        #[trigger] k.events@[a].int_pre@[y],
                        x.has,
                        x.src,
                        n as int,
                    ),
                forall|y: int|
                    0 <= y < i ==> fact_within(#[trigger] pre@[y], x.has, x.src, n as int),
            decreases pre@.len() - i,
        {
            let ghost was = n as int;
            if let AssertData::AllHold { bounds, conclusion, .. } = &pre[i] {
                if bounds.len() == 1 && bounds[0].terms.is_empty() && (check_reads_table(
                    conclusion,
                    &x.has,
                ) || check_reads_table(conclusion, &x.src)) {
                    let c = bounds[0].constant;
                    if c > u32::MAX as i64 {
                        return None;
                    }
                    if c > n as i64 {
                        n = c as u32;
                    }
                }
            }
            proof {
                reveal(fact_within);
            }
            i += 1;
        }
        j += 1;
    }
    proof {
        reveal(covers_tokens);
        assert(param_term(p as nat) == k.items.linear.den());
    }
    Some(n)
}

/// Decides `table_before`.
fn is_before(
    d: &DeploymentData,
    at: (usize, usize),
    x: &TableAt,
    there: &TableAt,
    n: u32,
    cs: &mut CopyChains,
) -> (r: bool)
    requires
        input_bounds_ok(*d),
        at.0 < d.plans@.len(),
        old(cs).of(*d, at.0 as int),
    ensures
        final(cs).of(*d, at.0 as int),
        r ==> table_before(*d, at.0 as int, *x, *there, n as int, at.1 as int),
{
    let (q, u) = at;
    proof {
        reveal(table_before);
    }
    if x.buf == there.buf && x.at == there.at {
        return true;
    }
    let Ok(c) = cs.chain(d, q, BufferIx(there.buf), &mut 0) else {
        return false;
    };
    if c.inbox.0 != x.buf || x.at != there.at || c.by.0 >= u || !check_within_pairs(
        x.at,
        n as i64,
        WordKindData::I32,
        c.up,
    ) {
        return false;
    }
    proof {
        assert(4 * c.up <= c.len) by {
            reveal(chain_ok);
        }
        lemma_place_copied(*x, *there, WordKindData::I32, n as int, c);
        assert(chain_ok(*d, q as int, c) && stands_before(c.by, u as int, 0));
    }
    true
}

/// The inbox's table that `there` is a copy of: `there` itself if it is in a part of the block,
/// else the same words of the inbox from which its device block is filled. This is only a proposal:
/// [`is_before`] decides it.
fn in_inbox(
    d: &DeploymentData,
    q: usize,
    parts: &[InboxPart],
    there: &TableAt,
    cs: &mut CopyChains,
) -> (r: Option<TableAt>)
    requires
        input_bounds_ok(*d),
        q < d.plans@.len(),
        old(cs).of(*d, q as int),
    ensures
        final(cs).of(*d, q as int),
        r matches Some(t) ==> part_of(parts@, t.buf),
{
    if check_is_part(parts, there.buf) {
        return Some(*there);
    }
    let Ok(c) = cs.chain(d, q, BufferIx(there.buf), &mut 0) else {
        return None;
    };
    if !check_is_part(parts, c.inbox.0) {
        return None;
    }
    Some(TableAt { buf: c.inbox.0, at: there.at })
}

/// The one parameter that bounds the entries in all facts about kept outputs, if there are any such
/// facts.
fn kept_param(entry: &[AssertData]) -> (r: Result<Option<u64>, PlanPlacesFault>)
    ensures
        r matches Ok(p) ==> forall|x: int|
            0 <= x < entry@.len() ==> kept_counted(#[trigger] entry@[x], p),
{
    let mut found: Option<u64> = None;
    let mut x: usize = 0;
    while x < entry.len()
        invariant
            x <= entry@.len(),
            forall|y: int| 0 <= y < x ==> kept_counted(#[trigger] entry@[y], found),
        decreases entry@.len() - x,
    {
        proof {
            // An entry fact that is not about kept outputs holds whatever the parameter turns out
            // to be.
            reveal(kept_counted);
        }
        if let AssertData::Stores { view, target } = &entry[x] {
            if check_is_constant(&target.group, -4) {
                if view.bounds.is_empty() {
                    return Err(PlanPlacesFault::FeedKept);
                }
                let Some(p) = param_of(&view.bounds[0]) else {
                    return Err(PlanPlacesFault::FeedKept);
                };
                match found {
                    Some(f) if f != p => return Err(PlanPlacesFault::FeedKept),
                    _ => {},
                }
                found = Some(p);
            }
        }
        x += 1;
    }
    Ok(found)
}

/// When the unit of `x` starts, its own two tables hold the words of the tables `f`.
#[verifier::opaque]
pub(super) open(super) spec fn finds(
    d: DeploymentData,
    q: int,
    f: FeedAt,
    x: TableMemberPort,
) -> bool {
    table_before(d, q, f.has, x.has, f.tokens as int, x.unit as int) && table_before(
        d,
        q,
        f.src,
        x.src,
        f.tokens as int,
        x.unit as int,
    )
}

/// So a port that reads its own two tables, and no row after the plan's last, reads the plan's.
pub(super) proof fn lemma_feed_read(d: DeploymentData, q: int, f: FeedAt, x: TableMemberPort)
    requires
        port_found(d, q, x) && finds(d, q, f, x) && port_reads_within_tokens(
            d,
            q,
            x,
            f.tokens as int,
        ),
    ensures
        feed_read(d, q, f, x.unit as int, x.port@ as int),
{
    reveal(finds);
    reveal(feed_read);
}

/// **The two tables of the ports `xs`**, in the inbox: every unit with such a port finds them when
/// it starts, in the inbox itself or in its device's copy. `None`: no part of the block has a
/// table, or the ports read different ones. `n`: the most rows that the units read, and the
/// parameter that counts the kept outputs.
pub(super) fn one_table(
    d: &DeploymentData,
    q: usize,
    parts: &[InboxPart],
    xs: &[TableMemberPort],
    n: (u32, u64),
    cs: &mut CopyChains,
) -> (r: Option<FeedAt>)
    requires
        input_bounds_ok(*d),
        q < d.plans@.len(),
        old(cs).of(*d, q as int),
    ensures
        final(cs).of(*d, q as int),
        r matches Some(f) ==> f.tokens == n.0 && f.prev == n.1 && part_of(parts@, f.has.buf)
            && part_of(parts@, f.src.buf),
        r matches Some(f) ==> forall|k: int|
            0 <= k < xs@.len() ==> #[trigger] finds(*d, q as int, f, xs@[k]),
{
    if xs.is_empty() {
        return None;
    }
    let has = in_inbox(d, q, parts, &xs[0].has, cs)?;
    let src = in_inbox(d, q, parts, &xs[0].src, cs)?;
    let f = FeedAt { has, src, tokens: n.0, prev: n.1 };
    let mut i: usize = 0;
    while i < xs.len()
        invariant
            input_bounds_ok(*d),
            q < d.plans@.len(),
            cs.of(*d, q as int),
            i <= xs@.len(),
            forall|k: int| 0 <= k < i ==> #[trigger] finds(*d, q as int, f, xs@[k]),
        decreases xs@.len() - i,
    {
        let x = &xs[i];
        let has_there = is_before(d, (q, x.unit), &f.has, &x.has, f.tokens, cs);
        if !has_there {
            return None;
        }
        let src_there = is_before(d, (q, x.unit), &f.src, &x.src, f.tokens, cs);
        if !src_there {
            return None;
        }
        proof {
            reveal(finds);
        }
        i += 1;
    }
    Some(f)
}

/// **Finds the feed table of plan `q`** in the inbox, from its ports that read kept outputs.
/// `Ok(None)`: it has no such port. `parts` are the block's parts, `cs` what the plan's copies
/// say.
pub fn open_feed(d: &DeploymentData, q: usize, parts: &[InboxPart], cs: &mut CopyChains) -> (r:
    Result<Option<FeedAt>, PlanPlacesFault>)
    requires
        input_bounds_ok(*d),
        q < d.plans@.len(),
        old(cs).of(*d, q as int),
    ensures
        final(cs).of(*d, q as int),
        r matches Ok(f) ==> feed_opened(*d, q as int, f),
        r matches Ok(Some(f)) ==> part_of(parts@, f.has.buf) && part_of(parts@, f.src.buf),
{
    let xs = feed_ports(d, q)?;
    let prev = kept_param(d.plans[q].entry.as_slice())?;
    if xs.is_empty() && prev.is_none() {
        proof {
            reveal(feed_opened);
        }
        return Ok(None);
    }
    let Some(prev) = prev else {
        return Err(PlanPlacesFault::FeedKept);
    };
    if xs.is_empty() {
        return Err(PlanPlacesFault::FeedKept);
    }
    let tokens = most_tokens(d, q, xs.as_slice())?;
    let Some(f) = one_table(d, q, parts, xs.as_slice(), (tokens, prev), cs) else {
        return Err(PlanPlacesFault::FeedPlace);
    };
    proof {
        assert forall|k: int| 0 <= k < xs@.len() implies feed_read(
            *d,
            q as int,
            f,
            (#[trigger] xs@[k]).unit as int,
            xs@[k].port@ as int,
        ) by {
            assert(finds(*d, q as int, f, xs@[k]) && port_reads_within_tokens(
                *d,
                q as int,
                xs@[k],
                f.tokens as int,
            ));
            lemma_feed_read(*d, q as int, f, xs@[k]);
        }
        lemma_all_read(*d, q as int, f, xs@);
    }
    Ok(Some(f))
}

/// Every listed port reads the table, so every port that reads kept outputs does, and there is at
/// least one. The entry facts count by the table's parameter.
proof fn lemma_all_read(d: DeploymentData, q: int, f: FeedAt, xs: Seq<TableMemberPort>)
    requires
        xs.len() > 0 && port_found(d, q, xs[0]) && of_feed(d, q, xs[0]),
        forall|k: int|
            0 <= k < xs.len() ==> feed_read(
                d,
                q,
                f,
                (#[trigger] xs[k]).unit as int,
                xs[k].port@ as int,
            ),
        forall|u: int, p: int|
            0 <= u < d.plans@[q].units@.len() && 0 <= p
                < d.plans@[q].units@[u].binding.inputs@.len() && is_const(
                (#[trigger] d.plans@[q].units@[u].binding.inputs@[p]).group.den(),
                -4,
            ) ==> listed(xs, u, p),
        forall|x: int|
            0 <= x < d.plans@[q].entry@.len() ==> kept_counted(
                #[trigger] d.plans@[q].entry@[x],
                Some(f.prev),
            ),
    ensures
        feed_opened(d, q, Some(f)),
{
    reveal(feed_opened);
    assert forall|u: int, p: int|
        0 <= u < d.plans@[q].units@.len() && 0 <= p < d.plans@[q].units@[u].binding.inputs@.len()
            && is_const(
            (#[trigger] d.plans@[q].units@[u].binding.inputs@[p]).group.den(),
            -4,
        ) implies feed_read(d, q, f, u, p) by {
        assert(listed(xs, u, p));
        let k = choose|k: int|
            0 <= k < xs.len() && (#[trigger] xs[k]).unit == u && xs[k].port@ == p;
        assert(feed_read(d, q, f, xs[k].unit as int, xs[k].port@ as int));
    }
    reveal(feed_port);
    let (u, p) = (xs[0].unit as int, xs[0].port@ as int);
    assert(is_const(d.plans@[q].units@[u].binding.inputs@[p].group.den(), -4));
}

/// The unit of port `x` reads nothing after the first `tokens` tokens.
pub(super) open(super) spec fn port_reads_within_tokens(
    d: DeploymentData,
    q: int,
    x: TableMemberPort,
    tokens: int,
) -> bool {
    covers_tokens(
        d,
        q,
        d.contracts@[d.plans@[q].units@[x.unit as int].contract.0 as int],
        x.has,
        x.src,
        tokens,
    )
}

/// A larger number of rows covers them too.
pub(super) proof fn lemma_more_tokens(d: DeploymentData, q: int, x: TableMemberPort, a: int, b: int)
    requires
        port_reads_within_tokens(d, q, x, a),
        a <= b,
    ensures
        port_reads_within_tokens(d, q, x, b),
{
    reveal(covers_tokens);
    reveal(fact_within);
}

/// The most rows that any unit of the ports `xs` reads. The kernels of all ranks have the same
/// class.
pub(super) fn most_tokens(d: &DeploymentData, q: usize, xs: &[TableMemberPort]) -> (r: Result<
    u32,
    PlanPlacesFault,
>)
    requires
        input_bounds_ok(*d),
        q < d.plans@.len(),
        forall|k: int|
            0 <= k < xs@.len() ==> (#[trigger] xs@[k]).unit < d.plans@[q as int].units@.len(),
    ensures
        r matches Ok(n) ==> forall|k: int|
            0 <= k < xs@.len() ==> #[trigger] port_reads_within_tokens(
                *d,
                q as int,
                xs@[k],
                n as int,
            ),
{
    let mut n: u32 = 0;
    let mut i: usize = 0;
    while i < xs.len()
        invariant
            input_bounds_ok(*d),
            q < d.plans@.len(),
            forall|k: int|
                0 <= k < xs@.len() ==> (#[trigger] xs@[k]).unit < d.plans@[q as int].units@.len(),
            i <= xs@.len(),
            forall|k: int|
                0 <= k < i ==> #[trigger] port_reads_within_tokens(*d, q as int, xs@[k], n as int),
        decreases xs@.len() - i,
    {
        let x = &xs[i];
        assert(xs@[i as int].unit < d.plans@[q as int].units@.len());
        proof {
            lemma_bounds_unit(*d, q as int, x.unit as int);
        }
        let c = d.plans[q].units[x.unit].contract.0;
        let nk = d.contracts.len();
        assert(c < nk as u64);
        let Some(m) = tokens_read(d, q, &d.contracts[c as usize], x, n) else {
            return Err(PlanPlacesFault::Sizes);
        };
        proof {
            assert forall|k: int| 0 <= k < i implies #[trigger] port_reads_within_tokens(
                *d,
                q as int,
                xs@[k],
                m as int,
            ) by {
                lemma_more_tokens(*d, q as int, xs@[k], n as int, m as int);
            }
        }
        n = m;
        i += 1;
    }
    Ok(n)
}

} // verus!
