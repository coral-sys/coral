//! **Where a plan's tables of values and of groups lie, from the plan, found once for each plan
//! when the session opens** ([`open_aux_inputs`]), as `record_open_feed` finds the feed's. The
//! plan's own ports say it:
//!
//! - A port whose key has the group of a kind of value counts its members by `has` and names its
//!   unit by `unit`.
//! - `at` is in no key. An integer fact of such a port's contract ties it to `unit`: the token's
//!   own word, and a fixed number of rows more for each unit before the one it reads (`tied_word`).
//! - A pinned port whose member count is one word of the token less another reads up to the end of
//!   the token's group. The first word is `high`. The other, from which its name counts, is where
//!   the read starts: in `whole` where a fact of the contract says that it is 0, else in `near`.
//!   How many positions back the start may lie is in the fact that ties it to the token's own place
//!   (`find_read_window`).
//! - A port that one word of the token names by a request and another by a position reads the
//!   token's own query: `req` and `pos`.
//!
//! Refused by name: a port that reads only one of its two words, one that reads a group in another
//! form, tables that no copy fills from the block, ranks whose tables come from two places, and a
//! plan whose tokens read two kinds of value.
use super::record_aux_inputs::{AuxiliaryInputTables, GroupTables, ValueTables};
use super::record_check::InboxPart;
use super::record_window::window_less_one;
use super::record_feed::FeedAt;
use super::copy_chains::CopyChains;
use super::record_open::PlanPlacesFault;
use super::record_open_feed::{most_tokens, one_table, port_tables, token_table, TableMemberPort};
use coral_plan_ir::data::{
    AffineData, AssertData, BindingData, ContractData, DeploymentData, VarData, WordData,
};
use coral_plan_units::key_forms::{
    check_is_constant, from_token_word_x, token_word_x, check_steps_alone, value_kind,
};
use coral_plan_units::paged_read::TableAt;
use coral_plan_dataflow::kept_values_kind::{reads_value_tables_x, ValueUnitTables};
use coral_spec::model::value::WordKindData;
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use {
    super::record_aux_inputs::{aux_inputs_opened, value_tables_of, value_port, value_words},
    super::record_open::part_of,
    super::record_open_groups::{
        all_find, count_found, counts_between, grew, group_port, groups_to, lemma_group_ports,
        lemma_groups_more, named_by_place, place_found, reads_group, reads_whole, token_word_of,
        says_zero, tables_in, window_of, GroupLists, GroupsFound,
    },
    super::record_open_feed::{
        feed_port, feed_read, finds, lemma_feed_read, lemma_listed_more, lemma_more_tokens, listed,
        port_found, port_reads_within_tokens,
    },
    coral_plan_ir::bounds::{input_bounds_ok, lemma_bounds_unit},
    coral_plan_units::key_forms::{is_const, steps_alone, value_group},
    coral_plan_dataflow::kept_values_kind::reads_value_tables,
    coral_spec::execution::memory::{BufferId, DimId, Var, WordKind},
};

verus! {

/// Port `p` of unit `u` reads a value of some kind.
spec fn of_value(d: DeploymentData, q: int, u: int, p: int, kind: u64) -> bool {
    is_const(d.plans@[q].units@[u].binding.inputs@[p].group.den(), value_group(kind))
}

/// Port `p` of unit `u` is listed, and `kind` is the listed kind; or it has no member, and the last
/// field says that there is such a port.
spec fn known(
    d: DeploymentData,
    q: int,
    x: (Seq<TableMemberPort>, Option<u64>, bool),
    u: int,
    p: int,
    kind: u64,
) -> bool {
    let k = d.contracts@[d.plans@[q].units@[u].contract.0 as int];
    p < k.inputs@.len() && (listed(x.0, u, p) && x.1 == Some(kind) || is_const(
        k.inputs@[p].members.den(),
        0,
    ) && x.2)
}

/// Every port of the first `u` units, and of the first `p` ports of unit `u`, that reads a value is
/// known.
#[verifier::opaque]
spec fn known_to(
    d: DeploymentData,
    q: int,
    x: (Seq<TableMemberPort>, Option<u64>, bool),
    u: int,
    p: int,
) -> bool {
    forall|v: int, y: int, kind: u64|
        0 <= v < d.plans@[q].units@.len() && 0 <= y < d.plans@[q].units@[v].binding.inputs@.len()
            && (v < u || v == u && y < p) && #[trigger] of_value(d, q, v, y, kind) ==> known(
            d,
            q,
            x,
            v,
            y,
            kind,
        )
}

/// The ports that each name a table, by what they are for.
struct Ports {
    /// The ports that read a value.
    values: Vec<TableMemberPort>,
    /// The kind of that value.
    kind: Option<u64>,
    /// Some port that would read a value has no member.
    none: bool,
    /// The table `at`, given as both words.
    at: Vec<TableMemberPort>,
    /// `high` and the first position, of the ports that read a group from a window back.
    near: Vec<TableMemberPort>,
    /// How many positions that window has.
    near_back: u32,
    /// The same for the ports that read a group from the first position on.
    whole: Vec<TableMemberPort>,
    /// The number of positions that the fact of such a port names, which no position reaches.
    whole_back: u32,
    /// `req` and `pos`.
    place: Vec<TableMemberPort>,
}

impl Ports {
    /// What the lists say of the ports that read a value.
    spec fn read(&self) -> (Seq<TableMemberPort>, Option<u64>, bool) {
        (self.values@, self.kind, self.none)
    }

    /// What the lists say of the ports that read a group and of those named by a place.
    spec fn grouped(&self) -> GroupLists {
        GroupLists { near: self.near@, whole: self.whole@, place: self.place@ }
    }

    /// The listed ports read the tables that they are listed with, and every unit is the plan's.
    spec fn right(&self, d: DeploymentData, q: int) -> bool {
        &&& values_right(d, q, self.values@) && units_right(d, q, self.at@)
        &&& counts_right(d, q, self.near@, false) && counts_right(d, q, self.whole@, true)
            && places_right(d, q, self.place@)
    }

    /// Every listed port is of a unit of the plan.
    proof fn lemma_units(&self, d: DeploymentData, q: int)
        requires
            self.right(d, q),
        ensures
            forall|k: int|
                0 <= k < self.values@.len() ==> (#[trigger] self.values@[k]).unit
                    < d.plans@[q].units@.len(),
            forall|k: int|
                0 <= k < self.at@.len() ==> (#[trigger] self.at@[k]).unit
                    < d.plans@[q].units@.len(),
            forall|k: int|
                0 <= k < self.near@.len() ==> (#[trigger] self.near@[k]).unit
                    < d.plans@[q].units@.len(),
            forall|k: int|
                0 <= k < self.whole@.len() ==> (#[trigger] self.whole@[k]).unit
                    < d.plans@[q].units@.len(),
            forall|k: int|
                0 <= k < self.place@.len() ==> (#[trigger] self.place@[k]).unit
                    < d.plans@[q].units@.len(),
    {
        reveal(values_right);
        reveal(units_right);
        reveal(counts_right);
        reveal(places_right);
    }

    /// What the lists of groups say, port by port, in the form that `lemma_group_ports` asks for.
    proof fn lemma_groups(&self, d: DeploymentData, q: int)
        requires
            self.right(d, q),
        ensures
            forall|i: int|
                0 <= i < self.near@.len() ==> count_found(d, q, #[trigger] self.near@[i], false),
            forall|i: int|
                0 <= i < self.whole@.len() ==> count_found(d, q, #[trigger] self.whole@[i], true),
            forall|i: int|
                0 <= i < self.place@.len() ==> place_found(d, q, #[trigger] self.place@[i]),
    {
        reveal(counts_right);
        reveal(places_right);
    }
}

/// The ports `xs` read values by the tables that they are listed with.
#[verifier::opaque]
spec fn values_right(d: DeploymentData, q: int, xs: Seq<TableMemberPort>) -> bool {
    forall|i: int| 0 <= i < xs.len() ==> port_found(d, q, #[trigger] xs[i])
}

/// The ports `xs` belong to units of the plan.
#[verifier::opaque]
spec fn units_right(d: DeploymentData, q: int, xs: Seq<TableMemberPort>) -> bool {
    forall|i: int| 0 <= i < xs.len() ==> (#[trigger] xs[i]).unit < d.plans@[q].units@.len()
}

/// The ports `xs` count between the tables that they are listed with, and are of the kind `whole`.
#[verifier::opaque]
spec fn counts_right(d: DeploymentData, q: int, xs: Seq<TableMemberPort>, whole: bool) -> bool {
    forall|i: int| 0 <= i < xs.len() ==> count_found(d, q, #[trigger] xs[i], whole)
}

/// The ports `xs` are named by the tables that they are listed with.
#[verifier::opaque]
spec fn places_right(d: DeploymentData, q: int, xs: Seq<TableMemberPort>) -> bool {
    forall|i: int| 0 <= i < xs.len() ==> place_found(d, q, #[trigger] xs[i])
}

/// An empty list says all of this when no port was looked at.
proof fn lemma_none_listed(d: DeploymentData, q: int, x: (Seq<TableMemberPort>, Option<u64>, bool))
    ensures
        values_right(d, q, Seq::empty()) && units_right(d, q, Seq::empty()) && places_right(
            d,
            q,
            Seq::empty(),
        ),
        counts_right(d, q, Seq::empty(), false) && counts_right(d, q, Seq::empty(), true),
        known_to(d, q, x, 0, 0),
{
    reveal(values_right);
    reveal(units_right);
    reveal(counts_right);
    reveal(places_right);
    reveal(known_to);
}

/// One more port in a list.
proof fn lemma_port_more(d: DeploymentData, q: int, xs: Seq<TableMemberPort>, x: TableMemberPort)
    ensures
        values_right(d, q, xs) && port_found(d, q, x) ==> values_right(d, q, xs.push(x)),
        units_right(d, q, xs) && x.unit < d.plans@[q].units@.len() ==> units_right(
            d,
            q,
            xs.push(x),
        ),
        counts_right(d, q, xs, false) && count_found(d, q, x, false) ==> counts_right(
            d,
            q,
            xs.push(x),
            false,
        ),
        counts_right(d, q, xs, true) && count_found(d, q, x, true) ==> counts_right(
            d,
            q,
            xs.push(x),
            true,
        ),
        places_right(d, q, xs) && place_found(d, q, x) ==> places_right(d, q, xs.push(x)),
{
    reveal(values_right);
    reveal(units_right);
    reveal(counts_right);
    reveal(places_right);
    assert forall|i: int| 0 <= i < xs.push(x).len() implies #[trigger] xs.push(x)[i] == if i
        < xs.len() {
        xs[i]
    } else {
        x
    } by {}
}

/// Port `p` of unit `u` is looked at: `a` was known before it, `b` is known with it.
proof fn lemma_known_more(
    d: DeploymentData,
    q: int,
    a: (Seq<TableMemberPort>, Option<u64>, bool),
    b: (Seq<TableMemberPort>, Option<u64>, bool),
    u: int,
    p: int,
)
    requires
        known_to(d, q, a, u, p) && grew(a.0, b.0) && (a.1 is Some ==> b.1 == a.1) && (a.2 ==> b.2),
        forall|kind: u64| #[trigger] of_value(d, q, u, p, kind) ==> known(d, q, b, u, p, kind),
    ensures
        known_to(d, q, b, u, p + 1),
{
    reveal(known_to);
    assert forall|v: int, y: int, kind: u64|
        0 <= v < d.plans@[q].units@.len() && 0 <= y < d.plans@[q].units@[v].binding.inputs@.len()
            && (v < u || v == u && y < p + 1) && #[trigger] of_value(
            d,
            q,
            v,
            y,
            kind,
        ) implies known(d, q, b, v, y, kind) by {
        if v < u || y < p {
            assert(known(d, q, a, v, y, kind));
            if listed(a.0, v, y) && b.0 != a.0 {
                let x = choose|x: TableMemberPort| b.0 == #[trigger] a.0.push(x);
                lemma_listed_more(a.0, x);
                assert(listed(a.0.push(x), v, y));
            }
        }
    }
}

/// Every port of unit `u` was looked at.
proof fn lemma_known_unit(
    d: DeploymentData,
    q: int,
    x: (Seq<TableMemberPort>, Option<u64>, bool),
    u: int,
)
    requires
        0 <= u < d.plans@[q].units@.len() && known_to(
            d,
            q,
            x,
            u,
            d.plans@[q].units@[u].binding.inputs@.len() as int,
        ),
    ensures
        known_to(d, q, x, u + 1, 0),
{
    reveal(known_to);
}

/// The ports `xs` read no batch token past `b`, which is no less than `a`.
proof fn lemma_most_more(d: DeploymentData, q: int, xs: Seq<TableMemberPort>, a: int, b: int)
    requires
        a <= b && forall|k: int|
            0 <= k < xs.len() ==> #[trigger] port_reads_within_tokens(d, q, xs[k], a),
    ensures
        forall|k: int| 0 <= k < xs.len() ==> #[trigger] port_reads_within_tokens(d, q, xs[k], b),
{
    assert forall|k: int| 0 <= k < xs.len() implies #[trigger] port_reads_within_tokens(
        d,
        q,
        xs[k],
        b,
    ) by {
        assert(port_reads_within_tokens(d, q, xs[k], a));
        lemma_more_tokens(d, q, xs[k], a, b);
    }
}

/// The ports `xs` read a value by the words `g`, and no batch token past those that `g` has.
proof fn lemma_values_read(
    d: DeploymentData,
    q: int,
    xs: Seq<TableMemberPort>,
    g: FeedAt,
    most: int,
)
    requires
        values_right(d, q, xs) && most <= g.tokens,
        forall|k: int| 0 <= k < xs.len() ==> #[trigger] finds(d, q, g, xs[k]),
        forall|k: int| 0 <= k < xs.len() ==> #[trigger] port_reads_within_tokens(d, q, xs[k], most),
    ensures
        forall|k: int|
            0 <= k < xs.len() ==> feed_read(
                d,
                q,
                g,
                (#[trigger] xs[k]).unit as int,
                xs[k].port@ as int,
            ),
{
    reveal(values_right);
    assert forall|k: int| 0 <= k < xs.len() implies feed_read(
        d,
        q,
        g,
        (#[trigger] xs[k]).unit as int,
        xs[k].port@ as int,
    ) by {
        assert(finds(d, q, g, xs[k]) && port_reads_within_tokens(d, q, xs[k], most) && port_found(
            d,
            q,
            xs[k],
        ));
        lemma_more_tokens(d, q, xs[k], most, g.tokens as int);
        lemma_feed_read(d, q, g, xs[k]);
    }
}

/// A word that is a batch token's word of a table has these numbers.
proof fn lemma_token_word_found(w: WordData, t: TableAt)
    requires
        w.den() == token_word_of(t),
    ensures
        w.kind == WordKindData::I32 && w.buffer.0 == t.buf && w.index.constant == t.at,
        w.index.terms@.len() == 1 && w.index.stride_terms@.len() == 0 && w.index.terms@[0].0 == 1
            && w.index.terms@[0].1 == VarData::Dim(0),
{
    let (a, z) = (w.den(), token_word_of(t));
    assert(z.index.terms.len() == 1 && z.index.terms[0] == (1int, Var::Dim(DimId(0)))
        && z.index.stride_terms.len() == 0 && z.index.constant == t.at);
    assert(a.index.terms.len() == w.index.terms@.len() && a.index.stride_terms.len()
        == w.index.stride_terms@.len());
    assert(a.index.terms[0] == (w.index.terms@[0].0 as int, w.index.terms@[0].1.den()));
    assert(z.buffer == BufferId(t.buf as nat) && z.kind == WordKind::I32);
}

/// The table in which the word is a batch token's word.
fn word_table(w: &WordData) -> (r: Option<TableAt>)
    ensures
        r matches Some(t) ==> w.den() == token_word_of(t),
        r is None ==> forall|t: TableAt| w.den() != #[trigger] token_word_of(t),
{
    let l = &w.index;
    proof {
        assert forall|t: TableAt| w.den() == #[trigger] token_word_of(t) implies w.kind
            == WordKindData::I32 && l.terms@.len() == 1 && l.stride_terms@.len() == 0
            && l.terms@[0].0 == 1 && l.terms@[0].1 == VarData::Dim(0) by {
            lemma_token_word_found(*w, t);
        }
    }
    if !matches!(w.kind, WordKindData::I32) || l.terms.len() != 1 || !l.stride_terms.is_empty()
        || l.terms[0].0 != 1 || !matches!(l.terms[0].1, VarData::Dim(0)) {
        return None;
    }
    let t = TableAt { buf: w.buffer.0, at: l.constant };
    proof {
        assert(l.den().terms[0] == (1int, Var::Dim(DimId(0))));
        assert(l.den().terms =~= seq![(1int, Var::Dim(DimId(0)))] && l.den().stride_terms
            =~= Seq::empty());
        assert(w.den() == token_word_of(t));
    }
    Some(t)
}

/// Whether the two are the same table.
fn same_table(a: &TableAt, b: &TableAt) -> (r: bool)
    ensures
        r == (*a == *b),
{
    a.buf == b.buf && a.at == b.at
}

/// The tables between whose words for the batch token port `p` has its members (`counts_between`):
/// the end first, then the start.
fn count_between(k: &ContractData, b: &BindingData, p: usize) -> (r: Option<(TableAt, TableAt)>)
    requires
        p < k.inputs@.len() && p < b.inputs@.len(),
    ensures
        r matches Some((high, low)) ==> counts_between(*k, *b, p as int, high, low),
{
    let (a, x) = (&k.inputs[p].members, &b.inputs[p].index);
    let l = &a.linear;
    if a.words.len() != 2 || l.constant != 0 || !l.terms.is_empty() || !l.stride_terms.is_empty()
        || a.words[0].0 != 1 || a.words[1].0 != -1 || x.words.len() != 1 {
        return None;
    }
    let high = word_table(&a.words[0].1)?;
    let low = word_table(&a.words[1].1)?;
    let from = word_table(&x.words[0].1)?;
    if !same_table(&low, &from) {
        return None;
    }
    proof {
        let d = a.den();
        assert(l.den().terms =~= Seq::empty() && l.den().stride_terms =~= Seq::empty());
        assert(d.words[0] == (1int, a.words@[0].1.den()) && d.words[1] == (
            -1int,
            a.words@[1].1.den(),
        ));
        assert(d.words =~= seq![(1int, token_word_of(high)), (-1int, token_word_of(low))]);
        assert(x.den().words[0].1 == x.words@[0].1.den());
    }
    Some((high, low))
}

/// `says_zero`, decided.
fn check_says_zero(a: &AssertData, low: &TableAt) -> (r: bool)
    ensures
        r == says_zero(*a, *low),
{
    let conclusion = match a {
        AssertData::AllHold { conclusion, .. } => conclusion,
        _ => return false,
    };
    let l = &conclusion.linear;
    proof {
        assert(conclusion.den().words.len() == conclusion.words@.len());
        assert(l.den().terms.len() == l.terms@.len() && l.den().stride_terms.len()
            == l.stride_terms@.len());
    }
    if conclusion.words.len() != 1 || conclusion.words[0].0 != -1 || l.constant != 0
        || !l.terms.is_empty() || !l.stride_terms.is_empty() {
        proof {
            if says_zero(*a, *low) {
                assert(conclusion.den().words[0] == (
                    conclusion.words@[0].0 as int,
                    conclusion.words@[0].1.den(),
                ));
            }
        }
        return false;
    }
    let is_low = is_token_word(&conclusion.words[0].1, low);
    proof {
        assert(l.den().terms =~= Seq::empty() && l.den().stride_terms =~= Seq::empty());
        assert(conclusion.den().words[0] == (-1int, conclusion.words@[0].1.den()));
        if is_low {
            assert(conclusion.den().words =~= seq![(-1int, token_word_of(*low))]);
        }
    }
    is_low
}

/// Whether the word is the batch token's word of table `t`.
fn is_token_word(w: &WordData, t: &TableAt) -> (r: bool)
    ensures
        r == (w.den() == token_word_of(*t)),
{
    match word_table(w) {
        Some(x) => {
            proof {
                if w.den() == token_word_of(*t) {
                    lemma_token_word_found(*w, *t);
                    lemma_token_word_found(*w, x);
                }
            }
            same_table(&x, t)
        },
        None => false,
    }
}

/// `reads_whole`, decided.
fn check_reads_from_request_start(k: &ContractData, low: &TableAt) -> (r: bool)
    ensures
        r == reads_whole(*k, *low),
{
    proof {
        reveal(reads_whole);
    }
    let mut j: usize = 0;
    while j < k.events.len()
        invariant
            j <= k.events@.len(),
            forall|x: int, i: int|
                0 <= x < j && 0 <= i < k.events@[x].int_pre@.len() ==> !says_zero(
                    #[trigger] k.events@[x].int_pre@[i],
                    *low,
                ),
        decreases k.events@.len() - j,
    {
        let pre = &k.events[j].int_pre;
        let mut i: usize = 0;
        while i < pre.len()
            invariant
                j < k.events@.len() && *pre == k.events@[j as int].int_pre && i <= pre@.len(),
                forall|y: int| 0 <= y < i ==> !says_zero(#[trigger] pre@[y], *low),
            decreases pre@.len() - i,
        {
            if check_says_zero(&pre[i], low) {
                proof {
                    reveal(reads_whole);
                    assert(says_zero(k.events@[j as int].int_pre@[i as int], *low));
                }
                return true;
            }
            i += 1;
        }
        j += 1;
    }
    false
}

/// How many positions back of its own a token's read may start, its own among them, by the fact
/// that ties the start `low` to the token's place. This is only a proposal: when the block's writer
/// is opened, it is compared with the number by which the word is written (`written::lows`), and
/// the engine's startup compares it with the graph's window.
fn find_read_window(k: &ContractData, low: &TableAt) -> (r: Option<u32>) {
    let mut j: usize = 0;
    while j < k.events.len()
        decreases k.events@.len() - j,
    {
        let pre = &k.events[j].int_pre;
        let mut i: usize = 0;
        while i < pre.len()
            decreases pre@.len() - i,
        {
            if let AssertData::AllHold { conclusion, .. } = &pre[i] {
                if let Some(back) = window_less_one(&conclusion.linear) {
                    let mut w: usize = 0;
                    while w < conclusion.words.len()
                        decreases conclusion.words@.len() - w,
                    {
                        if conclusion.words.len() == 3 && conclusion.words[w].0 == 1
                            && is_token_word(&conclusion.words[w].1, low) {
                            return Some(back);
                        }
                        w += 1;
                    }
                }
            }
            i += 1;
        }
        j += 1;
    }
    None
}

/// `window_of`, for the engine's startup: how many positions back, its own among them, port `p`
/// reads by the plan's tables. `None`: it reads from the first position on.
#[allow(clippy::manual_map, reason = "Verus reads a plain match; Option::map takes a closure it does not specify")]
pub fn compute_window(k: &ContractData, b: &BindingData, p: usize, g: &GroupTables) -> (r: Option<
    u32,
>)
    requires
        p < k.inputs@.len() && p < b.inputs@.len() && b.inputs@[p as int].index.words@.len() == 1,
    ensures
        r == window_of(*k, *b, p as int, *g),
{
    let w = &b.inputs[p].index.words[0].1;
    proof {
        reveal(window_of);
        assert(b.inputs@[p as int].index.den().words[0].1 == w.den());
    }
    if let Some(low) = word_table(w) {
        if check_reads_from_request_start(k, &low) {
            proof {
                assert(token_word_of(low) == w.den());
            }
            return None;
        }
        proof {
            assert forall|x: TableAt| w.den() == #[trigger] token_word_of(x) implies x == low by {
                lemma_token_word_found(*w, x);
                lemma_token_word_found(*w, low);
            }
        }
    }
    match &g.near {
        Some(x) => Some(x.1),
        None => None,
    }
}

/// The word that the term ties to `unit`: the first other table's word whose factor is 1 or -1, of
/// the sign opposite to that of `unit`.
fn tied_word(a: &AffineData, unit: &TableAt) -> (r: Option<TableAt>) {
    let mut by: i64 = 0;
    let mut w: usize = 0;
    while w < a.words.len()
        decreases a.words@.len() - w,
    {
        if let Some(t) = word_table(&a.words[w].1) {
            if same_table(&t, unit) {
                by = a.words[w].0;
            }
        }
        w += 1;
    }
    if by == 0 {
        return None;
    }
    let one: i64 = if by > 0 {
        -1
    } else {
        1
    };
    let mut w: usize = 0;
    while w < a.words.len()
        decreases a.words@.len() - w,
    {
        if a.words[w].0 == one {
            if let Some(t) = word_table(&a.words[w].1) {
                if !same_table(&t, unit) {
                    return Some(t);
                }
            }
        }
        w += 1;
    }
    None
}

/// The table `at` of a unit whose batch tokens read values in the units that `unit` names, if its
/// contract has one.
fn at_table(k: &ContractData, unit: &TableAt) -> (r: Option<TableAt>) {
    let mut j: usize = 0;
    while j < k.events.len()
        decreases k.events@.len() - j,
    {
        let pre = &k.events[j].int_pre;
        let mut i: usize = 0;
        while i < pre.len()
            decreases pre@.len() - i,
        {
            if let AssertData::AllHold { conclusion, .. } = &pre[i] {
                if let Some(t) = tied_word(conclusion, unit) {
                    return Some(t);
                }
            }
            i += 1;
        }
        j += 1;
    }
    None
}

/// Port `at.1` of unit `at.0` belongs to the plan, to the contract and the binding `on`, and has a
/// slot in both.
spec fn port_of(
    d: DeploymentData,
    q: int,
    on: (&ContractData, &BindingData),
    at: (usize, usize),
) -> bool {
    let (k, b) = (*on.0, *on.1);
    &&& 0 <= q < d.plans@.len() && at.0 < d.plans@[q].units@.len() && at.1 < b.inputs@.len() && at.1
        < k.inputs@.len()
    &&& b == d.plans@[q].units@[at.0 as int].binding && k
        == d.contracts@[d.plans@[q].units@[at.0 as int].contract.0 as int]
}

/// The lists cover all of the ports before port `p` of unit `u`.
spec fn said_to(d: DeploymentData, q: int, x: Ports, u: int, p: int) -> bool {
    x.right(d, q) && known_to(d, q, x.read(), u, p) && groups_to(d, q, x.grouped(), u, p)
}

/// Lists a port that reads a value of the kind `v`, if it has members, and with it its table `at`,
/// if its contract names one.
fn look_value(
    d: &DeploymentData,
    Ghost(q): Ghost<int>,
    on: (&ContractData, &BindingData),
    at: (usize, usize),
    v: u64,
    x: &mut Ports,
) -> (r: Result<(), PlanPlacesFault>)
    requires
        port_of(*d, q, on, at) && said_to(*d, q, *old(x), at.0 as int, at.1 as int) && of_value(
            *d,
            q,
            at.0 as int,
            at.1 as int,
            v,
        ),
    ensures
        r is Ok ==> said_to(*d, q, *final(x), at.0 as int, at.1 + 1),
{
    let ((k, b), (u, p)) = (on, at);
    let ghost (before, was, at0) = (x.read(), x.values@, x.at@);
    if check_is_constant(&k.inputs[p].members, 0) {
        x.none = true;
        proof {
            assert(k.inputs@[p as int].members.den().words.len()
                == k.inputs@[p as int].members.words@.len());
        }
    } else {
        if let Some(w) = x.kind {
            if w != v {
                return Err(PlanPlacesFault::ValueTables);
            }
        }
        x.kind = Some(v);
        let Some((has, src)) = port_tables(k, b, p) else {
            return Err(PlanPlacesFault::ValueTables);
        };
        if let Some(t) = at_table(k, &src) {
            x.at.push(TableMemberPort { unit: u, port: Ghost(p), has: t, src: t });
            proof {
                lemma_port_more(*d, q, at0, x.at@[at0.len() as int]);
            }
        }
        x.values.push(TableMemberPort { unit: u, port: Ghost(p), has, src });
        proof {
            let more = x.values@[was.len() as int];
            assert(x.values@ == was.push(more));
            lemma_listed_more(was, more);
            lemma_port_more(*d, q, was, more);
            reveal(feed_port);
        }
    }
    proof {
        lemma_groups_more(*d, q, x.grouped(), x.grouped(), u as int, p as int);
        assert forall|kind: u64| #[trigger] of_value(*d, q, u as int, p as int, kind) implies known(
            *d,
            q,
            x.read(),
            u as int,
            p as int,
            kind,
        ) by {}
        lemma_known_more(*d, q, before, x.read(), u as int, p as int);
    }
    Ok(())
}

/// Lists a port that reads the positions of a group, up to its end: among those that start at the
/// first position, or among those that start a window back.
fn look_group(
    d: &DeploymentData,
    Ghost(q): Ghost<int>,
    on: (&ContractData, &BindingData),
    at: (usize, usize),
    x: &mut Ports,
) -> (r: Result<(), PlanPlacesFault>)
    requires
        port_of(*d, q, on, at) && said_to(*d, q, *old(x), at.0 as int, at.1 as int) && reads_group(
            *on.0,
            *on.1,
            at.1 as int,
        ),
        forall|kind: u64| !#[trigger] of_value(*d, q, at.0 as int, at.1 as int, kind),
    ensures
        r is Ok ==> said_to(*d, q, *final(x), at.0 as int, at.1 + 1),
{
    let ((k, b), (u, p)) = (on, at);
    let ghost groups = x.grouped();
    let Some((high, low)) = count_between(k, b, p) else {
        return Err(PlanPlacesFault::GroupTables);
    };
    let Some(back) = find_read_window(k, &low) else {
        return Err(PlanPlacesFault::GroupTables);
    };
    let port = TableMemberPort { unit: u, port: Ghost(p), has: high, src: low };
    if check_reads_from_request_start(k, &low) {
        if !x.whole.is_empty() && x.whole_back != back {
            return Err(PlanPlacesFault::GroupTables);
        }
        x.whole_back = back;
        x.whole.push(port);
        proof {
            lemma_listed_more(groups.whole, port);
            lemma_port_more(*d, q, groups.whole, port);
        }
    } else {
        if !x.near.is_empty() && x.near_back != back {
            return Err(PlanPlacesFault::GroupTables);
        }
        x.near_back = back;
        x.near.push(port);
        proof {
            lemma_listed_more(groups.near, port);
            lemma_port_more(*d, q, groups.near, port);
        }
    }
    proof {
        lemma_groups_more(*d, q, groups, x.grouped(), u as int, p as int);
        lemma_known_more(*d, q, x.read(), x.read(), u as int, p as int);
    }
    Ok(())
}

/// Lists a port that reads the token's own query, by a request and a position.
fn look_place(
    d: &DeploymentData,
    Ghost(q): Ghost<int>,
    on: (&ContractData, &BindingData),
    at: (usize, usize),
    x: &mut Ports,
) -> (r: Result<(), PlanPlacesFault>)
    requires
        port_of(*d, q, on, at) && said_to(*d, q, *old(x), at.0 as int, at.1 as int)
            && named_by_place(*on.1, at.1 as int),
        forall|kind: u64| !#[trigger] of_value(*d, q, at.0 as int, at.1 as int, kind),
    ensures
        r is Ok ==> said_to(*d, q, *final(x), at.0 as int, at.1 + 1),
{
    let ((k, b), (u, p)) = (on, at);
    let ghost groups = x.grouped();
    if k.inputs[p].pin.is_some() {
        return Err(PlanPlacesFault::GroupTables);
    }
    let (Some(req), Some(pos)) = (
        token_table(&b.inputs[p].group),
        token_table(&b.inputs[p].index),
    ) else {
        return Err(PlanPlacesFault::GroupTables);
    };
    let port = TableMemberPort { unit: u, port: Ghost(p), has: req, src: pos };
    x.place.push(port);
    proof {
        lemma_listed_more(groups.place, port);
        lemma_port_more(*d, q, groups.place, port);
        lemma_groups_more(*d, q, groups, x.grouped(), u as int, p as int);
        lemma_known_more(*d, q, x.read(), x.read(), u as int, p as int);
    }
    Ok(())
}

/// Adds to the lists what port `p` of unit `u` says of the tables.
fn look(
    d: &DeploymentData,
    q: usize,
    on: (&ContractData, &BindingData),
    at: (usize, usize),
    x: &mut Ports,
) -> (r: Result<(), PlanPlacesFault>)
    requires
        input_bounds_ok(*d) && q < d.plans@.len() && at.0 < d.plans@[q as int].units@.len() && at.1
            < on.1.inputs@.len(),
        *on.1 == d.plans@[q as int].units@[at.0 as int].binding && *on.0
            == d.contracts@[d.plans@[q as int].units@[at.0 as int].contract.0 as int],
        old(x).right(*d, q as int) && known_to(
            *d,
            q as int,
            old(x).read(),
            at.0 as int,
            at.1 as int,
        ),
        groups_to(*d, q as int, old(x).grouped(), at.0 as int, at.1 as int),
    ensures
        r is Ok ==> final(x).right(*d, q as int) && known_to(
            *d,
            q as int,
            final(x).read(),
            at.0 as int,
            at.1 + 1,
        ) && groups_to(*d, q as int, final(x).grouped(), at.0 as int, at.1 + 1),
{
    let ((k, b), (u, p)) = (on, at);
    if p >= k.inputs.len() {
        return Err(PlanPlacesFault::ValueTables);
    }
    if let Some(v) = value_kind(&b.inputs[p].group) {
        return look_value(d, Ghost(q as int), on, at, v, x);
    }
    if k.inputs[p].pin.is_some() && k.inputs[p].members.words.len() == 2 && from_token_word_x(
        &b.inputs[p].index,
    ) {
        return look_group(d, Ghost(q as int), on, at, x);
    }
    if b.inputs[p].pin.is_none() && token_word_x(&b.inputs[p].group) && token_word_x(
        &b.inputs[p].index,
    ) {
        return look_place(d, Ghost(q as int), on, at, x);
    }
    proof {
        lemma_groups_more(*d, q as int, x.grouped(), x.grouped(), u as int, p as int);
        lemma_known_more(*d, q as int, x.read(), x.read(), u as int, p as int);
    }
    Ok(())
}

/// Every port of plan `q` that says where a table of values or of groups lies.
fn look_all(d: &DeploymentData, q: usize) -> (r: Result<Ports, PlanPlacesFault>)
    requires
        input_bounds_ok(*d) && q < d.plans@.len(),
    ensures
        r matches Ok(x) ==> x.right(*d, q as int) && known_to(
            *d,
            q as int,
            x.read(),
            d.plans@[q as int].units@.len() as int,
            0,
        ) && groups_to(*d, q as int, x.grouped(), d.plans@[q as int].units@.len() as int, 0),
{
    let units = &d.plans[q].units;
    let mut x = Ports {
        values: Vec::new(),
        kind: None,
        none: false,
        at: Vec::new(),
        near: Vec::new(),
        near_back: 0,
        whole: Vec::new(),
        whole_back: 0,
        place: Vec::new(),
    };
    let mut u: usize = 0;
    proof {
        lemma_none_listed(*d, q as int, x.read());
        assert(x.values@ =~= Seq::empty() && x.at@ =~= Seq::empty() && x.near@ =~= Seq::empty()
            && x.whole@ =~= Seq::empty() && x.place@ =~= Seq::empty());
    }
    while u < units.len()
        invariant
            input_bounds_ok(*d) && q < d.plans@.len() && *units == d.plans@[q as int].units && u
                <= units@.len(),
            x.right(*d, q as int) && known_to(*d, q as int, x.read(), u as int, 0) && groups_to(
                *d,
                q as int,
                x.grouped(),
                u as int,
                0,
            ),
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
                input_bounds_ok(*d) && q < d.plans@.len() && *units == d.plans@[q as int].units && u
                    < units@.len(),
                *b == units@[u as int].binding && *k
                    == d.contracts@[units@[u as int].contract.0 as int] && p <= b.inputs@.len(),
                x.right(*d, q as int) && known_to(*d, q as int, x.read(), u as int, p as int)
                    && groups_to(*d, q as int, x.grouped(), u as int, p as int),
            decreases b.inputs@.len() - p,
        {
            look(d, q, (k, b), (u, p), &mut x)?;
            p += 1;
        }
        proof {
            lemma_known_unit(*d, q as int, x.read(), u as int);
        }
        u += 1;
    }
    Ok(x)
}

/// The tables of the ports `xs`, one place for all of them; `None` where there is no such port. A
/// table that is not found is refused as `why`.
fn found(
    d: &DeploymentData,
    q: usize,
    parts: &[InboxPart],
    xs: &[TableMemberPort],
    tokens: u32,
    cs: &mut CopyChains,
    why: PlanPlacesFault,
) -> (r: Result<Option<FeedAt>, PlanPlacesFault>)
    requires
        input_bounds_ok(*d) && q < d.plans@.len(),
        old(cs).of(*d, q as int),
    ensures
        final(cs).of(*d, q as int),
        r matches Ok(v) ==> (v is None <==> xs@.len() == 0),
        r matches Ok(Some(f)) ==> f.tokens == tokens && f.prev == 0 && part_of(parts@, f.has.buf)
            && part_of(parts@, f.src.buf),
        r matches Ok(Some(f)) ==> forall|k: int|
            0 <= k < xs@.len() ==> #[trigger] finds(*d, q as int, f, xs@[k]),
{
    if xs.is_empty() {
        return Ok(None);
    }
    match one_table(d, q, parts, xs, (tokens, 0), cs) {
        Some(f) => Ok(Some(f)),
        None => Err(why),
    }
}

/// Whether some unit of plan `q` is for batch tokens that are each alone in their group.
fn has_alone(d: &DeploymentData, q: usize) -> (r: bool)
    requires
        q < d.plans@.len(),
    ensures
        !r ==> forall|u: int|
            0 <= u < d.plans@[q as int].units@.len() ==> !steps_alone(
                #[trigger] d.plans@[q as int].units@[u].binding.den(),
            ),
{
    let units = &d.plans[q].units;
    let mut u: usize = 0;
    while u < units.len()
        invariant
            *units == d.plans@[q as int].units && u <= units@.len(),
            forall|v: int| 0 <= v < u ==> !steps_alone(#[trigger] units@[v].binding.den()),
        decreases units@.len() - u,
    {
        if check_steps_alone(&units[u].binding) {
            return true;
        }
        u += 1;
    }
    false
}

/// The larger of the two.
fn more(a: u32, b: u32) -> (r: u32)
    ensures
        a <= r && b <= r,
{
    if a < b {
        b
    } else {
        a
    }
}

/// **The tables of plan `q`**, in the inbox, from its ports that read values and those that read a
/// group, or `None` where it has no such port. `parts` are the block's, `cs` what the plan's
/// copies say.
#[allow(clippy::manual_map, reason = "Verus reads a plain match; Option::map takes a closure it does not specify")]
pub fn open_aux_inputs(
    d: &DeploymentData,
    q: usize,
    parts: &[InboxPart],
    cs: &mut CopyChains,
) -> (r: Result<Option<AuxiliaryInputTables>, PlanPlacesFault>)
    requires
        input_bounds_ok(*d) && q < d.plans@.len(),
        old(cs).of(*d, q as int),
    ensures
        final(cs).of(*d, q as int),
        r matches Ok(f) ==> aux_inputs_opened(*d, q as int, f),
        r matches Ok(Some(f)) ==> tables_in(parts@, f),
{
    let x = look_all(d, q)?;
    // A port without a member beside one that counts would leave out the value.
    if !x.values.is_empty() && x.none {
        return Err(PlanPlacesFault::ValueTables);
    }
    if x.values.is_empty() && x.near.is_empty() && x.whole.is_empty() && x.place.is_empty() {
        if let Err(fact) = reads_value_tables_x(d, q, &None) {
            return Err(PlanPlacesFault::ValueFact(fact));
        }
        proof {
            assert(value_tables_of(None) == None::<ValueUnitTables>);
            x.lemma_groups(*d, q as int);
            lemma_group_ports(
                *d,
                q as int,
                x.grouped(),
                GroupsFound { near: None, whole: None, place: None },
                None,
            );
            lemma_opened(*d, q as int, None, x.read());
        }
        return Ok(None);
    }
    proof {
        x.lemma_units(*d, q as int);
    }
    let of_values = most_tokens(d, q, x.values.as_slice())?;
    let of_at = most_tokens(d, q, x.at.as_slice())?;
    let of_near = most_tokens(d, q, x.near.as_slice())?;
    let of_whole = most_tokens(d, q, x.whole.as_slice())?;
    let of_place = most_tokens(d, q, x.place.as_slice())?;
    let tokens = more(more(more(of_values, of_at), of_place), more(of_near, of_whole));
    let values = found(d, q, parts, x.values.as_slice(), tokens, cs, PlanPlacesFault::ValueTables)?;
    let at = found(d, q, parts, x.at.as_slice(), tokens, cs, PlanPlacesFault::ValueTables)?;
    let near = found(d, q, parts, x.near.as_slice(), tokens, cs, PlanPlacesFault::GroupTables)?;
    let whole = found(d, q, parts, x.whole.as_slice(), tokens, cs, PlanPlacesFault::GroupTables)?;
    // One table has the end of each token's group, whatever the read.
    let high = match (&near, &whole) {
        (Some(a), Some(b)) => {
            if !same_table(&a.has, &b.has) {
                return Err(PlanPlacesFault::GroupTables);
            }
            Some(a.has)
        },
        (Some(a), None) => Some(a.has),
        (None, Some(b)) => Some(b.has),
        (None, None) => None,
    };
    let place = found(d, q, parts, x.place.as_slice(), tokens, cs, PlanPlacesFault::GroupTables)?;
    let groups = match (high, place) {
        (None, None) => None,
        (Some(high), Some(p)) => Some(
            GroupTables {
                high,
                req: p.has,
                pos: p.src,
                near: match &near {
                    Some(x_near) => Some((x_near.src, x.near_back)),
                    None => None,
                },
                whole: match &whole {
                    Some(x_whole) => Some((x_whole.src, x.whole_back)),
                    None => None,
                },
            },
        ),
        _ => return Err(PlanPlacesFault::GroupTables),
    };
    if groups.is_some() && has_alone(d, q) {
        return Err(PlanPlacesFault::GroupTables);
    }
    let ghost first = values;
    let values = match (values, x.kind) {
        (Some(v), Some(kind)) => Some(
            ValueTables {
                kind,
                has: v.has,
                unit: v.src,
                at: match at {
                    Some(a) => Some(a.has),
                    None => None,
                },
            },
        ),
        (Some(_), None) => return Err(PlanPlacesFault::ValueTables),
        _ => None,
    };
    let f = AuxiliaryInputTables { values, groups, tokens };
    let unit_tables = match &f.values {
        Some(v) => Some(ValueUnitTables { kind: v.kind, has: v.has, unit: v.unit, rows: tokens }),
        None => None,
    };
    if let Err(fact) = reads_value_tables_x(d, q, &unit_tables) {
        return Err(PlanPlacesFault::ValueFact(fact));
    }
    assert(unit_tables == value_tables_of(Some(f)));
    proof {
        if let Some(v) = f.values {
            assert(first == Some(value_words(f, v)));
            lemma_values_read(*d, q as int, x.values@, value_words(f, v), of_values as int);
        }
        lemma_most_more(*d, q as int, x.near@, of_near as int, tokens as int);
        lemma_most_more(*d, q as int, x.whole@, of_whole as int, tokens as int);
        lemma_most_more(*d, q as int, x.place@, of_place as int, tokens as int);
        x.lemma_groups(*d, q as int);
        lemma_group_ports(*d, q as int, x.grouped(), GroupsFound { near, whole, place }, Some(f));
        lemma_opened(*d, q as int, Some(f), x.read());
    }
    Ok(Some(f))
}

/// Every listed port reads the plan's words, so every port of a value does.
proof fn lemma_opened(
    d: DeploymentData,
    q: int,
    f: Option<AuxiliaryInputTables>,
    x: (Seq<TableMemberPort>, Option<u64>, bool),
)
    requires
        known_to(d, q, x, d.plans@[q].units@.len() as int, 0),
        (f matches Some(x) && x.groups is Some) ==> forall|u: int|
            0 <= u < d.plans@[q].units@.len() ==> !steps_alone(
                #[trigger] d.plans@[q].units@[u].binding.den(),
            ),
        x.0.len() > 0 ==> !x.2 && (f matches Some(y) && (y.values matches Some(v) && x.1 == Some(
            v.kind,
        ) && forall|k: int|
            0 <= k < x.0.len() ==> feed_read(
                d,
                q,
                value_words(y, v),
                (#[trigger] x.0[k]).unit as int,
                x.0[k].port@ as int,
            ))),
        x.0.len() == 0 ==> !(f matches Some(y) && y.values is Some),
        reads_value_tables(d, q, value_tables_of(f)),
        forall|u: int, p: int|
            0 <= u < d.plans@[q].units@.len() && 0 <= p
                < d.plans@[q].units@[u].binding.inputs@.len() ==> #[trigger] group_port(
                d,
                q,
                u,
                p,
                f,
            ),
    ensures
        aux_inputs_opened(d, q, f),
{
    reveal(aux_inputs_opened);
    reveal(known_to);
    assert forall|u: int, p: int, kind: u64|
        0 <= u < d.plans@[q].units@.len() && 0 <= p < d.plans@[q].units@[u].binding.inputs@.len()
            && is_const(
            (#[trigger] d.plans@[q].units@[u].binding.inputs@[p]).group.den(),
            #[trigger] value_group(kind),
        ) implies value_port(d, q, u, p, kind, f) by {
        reveal(value_port);
        assert(of_value(d, q, u, p, kind));
        assert(known(d, q, x, u, p, kind));
        if listed(x.0, u, p) {
            let k = choose|k: int|
                0 <= k < x.0.len() && (#[trigger] x.0[k]).unit == u && x.0[k].port@ == p;
            assert(feed_read(
                d,
                q,
                value_words(f->0, f->0.values->0),
                x.0[k].unit as int,
                x.0[k].port@ as int,
            ));
        }
    }
}

} // verus!
