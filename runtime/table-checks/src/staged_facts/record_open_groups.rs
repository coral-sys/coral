//! **Which tables the ports of a group read.** A port that reads up to the end of its token's group
//! counts by the plan's `high` and by one of its two tables of first positions: that of a window or
//! that of a read of the whole request. A port that one word of the token names by a request and
//! another by a position names its query by the plan's `req` and `pos`. `record_open_aux_inputs`
//! finds these tables and refuses a port that reads others; what they hold is
//! `record_aux_inputs::aux_inputs_match`.
#![cfg_attr(
    not(verus_keep_ghost),
    allow(
        unused_imports,
        dead_code,
        reason = "proofs: plain cargo erases what reads them"
    )
)]
#[cfg(verus_keep_ghost)]
use super::{
    record_aux_inputs::{AuxiliaryInputTables, GroupTables},
    record_check::InboxPart,
    record_open::part_of,
    record_feed::token_word_at,
    record_open_feed::{
        finds, lemma_listed_more, listed, port_reads_within_tokens, covers_tokens, table_before,
    },
};
use super::{record_feed::FeedAt, record_open_feed::TableMemberPort};
#[cfg(verus_keep_ghost)]
use coral_plan_ir::data::{AssertData, BindingData, ContractData, DeploymentData};
#[cfg(verus_keep_ghost)]
use coral_plan_ir::facts::lin_c;
#[cfg(verus_keep_ghost)]
use coral_plan_units::{
    key_forms::{from_token_word, token_word},
    paged_read::TableAt,
};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::{Affine, Word};
use vstd::prelude::*;

verus! {

/// The batch token's word of table `t`.
// verus-lint: allow(no-new-open-spec): one word, named
pub open spec fn token_word_of(t: TableAt) -> Word {
    token_word_at(t).words[0].1
}

/// Port `p` counts its members from the token's word in `low`, from which its name counts too, up
/// to the one in `high`: the count is the word in `high` less the word in `low`, and nothing else.
// verus-lint: allow(no-new-open-spec): a term of two words, compared whole
pub open spec fn counts_between(
    k: ContractData,
    b: BindingData,
    p: int,
    high: TableAt,
    low: TableAt,
) -> bool {
    &&& k.inputs@[p].members.den() == (Affine {
        linear: lin_c(0),
        words: seq![(1int, token_word_of(high)), (-1int, token_word_of(low))],
    })
    &&& b.inputs@[p].index.den().words.len() == 1 && b.inputs@[p].index.den().words[0].1
        == token_word_of(low)
}

/// Fact `a` says that the token's word in `low` is at most 0.
// verus-lint: allow(no-new-open-spec): a term of one word, compared whole
pub open spec fn says_zero(a: AssertData, low: TableAt) -> bool {
    a matches AssertData::AllHold { conclusion, .. } && conclusion.den() == (Affine {
        linear: lin_c(0),
        words: seq![(-1int, token_word_of(low))],
    })
}

/// **A read with this `low` starts at the request's first position, whatever the batch token**: a
/// fact of the unit's contract says so. Any other read goes back a window.
#[verifier::opaque]
pub open spec fn reads_whole(k: ContractData, low: TableAt) -> bool {
    exists|j: int, i: int|
        0 <= j < k.events@.len() && 0 <= i < k.events@[j].int_pre@.len() && says_zero(
            #[trigger] k.events@[j].int_pre@[i],
            low,
        )
}

/// Port `p` reads from one word of the batch token up to another: its name counts from the first,
/// and its count has two words.
// verus-lint: allow(no-new-open-spec): the form that `key_forms::read_group` asks, which the names proof matches
pub open spec fn reads_group(k: ContractData, b: BindingData, p: int) -> bool {
    k.inputs@[p].pin is Some && from_token_word(b.inputs@[p].index.den())
        && k.inputs@[p].members.words@.len() == 2
}

/// Port `p` is named by two words of the batch token: a request, and a position in it.
// verus-lint: allow(no-new-open-spec): the form of `key_forms::place_key`, which the names proof matches
pub open spec fn named_by_place(b: BindingData, p: int) -> bool {
    b.inputs@[p].pin is None && token_word(b.inputs@[p].group.den()) && token_word(
        b.inputs@[p].index.den(),
    )
}

/// Unit `u` finds in `low` the first positions that the plan's tables have for its kind of read.
// verus-lint: allow(no-new-open-spec): one of two tables, by the kind of the read
pub open spec fn low_before(
    d: DeploymentData,
    q: int,
    g: GroupTables,
    k: ContractData,
    low: TableAt,
    tokens: int,
    u: int,
) -> bool {
    if reads_whole(k, low) {
        g.whole matches Some(x) && table_before(d, q, x.0, low, tokens, u)
    } else {
        g.near matches Some(x) && table_before(d, q, x.0, low, tokens, u)
    }
}

/// **Port `p` of unit `u` has the members from its token's word in the plan's table of first
/// positions up to the one in `high`** when the unit starts, in the block or in a device's copy of
/// it, and the unit reads no batch token past the plan's.
#[verifier::opaque]
pub open spec fn group_read(
    d: DeploymentData,
    q: int,
    g: GroupTables,
    tokens: int,
    u: int,
    p: int,
) -> bool {
    let k = d.contracts@[d.plans@[q].units@[u].contract.0 as int];
    let b = d.plans@[q].units@[u].binding;
    exists|high: TableAt, low: TableAt| #[trigger]
        counts_between(k, b, p, high, low) && table_before(d, q, g.high, high, tokens, u)
            && low_before(d, q, g, k, low, tokens, u) && covers_tokens(d, q, k, high, low, tokens)
}

/// How many positions back, its own among them, port `p` reads by the plan's tables. `None`: it
/// reads from the first position on. The graph's window has to be the same number. The engine's
/// startup compares the two, since this crate does not see the graph that the plan runs.
#[verifier::opaque]
pub open spec fn window_of(k: ContractData, b: BindingData, p: int, g: GroupTables) -> Option<u32> {
    if exists|low: TableAt|
        b.inputs@[p].index.den().words[0].1 == #[trigger] token_word_of(low) && reads_whole(
            k,
            low,
        ) {
        None
    } else {
        match g.near {
            Some(x) => Some(x.1),
            None => None,
        }
    }
}

/// Port `p` of unit `u` is named by its token's word in `at.0`, the request, and by the one in
/// `at.1`, the position, when the unit starts.
#[verifier::opaque]
pub open spec fn place_read(
    d: DeploymentData,
    q: int,
    at: (TableAt, TableAt),
    tokens: int,
    u: int,
    p: int,
) -> bool {
    let (k, t) = (
        d.contracts@[d.plans@[q].units@[u].contract.0 as int],
        d.plans@[q].units@[u].binding.inputs@[p],
    );
    exists|req: TableAt, pos: TableAt|
        #![trigger token_word_at(req), token_word_at(pos)]
        t.group.den() == token_word_at(req) && t.index.den() == token_word_at(pos) && table_before(
            d,
            q,
            at.0,
            req,
            tokens,
            u,
        ) && table_before(d, q, at.1, pos, tokens, u) && covers_tokens(d, q, k, req, pos, tokens)
}

/// **What port `p` of unit `u` reads of a group is in the plan's tables.** A plan without them has
/// no such port.
#[verifier::opaque]
pub open spec fn group_port(
    d: DeploymentData,
    q: int,
    u: int,
    p: int,
    f: Option<AuxiliaryInputTables>,
) -> bool {
    let (k, b) = (
        d.contracts@[d.plans@[q].units@[u].contract.0 as int],
        d.plans@[q].units@[u].binding,
    );
    &&& 0 <= p < k.inputs@.len()
    &&& reads_group(k, b, p) ==> (f matches Some(x) && x.groups matches Some(g) && group_read(
        d,
        q,
        g,
        x.tokens as int,
        u,
        p,
    ))
    &&& named_by_place(b, p) ==> (f matches Some(x) && x.groups matches Some(g) && place_read(
        d,
        q,
        (g.req, g.pos),
        x.tokens as int,
        u,
        p,
    ))
}

/// Every table lies in a part of the block.
// verus-lint: allow(no-new-open-spec): a list of `part_of`, one a table
// verus-lint: allow(closed-by-default-owed): heavy, and each proof that uses it reads its body
pub open spec fn tables_in(parts: Seq<InboxPart>, f: AuxiliaryInputTables) -> bool {
    &&& f.values matches Some(v) ==> {
        &&& part_of(parts, v.has.buf) && part_of(parts, v.unit.buf)
        &&& v.at matches Some(x) ==> part_of(parts, x.buf)
    }
    &&& f.groups matches Some(g) ==> {
        &&& part_of(parts, g.high.buf) && part_of(parts, g.req.buf) && part_of(parts, g.pos.buf)
        &&& g.near matches Some(x) ==> part_of(parts, x.0.buf)
        &&& g.whole matches Some(x) ==> part_of(parts, x.0.buf)
    }
}

// ---------------------------------------------------------------- What verified startup lists
/// Port `x` counts from `x.src` up to `x.has`, and `whole` says whether it reads from the first
/// position on.
pub(super) open(super) spec fn count_found(
    d: DeploymentData,
    q: int,
    x: TableMemberPort,
    whole: bool,
) -> bool {
    let k = d.contracts@[d.plans@[q].units@[x.unit as int].contract.0 as int];
    x.unit < d.plans@[q].units@.len() && counts_between(
        k,
        d.plans@[q].units@[x.unit as int].binding,
        x.port@ as int,
        x.has,
        x.src,
    ) && reads_whole(k, x.src) == whole
}

/// The tables `x.has` and `x.src` name port `x`.
pub(super) open(super) spec fn place_found(d: DeploymentData, q: int, x: TableMemberPort) -> bool {
    let t = d.plans@[q].units@[x.unit as int].binding.inputs@[x.port@ as int];
    x.unit < d.plans@[q].units@.len() && t.group.den() == token_word_at(x.has) && t.index.den()
        == token_word_at(x.src)
}

/// The three lists that verified startup makes: the ports that read a group from a window back,
/// those that read it from the first position on, and those named by a place.
pub(super) ghost struct GroupLists {
    /// The ports that read a group from a window back.
    pub near: Seq<TableMemberPort>,
    /// The ports that read a group from the first position on.
    pub whole: Seq<TableMemberPort>,
    /// The ports named by a place.
    pub place: Seq<TableMemberPort>,
}

/// Port `p` of unit `u` is on a list of `x` if it reads a group or is named by its place.
pub(super) open(super) spec fn group_known(
    d: DeploymentData,
    q: int,
    x: GroupLists,
    u: int,
    p: int,
) -> bool {
    let (k, b) = (
        d.contracts@[d.plans@[q].units@[u].contract.0 as int],
        d.plans@[q].units@[u].binding,
    );
    &&& p < k.inputs@.len()
    &&& reads_group(k, b, p) ==> listed(x.near, u, p) || listed(x.whole, u, p)
    &&& named_by_place(b, p) ==> listed(x.place, u, p)
}

/// Every port of the first `u` units, and each of the first `p` ports of unit `u`, is on a list if
/// it has to be (`group_known`).
pub(super) open(super) spec fn groups_to(
    d: DeploymentData,
    q: int,
    x: GroupLists,
    u: int,
    p: int,
) -> bool {
    forall|v: int, y: int|
        0 <= v < d.plans@[q].units@.len() && 0 <= y < d.plans@[q].units@[v].binding.inputs@.len()
            && (v < u || v == u && y < p) ==> #[trigger] group_known(d, q, x, v, y)
}

/// `b` is `a`, or `a` and one more port.
pub(super) open(super) spec fn grew(a: Seq<TableMemberPort>, b: Seq<TableMemberPort>) -> bool {
    b == a || exists|x: TableMemberPort| b == #[trigger] a.push(x)
}

/// A list that grew has each port it had.
pub(super) proof fn lemma_grew(a: Seq<TableMemberPort>, b: Seq<TableMemberPort>, u: int, p: int)
    requires
        grew(a, b) && listed(a, u, p),
    ensures
        listed(b, u, p),
{
    if b != a {
        let x = choose|x: TableMemberPort| b == #[trigger] a.push(x);
        lemma_listed_more(a, x);
        assert(listed(a.push(x), u, p));
    }
}

/// One more port is known.
pub(super) proof fn lemma_groups_more(
    d: DeploymentData,
    q: int,
    a: GroupLists,
    b: GroupLists,
    u: int,
    p: int,
)
    requires
        groups_to(d, q, a, u, p),
        grew(a.near, b.near) && grew(a.whole, b.whole) && grew(a.place, b.place) && group_known(
            d,
            q,
            b,
            u,
            p,
        ),
    ensures
        groups_to(d, q, b, u, p + 1),
{
    assert forall|v: int, y: int|
        0 <= v < d.plans@[q].units@.len() && 0 <= y < d.plans@[q].units@[v].binding.inputs@.len()
            && (v < u || v == u && y < p + 1) implies #[trigger] group_known(d, q, b, v, y) by {
        if v < u || y < p {
            assert(group_known(d, q, a, v, y));
            let (k, n) = (
                d.contracts@[d.plans@[q].units@[v].contract.0 as int],
                d.plans@[q].units@[v].binding,
            );
            if reads_group(k, n, y) {
                if listed(a.near, v, y) {
                    lemma_grew(a.near, b.near, v, y);
                } else {
                    lemma_grew(a.whole, b.whole, v, y);
                }
            }
            if named_by_place(n, y) {
                lemma_grew(a.place, b.place, v, y);
            }
        }
    }
}

/// Every listed port finds the tables where its unit starts, and reads no batch token past `rows`.
pub(super) open(super) spec fn all_find(
    d: DeploymentData,
    q: int,
    xs: Seq<TableMemberPort>,
    f: Option<FeedAt>,
    tokens: int,
) -> bool {
    &&& f is None ==> xs.len() == 0
    &&& f matches Some(t) ==> t.tokens == tokens && forall|k: int|
        0 <= k < xs.len() ==> #[trigger] finds(d, q, t, xs[k])
    &&& forall|k: int|
        0 <= k < xs.len() ==> #[trigger] port_reads_within_tokens(d, q, xs[k], tokens)
}

/// A listed port that reads a group has its members between the plan's tables. `at` is the port's
/// unit and its number there.
proof fn lemma_count(
    d: DeploymentData,
    q: int,
    xs: Seq<TableMemberPort>,
    f: FeedAt,
    g: GroupTables,
    whole: bool,
    at: (int, int),
)
    requires
        listed(xs, at.0, at.1) && all_find(d, q, xs, Some(f), f.tokens as int),
        forall|i: int| 0 <= i < xs.len() ==> count_found(d, q, #[trigger] xs[i], whole),
        g.high == f.has && (if whole {
            g.whole matches Some(x) && x.0 == f.src
        } else {
            g.near matches Some(x) && x.0 == f.src
        }),
    ensures
        group_read(d, q, g, f.tokens as int, at.0, at.1),
{
    let (u, p) = at;
    let k = choose|k: int| 0 <= k < xs.len() && (#[trigger] xs[k]).unit == u && xs[k].port@ == p;
    assert(count_found(d, q, xs[k], whole) && finds(d, q, f, xs[k]) && port_reads_within_tokens(
        d,
        q,
        xs[k],
        f.tokens as int,
    ));
    reveal(finds);
    reveal(group_read);
    let c = d.contracts@[d.plans@[q].units@[u].contract.0 as int];
    let (high, low, tokens) = (xs[k].has, xs[k].src, f.tokens as int);
    assert(low_before(d, q, g, c, low, tokens, u));
    assert(table_before(d, q, g.high, high, tokens, u) && covers_tokens(
        d,
        q,
        c,
        high,
        low,
        tokens,
    ));
    assert(counts_between(c, d.plans@[q].units@[u].binding, p, high, low));
}

/// A listed port that is named by its place is named by the plan's tables.
proof fn lemma_place(d: DeploymentData, q: int, xs: Seq<TableMemberPort>, f: FeedAt, u: int, p: int)
    requires
        listed(xs, u, p) && all_find(d, q, xs, Some(f), f.tokens as int),
        forall|i: int| 0 <= i < xs.len() ==> place_found(d, q, #[trigger] xs[i]),
    ensures
        place_read(d, q, (f.has, f.src), f.tokens as int, u, p),
{
    let k = choose|k: int| 0 <= k < xs.len() && (#[trigger] xs[k]).unit == u && xs[k].port@ == p;
    assert(place_found(d, q, xs[k]) && finds(d, q, f, xs[k]) && port_reads_within_tokens(
        d,
        q,
        xs[k],
        f.tokens as int,
    ));
    reveal(finds);
    reveal(place_read);
}

/// Where verified startup found the tables of its three lists, each as the two tables of a
/// `FeedAt`.
pub(super) ghost struct GroupsFound {
    /// Of `GroupLists::near`: `high` and the first positions of a window.
    pub near: Option<FeedAt>,
    /// Of `GroupLists::whole`: `high` and the first positions of a whole read.
    pub whole: Option<FeedAt>,
    /// Of `GroupLists::place`: `req` and `pos`.
    pub place: Option<FeedAt>,
}

/// `g` has these tables, the same `high` for both kinds of read.
pub(super) open(super) spec fn groups_from(g: GroupTables, at: GroupsFound) -> bool {
    &&& at.near matches Some(x) ==> x.has == g.high && (g.near matches Some(n) && n.0 == x.src)
    &&& at.whole matches Some(x) ==> x.has == g.high && (g.whole matches Some(n) && n.0 == x.src)
    &&& at.place matches Some(x) ==> x.has == g.req && x.src == g.pos
}

/// **Every port that reads a group, or is named by its place, reads the plan's tables.** `x`:
/// verified startup's lists; `at`: the tables found for each.
pub(super) proof fn lemma_group_ports(
    d: DeploymentData,
    q: int,
    x: GroupLists,
    at: GroupsFound,
    f: Option<AuxiliaryInputTables>,
)
    requires
        groups_to(d, q, x, d.plans@[q].units@.len() as int, 0),
        forall|i: int| 0 <= i < x.near.len() ==> count_found(d, q, #[trigger] x.near[i], false),
        forall|i: int| 0 <= i < x.whole.len() ==> count_found(d, q, #[trigger] x.whole[i], true),
        forall|i: int| 0 <= i < x.place.len() ==> place_found(d, q, #[trigger] x.place[i]),
        x.near.len() > 0 || x.whole.len() > 0 || x.place.len() > 0 ==> {
            &&& f matches Some(y) && (y.groups matches Some(g) && groups_from(g, at))
            &&& all_find(d, q, x.near, at.near, f->0.tokens as int) && all_find(
                d,
                q,
                x.whole,
                at.whole,
                f->0.tokens as int,
            ) && all_find(d, q, x.place, at.place, f->0.tokens as int)
        },
    ensures
        forall|u: int, p: int|
            0 <= u < d.plans@[q].units@.len() && 0 <= p
                < d.plans@[q].units@[u].binding.inputs@.len() ==> #[trigger] group_port(
                d,
                q,
                u,
                p,
                f,
            ),
{
    assert forall|u: int, p: int|
        0 <= u < d.plans@[q].units@.len() && 0 <= p
            < d.plans@[q].units@[u].binding.inputs@.len() implies #[trigger] group_port(
        d,
        q,
        u,
        p,
        f,
    ) by {
        reveal(group_port);
        assert(group_known(d, q, x, u, p));
        let (k, b) = (
            d.contracts@[d.plans@[q].units@[u].contract.0 as int],
            d.plans@[q].units@[u].binding,
        );
        if reads_group(k, b, p) {
            if listed(x.near, u, p) {
                lemma_count(d, q, x.near, at.near->0, f->0.groups->0, false, (u, p));
            } else {
                lemma_count(d, q, x.whole, at.whole->0, f->0.groups->0, true, (u, p));
            }
        }
        if named_by_place(b, p) {
            lemma_place(d, q, x.place, at.place->0, u, p);
        }
    }
}

} // verus!
