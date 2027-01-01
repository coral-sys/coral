//! **What a record's block says of the values that its batch tokens read, and of the tokens that
//! are computed together**: one word for each batch token in each of a few tables. Only a plan with
//! a port that reads them has these tables.
//!
//! - `has`, `unit`: whether the token reads an auxiliary input of a request, and the unit of the
//!   store that holds it. The port that reads it counts its members by `has` and names its key by
//!   `unit` (`VALUE_GROUP - kind`, unit), so the kernel reads the unit whose step the names say.
//! - `at`: the row that a kernel takes for the token, if the kernel counts its own rows and the
//!   kept units as rows of one table: the token's word, and for a place of a value also the rows of
//!   the units before its own. An integer fact of the contract gives `at` from the word and the
//!   unit alone; the leaf keeps the word that the graph has.
//! - `high`: one past the last position that the token reads: the end of its group.
//! - `near`, `whole`: the first position that the token reads through a window, or of its whole
//!   request. The block's window writer fills them from the batch (`record_window`). That they are
//!   right for the tokens as the session tells of them is `written::lows`.
//! - `req`, `pos`: the token's request, by its place in the batch, and the token's position in it.
//!   A unit names its own token by them where the last member of its read is another one.
//!
//! An entry after the live batch tokens reads nothing: its words are 0. A plan without the tables
//! of values takes no record in which a token reads a value (`no_value_read`): such a port has no
//! member there, and no kernel would find the value. A plan without the tables of groups takes no
//! record in which tokens are computed together (`every_batch_token_alone`).
//! What the tables say (`aux_say`) is a statement about their words as numbers, with no memory: the
//! check says it of the block's words (`written::placed_words::aux_in`), the writers of the words
//! they write (`written::aux_inputs::aux_of`, `written::lows`). `record_open_aux_inputs` finds the
//! tables, `kept_block::aux_inputs` writes them.
#[cfg(verus_keep_ghost)]
use super::{
    kept_block::aux_inputs::{aux_input_word, AuxiliaryInputColumn},
    record_check::{block_aux_say, InboxPart},
    record_feed::FeedAt,
    written::placed_words::{aux_in, block_words},
    record_open_feed::feed_read,
    record_open_groups::group_port,
};
#[cfg(verus_keep_ghost)]
use coral_plan_ir::data::DeploymentData;
#[cfg(verus_keep_ghost)]
use coral_plan_units::key_forms::{is_const, steps_alone, value_group};
use coral_plan_units::paged_read::TableAt;
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::kept_values_kind::{reads_value_tables, ValueUnitTables};
#[cfg(verus_keep_ghost)]
use coral_spec::model::value::WordKindData;
use vstd::prelude::*;

verus! {

/// The tables of a plan whose batch tokens read values: i32 words, one for each token that the plan
/// has room for.
#[derive(Clone, Copy)]
pub struct ValueTables {
    /// The kind of value that the plan's ports read. A unit of another kind belongs to another
    /// store.
    pub kind: u64,
    /// 1 where the token reads a value.
    pub has: TableAt,
    /// The unit that it reads.
    pub unit: TableAt,
    /// The row that a kernel takes for the token, counted through its own rows and the kept units
    /// together.
    pub at: Option<TableAt>,
}

/// The tables of a plan whose batch tokens are computed together.
#[derive(Clone, Copy)]
pub struct GroupTables {
    /// One past the last position that the token reads: the end of its group.
    pub high: TableAt,
    /// The token's request, by its place in the batch.
    pub req: TableAt,
    /// The token's position in that request.
    pub pos: TableAt,
    /// The first position that the token reads through a window, and how many positions that window
    /// has, including the token's own. The block's window writer fills the table (`record_window`).
    pub near: Option<(TableAt, u32)>,
    /// The first position that the token reads of its whole request, which is 0. The number is one
    /// that no token's position reaches.
    pub whole: Option<(TableAt, u32)>,
}

/// Where a plan's tables lie.
#[derive(Clone, Copy)]
pub struct AuxiliaryInputTables {
    /// Those of the values. A plan reads one kind of value.
    pub values: Option<ValueTables>,
    /// Those of the groups.
    pub groups: Option<GroupTables>,
    /// How many batch tokens the plan has room for, live or not: as many as the kernels read.
    pub tokens: u32,
}

/// What the session says of one batch token.
#[derive(Clone, Copy)]
pub struct TokenAuxiliaryInput {
    /// The kind and the unit of the value that it reads.
    pub unit: Option<(usize, u32)>,
    /// Which row a kernel takes for it, counted through the kernel's own rows and the kept units
    /// together.
    pub at: u32,
    /// The first position of the tokens that are computed together with it.
    pub first: u32,
    /// The last position of those tokens. Both are its own position if it is computed alone.
    pub last: u32,
    /// Its request, by its place in the batch.
    pub req: u32,
    /// Its position there.
    pub pos: u32,
}

/// The first position that the token reads through a window of `back` positions: the window's own,
/// or the first of the token's group if that is earlier.
// verus-lint: allow(no-new-open-spec): one number, which the names proof compares with the graph's window
pub open spec fn first_of(r: TokenAuxiliaryInput, back: int) -> int {
    let own = if r.pos + 1 <= back {
        0
    } else {
        r.pos + 1 - back
    };
    if r.first < own {
        r.first as int
    } else {
        own
    }
}

/// The words of a plan's tables of auxiliary inputs, as numbers, one for each batch token that the
/// plan has room for; `None` where the plan has no such table. What they say (`aux_say`) speaks of
/// these values alone, so a memory whose words are equal says the same.
pub ghost struct AuxWords {
    /// Whether the token reads a value.
    pub has: Option<Seq<int>>,
    /// The unit that holds it.
    pub unit: Option<Seq<int>>,
    /// The row that a kernel takes for it.
    pub at: Option<Seq<int>>,
    /// One past the last position of its group.
    pub high: Option<Seq<int>>,
    /// Its request, by its place in the batch.
    pub req: Option<Seq<int>>,
    /// Its position there.
    pub pos: Option<Seq<int>>,
    /// The first position that it reads through a window.
    pub near: Option<Seq<int>>,
    /// The first position that it reads of its whole request.
    pub whole: Option<Seq<int>>,
}

/// Words `ws` are column `c` of the batch tokens `tokens`: one for each of the `n` that the plan
/// has room for, and 0 past the last live one.
#[verifier::opaque]
pub open spec fn column_says(
    ws: Seq<int>,
    n: int,
    tokens: Seq<TokenAuxiliaryInput>,
    c: AuxiliaryInputColumn,
) -> bool {
    ws.len() == n && forall|t: int| 0 <= t < n ==> #[trigger] ws[t] == aux_input_word(tokens, c, t)
}

/// Words `ws` say where the reads of each of the `n` batch tokens start: through a window of `back`
/// positions (`first_of`), or with no window (`None`) at 0, the first position of its request. 0
/// past the last live one.
#[verifier::opaque]
pub open spec fn starts_say(
    ws: Seq<int>,
    n: int,
    tokens: Seq<TokenAuxiliaryInput>,
    back: Option<int>,
) -> bool {
    ws.len() == n && forall|t: int|
        0 <= t < n ==> #[trigger] ws[t] == if t < tokens.len() && back is Some {
            first_of(tokens[t], back->0)
        } else {
            0int
        }
}

/// **What the words of the tables of auxiliary inputs say**, of tables with room for `room.0`
/// batch tokens, whose window reads `room.1` positions: each table that is there has, for each live
/// batch token, what the session gave (`tokens`), and 0 past the last one. The writers say it of
/// the words they write (`aux_of`), the check of the block's words (`aux_in`).
#[verifier::opaque]
pub open spec fn aux_say(w: AuxWords, room: (int, int), tokens: Seq<TokenAuxiliaryInput>) -> bool {
    let n = room.0;
    &&& w.has matches Some(x) ==> column_says(x, n, tokens, AuxiliaryInputColumn::Has)
    &&& w.unit matches Some(x) ==> column_says(x, n, tokens, AuxiliaryInputColumn::Unit)
    &&& w.at matches Some(x) ==> column_says(x, n, tokens, AuxiliaryInputColumn::ValueIndex)
    &&& w.high matches Some(x) ==> column_says(x, n, tokens, AuxiliaryInputColumn::High)
    &&& w.req matches Some(x) ==> column_says(x, n, tokens, AuxiliaryInputColumn::Req)
    &&& w.pos matches Some(x) ==> column_says(x, n, tokens, AuxiliaryInputColumn::Pos)
    &&& w.near matches Some(x) ==> starts_say(x, n, tokens, Some(room.1))
    &&& w.whole matches Some(x) ==> starts_say(x, n, tokens, None)
}

/// The room of the tables `f`: batch tokens, and the positions of the window.
// verus-lint: allow(no-new-open-spec): two fields, which every reader of `aux_say` unfolds
pub open spec fn room_of(f: AuxiliaryInputTables) -> (int, int) {
    (
        f.tokens as int,
        match f.groups {
            Some(g) => match g.near {
                Some(x) => x.1 as int,
                None => 0,
            },
            None => 0,
        },
    )
}

/// **Word `t` of each table of values is what the session gave the live batch token `t`**, in
/// words `w` that say what `aux_say` asks.
pub proof fn lemma_value_word(
    w: AuxWords,
    f: AuxiliaryInputTables,
    tokens: Seq<TokenAuxiliaryInput>,
    t: int,
)
    requires
        aux_say(w, room_of(f), tokens) && tokens.len() <= f.tokens && 0 <= t < tokens.len(),
        f.values matches Some(v) && w.has is Some && w.unit is Some && (v.at is Some
            ==> w.at is Some),
    ensures
        ({
            let (v, r) = (f.values->0, tokens[t]);
            &&& w.has->0.len() == f.tokens && w.unit->0.len() == f.tokens
            &&& w.has->0[t] == if r.unit is Some {
                1int
            } else {
                0
            }
            &&& w.unit->0[t] == if r.unit is Some {
                (r.unit->0).1 as int
            } else {
                0
            }
            &&& v.at is Some ==> w.at->0.len() == f.tokens && w.at->0[t] == r.at as int
        }),
{
    reveal(aux_say);
    reveal(column_says);
}

/// **Word `t` of each table of groups is what the session gave the live batch token `t`**, in words
/// `w` that say what `aux_say` asks.
pub proof fn lemma_group_word(
    w: AuxWords,
    f: AuxiliaryInputTables,
    tokens: Seq<TokenAuxiliaryInput>,
    t: int,
)
    requires
        aux_say(w, room_of(f), tokens) && tokens.len() <= f.tokens && 0 <= t < tokens.len(),
        f.groups matches Some(g) && w.high is Some && w.req is Some && w.pos is Some && (
        g.near is Some ==> w.near is Some) && (g.whole is Some ==> w.whole is Some),
    ensures
        ({
            let (g, r, n) = (f.groups->0, tokens[t], f.tokens as int);
            &&& w.high->0.len() == n && w.high->0[t] == r.last + 1
            &&& w.req->0.len() == n && w.req->0[t] == r.req as int
            &&& w.pos->0.len() == n && w.pos->0[t] == r.pos as int
            &&& g.near matches Some(x) ==> w.near->0.len() == n && w.near->0[t] == first_of(
                r,
                x.1 as int,
            )
            &&& g.whole is Some ==> w.whole->0.len() == n && w.whole->0[t] == 0int
        }),
{
    reveal(aux_say);
    reveal(column_says);
    reveal(starts_say);
}

/// Each value that a token reads is of kind `kind`.
#[verifier::opaque]
pub open spec fn of_kind(tokens: Seq<TokenAuxiliaryInput>, kind: u64) -> bool {
    forall|t: int|
        0 <= t < tokens.len() ==> ((#[trigger] tokens[t]).unit matches Some(u) ==> u.0 == kind)
}

/// No token reads a value.
#[verifier::opaque]
pub open spec fn no_value_read(tokens: Seq<TokenAuxiliaryInput>) -> bool {
    forall|t: int| 0 <= t < tokens.len() ==> (#[trigger] tokens[t]).unit is None
}

/// Each token is computed alone.
#[verifier::opaque]
pub open spec fn every_batch_token_alone(tokens: Seq<TokenAuxiliaryInput>) -> bool {
    forall|t: int| 0 <= t < tokens.len() ==> (#[trigger] tokens[t]).first == tokens[t].last
}

/// Whether a plan takes these batch tokens. `values`: the kind of value for which it has tables.
/// `groups`: it has the tables of groups.
pub fn token_aux_inputs_supported(
    tokens: &[TokenAuxiliaryInput],
    values: Option<u64>,
    groups: bool,
) -> (r: bool)
    ensures
        r ==> (match values {
            Some(kind) => of_kind(tokens@, kind),
            None => no_value_read(tokens@),
        }) && (groups || every_batch_token_alone(tokens@)),
{
    let mut t: usize = 0;
    proof {
        reveal(no_value_read);
        reveal(of_kind);
        reveal(every_batch_token_alone);
    }
    while t < tokens.len()
        invariant
            t <= tokens@.len(),
            values is None ==> forall|i: int| 0 <= i < t ==> (#[trigger] tokens@[i]).unit is None,
            values matches Some(kind) ==> forall|i: int|
                0 <= i < t ==> ((#[trigger] tokens@[i]).unit matches Some(u) ==> u.0 == kind),
            !groups ==> forall|i: int|
                0 <= i < t ==> (#[trigger] tokens@[i]).first == tokens@[i].last,
        decreases tokens@.len() - t,
    {
        let read = match (&tokens[t].unit, values) {
            (None, _) => true,
            (Some((of, _)), Some(kind)) => *of as u64 == kind,
            (Some(_), None) => false,
        };
        if !read || tokens[t].first != tokens[t].last && !groups {
            return false;
        }
        t += 1;
    }
    proof {
        assert(tokens@.len() == t);
    }
    true
}

/// Case: a token of an image in a record of a plan for text is refused, even if nobody says that it
/// reads a value, because its group has several tokens.
// verus-lint: allow(bytes): the block's bytes, which the check judges
proof fn lemma_group_without_tables_refused(
    b: Seq<u8>,
    parts: Seq<InboxPart>,
    tokens: Seq<TokenAuxiliaryInput>,
    t: int,
)
    requires
        0 <= t < tokens.len() && tokens[t].first != tokens[t].last,
    ensures
        !block_aux_say(b, parts, None, tokens),
{
    reveal(block_aux_say);
    reveal(every_batch_token_alone);
}

/// Case: a plan without tables takes no record with a token that reads a value.
// verus-lint: allow(bytes): the block's bytes, which the check judges
proof fn lemma_value_without_tables_refused(
    b: Seq<u8>,
    parts: Seq<InboxPart>,
    tokens: Seq<TokenAuxiliaryInput>,
    t: int,
)
    requires
        0 <= t < tokens.len() && tokens[t].unit is Some,
    ensures
        !block_aux_say(b, parts, None, tokens),
{
    reveal(block_aux_say);
    reveal(no_value_read);
}

/// Case: a block is refused if a table's word for a live token names another unit than the session
/// gave, whatever else is right. So a block that tells a kernel of a neighbour's unit is refused.
// verus-lint: allow(bytes): the block's bytes, which the check judges
proof fn lemma_other_unit_refused(
    b: Seq<u8>,
    parts: Seq<InboxPart>,
    f: AuxiliaryInputTables,
    tokens: Seq<TokenAuxiliaryInput>,
    t: int,
)
    requires
        f.values is Some && 0 <= t < tokens.len() && tokens[t].unit is Some,
        block_words(parts, b, f.values->0.unit, WordKindData::I32, f.tokens as nat) matches Some(ws)
            && ws[t] != (tokens[t].unit->0).1 as int,
    ensures
        !block_aux_say(b, parts, Some(f), tokens),
{
    if block_aux_say(b, parts, Some(f), tokens) {
        reveal(block_aux_say);
        reveal(aux_in);
        lemma_value_word(aux_in(parts, b, f)->0, f, tokens, t);
    }
}

/// Case: a block is refused either if it sends the kernel to the rows of another unit (`at`), even
/// with the right unit in the key.
// verus-lint: allow(bytes): the block's bytes, which the check judges
proof fn lemma_other_at_refused(
    b: Seq<u8>,
    parts: Seq<InboxPart>,
    f: AuxiliaryInputTables,
    tokens: Seq<TokenAuxiliaryInput>,
    t: int,
)
    requires
        f.values matches Some(v) && v.at is Some && 0 <= t < tokens.len(),
        block_words(parts, b, f.values->0.at->0, WordKindData::I32, f.tokens as nat) matches Some(
            ws,
        ) && ws[t] != tokens[t].at as int,
    ensures
        !block_aux_say(b, parts, Some(f), tokens),
{
    if block_aux_say(b, parts, Some(f), tokens) {
        reveal(block_aux_say);
        reveal(aux_in);
        lemma_value_word(aux_in(parts, b, f)->0, f, tokens, t);
    }
}

// ---------------------------------------------------------------- Where the tables lie
/// The two words by which a port reads a value, in the form of the feed's own: how many members a
/// token has, and which one it names.
// verus-lint: allow(no-new-open-spec): one struct
pub open spec fn value_words(x: AuxiliaryInputTables, v: ValueTables) -> FeedAt {
    FeedAt { has: v.has, src: v.unit, tokens: x.tokens, prev: 0 }
}

/// Port `p` of unit `u` reads a value of kind `kind`. In a plan that has the tables of values,
/// which are of this kind, the port counts its members by the plan's `has` and names them by its
/// `unit`. It reads both where the unit starts, in the block or in a device's copy of it
/// (`feed_read`), and for no token past the plan's. In a plan without those tables the port has no
/// member: a port that counts none leaves the value out.
#[verifier::opaque]
pub open spec fn value_port(
    d: DeploymentData,
    q: int,
    u: int,
    p: int,
    kind: u64,
    f: Option<AuxiliaryInputTables>,
) -> bool {
    let k = d.contracts@[d.plans@[q].units@[u].contract.0 as int];
    &&& 0 <= p < k.inputs@.len()
    &&& if f is Some && f->0.values is Some {
        f->0.values->0.kind == kind && feed_read(d, q, value_words(f->0, f->0.values->0), u, p)
    } else {
        is_const(k.inputs@[p].members.den(), 0)
    }
}

/// The tables of values, in the form in which the plan's own facts are held against them.
// verus-lint: allow(no-new-open-spec): four fields under other names
pub open spec fn value_tables_of(f: Option<AuxiliaryInputTables>) -> Option<ValueUnitTables> {
    if f is Some && f->0.values is Some {
        let v = f->0.values->0;
        Some(ValueUnitTables { kind: v.kind, has: v.has, unit: v.unit, rows: f->0.tokens })
    } else {
        None
    }
}

/// **The tables are the plan's**: every port of plan `q` that reads a value reads its count and its
/// unit there. A plan without such a port has no such tables.
///
/// **A plan that has the tables of groups has no unit for tokens that are each alone in their
/// group** (`steps_alone`). Such a unit reads a group as if it had one token, and only a plan
/// without the tables is held to such tokens (`every_batch_token_alone`).
///
/// Every port that reads a group up to its end, or that is named by its token's request and
/// position, reads `high`, `req` and `pos` there (`group_port`). The plan's own facts about a value
/// name its unit by the same words (`reads_value_tables`). That `at` is the row of `unit` is not
/// stated here: a fact of the contract gives it.
#[verifier::opaque]
pub open spec fn aux_inputs_opened(
    d: DeploymentData,
    q: int,
    f: Option<AuxiliaryInputTables>,
) -> bool {
    &&& (f matches Some(x) && x.groups is Some) ==> forall|u: int|
        0 <= u < d.plans@[q].units@.len() ==> !steps_alone(
            #[trigger] d.plans@[q].units@[u].binding.den(),
        )
    &&& forall|u: int, p: int, kind: u64|
        0 <= u < d.plans@[q].units@.len() && 0 <= p < d.plans@[q].units@[u].binding.inputs@.len()
            && is_const(
            (#[trigger] d.plans@[q].units@[u].binding.inputs@[p]).group.den(),
            #[trigger] value_group(kind),
        ) ==> value_port(d, q, u, p, kind, f)
    &&& forall|u: int, p: int|
        0 <= u < d.plans@[q].units@.len() && 0 <= p < d.plans@[q].units@[u].binding.inputs@.len()
            ==> #[trigger] group_port(d, q, u, p, f)
    &&& reads_value_tables(d, q, value_tables_of(f))
}

} // verus!
