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
//! `record_open_aux_inputs` finds the tables, `kept_block::aux_inputs` writes them.
#[cfg(verus_keep_ghost)]
use super::{
    page_words::table_word, record_feed::FeedAt, record_open_feed::feed_read,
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
use coral_spec::execution::memory::{Args, Mem};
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

/// Word `t` of table `x` is `w` of the batch token `t`, if that is a live one, and otherwise 0.
// verus-lint: allow(no-new-open-spec): one word of a table
pub open spec fn says(
    m: Mem,
    args: Args,
    x: TableAt,
    tokens: Seq<TokenAuxiliaryInput>,
    w: spec_fn(TokenAuxiliaryInput) -> int,
    t: int,
) -> bool {
    table_word(m, args, x, WordKindData::I32, t) == Some(
        if t < tokens.len() {
            w(tokens[t])
        } else {
            0int
        },
    )
}

/// What the table that counts a token's values says of it. It has a name of its own because a
/// trigger cannot hold a closure.
// verus-lint: allow(no-new-open-spec): one closure, named for the trigger
pub open spec fn has_value_word() -> spec_fn(TokenAuxiliaryInput) -> int {
    |r: TokenAuxiliaryInput|
        if r.unit is Some {
            1int
        } else {
            0
        }
}

/// What the table of the values' units says of a token: the unit that it reads, or 0.
// verus-lint: allow(no-new-open-spec): one closure, named as the others
pub open spec fn unit_says() -> spec_fn(TokenAuxiliaryInput) -> int {
    |r: TokenAuxiliaryInput|
        if r.unit is Some {
            (r.unit->0).1 as int
        } else {
            0
        }
}

/// What the table of the groups' ends says of a token: the position after the last one of its
/// group.
// verus-lint: allow(no-new-open-spec): one closure, named for the trigger
pub open spec fn high_says() -> spec_fn(TokenAuxiliaryInput) -> int {
    |r: TokenAuxiliaryInput| r.last + 1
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

/// Each token's word says where its reads start: `first_of` through the window, 0 for the whole
/// request.
#[verifier::opaque]
pub open spec fn starts_said(
    m: Mem,
    args: Args,
    g: GroupTables,
    n: int,
    tokens: Seq<TokenAuxiliaryInput>,
) -> bool {
    &&& g.near matches Some(x) ==> forall|t: int|
        0 <= t < n ==> #[trigger] table_word(m, args, x.0, WordKindData::I32, t) == Some(
            if t < tokens.len() {
                first_of(tokens[t], x.1 as int)
            } else {
                0int
            },
        )
    &&& g.whole matches Some(x) ==> forall|t: int|
        0 <= t < n ==> #[trigger] table_word(m, args, x.0, WordKindData::I32, t) == Some(0int)
}

/// **Every table says what the session gave**, for each batch token that the plan has room for, in
/// memory `m` under `args`.
#[verifier::opaque]
pub open spec fn aux_inputs_match(
    m: Mem,
    args: Args,
    f: AuxiliaryInputTables,
    tokens: Seq<TokenAuxiliaryInput>,
) -> bool {
    &&& tokens.len() <= f.tokens
    &&& f.values matches Some(v) ==> of_kind(tokens, v.kind) && forall|t: int|
        0 <= t < f.tokens ==> {
            &&& #[trigger] says(m, args, v.has, tokens, has_value_word(), t)
            &&& says(m, args, v.unit, tokens, unit_says(), t)
            &&& v.at matches Some(x) ==> says(
                m,
                args,
                x,
                tokens,
                |r: TokenAuxiliaryInput| r.at as int,
                t,
            )
        }
    &&& f.groups matches Some(g) ==> forall|t: int|
        0 <= t < f.tokens ==> {
            &&& #[trigger] says(m, args, g.high, tokens, high_says(), t)
            &&& says(m, args, g.req, tokens, |r: TokenAuxiliaryInput| r.req as int, t)
            &&& says(m, args, g.pos, tokens, |r: TokenAuxiliaryInput| r.pos as int, t)
        }
    &&& f.groups matches Some(g) ==> starts_said(m, args, g, f.tokens as int, tokens)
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

/// **What a record's block says of its batch tokens, `tokens`, for a plan with the tables `f`.**
/// Without tables of values no token reads one, and without tables of groups each token is computed
/// alone. So a plan for text, whose ports may read a group in the form of a window, takes no record
/// in which a group has two tokens.
// verus-lint: allow(no-new-open-spec): the clause of block_checked, by whether the plan has the tables
pub open spec fn aux_inputs_said(
    m: Mem,
    args: Args,
    f: Option<AuxiliaryInputTables>,
    tokens: Seq<TokenAuxiliaryInput>,
) -> bool {
    &&& f matches Some(x) ==> aux_inputs_match(m, args, x, tokens)
    &&& !(f matches Some(x) && x.values is Some) ==> no_value_read(tokens)
    &&& !(f matches Some(x) && x.groups is Some) ==> every_batch_token_alone(tokens)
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
proof fn lemma_group_without_tables_refused(
    m: Mem,
    args: Args,
    tokens: Seq<TokenAuxiliaryInput>,
    t: int,
)
    requires
        0 <= t < tokens.len() && tokens[t].first != tokens[t].last,
    ensures
        !aux_inputs_said(m, args, None, tokens),
{
    reveal(every_batch_token_alone);
}

/// Case: a plan without tables takes no record with a token that reads a value.
proof fn lemma_value_without_tables_refused(
    m: Mem,
    args: Args,
    tokens: Seq<TokenAuxiliaryInput>,
    t: int,
)
    requires
        0 <= t < tokens.len() && tokens[t].unit is Some,
    ensures
        !aux_inputs_said(m, args, None, tokens),
{
    reveal(no_value_read);
}

/// Case: a table does not match if its word for a live token names another unit than the session
/// gave, whatever else is right. So a block that tells a kernel of a neighbour's unit is refused.
proof fn lemma_other_unit_refused(
    m: Mem,
    args: Args,
    f: AuxiliaryInputTables,
    tokens: Seq<TokenAuxiliaryInput>,
    t: int,
)
    requires
        f.values is Some && 0 <= t < tokens.len() && tokens[t].unit is Some,
        table_word(m, args, f.values->0.unit, WordKindData::I32, t) != Some(
            (tokens[t].unit->0).1 as int,
        ),
    ensures
        !aux_inputs_match(m, args, f, tokens),
{
    reveal(aux_inputs_match);
    if aux_inputs_match(m, args, f, tokens) {
        assert(says(m, args, f.values->0.has, tokens, has_value_word(), t));
    }
}

/// Case: a table does not match either if it sends the kernel to the rows of another unit (`at`),
/// even with the right unit in the key.
proof fn lemma_other_at_refused(
    m: Mem,
    args: Args,
    f: AuxiliaryInputTables,
    tokens: Seq<TokenAuxiliaryInput>,
    t: int,
)
    requires
        f.values matches Some(v) && v.at is Some && 0 <= t < tokens.len(),
        table_word(m, args, f.values->0.at->0, WordKindData::I32, t) != Some(tokens[t].at as int),
    ensures
        !aux_inputs_match(m, args, f, tokens),
{
    reveal(aux_inputs_match);
    if aux_inputs_match(m, args, f, tokens) {
        assert(says(m, args, f.values->0.has, tokens, has_value_word(), t));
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
