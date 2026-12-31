//! Which steps the keys of a plan can name (rule `KeyForms`): the half of the core's
//! `invocation_names_ok` that the plan data decides. A key is a group and an index. The record's
//! names map gives them these meanings (coral-runtime-table-checks's `frame_names`):
//!
//! - group -2, index `t`: the record's batch token `t`;
//! - group -2, index `b + i` with a number `b`: the batch tokens from `b` on, of a unit that has
//!   some rows of the record, or of a copy's port (`key_ranges`);
//! - group `s`, index `j`: position `j` of the request in batched request `s`;
//! - group -1, index 0: the load step, whose values are the weights;
//! - group -3, index `t`: the step one back from batch token `t`, along an edge of its own. How
//!   many there are, none or one, is a number of the record or a word of the token. A port of a
//!   whole piece of a request, the batch tokens that one record runs of it, names so the step
//!   before the piece: `t` is then the piece's first batch token, a word of the pinned request;
//! - group -4, index `i`: the step of pick `i` of the last record that wrote the buffer of kept
//!   outputs. A port reads there the output of the step one back on the rule's feed edge: the
//!   token's own words say which entry, and whether there is one;
//! - group `VALUE_GROUP - k`, index `x`: the step whose value unit `x` of the kept values of kind
//!   `k` holds. A port reads there the auxiliary input of the token's request, one step back on
//!   that kind's own edge: the token's own words say which unit, and whether the token reads one.
//!
//! Every unit's item key is of one of these forms, with an item count that fits it, and every
//! port's key fits the window through which the graph reads its node: the item's own key where the
//! graph reads the same step, the load key where it reads one step back on the load edge, a pinned
//! request with the member as its position where it reads the whole chain, with the last position
//! of the member's block where it reads the steps of the chain that each end a block, or with the
//! token's first position added where it reads the last few steps of the chain, and so on
//! (`port_key_ok`).
//!
//! A unit that reads whole groups has the same members for every place of one, so its members do
//! not say which place reads. It names one port more, the token's own step, by two words of the
//! token, its request and position (`place_key`): that port is what ties `(-2, t)` to a position.
//!
//! A plan for tokens that are each alone in their group may leave that out: its ports have the
//! members, and the keys, that they would have if the graph read no group (`read_alone`). It says
//! so by those keys and by naming no token by its place (`steps_alone`), and the check of each
//! record has to refuse two steps of one group for it.
//!
//! The rule speaks of forms, not of steps: a plan whose records use another names map, such as
//! block diffusion's first round, passes with the same forms, and the check of its records has to
//! use that map.
//!
//! What it leaves to the check of each record:
//! - a picked key may have any index term: that it is a batch token of the record, and that two
//!   items name different tokens;
//! - a pinned key only has a pin: that the pin gives each batch token its own batched request, and
//!   that the port's member count is the length of the chain up to that token, or, through a
//!   window, that the token's word is the first position inside it, or, for the step before a
//!   piece, that the request's two words are the piece's first batch token and whether there is a
//!   step before it;
//! - for a unit of tokens that are each alone in their group: that they are;
//! - for the keys one step back and before the record: that the count parameter is the number of
//!   steps there.
use crate::bind_graph::*;
use crate::key_ranges::*;
use coral_graph_ir::data::*;
use coral_plan_ir::data::*;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::facts::lin_c;
use coral_plan_ir::facts::check_is_constant_linear;
use coral_plan_ir::facts::word_eq;
use coral_graph_rewrites::derived::*;
use crate::paged_read::dim_term_is;
#[cfg(verus_keep_ghost)]
use crate::paged_read::dims_lin;
use coral_plan_ir::ids::*;
use coral_graph_ir::steps::*;
use coral_plan_ir::terms::*;
use coral_spec::execution::plan_verifier::*;
use coral_spec::execution::kernel_contract::*;
use coral_spec::model::graph::*;
use coral_spec::optimization::rewrite::*;
use coral_spec::execution::memory::*;
use vstd::prelude::*;
use vstd::view::View as _;
use coral_spec::model::value::WordKindData;
// the trait behind `@`, which `execution::memory::View` hides

verus! {

/// An edge of the reference graph along which ports read, and the parameter that counts the steps
/// read there.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct EdgeCount {
    /// The edge.
    pub edge: u64,
    /// The parameter with the number of steps.
    pub count: u64,
}

/// What the keys of a deployment's plans count with and read along: the parameters with a record's
/// batch tokens and with its picks, the edge to the load step and the edge a request's steps follow
/// one another on.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct KeyParts {
    /// The parameter with the number of batch tokens.
    pub token_count_param: u64,
    /// The parameter with the number of picks.
    pub picks: u64,
    /// The edge to the load step.
    pub load: u64,
    /// The edge of the request's chain.
    pub chain: u64,
    /// Where ports read a token one step back: the edge, and the parameter with the number of steps
    /// there (none, or one).
    pub back: EdgeCount,
    /// Where ports read everything before the record: the edge, and the parameter with the number
    /// of steps there.
    pub past: EdgeCount,
    /// Where a token reads, on the GPU, the output of the step one back: the edge.
    pub feed: u64,
    /// The parameter with the number of outputs that the last record left in place, which entry
    /// facts of group -4 count with.
    pub prev: u64,
    /// Where a token reads the auxiliary input of kind 0 of its request: the edge. Kind `k` has the
    /// `k`-th edge behind it.
    pub value: u64,
    /// The GPUs' own counts of rows, where each GPU works on its own rows of a record: the first
    /// parameter, and how many GPUs. GPU `q`'s is the `q`-th behind the first. See
    /// [`crate::key_ranges`].
    pub per_gpu_counts: (u64, u64),
}

/// The group of the keys that name the steps whose values of kind 0 are kept; kind `k` has group
/// `VALUE_GROUP - k`. Below every other group that is no request's: the load step, a token, the
/// step before a token and a kept output have -1 to -4.
pub const VALUE_GROUP: i64 = -5;

/// The group of kind `k`.
// verus-lint: allow(no-new-open-spec): one difference, which the names proof reads
pub open spec fn value_group(kind: u64) -> int {
    VALUE_GROUP - kind
}

// ---------------------------------------------------------------- Statements
/// The term is the number `c`.
// verus-lint: allow(no-new-open-spec): the names proof evaluates each key form with it
pub open spec fn is_const(a: Affine, c: int) -> bool {
    a.linear.constant == c && a.linear.terms.len() == 0 && a.linear.stride_terms.len() == 0
        && a.words.len() == 0
}

/// The term is the variable `x`.
// verus-lint: allow(no-new-open-spec): the names proof evaluates each key form with it
pub open spec fn is_var(a: Affine, x: Var) -> bool {
    a.linear.constant == 0 && a.linear.terms =~= seq![(1int, x)] && a.linear.stride_terms.len() == 0
        && a.words.len() == 0
}

/// The key of a batch token whose index is the item itself.
// verus-lint: allow(no-new-open-spec): the names proof reads the form of each item key
pub open spec fn batch_token_key(g: Affine, x: Affine) -> bool {
    is_const(g, -2) && is_var(x, Var::Dim(DimId(0)))
}

/// The key of the load step.
// verus-lint: allow(no-new-open-spec): the names proof reads the form of each item key
pub open spec fn load_key(g: Affine, x: Affine) -> bool {
    is_const(g, -1) && is_const(x, 0)
}

/// The term is one parameter of the record.
#[verifier::opaque]
pub open spec fn is_param(a: Affine) -> bool {
    a.linear.constant == 0 && a.linear.terms.len() == 1 && a.linear.terms[0].0 == 1
        && a.linear.terms[0].1 is Param && a.linear.stride_terms.len() == 0 && a.words.len() == 0
}

/// **The key of an old position of a batched request**: a parameter says the request, and the
/// position counts from another parameter on, item by item, with a fixed number of positions
/// between. That they are positions of that request is for the record to say.
#[verifier::opaque]
pub open spec fn old_key(g: Affine, x: Affine) -> bool {
    &&& is_param(g)
    &&& x.linear.terms.len() == 2 && x.linear.terms[0].0 == 1 && x.linear.terms[0].1 is Param
        && x.linear.terms[1] == (1int, Var::Dim(DimId(0)))
    &&& x.linear.stride_terms.len() == 0 && x.words.len() == 0
}

/// The term is one i32 word a token: at batch token `t`, entry `t` of a table that starts at some
/// fixed word of its buffer. Which table is for the check of each record: the tables of a plan
/// share one uploaded block, so the place is the plan's own.
// verus-lint: allow(no-new-open-spec): the names proof evaluates each key form with it
pub open spec fn token_word(a: Affine) -> bool {
    &&& a.linear.constant == 0 && a.linear.terms.len() == 0 && a.linear.stride_terms.len() == 0
    &&& a.words.len() == 1 && a.words[0].0 == 1 && a.words[0].1.kind is I32
    &&& a.words[0].1.index.terms =~= seq![(1int, Var::Dim(DimId(0)))]
        && a.words[0].1.index.stride_terms.len() == 0
}

/// The term is a flag a token: at batch token `t`, entry `t` of a table of bytes or of i32 words.
/// That it is 0 or 1 is what the port's points say: its box has one member, and a count of more
/// would ask for elements without a point (`wanted_points`).
// verus-lint: allow(no-new-open-spec): the names proof evaluates each key form with it
pub open spec fn token_flag(a: Affine) -> bool {
    &&& a.linear.constant == 0 && a.linear.terms.len() == 0 && a.linear.stride_terms.len() == 0
    &&& a.words.len() == 1 && a.words[0].0 == 1 && (a.words[0].1.kind is I32
        || a.words[0].1.kind is U8)
    &&& a.words[0].1.index.terms =~= seq![(1int, Var::Dim(DimId(0)))]
        && a.words[0].1.index.stride_terms.len() == 0
}

/// The term is one i32 word a request: entry `r` of a table, at the pinned request `r`. Which table
/// is for the check of each record.
// verus-lint: allow(no-new-open-spec): the names proof evaluates each key form with it
pub open spec fn pinned_word(a: Affine) -> bool {
    &&& a.linear.constant == 0 && a.linear.terms.len() == 0 && a.linear.stride_terms.len() == 0
    &&& a.words.len() == 1 && a.words[0].0 == 1 && a.words[0].1.kind is I32
    &&& a.words[0].1.index.terms =~= seq![(1int, Var::Dim(DimId(3)))]
        && a.words[0].1.index.stride_terms.len() == 0
}

/// The term is the position that ends the member's block of `block` positions,
/// `block * j + block - 1` for member `j`, counted from the chain's first. With blocks of one it is
/// the member's number.
// verus-lint: allow(no-new-open-spec): the names proof evaluates each key form with it
pub open spec fn block_end(a: Affine, block: int) -> bool {
    &&& a.linear.constant == block - 1 && a.linear.terms =~= seq![(block, Var::Dim(DimId(1)))]
        && a.linear.stride_terms.len() == 0
    &&& a.words.len() == 0
}

/// The index names a member by the last position of its block, of two positions or more.
// verus-lint: allow(no-new-open-spec): the names proof reads the count of members by it
pub open spec fn by_blocks(a: Affine) -> bool {
    a.linear.terms.len() == 1 && a.linear.terms[0].0 >= 2 && block_end(a, a.linear.terms[0].0)
}

/// The count of a read that leaves the token's own position out: two words, the length and the end
/// of the request's tokens, and no number beside the token's. Where the own position is read too
/// that number is 1 (`read_points::count_of`). One name of a port stands for both reads, so the
/// count alone tells them apart.
// verus-lint: allow(no-new-open-spec): the names proof reads the count of members by it
pub open spec fn before_own(members: Affine) -> bool {
    members.words.len() == 2 && members.linear.constant == 0
}

/// `before_own`, both ways.
pub fn check_before_own(members: &AffineData) -> (ok: bool)
    ensures
        ok == before_own(members.den()),
{
    assert(members.den().words.len() == members.words@.len());
    members.words.len() == 2 && members.linear.constant == 0
}

/// How many members a port has for the first `n` positions of a request, by the index `a` of its
/// name: one a position, or one a closed block.
// verus-lint: allow(no-new-open-spec): the names proof reads the count of members by it
pub open spec fn members_of(a: Affine, n: int) -> int {
    if by_blocks(a) {
        n / a.linear.terms[0].0
    } else {
        n
    }
}

/// The term is a flag a request: entry `r` of a table of i32 or i64 words, at the pinned request
/// `r`. That it is 0 or 1 is for the port's own check.
// verus-lint: allow(no-new-open-spec): the names proof evaluates each key form with it
pub open spec fn pinned_flag(a: Affine) -> bool {
    &&& a.linear.constant == 0 && a.linear.terms.len() == 0 && a.linear.stride_terms.len() == 0
    &&& a.words.len() == 1 && a.words[0].0 == 1 && (a.words[0].1.kind is I32
        || a.words[0].1.kind is I64)
    &&& a.words[0].1.index.terms =~= seq![(1int, Var::Dim(DimId(3)))]
        && a.words[0].1.index.stride_terms.len() == 0
}

/// The term is the member's number plus one i32 word a token: the position of member `j` of batch
/// token `t`, when the token's word is the first position it reads.
// verus-lint: allow(no-new-open-spec): the names proof evaluates each key form with it
pub open spec fn from_token_word(a: Affine) -> bool {
    &&& a.linear.constant == 0 && a.linear.terms =~= seq![(1int, Var::Dim(DimId(1)))]
        && a.linear.stride_terms.len() == 0
    &&& a.words.len() == 1 && a.words[0].0 == 1 && a.words[0].1.kind is I32
    &&& a.words[0].1.index.terms =~= seq![(1int, Var::Dim(DimId(0)))]
        && a.words[0].1.index.stride_terms.len() == 0
}

/// The key is two words a token: at batch token `t`, the token's request and its position there. It
/// is a second name of the token's own step.
// verus-lint: allow(no-new-open-spec): the names proof reads the form of each key
pub open spec fn place_key(g: Affine, x: Affine) -> bool {
    token_word(g) && token_word(x)
}

/// The unit's item key names what its item count counts: the batch tokens, one by one; batch tokens
/// that a word names, one a pick; the load step, once; positions of batched request 0, the first
/// one at most once or as many as there are batch tokens, with nothing computed; or a fixed number
/// of old positions of a batched request, with nothing computed; or rows from a fixed one on, as
/// many as a number or a GPU's own count says.
#[verifier::opaque]
pub open spec fn item_key_ok(n: KeyParts, k: KernelContract, b: Binding) -> bool {
    ||| batch_token_key(b.item_group, b.item_index) && is_var(
        k.items,
        Var::Param(ParamId(n.token_count_param as nat)),
    )
    ||| is_const(b.item_group, -2) && b.item_index.words.len() > 0 && is_var(
        k.items,
        Var::Param(ParamId(n.picks as nat)),
    )
    ||| load_key(b.item_group, b.item_index) && is_const(k.items, 1)
    ||| is_const(b.item_group, 0) && is_const(b.item_index, 0) && (is_const(k.items, 0) || is_const(
        k.items,
        1,
    )) && k.body.len() == 0
    ||| is_const(b.item_group, 0) && is_var(b.item_index, Var::Dim(DimId(0))) && is_var(
        k.items,
        Var::Param(ParamId(n.token_count_param as nat)),
    ) && k.body.len() == 0
    ||| old_key(b.item_group, b.item_index) && is_const(k.items, k.items.linear.constant)
        && k.body.len() == 0
    ||| range_key(b.item_group, b.item_index, 0) && is_range_count(n, k.items)
}

/// How far before its step the graph reads a port's node.
pub enum PortReach {
    /// In the same step.
    Same,
    /// One step back on the load edge.
    Load,
    /// At the steps of the request's chain that each end a block, this one if it does: every step
    /// where blocks have one.
    Chain {
        /// How many steps a block has.
        block: u64,
    },
    /// At the last `window` steps of the request's chain, this one included: fewer where the chain
    /// is shorter.
    Window {
        /// How many steps.
        window: u64,
    },
    /// At the last `window` steps of the request's chain, or at all of them, and at every step of
    /// the reader's group: those after the reader too.
    Group {
        /// How many steps, this one included; `None` reads back to the first.
        window: Option<u64>,
    },
    /// As `Group`, by a key of a plan whose every token is alone in its group: then the group adds
    /// no step to the last `window`, or to all of them. That the tokens of such a record are alone
    /// is for the record's check (`steps_alone`).
    Alone {
        /// How many steps, this one included; `None` reads back to the first.
        window: Option<u64>,
    },
    /// One step back on an edge other than the load edge.
    Back,
    /// At every step of the request's chain before the token's own, which the reader leaves out.
    Earlier,
    /// At every step before the record.
    Past,
    /// One step back on the rule's feed edge.
    Feed,
    /// One step back on the edge of a kind of auxiliary input of a request.
    Value {
        /// Which kind, counted from 0.
        kind: u64,
    },
    /// One step back from the first batch token of the request's piece, whatever token of the piece
    /// the item is. No operand that reads the port alone does so (`reaches` is false): from the
    /// piece's second token on, the graph's step one back is the token ahead, which the port does
    /// not have. An operand that goes on from the token ahead does, and it reads no other port
    /// (`read_with`).
    Piece,
}

/// The pick takes, of the steps in its range, those that each end a block of `block`: every one
/// where blocks have one step.
// verus-lint: allow(no-new-open-spec): the names proof computes the window's steps from it
pub open spec fn takes_ends(p: Pick, block: u64) -> bool {
    match p {
        Pick::Each => block == 1,
        Pick::Group => false,
        Pick::Ends(k) => k == block && block >= 1,
    }
}

/// The window is of that reach. Each but the chain's and the group's asks the graph for every step
/// of its range.
// verus-lint: allow(no-new-open-spec): the names proof computes the window's steps from it
pub open spec fn reaches(n: KeyParts, r: PortReach, w: DepWindow) -> bool {
    match r {
        PortReach::Chain { block } => w.edge == EdgeId(n.chain as nat) && w.lo == 0 && w.hi is None
            && takes_ends(w.pick, block),
        PortReach::Window { window } => w.edge == EdgeId(n.chain as nat) && w.lo == 0 && w.hi
            == Some(window as nat) && w.pick is Each,
        PortReach::Group { window } => reaches_group(n, window, w),
        PortReach::Alone { window } => reaches_group(n, window, w),
        _ => w.pick is Each && reaches_step(n, r, w),
    }
}

/// The window is the reader's whole group and the steps before the reader that `window` reaches.
// verus-lint: allow(no-new-open-spec): the names proof computes the window's steps from it
pub open spec fn reaches_group(n: KeyParts, window: Option<u64>, w: DepWindow) -> bool {
    &&& w.edge == EdgeId(n.chain as nat) && w.lo == 0 && w.pick is Group
    &&& w.hi == match window {
        Some(x) => Some(x as nat),
        None => None::<nat>,
    }
}

/// The window is of that reach, which is the step itself or one from the step before it on.
// verus-lint: allow(no-new-open-spec): the names proof computes the window's steps from it
// verus-lint: allow(closed-by-default-owed): heavy, and each proof that uses it reads its body
pub open spec fn reaches_step(n: KeyParts, r: PortReach, w: DepWindow) -> bool {
    match r {
        PortReach::Same => w.lo == 0 && w.hi == Some(1nat),
        PortReach::Load => w.edge == EdgeId(n.load as nat) && w.lo == 1 && w.hi == Some(2nat),
        PortReach::Back => w.edge == EdgeId(n.back.edge as nat) && w.lo == 1 && w.hi == Some(2nat),
        PortReach::Earlier => w.edge == EdgeId(n.chain as nat) && w.lo == 1 && w.hi is None,
        PortReach::Past => w.edge == EdgeId(n.past.edge as nat) && w.lo == 1 && w.hi is None,
        PortReach::Feed => w.edge == EdgeId(n.feed as nat) && w.lo == 1 && w.hi == Some(2nat),
        PortReach::Value { kind } => w.edge == EdgeId((n.value + kind) as nat) && w.lo == 1 && w.hi
            == Some(2nat),
        _ => false,
    }
}

/// Every operand that reads port `p` reads it with that reach. One that goes on from the item
/// before (`Operand::Carry`) starts from the state before the request's piece and from no other
/// port, and the graph reads it one step back, on the edge of the step before a token. It goes on
/// from the piece's second token on, by the very word that the port's name has for the piece's
/// first token (`later_token`).
#[verifier::opaque]
pub open spec fn read_with(
    ns: IMap<GraphNodeId, GraphNode>,
    n: KeyParts,
    k: KernelContract,
    b: Binding,
    p: int,
    r: PortReach,
) -> bool {
    &&& forall|bi: int, a: int|
        #![trigger k.body[bi].args[a]]
        0 <= bi < k.body.len() && 0 <= a < k.body[bi].args.len() && k.body[bi].args[a]
            == Operand::Input(p as nat) ==> a < ns[b.body_nodes[bi]].inputs.len() && reaches(
            n,
            r,
            ns[b.body_nodes[bi]].inputs[a].window,
        )
    &&& forall|bi: int, a: int|
        #![trigger k.body[bi].args[a]]
        0 <= bi < k.body.len() && 0 <= a < k.body[bi].args.len() && starts_from(
            k.body[bi].args[a],
            p,
        ) ==> r is Piece && a < ns[b.body_nodes[bi]].inputs.len() && reaches(
            n,
            PortReach::Back,
            ns[b.body_nodes[bi]].inputs[a].window,
        ) && k.body[bi].args[a]->Carry_cont == later_token(b.inputs[p].index)
}

/// `t - w - 1`, for the word `w` of the term `first`: how many tokens token `t` lies after the one
/// after token `w`, so not negative from the piece's second token on when `w` is its first.
// verus-lint: allow(no-new-open-spec): the names proof evaluates it
pub open spec fn later_token(first: Affine) -> Affine {
    Affine { linear: dims_lin(-1, seq![(1, 0)]), words: seq![(-1int, first.words[0].1)] }
}

/// `later_token`, soundly.
fn later_token_x(a: &AffineData, first: &AffineData) -> (ok: bool)
    ensures
        ok ==> a.den() == later_token(first.den()),
{
    if a.words.len() != 1 || first.words.len() != 1 || a.words[0].0 != -1 || !word_eq(
        &a.words[0].1,
        &first.words[0].1,
    ) || !dim_term_is(&a.linear, -1, 1, 0) {
        return false;
    }
    assert(first.den().words[0].1 == first.words@[0].1.den());
    assert(a.den().words =~= later_token(first.den()).words);
    true
}

/// The operand goes on from the item before, and starts from port `p`.
// verus-lint: allow(no-new-open-spec): a field test, read by the names proof
pub open spec fn starts_from(o: Operand, p: int) -> bool {
    o matches Operand::Carry { init, .. } && init == p
}

/// The port has at most `window` members, and the graph reads its node at the last `window` steps
/// of the chain: the port's own number, the bound of its members, is the graph's.
// verus-lint: allow(no-new-open-spec): the names proof takes the window's length from it
pub open spec fn read_window(
    ns: IMap<GraphNodeId, GraphNode>,
    n: KeyParts,
    k: KernelContract,
    b: Binding,
    p: int,
    window: u64,
) -> bool {
    let v = k.inputs[p].view;
    &&& window >= 1 && v.bounds.len() >= 2 && v.bounds[1] == lin_c(window as int)
        && k.inputs[p].members.words.len() == 3
    &&& read_with(ns, n, k, b, p, PortReach::Window { window })
}

/// Member `j` of the port is the position that ends block `j`, and the graph reads its node at the
/// steps of the chain that end one: the port's own number of positions a block is the graph's. The
/// token's own position is one of those that the port counts.
// verus-lint: allow(no-new-open-spec): the names proof takes the block's length from it
pub open spec fn read_ends(
    ns: IMap<GraphNodeId, GraphNode>,
    n: KeyParts,
    k: KernelContract,
    b: Binding,
    p: int,
    block: u64,
) -> bool {
    block >= 1 && block_end(b.inputs[p].index, block as int) && !before_own(k.inputs[p].members)
        && read_with(ns, n, k, b, p, PortReach::Chain { block })
}

/// The port counts its members from a word of the token, and the graph reads its node at the
/// reader's whole group and at the steps before it that the window reaches.
// verus-lint: allow(no-new-open-spec): the names proof takes the window's length from it
pub open spec fn read_group(
    ns: IMap<GraphNodeId, GraphNode>,
    n: KeyParts,
    k: KernelContract,
    b: Binding,
    p: int,
    window: Option<u64>,
) -> bool {
    k.inputs[p].members.words.len() == 2 && read_with(ns, n, k, b, p, PortReach::Group { window })
}

/// Some port of the unit names its token by the token's request and position, as a unit with a
/// member for each step of a group does.
// verus-lint: allow(no-new-open-spec): the names proof and the record's check read which units need every token alone from it
// verus-lint: allow(closed-by-default-owed): heavy, and each proof that uses it reads its body
pub open spec fn by_place(b: Binding) -> bool {
    exists|q: int|
        0 <= q < b.inputs.len() && #[trigger] place_key(b.inputs[q].group, b.inputs[q].index)
}

/// **The unit is for tokens that are each alone in their group**: some port has positions of a
/// token's request, and none names the token by its place. Where the graph reads a group, the
/// unit's keys stand for the steps up to the reader alone (`read_alone`), so its record may hold no
/// two steps of one group.
// verus-lint: allow(no-new-open-spec): the names proof and the record's check read which units need every token alone from it
// verus-lint: allow(closed-by-default-owed): heavy, and each proof that uses it reads its body
pub open spec fn steps_alone(b: Binding) -> bool {
    !by_place(b) && exists|q: int|
        0 <= q < b.inputs.len() && #[trigger] b.inputs[q].pin.get() is Some && is_var(
            b.inputs[q].group,
            Var::Dim(DimId(3)),
        )
}

/// The port has the members it would have if the graph read no group: every step of the chain by
/// its number, or the last ones, as many as the port's own bound says. The graph reads its node at
/// the reader's whole group and at the steps before it that the window reaches: the same steps for
/// a token alone in its group.
// verus-lint: allow(no-new-open-spec): the names proof takes the window's length from it
pub open spec fn read_alone(
    ns: IMap<GraphNodeId, GraphNode>,
    n: KeyParts,
    k: KernelContract,
    b: Binding,
    p: int,
    window: Option<u64>,
) -> bool {
    &&& !by_place(b)
    &&& match window {
        None => block_end(b.inputs[p].index, 1) && !before_own(k.inputs[p].members),
        Some(w) => from_token_word(b.inputs[p].index) && w >= 1 && k.inputs[p].view.bounds.len()
            >= 2 && k.inputs[p].view.bounds[1] == lin_c(w as int) && k.inputs[p].members.words.len()
            == 3,
    }
    &&& read_with(ns, n, k, b, p, PortReach::Alone { window })
}

/// The port's key names a step by the unit that holds its value of that kind, and the graph reads
/// its node one step back on that kind's edge.
// verus-lint: allow(no-new-open-spec): the names proof takes the kind from it
pub open spec fn read_value(
    ns: IMap<GraphNodeId, GraphNode>,
    n: KeyParts,
    k: KernelContract,
    b: Binding,
    p: int,
    kind: u64,
) -> bool {
    is_const(b.inputs[p].group, value_group(kind)) && read_with(
        ns,
        n,
        k,
        b,
        p,
        PortReach::Value { kind },
    )
}

/// Some node that the unit computes reads the reader's whole group in the graph.
// verus-lint: allow(no-new-open-spec): the names proof of a unit without one skips the keys that only such a unit has
// verus-lint: allow(closed-by-default-owed): heavy, and each proof that uses it reads its body
pub open spec fn has_group(ns: IMap<GraphNodeId, GraphNode>, b: Binding) -> bool {
    exists|bi: int, a: int|
        #![trigger ns[b.body_nodes[bi]].inputs[a]]
        0 <= bi < b.body_nodes.len() && ns.contains_key(b.body_nodes[bi]) && 0 <= a
            < ns[b.body_nodes[bi]].inputs.len()
            && ns[b.body_nodes[bi]].inputs[a].window.pick is Group
}

/// The port's key names the steps through which the graph reads its node, and no point of the port
/// is taken for padding.
#[verifier::opaque]
pub open spec fn port_key_ok(
    ns: IMap<GraphNodeId, GraphNode>,
    n: KeyParts,
    k: KernelContract,
    b: Binding,
    p: int,
) -> bool {
    let (t, port) = (b.inputs[p], k.inputs[p]);
    &&& port.zero.len() == 0
    &&& {
        ||| t.group == b.item_group && t.index == b.item_index && t.pin.get() is None && is_const(
            port.members,
            1,
        ) && read_with(ns, n, k, b, p, PortReach::Same)
        ||| load_key(t.group, t.index) && t.pin.get() is None && is_const(port.members, 1)
            && read_with(
            ns,
            n,
            k,
            b,
            p,
            PortReach::Load,
        )
        // A GPU with its own tokens of the step reads their requests' kept values as one with all
        // of them does: its items are the tokens from a number on.
        ||| is_var(t.group, Var::Dim(DimId(3))) && t.pin.get() is Some && range_key(
            b.item_group,
            b.item_index,
            0,
        ) && exists|block: u64| #[trigger] read_ends(ns, n, k, b, p, block)
        ||| is_var(t.group, Var::Dim(DimId(3))) && from_token_word(t.index) && t.pin.get() is Some
            && range_key(b.item_group, b.item_index, 0) && exists|window: u64| #[trigger]
            read_window(ns, n, k, b, p, window)
        ||| is_var(t.group, Var::Dim(DimId(3))) && from_token_word(t.index) && t.pin.get() is Some
            && batch_token_key(b.item_group, b.item_index) && exists|window: Option<u64>|
         #[trigger]
            read_group(ns, n, k, b, p, window)
        ||| is_var(t.group, Var::Dim(DimId(3))) && t.pin.get() is Some && batch_token_key(
            b.item_group,
            b.item_index,
        ) && exists|window: Option<u64>| #[trigger] read_alone(ns, n, k, b, p, window)
        ||| is_var(t.group, Var::Dim(DimId(3))) && block_end(t.index, 1) && t.pin.get() is Some
            && batch_token_key(b.item_group, b.item_index) && before_own(port.members) && read_with(
            ns,
            n,
            k,
            b,
            p,
            PortReach::Earlier,
        )
        // Every place of a group reads the same members, so none of them says which place reads. A
        // unit with such a port names one more by the token's place: read at the item's own step,
        // it is what ties the item to its position.
        ||| place_key(t.group, t.index) && t.pin.get() is None && is_const(port.members, 1)
            && batch_token_key(b.item_group, b.item_index) && has_group(ns, b) && read_with(
            ns,
            n,
            k,
            b,
            p,
            PortReach::Same,
        )
        ||| is_const(t.group, -3) && t.index == b.item_index && t.pin.get() is None
            && batch_token_key(b.item_group, b.item_index) && (is_var(
            port.members,
            Var::Param(ParamId(n.back.count as nat)),
        ) || token_flag(port.members)) && read_with(ns, n, k, b, p, PortReach::Back)
        ||| is_const(t.group, 0) && is_var(t.index, Var::Dim(DimId(1))) && t.pin.get() is None
            && is_var(port.members, Var::Param(ParamId(n.past.count as nat))) && read_with(
            ns,
            n,
            k,
            b,
            p,
            PortReach::Past,
        )
        ||| is_const(t.group, -4) && token_word(t.index) && t.pin.get() is None && batch_token_key(
            b.item_group,
            b.item_index,
        ) && token_word(port.members) && read_with(ns, n, k, b, p, PortReach::Feed)
        ||| token_word(t.index) && t.pin.get() is None && batch_token_key(
            b.item_group,
            b.item_index,
        ) && token_flag(port.members) && exists|kind: u64| #[trigger]
            read_value(
                ns,
                n,
                k,
                b,
                p,
                kind,
            )
        // A plan for tokens of which none has a value: the port has no member, and its key no word.
        // That such a record has no token with a value is for the record's check.
        ||| is_const(t.index, 0) && t.pin.get() is None && batch_token_key(
            b.item_group,
            b.item_index,
        ) && is_const(port.members, 0) && exists|kind: u64| #[trigger]
            read_value(ns, n, k, b, p, kind)
        ||| is_const(t.group, -3) && pinned_word(t.index) && t.pin.get() is Some && batch_token_key(
            b.item_group,
            b.item_index,
        ) && pinned_flag(port.members) && read_with(
            ns,
            n,
            k,
            b,
            p,
            PortReach::Piece,
        )
        // A copy that brings together rows which several GPUs hold: it computes nothing, so no
        // operand reads the port.
        ||| range_key(t.group, t.index, 1) && t.pin.get() is None && is_range_count(n, port.members)
            && k.body.len() == 0 && read_with(ns, n, k, b, p, PortReach::Same)
    }
}

/// **The unit's keys are of the forms the record's names map gives a meaning.**
#[verifier::opaque]
pub open spec fn unit_keys_ok(
    ns: IMap<GraphNodeId, GraphNode>,
    n: KeyParts,
    k: KernelContract,
    b: Binding,
) -> bool {
    &&& b.inputs.len() == k.inputs.len()
    &&& item_key_ok(n, k, b)
    &&& forall|p: int| 0 <= p < k.inputs.len() ==> #[trigger] port_key_ok(ns, n, k, b, p)
}

// ---------------------------------------------------------------- Terms
/// `is_const`, decided.
pub fn check_is_constant(a: &AffineData, c: i64) -> (r: bool)
    ensures
        r == is_const(a.den(), c as int),
{
    assert(a.den().linear.terms.len() == a.linear.terms@.len() && a.den().linear.stride_terms.len()
        == a.linear.stride_terms@.len());
    assert(a.den().words.len() == a.words@.len());
    a.linear.constant == c && a.linear.terms.is_empty() && a.linear.stride_terms.is_empty()
        && a.words.is_empty()
}

/// Such a key's group is a parameter, and no number.
pub proof fn lemma_old_key(g: Affine, x: Affine)
    ensures
        old_key(g, x) ==> is_param(g),
        is_param(g) ==> forall|c: int| !#[trigger] is_const(g, c),
{
    reveal(old_key);
    reveal(is_param);
}

/// `is_param`, decided.
pub fn check_is_param(a: &AffineData) -> (r: bool)
    ensures
        r == is_param(a.den()),
{
    proof {
        reveal(is_param);
    }
    let ghost d = a.den();
    assert(d.linear.terms.len() == a.linear.terms@.len() && d.linear.stride_terms.len()
        == a.linear.stride_terms@.len() && d.words.len() == a.words@.len());
    if a.linear.constant != 0 || a.linear.terms.len() != 1 || !a.linear.stride_terms.is_empty()
        || !a.words.is_empty() {
        return false;
    }
    assert(d.linear.terms[0].0 == a.linear.terms@[0].0 && d.linear.terms[0].1
        == a.linear.terms@[0].1.den());
    a.linear.terms[0].0 == 1 && matches!(a.linear.terms[0].1, VarData::Param(_))
}

/// `old_key`, decided.
pub fn check_old_position_key(g: &AffineData, x: &AffineData) -> (r: bool)
    ensures
        r == old_key(g.den(), x.den()),
{
    proof {
        reveal(old_key);
    }
    if !check_is_param(g) {
        return false;
    }
    let ghost d = x.den();
    assert(d.linear.terms.len() == x.linear.terms@.len() && d.linear.stride_terms.len()
        == x.linear.stride_terms@.len() && d.words.len() == x.words@.len());
    if x.linear.terms.len() != 2 || !x.linear.stride_terms.is_empty() || !x.words.is_empty() {
        return false;
    }
    assert(d.linear.terms[0].0 == x.linear.terms@[0].0 && d.linear.terms[0].1
        == x.linear.terms@[0].1.den());
    assert(d.linear.terms[1].0 == x.linear.terms@[1].0 && d.linear.terms[1].1
        == x.linear.terms@[1].1.den());
    x.linear.terms[0].0 == 1 && matches!(x.linear.terms[0].1, VarData::Param(_))
        && x.linear.terms[1].0 == 1 && matches!(x.linear.terms[1].1, VarData::Dim(0))
}

/// `is_var`, decided.
pub fn check_is_variable(a: &AffineData, x: &VarData) -> (r: bool)
    ensures
        r == is_var(a.den(), x.den()),
{
    let ghost ts = a.den().linear.terms;
    assert(ts.len() == a.linear.terms@.len() && a.den().linear.stride_terms.len()
        == a.linear.stride_terms@.len());
    assert(a.den().words.len() == a.words@.len());
    assert(seq![(1int, x.den())].len() == 1 && seq![(1int, x.den())][0] == (1int, x.den()));
    if a.linear.constant != 0 || a.linear.terms.len() != 1 || !a.linear.stride_terms.is_empty()
        || !a.words.is_empty() {
        return false;
    }
    let t = &a.linear.terms[0];
    assert(a.den().linear.terms[0] == (t.0 as int, t.1.den()));
    if t.0 != 1 || !var_eq(&t.1, x) {
        return false;
    }
    assert(a.den().linear.terms =~= seq![(1int, x.den())]);
    true
}

/// The one word of the list is entry `t` of a table, where `t` is coordinate `d` (0 the token, 3
/// the pinned request), once.
// verus-lint: allow(no-new-open-spec): the word's half of the forms with one word, for their checks
pub open spec fn one_word_by(ws: Seq<(int, Word)>, d: nat) -> bool {
    &&& ws.len() == 1 && ws[0].0 == 1
    &&& ws[0].1.index.terms =~= seq![(1int, Var::Dim(DimId(d)))] && ws[0].1.index.stride_terms.len()
        == 0
}

/// `one_word_by`, decided.
fn check_one_word_by(a: &AffineData, d: u64) -> (r: bool)
    ensures
        r == one_word_by(a.den().words, d as nat),
        r ==> a.words@.len() == 1 && a.den().words[0].1 == a.words@[0].1.den(),
{
    assert(a.den().words.len() == a.words@.len());
    if a.words.len() != 1 {
        return false;
    }
    let w = &a.words[0];
    assert(a.den().words[0] == (w.0 as int, w.1.den()));
    let ghost ts = w.1.den().index.terms;
    assert(ts.len() == w.1.index.terms@.len() && w.1.den().index.stride_terms.len()
        == w.1.index.stride_terms@.len());
    assert(seq![(1int, Var::Dim(DimId(d as nat)))].len() == 1 && seq![
        (1int, Var::Dim(DimId(d as nat))),
    ][0] == (1int, Var::Dim(DimId(d as nat))));
    if w.0 != 1 || w.1.index.terms.len() != 1 || !w.1.index.stride_terms.is_empty() {
        return false;
    }
    let t = &w.1.index.terms[0];
    assert(ts[0] == (t.0 as int, t.1.den()));
    if t.0 != 1 || !var_eq(&t.1, &VarData::Dim(d)) {
        return false;
    }
    assert(ts =~= seq![(1int, Var::Dim(DimId(d as nat)))]);
    true
}

/// The term has no constant, coordinate or stride.
fn check_no_linear_part(a: &AffineData) -> (r: bool)
    ensures
        r == (a.den().linear.constant == 0 && a.den().linear.terms.len() == 0
            && a.den().linear.stride_terms.len() == 0),
{
    assert(a.den().linear.terms.len() == a.linear.terms@.len() && a.den().linear.stride_terms.len()
        == a.linear.stride_terms@.len());
    a.linear.constant == 0 && a.linear.terms.is_empty() && a.linear.stride_terms.is_empty()
}

/// `token_word`, decided.
pub fn token_word_x(a: &AffineData) -> (r: bool)
    ensures
        r == token_word(a.den()),
{
    check_no_linear_part(a) && check_one_word_by(a, 0)
        && matches!(a.words[0].1.kind, WordKindData::I32)
}

/// `token_flag`, decided.
pub fn token_flag_x(a: &AffineData) -> (r: bool)
    ensures
        r == token_flag(a.den()),
{
    check_no_linear_part(a) && check_one_word_by(a, 0)
        && matches!(a.words[0].1.kind, WordKindData::I32 | WordKindData::U8)
}

/// `pinned_word`, decided.
pub fn check_pinned_word(a: &AffineData) -> (r: bool)
    ensures
        r == pinned_word(a.den()),
{
    check_no_linear_part(a) && check_one_word_by(a, 3)
        && matches!(a.words[0].1.kind, WordKindData::I32)
}

/// `pinned_flag`, decided.
pub fn check_pinned_flag(a: &AffineData) -> (r: bool)
    ensures
        r == pinned_flag(a.den()),
{
    check_no_linear_part(a) && check_one_word_by(a, 3)
        && matches!(a.words[0].1.kind, WordKindData::I32 | WordKindData::I64)
}

/// `from_token_word`, decided.
pub fn from_token_word_x(a: &AffineData) -> (r: bool)
    ensures
        r == from_token_word(a.den()),
{
    let ghost ts = a.den().linear.terms;
    assert(ts.len() == a.linear.terms@.len() && a.den().linear.stride_terms.len()
        == a.linear.stride_terms@.len());
    assert(seq![(1int, Var::Dim(DimId(1)))].len() == 1 && seq![(1int, Var::Dim(DimId(1)))][0] == (
        1int,
        Var::Dim(DimId(1)),
    ));
    if a.linear.constant != 0 || a.linear.terms.len() != 1 || !a.linear.stride_terms.is_empty() {
        return false;
    }
    let t = &a.linear.terms[0];
    assert(ts[0] == (t.0 as int, t.1.den()));
    if t.0 != 1 || !var_eq(&t.1, &VarData::Dim(1)) {
        return false;
    }
    assert(ts =~= seq![(1int, Var::Dim(DimId(1)))]);
    check_one_word_by(a, 0) && matches!(a.words[0].1.kind, WordKindData::I32)
}

/// `block_end`, for a block of `block` positions.
pub(crate) fn block_end_is(a: &AffineData, block: i64) -> (r: bool)
    ensures
        r ==> block_end(a.den(), block as int),
{
    match find_block_size(a) {
        Some(x) => x as i128 == block as i128,
        None => false,
    }
}

/// `by_blocks`, decided.
pub fn check_by_blocks(a: &AffineData) -> (r: bool)
    ensures
        r == by_blocks(a.den()),
{
    match find_block_size(a) {
        Some(block) => block >= 2,
        None => false,
    }
}

/// `block_end`, with the block's length read off the term.
pub fn find_block_size(a: &AffineData) -> (r: Option<u64>)
    ensures
        r matches Some(block) ==> block >= 1 && block_end(a.den(), block as int),
        by_blocks(a.den()) == (r matches Some(block) && block >= 2),
{
    let ghost ts = a.den().linear.terms;
    assert(ts.len() == a.linear.terms@.len() && a.den().linear.stride_terms.len()
        == a.linear.stride_terms@.len());
    assert(a.den().words.len() == a.words@.len());
    if a.linear.terms.len() != 1 || !a.linear.stride_terms.is_empty() || !a.words.is_empty() {
        return None;
    }
    let t = &a.linear.terms[0];
    assert(ts[0] == (t.0 as int, t.1.den()));
    if t.0 < 1 || a.linear.constant != t.0 - 1 || !var_eq(&t.1, &VarData::Dim(1)) {
        proof {
            if by_blocks(a.den()) {
                assert(seq![(ts[0].0, Var::Dim(DimId(1)))][0] == ts[0]);
            }
        }
        return None;
    }
    assert(ts =~= seq![(t.0 as int, Var::Dim(DimId(1)))]);
    Some(t.0 as u64)
}

/// `batch_token_key`, decided.
pub fn batch_token_key_x(g: &AffineData, x: &AffineData) -> (r: bool)
    ensures
        r == batch_token_key(g.den(), x.den()),
{
    check_is_constant(g, -2) && check_is_variable(x, &VarData::Dim(0))
}

/// `load_key`, decided.
pub fn check_load_key(g: &AffineData, x: &AffineData) -> (r: bool)
    ensures
        r == load_key(g.den(), x.den()),
{
    check_is_constant(g, -1) && check_is_constant(x, 0)
}

// ---------------------------------------------------------------- One unit
/// Why a unit is refused (`check_unit_keys`): each a fixed phrase, asserted by its negative
/// control.
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const ITEM_KEY: &'static str =
    "a unit's item key names no token, pick or load step that its item count counts";

/// See `ITEM_KEY`.
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const PORT_KEY: &'static str =
    "a port's key does not name the steps through which the graph reads its node";

/// See `ITEM_KEY`.
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const PORTS_LISTED: &'static str = "a binding does not list one target per port";

fn check_item_key(n: &KeyParts, k: &ContractData, b: &BindingData) -> (r: bool)
    ensures
        r ==> item_key_ok(*n, k.den(), b.den()),
{
    proof {
        reveal(item_key_ok);
        reveal(ContractData::den);
    }
    let (g, x) = (&b.item_group, &b.item_index);
    let alone = k.body.is_empty();
    (batch_token_key_x(g, x) && check_is_variable(
        &k.items,
        &VarData::Param(ParamIx(n.token_count_param)),
    )) || (check_is_constant(g, -2) && !x.words.is_empty() && check_is_variable(
        &k.items,
        &VarData::Param(ParamIx(n.picks)),
    )) || (check_load_key(g, x) && check_is_constant(&k.items, 1)) || (check_is_constant(g, 0)
        && check_is_constant(x, 0) && (check_is_constant(&k.items, 0) || check_is_constant(
        &k.items,
        1,
    )) && alone) || (check_is_constant(g, 0) && check_is_variable(x, &VarData::Dim(0))
        && check_is_variable(&k.items, &VarData::Param(ParamIx(n.token_count_param))) && alone) || (
    check_old_position_key(g, x) && check_is_constant(&k.items, k.items.linear.constant) && alone)
        || (check_range_key(g, x, 0) && check_range_count(n, &k.items))
}

/// `takes_ends`, decided.
fn check_takes_ends(p: &PickData, block: u64) -> (r: bool)
    ensures
        r == takes_ends(p.den(), block),
{
    match p {
        PickData::Each => block == 1,
        PickData::Group => false,
        PickData::Ends(k) => *k == block && block >= 1,
    }
}

/// `reaches`, soundly.
fn check_reaches(n: &KeyParts, r: &PortReach, w: &InputData) -> (ok: bool)
    ensures
        ok ==> reaches(*n, *r, w.den().window),
{
    match r {
        PortReach::Same => w.lo == 0 && w.hi == Some(1u64) && w.pick.is_each(),
        PortReach::Load => w.edge == n.load && w.lo == 1 && w.hi == Some(2u64) && w.pick.is_each(),
        PortReach::Chain { block } => w.edge == n.chain && w.lo == 0 && w.hi.is_none()
            && check_takes_ends(&w.pick, *block),
        PortReach::Window { window } => w.edge == n.chain && w.lo == 0 && w.hi == Some(*window)
            && w.pick.is_each(),
        PortReach::Group { window } | PortReach::Alone { window } => w.edge == n.chain && w.lo == 0
            && matches!(w.pick, PickData::Group) && w.hi == *window,
        PortReach::Back => w.edge == n.back.edge && w.lo == 1 && w.hi == Some(2u64)
            && w.pick.is_each(),
        PortReach::Earlier => w.edge == n.chain && w.lo == 1 && w.hi.is_none() && w.pick.is_each(),
        PortReach::Past => w.edge == n.past.edge && w.lo == 1 && w.hi.is_none() && w.pick.is_each(),
        PortReach::Feed => w.edge == n.feed && w.lo == 1 && w.hi == Some(2u64) && w.pick.is_each(),
        PortReach::Value { kind } => w.edge >= n.value && w.edge - n.value == *kind && w.lo == 1
            && w.hi == Some(2u64) && w.pick.is_each(),
        PortReach::Piece => false,
    }
}

/// `read_with` at port `p`: linear in the unit's operands.
fn check_read_with(
    ns: &NodesData,
    n: &KeyParts,
    u: (&ContractData, &BindingData),
    p: usize,
    r: PortReach,
    steps: &mut u64,
) -> (ok: bool)
    ensures
        ok ==> read_with(ns.den(), *n, u.0.den(), u.1.den(), p as int, r),
{
    let (k, b) = u;
    let ghost (dk, db, dn) = (k.den(), b.den(), ns.den());
    proof {
        reveal(ContractData::den);
    }
    if b.body_nodes.len() != k.body.len() || p >= b.inputs.len() {
        return false;
    }
    let mut bi: usize = 0;
    while bi < k.body.len()
        invariant
            bi <= k.body@.len() == b.body_nodes@.len(),
            p < b.inputs@.len(),
            dk == k.den(),
            db == b.den(),
            dn == ns.den(),
            dk.body.len() == k.body@.len(),
            forall|x: int, a: int|
                #![trigger dk.body[x].args[a]]
                0 <= x < bi && 0 <= a < dk.body[x].args.len() && dk.body[x].args[a]
                    == Operand::Input(p as nat) ==> a < dn[db.body_nodes[x]].inputs.len()
                    && reaches(*n, r, dn[db.body_nodes[x]].inputs[a].window),
            forall|x: int, a: int|
                #![trigger dk.body[x].args[a]]
                0 <= x < bi && 0 <= a < dk.body[x].args.len() && starts_from(
                    dk.body[x].args[a],
                    p as int,
                ) ==> r is Piece && a < dn[db.body_nodes[x]].inputs.len() && reaches(
                    *n,
                    PortReach::Back,
                    dn[db.body_nodes[x]].inputs[a].window,
                ) && dk.body[x].args[a]->Carry_cont == later_token(db.inputs[p as int].index),
        decreases k.body@.len() - bi,
    {
        proof {
            reveal(ContractData::den);
        }
        let args = &k.body[bi].args;
        assert(dk.body[bi as int] == k.body@[bi as int].den());
        assert(db.body_nodes[bi as int] == b.body_nodes@[bi as int].den());
        let node = node_at(ns, &b.body_nodes[bi]);
        let mut a: usize = 0;
        while a < args.len()
            invariant
                a <= args@.len(),
                p < b.inputs@.len(),
                db == b.den(),
                bi < k.body@.len(),
                args == &k.body@[bi as int].args,
                dk.body[bi as int] == k.body@[bi as int].den(),
                node matches Some(x) ==> x.den() == dn[db.body_nodes[bi as int]],
                forall|y: int|
                    #![trigger dk.body[bi as int].args[y]]
                    0 <= y < a && dk.body[bi as int].args[y] == Operand::Input(p as nat) ==> y
                        < dn[db.body_nodes[bi as int]].inputs.len() && reaches(
                        *n,
                        r,
                        dn[db.body_nodes[bi as int]].inputs[y].window,
                    ),
                forall|y: int|
                    #![trigger dk.body[bi as int].args[y]]
                    0 <= y < a && starts_from(dk.body[bi as int].args[y], p as int) ==> r is Piece
                        && y < dn[db.body_nodes[bi as int]].inputs.len() && reaches(
                        *n,
                        PortReach::Back,
                        dn[db.body_nodes[bi as int]].inputs[y].window,
                    ) && dk.body[bi as int].args[y]->Carry_cont == later_token(
                        db.inputs[p as int].index,
                    ),
            decreases args@.len() - a,
        {
            count(steps, 1);
            assert(dk.body[bi as int].args[a as int] == args@[a as int].den());
            // The port that the operand reads, and how far back: a carry operand has a reach of its
            // own.
            let (port, reach) = match &args[a] {
                OperandData::Input(q) => (Some(*q), &r),
                OperandData::Carry { init, .. } => (Some(*init), &PortReach::Back),
                OperandData::Body(_) => (None, &r),
            };
            if let Some(q) = port {
                if q == p as u64 {
                    if let OperandData::Carry { cont, .. } = &args[a] {
                        if !matches!(r, PortReach::Piece) || !later_token_x(
                            cont,
                            &b.inputs[p].index,
                        ) {
                            return false;
                        }
                        assert(db.inputs[p as int] == b.inputs@[p as int].den());
                    }
                    let Some(x) = node else {
                        return false;
                    };
                    if a >= x.inputs.len() {
                        return false;
                    }
                    let fits = check_reaches(n, reach, &x.inputs[a]);
                    if !fits {
                        return false;
                    }
                    assert(x.den().inputs[a as int] == x.inputs@[a as int].den());
                }
            }
            a += 1;
        }
        bi += 1;
    }
    proof {
        reveal(read_with);
    }
    true
}

/// `has_group`, soundly: linear in the inputs of the unit's nodes.
fn check_has_group(ns: &NodesData, b: &BindingData, steps: &mut u64) -> (ok: bool)
    ensures
        ok ==> has_group(ns.den(), b.den()),
{
    let ghost (dn, db) = (ns.den(), b.den());
    let mut bi: usize = 0;
    while bi < b.body_nodes.len()
        invariant
            bi <= b.body_nodes@.len(),
            dn == ns.den() && db == b.den(),
        decreases b.body_nodes@.len() - bi,
    {
        if let Some(x) = node_at(ns, &b.body_nodes[bi]) {
            assert(db.body_nodes[bi as int] == b.body_nodes@[bi as int].den());
            let mut a: usize = 0;
            while a < x.inputs.len()
                invariant
                    bi < b.body_nodes@.len() && a <= x.inputs@.len(),
                    dn == ns.den() && db == b.den(),
                    db.body_nodes[bi as int] == b.body_nodes@[bi as int].den(),
                    dn.contains_key(db.body_nodes[bi as int]) && x.den()
                        == dn[db.body_nodes[bi as int]],
                decreases x.inputs@.len() - a,
            {
                count(steps, 1);
                if matches!(x.inputs[a].pick, PickData::Group) {
                    assert(dn[db.body_nodes[bi as int]].inputs[a as int]
                        == x.inputs@[a as int].den());
                    return true;
                }
                a += 1;
            }
        }
        bi += 1;
    }
    false
}

/// `by_place`, decided.
fn check_keyed_by_position(b: &BindingData) -> (r: bool)
    ensures
        r == by_place(b.den()),
{
    let mut q: usize = 0;
    while q < b.inputs.len()
        invariant
            q <= b.inputs@.len() == b.den().inputs.len(),
            forall|y: int|
                0 <= y < q ==> !#[trigger] place_key(
                    b.den().inputs[y].group,
                    b.den().inputs[y].index,
                ),
        decreases b.inputs@.len() - q,
    {
        let t = &b.inputs[q];
        assert(b.den().inputs[q as int] == t.den());
        if token_word_x(&t.group) && token_word_x(&t.index) {
            assert(place_key(b.den().inputs[q as int].group, b.den().inputs[q as int].index));
            return true;
        }
        q += 1;
    }
    false
}

/// `steps_alone`, decided.
pub fn check_steps_alone(b: &BindingData) -> (r: bool)
    ensures
        r == steps_alone(b.den()),
{
    let mut q: usize = 0;
    while q < b.inputs.len()
        invariant
            q <= b.inputs@.len() == b.den().inputs.len(),
            forall|y: int|
                0 <= y < q ==> !(#[trigger] b.den().inputs[y].pin.get() is Some && is_var(
                    b.den().inputs[y].group,
                    Var::Dim(DimId(3)),
                )),
        decreases b.inputs@.len() - q,
    {
        let t = &b.inputs[q];
        assert(b.den().inputs[q as int] == t.den());
        proof {
            match &t.pin {
                Some(pin) => lemma_pinned(pin.den()),
                None => lemma_no_pin(),
            }
        }
        if t.pin.is_some() && check_is_variable(&t.group, &VarData::Dim(3)) {
            assert(b.den().inputs[q as int].pin.get() is Some);
            return !check_keyed_by_position(b);
        }
        q += 1;
    }
    false
}

/// The form of a port whose one member is the item's own step, named by the token's request and
/// position.
fn check_position_port_key(
    ns: &NodesData,
    n: &KeyParts,
    u: (&ContractData, &BindingData),
    p: usize,
    steps: &mut u64,
) -> (ok: bool)
    requires
        p < u.0.inputs@.len() == u.1.inputs@.len(),
    ensures
        ok ==> {
            let (t, b) = (u.1.inputs@[p as int].den(), u.1.den());
            &&& place_key(t.group, t.index) && batch_token_key(b.item_group, b.item_index)
                && has_group(ns.den(), b)
            &&& read_with(ns.den(), *n, u.0.den(), b, p as int, PortReach::Same)
        },
{
    let b = u.1;
    let t = &b.inputs[p];
    token_word_x(&t.group) && token_word_x(&t.index) && batch_token_key_x(
        &b.item_group,
        &b.item_index,
    ) && check_has_group(ns, b, steps) && check_read_with(ns, n, u, p, PortReach::Same, steps)
}

/// The two forms of a port with one member and no pin: the item's own step, and the load step.
fn check_same_step_or_load_key(
    ns: &NodesData,
    n: &KeyParts,
    u: (&ContractData, &BindingData),
    p: usize,
    steps: &mut u64,
) -> (ok: bool)
    requires
        p < u.0.inputs@.len() == u.1.inputs@.len(),
    ensures
        ok ==> {
            let (t, b) = (u.1.inputs@[p as int].den(), u.1.den());
            ||| t.group == b.item_group && t.index == b.item_index && read_with(
                ns.den(),
                *n,
                u.0.den(),
                b,
                p as int,
                PortReach::Same,
            )
            ||| load_key(t.group, t.index) && read_with(
                ns.den(),
                *n,
                u.0.den(),
                b,
                p as int,
                PortReach::Load,
            )
        },
{
    let b = u.1;
    let (g, x) = (&b.inputs[p].group, &b.inputs[p].index);
    (affine_eq(g, &b.item_group) && affine_eq(x, &b.item_index) && check_read_with(
        ns,
        n,
        u,
        p,
        PortReach::Same,
        steps,
    )) || (check_load_key(g, x) && check_read_with(ns, n, u, p, PortReach::Load, steps))
}

/// The form of a port that reads the token's step one back.
fn check_previous_step_key(
    ns: &NodesData,
    n: &KeyParts,
    u: (&ContractData, &BindingData),
    p: usize,
    steps: &mut u64,
) -> (ok: bool)
    requires
        p < u.0.inputs@.len() == u.1.inputs@.len(),
    ensures
        ok ==> {
            let (t, port, b) = (
                u.1.inputs@[p as int].den(),
                u.0.inputs@[p as int].den(),
                u.1.den(),
            );
            &&& is_const(t.group, -3) && t.index == b.item_index && batch_token_key(
                b.item_group,
                b.item_index,
            )
            &&& is_var(port.members, Var::Param(ParamId(n.back.count as nat))) || token_flag(
                port.members,
            )
            &&& read_with(ns.den(), *n, u.0.den(), b, p as int, PortReach::Back)
        },
{
    let (k, b) = u;
    let (t, port) = (&b.inputs[p], &k.inputs[p]);
    let counted = check_is_variable(&port.members, &VarData::Param(ParamIx(n.back.count)))
        || token_flag_x(&port.members);
    check_is_constant(&t.group, -3) && affine_eq(&t.index, &b.item_index) && batch_token_key_x(
        &b.item_group,
        &b.item_index,
    ) && counted && check_read_with(ns, n, u, p, PortReach::Back, steps)
}

/// The form of a port that reads the steps of the request's chain that each end a block, or every
/// step.
fn check_ends_key(
    ns: &NodesData,
    n: &KeyParts,
    u: (&ContractData, &BindingData),
    p: usize,
    steps: &mut u64,
) -> (ok: bool)
    requires
        p < u.0.inputs@.len() == u.1.inputs@.len(),
    ensures
        ok ==> exists|block: u64| #[trigger]
            read_ends(ns.den(), *n, u.0.den(), u.1.den(), p as int, block),
{
    let Some(block) = find_block_size(&u.1.inputs[p].index) else { return false };
    let ok = !check_before_own(&u.0.inputs[p].members) && check_read_with(
        ns,
        n,
        u,
        p,
        PortReach::Chain { block },
        steps,
    );
    proof {
        reveal(ContractData::den);
        assert(u.0.den().inputs[p as int] == u.0.inputs@[p as int].den());
        assert(u.1.den().inputs[p as int] == u.1.inputs@[p as int].den());
        if ok {
            assert(read_ends(ns.den(), *n, u.0.den(), u.1.den(), p as int, block));
        }
    }
    ok
}

/// The form of a port that reads every earlier step of the request's chain, and not the token's
/// own.
fn check_earlier_key(
    ns: &NodesData,
    n: &KeyParts,
    u: (&ContractData, &BindingData),
    p: usize,
    steps: &mut u64,
) -> (ok: bool)
    requires
        p < u.0.inputs@.len() == u.1.inputs@.len(),
    ensures
        ok ==> block_end(u.1.inputs@[p as int].index.den(), 1) && before_own(
            u.0.inputs@[p as int].members.den(),
        ) && read_with(ns.den(), *n, u.0.den(), u.1.den(), p as int, PortReach::Earlier),
{
    matches!(find_block_size(&u.1.inputs[p].index), Some(1)) && check_before_own(
        &u.0.inputs[p].members,
    ) && check_read_with(ns, n, u, p, PortReach::Earlier, steps)
}

/// How many members the port's own bound says, where it is a number from 1 on and the port counts
/// them to the end of its token's own window: by three words (`window_read`). A port that counts to
/// the end of its token's group does so by two words (`group_read`).
fn member_bound(k: &ContractData, p: usize) -> (r: Option<u64>)
    requires
        p < k.inputs@.len(),
    ensures
        r matches Some(w) ==> w >= 1 && k.den().inputs[p as int].view.bounds.len() >= 2
            && k.den().inputs[p as int].view.bounds[1] == lin_c(w as int)
            && k.den().inputs[p as int].members.words.len() == 3,
{
    let v = &k.inputs[p].view;
    if v.bounds.len() < 2 || v.bounds[1].constant < 1 || k.inputs[p].members.words.len() != 3 {
        return None;
    }
    let window = v.bounds[1].constant as u64;
    if !check_is_constant_linear(&v.bounds[1], window as i128) {
        return None;
    }
    proof {
        reveal(ContractData::den);
        reveal(ViewData::den);
        assert(k.den().inputs[p as int].view.bounds[1] == v.bounds@[1].den());
    }
    Some(window)
}

/// The form of a port that reads the last steps of the request's chain: a window as long as the
/// bound of its members.
fn check_window_key(
    ns: &NodesData,
    n: &KeyParts,
    u: (&ContractData, &BindingData),
    p: usize,
    steps: &mut u64,
) -> (ok: bool)
    requires
        p < u.0.inputs@.len() == u.1.inputs@.len(),
    ensures
        ok ==> from_token_word(u.1.inputs@[p as int].den().index) && exists|window: u64| #[trigger]
            read_window(ns.den(), *n, u.0.den(), u.1.den(), p as int, window),
{
    let (k, b) = u;
    if !from_token_word_x(&b.inputs[p].index) {
        return false;
    }
    let Some(window) = member_bound(k, p) else { return false };
    let ok = check_read_with(ns, n, u, p, PortReach::Window { window }, steps);
    proof {
        if ok {
            assert(read_window(ns.den(), *n, k.den(), b.den(), p as int, window));
        }
    }
    ok
}

/// The form of a port that has every step of the chain, or the last ones, where the graph reads a
/// group: for tokens that are each alone in theirs.
fn check_alone_key(
    ns: &NodesData,
    n: &KeyParts,
    u: (&ContractData, &BindingData),
    p: usize,
    steps: &mut u64,
) -> (ok: bool)
    requires
        p < u.0.inputs@.len() == u.1.inputs@.len(),
    ensures
        ok ==> exists|window: Option<u64>| #[trigger]
            read_alone(ns.den(), *n, u.0.den(), u.1.den(), p as int, window),
{
    let (k, b) = u;
    let index = &b.inputs[p].index;
    assert(b.den().inputs[p as int] == b.inputs@[p as int].den());
    let window = if block_end_is(index, 1) {
        if check_before_own(&k.inputs[p].members) {
            return false;
        }
        None
    } else if from_token_word_x(index) {
        let Some(w) = member_bound(k, p) else { return false };
        Some(w)
    } else {
        return false;
    };
    count(steps, b.inputs.len() as u64);
    let ok = !check_keyed_by_position(b) && check_read_with(
        ns,
        n,
        u,
        p,
        PortReach::Alone { window },
        steps,
    );
    proof {
        reveal(ContractData::den);
        assert(k.den().inputs[p as int] == k.inputs@[p as int].den());
        if ok {
            assert(read_alone(ns.den(), *n, k.den(), b.den(), p as int, window));
        }
    }
    ok
}

/// How far back the first group read of the unit's nodes goes. Nothing rests on which one it is:
/// `check_read_with` compares every operand of the port with it.
fn group_reach(ns: &NodesData, b: &BindingData) -> (r: Option<Option<u64>>) {
    let mut bi: usize = 0;
    while bi < b.body_nodes.len()
        decreases b.body_nodes@.len() - bi,
    {
        if let Some(x) = node_at(ns, &b.body_nodes[bi]) {
            let mut a: usize = 0;
            while a < x.inputs.len()
                decreases x.inputs@.len() - a,
            {
                if matches!(x.inputs[a].pick, PickData::Group) {
                    return Some(x.inputs[a].hi);
                }
                a += 1;
            }
        }
        bi += 1;
    }
    None
}

/// The form of a port that reads the reader's whole group and the steps before it that the graph's
/// window reaches.
fn check_group_key(
    ns: &NodesData,
    n: &KeyParts,
    u: (&ContractData, &BindingData),
    p: usize,
    steps: &mut u64,
) -> (ok: bool)
    requires
        p < u.0.inputs@.len() == u.1.inputs@.len(),
    ensures
        ok ==> from_token_word(u.1.inputs@[p as int].den().index) && exists|window: Option<u64>|
         #[trigger]
            read_group(ns.den(), *n, u.0.den(), u.1.den(), p as int, window),
{
    if !from_token_word_x(&u.1.inputs[p].index) || u.0.inputs[p].members.words.len() != 2 {
        return false;
    }
    let Some(window) = group_reach(ns, u.1) else { return false };
    let ok = check_read_with(ns, n, u, p, PortReach::Group { window }, steps);
    proof {
        reveal(ContractData::den);
        if ok {
            assert(read_group(ns.den(), *n, u.0.den(), u.1.den(), p as int, window));
        }
    }
    ok
}

/// The form of a port that reads everything before the record.
fn check_past_key(
    ns: &NodesData,
    n: &KeyParts,
    u: (&ContractData, &BindingData),
    p: usize,
    steps: &mut u64,
) -> (ok: bool)
    requires
        p < u.0.inputs@.len() == u.1.inputs@.len(),
    ensures
        ok ==> {
            let (t, port, b) = (
                u.1.inputs@[p as int].den(),
                u.0.inputs@[p as int].den(),
                u.1.den(),
            );
            &&& is_const(t.group, 0) && is_var(t.index, Var::Dim(DimId(1)))
            &&& is_var(port.members, Var::Param(ParamId(n.past.count as nat))) && read_with(
                ns.den(),
                *n,
                u.0.den(),
                b,
                p as int,
                PortReach::Past,
            )
        },
{
    let (k, b) = u;
    let (t, port) = (&b.inputs[p], &k.inputs[p]);
    check_is_constant(&t.group, 0) && check_is_variable(&t.index, &VarData::Dim(1))
        && check_is_variable(&port.members, &VarData::Param(ParamIx(n.past.count)))
        && check_read_with(ns, n, u, p, PortReach::Past, steps)
}

/// The form of a port through which a token reads, on the GPU, the output of the step one back.
fn check_feed_key(
    ns: &NodesData,
    n: &KeyParts,
    u: (&ContractData, &BindingData),
    p: usize,
    steps: &mut u64,
) -> (ok: bool)
    requires
        p < u.0.inputs@.len() == u.1.inputs@.len(),
    ensures
        ok ==> {
            let (t, port, b) = (
                u.1.inputs@[p as int].den(),
                u.0.inputs@[p as int].den(),
                u.1.den(),
            );
            &&& is_const(t.group, -4) && token_word(t.index) && batch_token_key(
                b.item_group,
                b.item_index,
            )
            &&& token_word(port.members) && read_with(
                ns.den(),
                *n,
                u.0.den(),
                b,
                p as int,
                PortReach::Feed,
            )
        },
{
    let (k, b) = u;
    let (t, port) = (&b.inputs[p], &k.inputs[p]);
    let one_word = token_word_x(&port.members);
    check_is_constant(&t.group, -4) && token_word_x(&t.index) && batch_token_key_x(
        &b.item_group,
        &b.item_index,
    ) && one_word && check_read_with(ns, n, u, p, PortReach::Feed, steps)
}

/// The kind whose kept values a key's group names.
pub fn value_kind(g: &AffineData) -> (r: Option<u64>)
    ensures
        r matches Some(kind) ==> is_const(g.den(), value_group(kind)),
        r is None ==> forall|kind: u64| !is_const(g.den(), #[trigger] value_group(kind)),
{
    let c = g.linear.constant;
    if c > VALUE_GROUP || !check_is_constant(g, c) {
        return None;
    }
    Some((VALUE_GROUP as i128 - c as i128) as u64)
}

/// How a port's members are told that a token reads a value through, or that none does: the unit's
/// number and a flag, each a word a token; or no word and no member.
// verus-lint: allow(no-new-open-spec): two of the forms of `port_key_ok`, named
pub open spec fn keyed_by_token_words(index: Affine, members: Affine) -> bool {
    token_word(index) && token_flag(members) || is_const(index, 0) && is_const(members, 0)
}

/// `keyed_by_token_words`, decided.
fn keyed_by_token_words_x(index: &AffineData, members: &AffineData) -> (r: bool)
    ensures
        r == keyed_by_token_words(index.den(), members.den()),
{
    (token_word_x(index) && token_flag_x(members)) || (check_is_constant(index, 0)
        && check_is_constant(members, 0))
}

/// The kind of a port through which a token reads the auxiliary input of its request, or that has
/// none in any token.
#[allow(clippy::question_mark, reason = "Verus reads the explicit exit")]
fn find_aux_input_kind(
    ns: &NodesData,
    n: &KeyParts,
    u: (&ContractData, &BindingData),
    p: usize,
    steps: &mut u64,
) -> (r: Option<u64>)
    requires
        p < u.0.inputs@.len() == u.1.inputs@.len(),
    ensures
        r matches Some(kind) ==> {
            let (k, b) = (u.0.den(), u.1.den());
            &&& batch_token_key(b.item_group, b.item_index) && keyed_by_token_words(
                b.inputs[p as int].index,
                k.inputs[p as int].members,
            )
            &&& read_value(ns.den(), *n, k, b, p as int, kind)
        },
{
    let (k, b) = u;
    let (t, port) = (&b.inputs[p], &k.inputs[p]);
    proof {
        reveal(ContractData::den);
        assert(b.den().inputs[p as int] == t.den());
        assert(k.den().inputs[p as int] == port.den());
    }
    let Some(kind) = value_kind(&t.group) else { return None };
    if !batch_token_key_x(&b.item_group, &b.item_index) || !keyed_by_token_words_x(
        &t.index,
        &port.members,
    ) || !check_read_with(ns, n, u, p, PortReach::Value { kind }, steps) {
        return None;
    }
    Some(kind)
}

/// The form of a pinned port that has the step before the first token of its request's piece.
fn check_piece_key(
    ns: &NodesData,
    n: &KeyParts,
    u: (&ContractData, &BindingData),
    p: usize,
    steps: &mut u64,
) -> (ok: bool)
    requires
        p < u.0.inputs@.len() == u.1.inputs@.len(),
    ensures
        ok ==> {
            let (t, port) = (u.1.inputs@[p as int].den(), u.0.inputs@[p as int].den());
            &&& is_const(t.group, -3) && pinned_word(t.index) && pinned_flag(port.members)
            &&& read_with(ns.den(), *n, u.0.den(), u.1.den(), p as int, PortReach::Piece)
        },
{
    let (k, b) = u;
    let (t, port) = (&b.inputs[p], &k.inputs[p]);
    let flagged = check_pinned_flag(&port.members);
    check_is_constant(&t.group, -3) && check_pinned_word(&t.index) && flagged && check_read_with(
        ns,
        n,
        u,
        p,
        PortReach::Piece,
        steps,
    )
}

/// `port_key_ok` of a pinned port: a step of its token's own chain, by its number or by its place
/// in a window, or the one before the token's whole piece.
fn check_pinned_key(
    ns: &NodesData,
    n: &KeyParts,
    u: (&ContractData, &BindingData),
    p: usize,
    steps: &mut u64,
) -> (ok: bool)
    requires
        p < u.0.inputs@.len() == u.1.inputs@.len(),
        u.0.inputs@[p as int].zero@.len() == 0,
    ensures
        ok ==> port_key_ok(ns.den(), *n, u.0.den(), u.1.den(), p as int),
{
    let (k, b) = u;
    let (t, port) = (&b.inputs[p], &k.inputs[p]);
    let Some(pin) = &t.pin else { return false };
    proof {
        reveal(port_key_ok);
        reveal(ContractData::den);
        assert(b.den().inputs[p as int] == t.den());
        assert(k.den().inputs[p as int] == port.den());
        lemma_pinned(pin.den());
    }
    if !check_range_key(&b.item_group, &b.item_index, 0) {
        return false;
    }
    let of_request = check_is_variable(&t.group, &VarData::Dim(3));
    if of_request && (check_ends_key(ns, n, u, p, steps) || check_window_key(ns, n, u, p, steps)) {
        return true;
    }
    batch_token_key_x(&b.item_group, &b.item_index) && (of_request && (check_group_key(
        ns,
        n,
        u,
        p,
        steps,
    ) || check_alone_key(ns, n, u, p, steps) || check_earlier_key(ns, n, u, p, steps))
        || check_piece_key(ns, n, u, p, steps))
}

/// The form of a copy's port whose members are the rows from a number on.
fn check_rows_port(
    ns: &NodesData,
    n: &KeyParts,
    u: (&ContractData, &BindingData),
    p: usize,
    steps: &mut u64,
) -> (ok: bool)
    requires
        p < u.0.inputs@.len() == u.1.inputs@.len(),
    ensures
        ok ==> u.0.den().body.len() == 0 && is_range_count(*n, u.0.inputs@[p as int].den().members)
            && read_with(ns.den(), *n, u.0.den(), u.1.den(), p as int, PortReach::Same),
{
    proof {
        reveal(ContractData::den);
    }
    u.0.body.is_empty() && check_range_count(n, &u.0.inputs[p].members) && check_read_with(
        ns,
        n,
        u,
        p,
        PortReach::Same,
        steps,
    )
}

fn check_port_key(
    ns: &NodesData,
    n: &KeyParts,
    u: (&ContractData, &BindingData),
    p: usize,
    steps: &mut u64,
) -> (ok: bool)
    requires
        p < u.0.inputs@.len() == u.1.inputs@.len(),
    ensures
        ok ==> port_key_ok(ns.den(), *n, u.0.den(), u.1.den(), p as int),
{
    let (k, b) = u;
    proof {
        reveal(port_key_ok);
        reveal(ContractData::den);
        lemma_no_pin();
    }
    let (t, port) = (&b.inputs[p], &k.inputs[p]);
    assert(b.den().inputs[p as int] == t.den());
    assert(k.den().inputs[p as int] == port.den());
    if !port.zero.is_empty() {
        return false;
    }
    match &t.pin {
        Some(_) => check_pinned_key(ns, n, u, p, steps),
        None => {
            if check_range_key(&t.group, &t.index, 1) {
                check_rows_port(ns, n, u, p, steps)
            } else if check_is_constant(&port.members, 1) {
                check_same_step_or_load_key(ns, n, u, p, steps) || check_position_port_key(
                    ns,
                    n,
                    u,
                    p,
                    steps,
                )
            } else if check_is_constant(&t.group, -4) {
                check_feed_key(ns, n, u, p, steps)
            } else if check_is_constant(&t.group, -3) {
                check_previous_step_key(ns, n, u, p, steps)
            } else if value_kind(&t.group).is_some() {
                match find_aux_input_kind(ns, n, u, p, steps) {
                    Some(kind) => {
                        assert(read_value(ns.den(), *n, k.den(), b.den(), p as int, kind));
                        true
                    },
                    None => false,
                }
            } else {
                check_past_key(ns, n, u, p, steps)
            }
        },
    }
}

/// `unit_keys_ok` of one unit. Refused: the phrase, and the port if one is at fault.
pub fn check_unit_keys(
    ns: &NodesData,
    n: &KeyParts,
    k: &ContractData,
    b: &BindingData,
    steps: &mut u64,
) -> (r: Result<(), (&'static str, Option<usize>)>)
    ensures
        r is Ok ==> unit_keys_ok(ns.den(), *n, k.den(), b.den()),
{
    count(steps, 1);
    if b.inputs.len() != k.inputs.len() {
        return Err((PORTS_LISTED, None));
    }
    if !check_item_key(n, k, b) {
        return Err((ITEM_KEY, None));
    }
    let mut p: usize = 0;
    while p < k.inputs.len()
        invariant
            p <= k.inputs@.len() == b.inputs@.len(),
            forall|x: int| 0 <= x < p ==> #[trigger] port_key_ok(ns.den(), *n, k.den(), b.den(), x),
        decreases k.inputs@.len() - p,
    {
        count(steps, 1);
        if !check_port_key(ns, n, (k, b), p, steps) {
            return Err((PORT_KEY, Some(p)));
        }
        p += 1;
    }
    proof {
        reveal(unit_keys_ok);
        reveal(ContractData::den);
    }
    Ok(())
}

// ---------------------------------------------------------------- The stages a key can stand for
/// How a key names a step.
pub enum Use {
    /// A batch token, by its number, by a member's number, or by its request and position.
    BatchToken,
    /// A batch token that a loaded word names.
    Pick,
    /// The load step.
    Load,
    /// A position of the pinned request, by a port that takes the token's own one in, or one of the
    /// input.
    Kept,
    /// A position of the pinned request before the token's own, by a port that leaves that one out
    /// (`leaves_own_out`). So the reader's own step need not hold what is read.
    Older,
    /// The step one back from a token.
    Back,
    /// A position of batched request 0.
    Past,
    /// The step whose output a token reads on the GPU.
    Feed,
    /// The step that holds the auxiliary input of its request that a token reads: of any kind.
    Value,
}

/// The number of the group of the keys of that use. A batch token's and a picked token's keys share
/// group -2. For `Use::Kept`, `Use::Older` and `Use::Value` the number means nothing: a position's
/// group is its batched request, and a value's group is that of its kind (`value_group`).
/// `names_step_as` tests those uses by themselves.
// verus-lint: allow(no-new-open-spec): the numbers of the groups, which the names proof reads
pub open spec fn group_of(w: Use) -> int {
    match w {
        Use::Load => -1,
        Use::Back => -3,
        Use::Past => 0,
        Use::Feed => -4,
        _ => -2,
    }
}

/// The port `t`, with as many members as `members` says, reads the positions of the token's request
/// before the token's own (`PortReach::Earlier`).
// verus-lint: allow(no-new-open-spec): the names proof tells the two reads of a position apart by it
pub open spec fn leaves_own_out(t: TargetName, members: Affine) -> bool {
    is_var(t.group, Var::Dim(DimId(3))) && block_end(t.index, 1) && before_own(members)
}

/// The key `(g, x)` is of that use. No key is of `Use::Older`: which positions a port reads is said
/// by its count (`port_step_as`).
// verus-lint: allow(no-new-open-spec): the names proof finds the stage a key's step must have with it
// verus-lint: allow(closed-by-default-owed): heavy, and each proof that uses it reads its body
pub open spec fn names_step_as(b: Binding, g: Affine, x: Affine, w: Use) -> bool {
    match w {
        Use::BatchToken => by_number(g, x) || place_key(g, x),
        Use::Pick => is_const(g, -2) && !by_number(g, x),
        Use::Kept => is_var(g, Var::Dim(DimId(3))) || is_param(g),
        Use::Older => false,
        Use::Value => exists|kind: u64| is_const(g, #[trigger] value_group(kind)),
        _ => is_const(g, group_of(w)),
    }
}

/// Port `p` reads its node at steps that it names by that use: its key's, but a position before the
/// token's own is of a use of its own.
// verus-lint: allow(no-new-open-spec): the names proof finds the stage that a member's step must have with it
pub open spec fn port_step_as(k: KernelContract, b: Binding, p: int, w: Use) -> bool {
    let t = b.inputs[p];
    let older = leaves_own_out(t, k.inputs[p].members);
    match w {
        Use::Kept => names_step_as(b, t.group, t.index, w) && !older,
        Use::Older => older,
        _ => names_step_as(b, t.group, t.index, w),
    }
}

/// Every node that the unit computes or reads under a key of that use is of the stage with nodes
/// `st`.
#[verifier::opaque]
pub open spec fn unit_in_stage(
    st: ISet<GraphNodeId>,
    k: KernelContract,
    b: Binding,
    w: Use,
) -> bool {
    &&& names_step_as(b, b.item_group, b.item_index, w) ==> forall|i: int|
        0 <= i < b.body_nodes.len() ==> st.contains(#[trigger] b.body_nodes[i])
    &&& forall|p: int|
        0 <= p < b.inputs.len() && port_step_as(k, b, p, w) ==> st.contains(
            (#[trigger] b.inputs[p]).node,
        )
}

/// For one stage and one plan: for each use, whether the stage has every node that the plan
/// computes or reads so. The record's part is then that each step it names so is of such a stage.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct StageUses {
    /// `Use::BatchToken`.
    pub batch_token: bool,
    /// `Use::Pick`.
    pub pick: bool,
    /// `Use::Load`.
    pub load: bool,
    /// `Use::Kept`.
    pub kept: bool,
    /// `Use::Older`.
    pub older: bool,
    /// `Use::Back`.
    pub back: bool,
    /// `Use::Past`.
    pub past: bool,
    /// `Use::Feed`.
    pub feed: bool,
    /// `Use::Value`: of every kind at once. So a plan that reads values of two kinds, whose steps
    /// are of two stages, is served by neither and refused.
    pub value: bool,
}

impl StageUses {
    /// The entry of a use.
    // verus-lint: allow(no-new-open-spec): the names proof reads the entry of the use at hand
    pub open spec fn at(self, w: Use) -> bool {
        ||| w is BatchToken && self.batch_token
        ||| w is Pick && self.pick
        ||| w is Load && self.load
        ||| w is Kept && self.kept
        ||| w is Older && self.older
        ||| w is Back && self.back
        ||| w is Past && self.past
        ||| w is Feed && self.feed
        ||| w is Value && self.value
    }
}

/// The entries of `r` are the uses that the key `(g, x)` is of.
#[verifier::opaque]
spec fn key_uses(b: Binding, g: Affine, x: Affine, r: StageUses) -> bool {
    forall|w: Use| #[trigger] r.at(w) == names_step_as(b, g, x, w)
}

/// Each use at which port `p` may read its node (`port_step_as`) is an entry of `r`.
#[verifier::opaque]
spec fn port_uses(k: KernelContract, b: Binding, p: int, r: StageUses) -> bool {
    forall|w: Use| #[trigger] port_step_as(k, b, p, w) ==> r.at(w)
}

/// Which uses the key `(g, x)` is of.
fn find_key_uses(g: &AffineData, x: &AffineData, b: Ghost<Binding>) -> (r: StageUses)
    ensures
        key_uses(b@, g.den(), x.den(), r),
{
    proof {
        reveal(key_uses);
    }
    let token = check_by_number(g, x);
    let place = token_word_x(g) && token_word_x(x);
    StageUses {
        batch_token: token || place,
        pick: check_is_constant(g, -2) && !token,
        load: check_is_constant(g, -1),
        kept: check_is_variable(g, &VarData::Dim(3)) || check_is_param(g),
        older: false,
        back: check_is_constant(g, -3),
        past: check_is_constant(g, 0),
        feed: check_is_constant(g, -4),
        value: value_kind(g).is_some(),
    }
}

/// `leaves_own_out`, soundly.
fn check_leaves_own_out(t: &TargetData, members: &AffineData) -> (r: bool)
    ensures
        r ==> leaves_own_out(t.den(), members.den()),
{
    check_is_variable(&t.group, &VarData::Dim(3)) && matches!(find_block_size(&t.index), Some(1))
        && check_before_own(members)
}

/// A port that leaves the token's own position out has the key of a position.
proof fn lemma_leaves_own_out(b: Binding, t: TargetName, members: Affine)
    ensures
        leaves_own_out(t, members) ==> names_step_as(b, t.group, t.index, Use::Kept),
{
}

/// The uses `r` have each that `port_step_as` says of port `p`, where `base` are its key's and
/// `older` says that it was seen to leave the token's own position out.
proof fn lemma_port_uses(
    k: KernelContract,
    b: Binding,
    p: int,
    base: StageUses,
    older: bool,
    r: StageUses,
)
    requires
        key_uses(b, b.inputs[p].group, b.inputs[p].index, base),
        own_seen(k, b, p, older),
        r == (StageUses { older: older || base.kept, kept: base.kept && !older, ..base }),
    ensures
        port_uses(k, b, p, r),
{
    reveal(key_uses);
    reveal(own_seen);
    reveal(port_uses);
    let t = b.inputs[p];
    lemma_leaves_own_out(b, t, k.inputs[p].members);
    assert(base.at(Use::Kept) == names_step_as(b, t.group, t.index, Use::Kept));
    assert forall|w: Use| #[trigger] port_step_as(k, b, p, w) implies r.at(w) by {
        assert(base.at(w) == names_step_as(b, t.group, t.index, w));
    }
}

/// `older` is seen of port `p` only where it leaves the token's own position out.
#[verifier::opaque]
spec fn own_seen(k: KernelContract, b: Binding, p: int, older: bool) -> bool {
    older ==> leaves_own_out(b.inputs[p], k.inputs[p].members)
}

/// Whether port `p` is seen to leave the token's own position out.
fn check_own_left_out(k: &ContractData, b: &BindingData, p: usize) -> (r: bool)
    requires
        p < b.inputs@.len(),
    ensures
        own_seen(k.den(), b.den(), p as int, r),
{
    proof {
        reveal(own_seen);
        reveal(ContractData::den);
    }
    p < k.inputs.len() && check_leaves_own_out(&b.inputs[p], &k.inputs[p].members)
}

/// The uses by which port `p` may read its node: all that `port_step_as` says, and where the port
/// is not seen to leave the token's own position out, both uses of a position.
fn find_port_uses(k: &ContractData, b: &BindingData, p: usize) -> (r: StageUses)
    requires
        p < b.inputs@.len(),
    ensures
        port_uses(k.den(), b.den(), p as int, r),
{
    let t = &b.inputs[p];
    let ghost db = b.den();
    assert(db.inputs[p as int] == t.den());
    let base = find_key_uses(&t.group, &t.index, Ghost(db));
    let older = check_own_left_out(k, b, p);
    let mut r = base;
    r.older = older || base.kept;
    r.kept = base.kept && !older;
    proof {
        lemma_port_uses(k.den(), db, p as int, base, older, r);
    }
    r
}

/// `a` without the uses of `b`.
fn without(a: StageUses, b: StageUses) -> (r: StageUses)
    ensures
        forall|w: Use| #[trigger] r.at(w) == (a.at(w) && !b.at(w)),
{
    StageUses {
        batch_token: a.batch_token && !b.batch_token,
        pick: a.pick && !b.pick,
        load: a.load && !b.load,
        kept: a.kept && !b.kept,
        older: a.older && !b.older,
        back: a.back && !b.back,
        past: a.past && !b.past,
        feed: a.feed && !b.feed,
        value: a.value && !b.value,
    }
}

/// The marked bases are in the graph's stage `s`, so a node of the derived graph over a marked base
/// is in its stage `s` too.
pub closed spec fn marked(g1: GraphData, s: int, mark: Seq<bool>) -> bool {
    forall|x: int|
        0 <= x < mark.len() && #[trigger] mark[x] ==> exists|j: int|
            0 <= j < g1.stages@[s].nodes@.len() && #[trigger] g1.stages@[s].nodes@[j] == x
}

/// A marked base is in the graph's stage.
pub(crate) proof fn lemma_marked(g1: GraphData, s: int, mark: Seq<bool>, b: int)
    requires
        0 <= s < g1.stages@.len(),
        marked(g1, s, mark),
        0 <= b < mark.len() && b <= u64::MAX,
        mark[b],
    ensures
        g1.den().stages[StageId(s as nat)].contains(reference_node_id(b as u64)),
{
    reveal(GraphData::den);
    let j = choose|j: int|
        0 <= j < g1.stages@[s].nodes@.len() && #[trigger] g1.stages@[s].nodes@[j] == b;
    assert(reference_node_id(g1.stages@[s].nodes@[j]) == reference_node_id(b as u64));
}

/// The members of stage `s`, one mark a base.
pub(crate) fn mark_stage_members(g1: &GraphData, s: usize, steps: &mut u64) -> (mark: Vec<bool>)
    requires
        s < g1.stages@.len(),
    ensures
        marked(*g1, s as int, mark@),
{
    let n = g1.nodes.len();
    let mut mark: Vec<bool> = Vec::new();
    while mark.len() < n
        invariant
            mark@.len() <= n,
            forall|x: int| 0 <= x < mark@.len() ==> !#[trigger] mark@[x],
        decreases n - mark@.len(),
    {
        mark.push(false);
    }
    let st = &g1.stages[s];
    let mut j: usize = 0;
    while j < st.nodes.len()
        invariant
            j <= st.nodes@.len(),
            s < g1.stages@.len(),
            *st == g1.stages@[s as int],
            mark@.len() == n,
            marked(*g1, s as int, mark@),
        decreases st.nodes@.len() - j,
    {
        count(steps, 1);
        let b = st.nodes[j];
        if b < n as u64 {
            let ghost was = mark@;
            mark.set(b as usize, true);
            assert forall|x: int| 0 <= x < mark@.len() && #[trigger] mark@[x] implies exists|j: int|

                0 <= j < g1.stages@[s as int].nodes@.len()
                    && #[trigger] g1.stages@[s as int].nodes@[j] == x by {
                if x == b {
                    assert(g1.stages@[s as int].nodes@[j as int] == x);
                } else {
                    assert(was[x]);
                }
            }
        }
        j += 1;
    }
    mark
}

/// Node `n` of the derived graph is of the marked stage.
fn check_node_in_stage(
    ns: &NodesData,
    mark: &[bool],
    n: &NodeIdData,
    d: Ghost<(DeploymentData, LensData, int)>,
) -> (r: bool)
    requires
        derive_ok(d@.0.reference_graph.den(), cert_den(d@.0.cert@), *ns, d@.1),
        0 <= d@.2 < d@.0.reference_graph.stages@.len(),
        marked(d@.0.reference_graph, d@.2, mark@),
    ensures
        r ==> optimized_graph(d@.0.den()).stages[StageId(d@.2 as nat)].contains(n.den()),
{
    if n.base.0 >= mark.len() as u64 || !mark[n.base.0 as usize] || node_at(ns, n).is_none() {
        return false;
    }
    proof {
        let (dd, s) = (d@.0, d@.2);
        reveal(derive_ok);
        reveal(GraphData::den);
        let g1 = dd.reference_graph.den();
        assert(optimized_graph(dd.den()) == derive(g1, cert_den(dd.cert@)));
        lemma_marked(dd.reference_graph, s, mark@, n.base.0 as int);
        assert(base_id(n.den()) == reference_node_id(n.base.0));
        assert(derive(g1, cert_den(dd.cert@)).nodes.contains_key(n.den()));
    }
    true
}

/// The body's half of `unit_in_stage`, for every use at once: the uses that are not the item key's,
/// and that one if the stage has every node the unit computes.
fn find_body_uses_in_stage(
    ns: &NodesData,
    mark: &[bool],
    b: &BindingData,
    d: Ghost<(DeploymentData, LensData, int)>,
    steps: &mut u64,
) -> (r: StageUses)
    requires
        derive_ok(d@.0.reference_graph.den(), cert_den(d@.0.cert@), *ns, d@.1),
        0 <= d@.2 < d@.0.reference_graph.stages@.len(),
        marked(d@.0.reference_graph, d@.2, mark@),
    ensures
        forall|w: Use, x: int| #[trigger]
            r.at(w) && names_step_as(b.den(), b.den().item_group, b.den().item_index, w) && 0 <= x
                < b.den().body_nodes.len() ==> optimized_graph(d@.0.den()).stages[StageId(
                d@.2 as nat,
            )].contains(#[trigger] b.den().body_nodes[x]),
{
    let ghost (db, st) = (b.den(), optimized_graph(d@.0.den()).stages[StageId(d@.2 as nat)]);
    let all = StageUses {
        batch_token: true,
        pick: true,
        load: true,
        kept: true,
        older: true,
        back: true,
        past: true,
        feed: true,
        value: true,
    };
    let mut i: usize = 0;
    while i < b.body_nodes.len()
        invariant
            i <= b.body_nodes@.len(),
            db == b.den(),
            st == optimized_graph(d@.0.den()).stages[StageId(d@.2 as nat)],
            derive_ok(d@.0.reference_graph.den(), cert_den(d@.0.cert@), *ns, d@.1),
            0 <= d@.2 < d@.0.reference_graph.stages@.len(),
            marked(d@.0.reference_graph, d@.2, mark@),
            forall|x: int| 0 <= x < i ==> st.contains(#[trigger] db.body_nodes[x]),
        decreases b.body_nodes@.len() - i,
    {
        count(steps, 1);
        assert(db.body_nodes[i as int] == b.body_nodes@[i as int].den());
        if !check_node_in_stage(ns, mark, &b.body_nodes[i], d) {
            let of_items = find_key_uses(&b.item_group, &b.item_index, Ghost(db));
            proof {
                reveal(key_uses);
            }
            return without(all, of_items);
        }
        i += 1;
    }
    all
}

/// `unit_in_stage` of one unit, for every use at once: the uses for which it holds.
pub(crate) fn find_unit_uses_in_stage(
    ns: &NodesData,
    mark: &[bool],
    (k, b): (&ContractData, &BindingData),
    d: Ghost<(DeploymentData, LensData, int)>,
    steps: &mut u64,
) -> (r: StageUses)
    requires
        derive_ok(d@.0.reference_graph.den(), cert_den(d@.0.cert@), *ns, d@.1),
        0 <= d@.2 < d@.0.reference_graph.stages@.len(),
        marked(d@.0.reference_graph, d@.2, mark@),
    ensures
        forall|w: Use| #[trigger]
            r.at(w) ==> unit_in_stage(
                optimized_graph(d@.0.den()).stages[StageId(d@.2 as nat)],
                k.den(),
                b.den(),
                w,
            ),
{
    let ghost (dk, db, st) = (
        k.den(),
        b.den(),
        optimized_graph(d@.0.den()).stages[StageId(d@.2 as nat)],
    );
    let mut r = find_body_uses_in_stage(ns, mark, b, d, steps);
    let ghost bodies = r;
    let mut p: usize = 0;
    while p < b.inputs.len()
        invariant
            p <= b.inputs@.len(),
            dk == k.den(),
            db == b.den(),
            st == optimized_graph(d@.0.den()).stages[StageId(d@.2 as nat)],
            derive_ok(d@.0.reference_graph.den(), cert_den(d@.0.cert@), *ns, d@.1),
            0 <= d@.2 < d@.0.reference_graph.stages@.len(),
            marked(d@.0.reference_graph, d@.2, mark@),
            forall|w: Use| #[trigger] r.at(w) ==> bodies.at(w),
            forall|w: Use, x: int| #[trigger]
                r.at(w) && 0 <= x < p && port_step_as(dk, db, x, w) ==> st.contains(
                    (#[trigger] db.inputs[x]).node,
                ),
        decreases b.inputs@.len() - p,
    {
        count(steps, 1);
        let t = &b.inputs[p];
        assert(db.inputs[p as int] == t.den());
        if !check_node_in_stage(ns, mark, &t.node, d) {
            let of_port = find_port_uses(k, b, p);
            proof {
                reveal(port_uses);
            }
            r = without(r, of_port);
        }
        p += 1;
    }
    proof {
        reveal(unit_in_stage);
        assert forall|w: Use| #[trigger] r.at(w) implies unit_in_stage(st, dk, db, w) by {
            assert(bodies.at(w));
        }
    }
    r
}

} // verus!
