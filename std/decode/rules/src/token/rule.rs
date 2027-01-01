//! **What a token rule reads from the deployment**: its place in the graph (the link words), the
//! vocabulary, and the two leaves it gives values to (a step's position and the request's sampling
//! settings). This module also has the checks of the nodes that the words name: the output node is
//! a `coral/sample` op over that vocabulary that reads those two leaves, and the joining node,
//! which takes a step's input token from the leaf or from the step before, is a `coral/feed-word`
//! op over it.
//!
//! The sixteen link words, in order:
//! - `across`, `within`: the chain edges
//! - `input_edge`, `input_node`: where a step takes its token in
//! - `input_stage`, `first_stage`, `stage`: the stage of a prompt step before the first output, of
//!   the first output step, and of a step that goes on from an output
//! - `fed`: 1 if the engine puts the token into the input leaf, 0 if the step reads its parent's
//!   output through a window
//! - `output`: the `coral/sample` node
//! - `position`, `settings`: a leaf by place and a leaf by request
//! - `load_edge`, `load_stage`: the load step's edge and stage
//! - `feeds`: 1 if a step may read the output of the step before on the device, in place of the
//!   token in the input leaf; 0 if the graph has no such edge
//! - `feed_edge`, `join`: the edge over which it reads that output, and the `coral/feed-word` node
//!   that reads it; ignored when `feeds` is 0
//!
//! The first output step of a token rule takes in the last prompt row itself.
//!
//! The seventeenth word is the vocabulary. After it come the kinds of auxiliary input that a
//! request may have, at most four, with fourteen words each ([`KIND_WORDS`]):
//! - `edge`, `stage`, `leaf`: the edge over which a row reads such an input, and the stage and leaf
//!   of the step that holds it
//! - `format`: 0 for a row of the codec table, 1 for bytes, 2 for 32-bit words
//! - `codec`: which row of the codec table
//! - `rank` and four dimensions
//! - `places`: 1 if placeholder tokens of the prompt stand for its rows, 0 if it is for the whole
//!   request
//! - `first`, `rows`, `together`: the placeholder token of row 0, how many rows it has, and 1 if
//!   they are computed together
//!
//! Kind `k` has the name `value-k`. One more word may follow the kinds: the most steps of a record
//! (`steps_in`). A step of a token rule keeps the parents of the step before it on the edges of
//! these kinds and on no others.
use coral_op_dense::feed_token::FeedToken;
use coral_op_dense::sample::Sample;
use coral_graph_ir::data::{InputData, OpKindData};
use coral_plan_ir::data::DeploymentData;
use coral_graph_ir::ids::NodeIx;
use coral_plan_ir::plugin::links::{
    AuxInputKindData, FeedLink, LinkedLeaf, Links, PlaceholderTokensData,
};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::aux_inputs::{aux_input_edge, GhostAuxiliaryInputKind, PlaceholderTokens};
#[cfg(verus_keep_ghost)]
use coral_plan_ir::plugin::links::keeps_values;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::plugin::links::is_client_leaf;
use coral_spec::serving::links::LeafDependence;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::links::{DeviceFeedLink, LinksV};
use coral_graph_ir::plugin::list::Named;
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::attr_words;
use coral_graph_ir::plugin::op::OpSpec;
use coral_graph_ir::plugin::text::same_text;
use coral_runtime_plugin::plugin::{Request, TensorData, TensorRef};
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::{ints, lemma_u32s_words, u32s_bytes};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::request::{Depth, ReqInput};
use coral_spec::model::value::{CodecIx, TensorCodec, WordKindData};
#[cfg(verus_keep_ghost)]
use coral_spec::model::value::TensorDataV;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::{EdgeId, OperatorGraph, GraphNodeId, StageId};
#[cfg(verus_keep_ghost)]
use coral_spec::optimization::preservation::is_cur;
#[cfg(verus_keep_ghost)]
use crate::token::shared::*;
use vstd::prelude::*;
use vstd::slice::slice_subrange;

verus! {

/// How many link words a token rule has.
pub const LINK_WORDS: usize = 16;

/// The index of the first kind's words: after the link words and the vocabulary.
pub const KINDS_FROM: usize = 17;

/// How many words describe one kind of auxiliary input.
pub const KIND_WORDS: usize = 14;

/// The most kinds of auxiliary input that a rule may have.
pub const MAX_KINDS: usize = 4;

/// How many kinds of auxiliary input the words describe.
// verus-lint: allow(no-new-open-spec): one quotient, which a rule's reader computes from the words
pub open spec fn kind_count(w: Seq<nat>) -> nat {
    if w.len() <= KINDS_FROM {
        0
    } else {
        ((w.len() - KINDS_FROM) / KIND_WORDS as int) as nat
    }
}

/// A list of `n` words has the right length: the link words, the vocabulary, at most four whole
/// kinds, and perhaps one more word after them, the most steps of a record (`steps_in`).
// verus-lint: allow(no-new-open-spec): the length of a rule's words
pub open spec fn whole_kinds(n: nat) -> bool {
    n >= KINDS_FROM && (n - KINDS_FROM) % KIND_WORDS as int <= 1 && n <= KINDS_FROM + MAX_KINDS
        * KIND_WORDS + 1
}

/// The largest number of steps a record that a rule's words may name.
pub const MAX_STEPS: u64 = 65_535;

/// **The most steps that a record adds to a request**: the last word if there is one after the
/// kinds, else 1.
// verus-lint: allow(no-new-open-spec): one word, which a rule's reader takes from the words
pub open spec fn steps_in(w: Seq<nat>) -> nat {
    if w.len() > KINDS_FROM && (w.len() - KINDS_FROM) % KIND_WORDS as int == 1 {
        w.last()
    } else {
        1
    }
}

/// The word for the steps is there only for two steps or more, so that two rows of a deployment
/// that mean the same have the same words.
pub closed spec fn steps_written(w: Seq<nat>) -> bool {
    w.len() > KINDS_FROM && (w.len() - KINDS_FROM) % KIND_WORDS as int == 1 ==> 2 <= w.last()
        <= MAX_STEPS
}

/// With well-formed words a record adds at least one step and at most `MAX_STEPS`.
pub proof fn lemma_steps_written(w: Seq<nat>)
    requires
        steps_written(w),
    ensures
        1 <= steps_in(w) <= MAX_STEPS,
{
}

/// Without that word a record adds one step, and the words are well formed in this respect.
pub proof fn lemma_one_step(w: Seq<nat>)
    requires
        w.len() <= KINDS_FROM || (w.len() - KINDS_FROM) % KIND_WORDS as int != 1,
    ensures
        steps_written(w) && steps_in(w) == 1,
{
}

/// `steps_in`, computed; `None` if the word is not well formed (`steps_written`).
#[allow(clippy::manual_range_contains, reason = "Verus has no specification for RangeInclusive::contains")]
pub fn parse_max_steps(w: &[u64]) -> (n: Option<u32>)
    ensures
        n is Some == steps_written(attr_words(w@)),
        n matches Some(n) ==> n == steps_in(attr_words(w@)) && 1 <= n <= MAX_STEPS,
{
    if w.len() <= KINDS_FROM || (w.len() - KINDS_FROM) % KIND_WORDS != 1 {
        return Some(1);
    }
    let n = w[w.len() - 1];
    assert(attr_words(w@).last() == n as nat);
    if n < 2 || n > MAX_STEPS {
        return None;
    }
    Some(n as u32)
}

/// `whole_kinds`, decided.
#[allow(clippy::manual_is_multiple_of, reason = "Verus has no specification for is_multiple_of")]
pub fn check_whole_kinds(n: usize) -> (r: bool)
    ensures
        r == whole_kinds(n as nat),
{
    n >= KINDS_FROM && (n - KINDS_FROM) % KIND_WORDS <= 1 && n <= KINDS_FROM + MAX_KINDS
        * KIND_WORDS + 1
}

/// No placeholder token is a token of the vocabulary, so no output of the model is one.
pub closed spec fn places_apart(w: Seq<nat>, vocab: nat) -> bool {
    forall|k: int|
        0 <= k < kind_count(w) ==> ((#[trigger] kind_at(w, k)).places matches Some(p) ==> vocab
            <= p.first)
}

/// **The words of each kind are well formed** (`kind_written`): so two rows of a deployment that
/// mean the same have the same words, and no word is ignored.
pub closed spec fn kinds_written(w: Seq<nat>) -> bool {
    forall|k: int| 0 <= k < kind_count(w) ==> #[trigger] kind_written(kind_words(w, k))
}

/// No kind has placeholder tokens in the prompt for its rows.
pub closed spec fn no_placeholder_tokens(w: Seq<nat>) -> bool {
    forall|k: int| 0 <= k < kind_count(w) ==> (#[trigger] kind_at(w, k)).places is None
}

/// Without kinds there are no placeholder tokens, and no kind has malformed words.
pub proof fn lemma_no_places(w: Seq<nat>, vocab: nat)
    requires
        kind_count(w) == 0,
    ensures
        places_apart(w, vocab) && kinds_written(w),
{
}

/// `kinds_written`, decided.
pub fn check_kinds_well_formed(w: &[u64]) -> (r: bool)
    ensures
        r == kinds_written(attr_words(w@)),
{
    let n = count_kinds(w);
    let mut k: usize = 0;
    while k < n
        invariant
            k <= n == kind_count(attr_words(w@)),
            forall|x: int| 0 <= x < k ==> #[trigger] kind_written(kind_words(attr_words(w@), x)),
        decreases n - k,
    {
        let ok = check_kind_well_formed(words_of_kind(w, k));
        assert(ok == kind_written(kind_words(attr_words(w@), k as int)));
        if !ok {
            return false;
        }
        k += 1;
    }
    true
}

/// A check that implies `no_placeholder_tokens`.
pub fn check_no_placeholder_tokens(w: &[u64]) -> (r: bool)
    ensures
        r ==> no_placeholder_tokens(attr_words(w@)),
{
    let kinds = kinds_exec(w).0;
    let mut k: usize = 0;
    while k < kinds.len()
        invariant
            k <= kinds@.len() == kind_count(attr_words(w@)),
            forall|x: int|
                0 <= x < kinds@.len() ==> (#[trigger] kinds@[x])@ == kind_at(attr_words(w@), x),
            forall|x: int| 0 <= x < k ==> (#[trigger] kind_at(attr_words(w@), x)).places is None,
        decreases kinds.len() - k,
    {
        if kinds[k].places.is_some() {
            return false;
        }
        assert(kinds@[k as int]@ == kind_at(attr_words(w@), k as int));
        k += 1;
    }
    true
}

/// A check that implies `places_apart`.
pub fn check_placeholders_outside_vocab(w: &[u64], vocab: u64) -> (r: bool)
    ensures
        r ==> places_apart(attr_words(w@), vocab as nat),
{
    let kinds = kinds_exec(w).0;
    let mut k: usize = 0;
    while k < kinds.len()
        invariant
            k <= kinds@.len() == kind_count(attr_words(w@)),
            forall|x: int|
                0 <= x < kinds@.len() ==> (#[trigger] kinds@[x])@ == kind_at(attr_words(w@), x),
            forall|x: int|
                0 <= x < k ==> ((#[trigger] kind_at(attr_words(w@), x)).places matches Some(p)
                    ==> vocab <= p.first),
        decreases kinds.len() - k,
    {
        if let Some(p) = &kinds[k].places {
            if p.first < vocab {
                return false;
            }
        }
        assert(kinds@[k as int]@ == kind_at(attr_words(w@), k as int));
        k += 1;
    }
    true
}

/// The name that a request's tensors of kind `k` have.
pub closed spec fn kind_name(k: int) -> Seq<char> {
    if k == 0 {
        "value-0"@
    } else if k == 1 {
        "value-1"@
    } else if k == 2 {
        "value-2"@
    } else {
        "value-3"@
    }
}

/// The number format of a kind's tensors, from its words `format` and `codec`.
pub closed spec fn kind_codec(format: nat, codec: nat) -> TensorCodec {
    if format == 1 {
        TensorCodec::Int(WordKindData::U8)
    } else if format == 2 {
        TensorCodec::Int(WordKindData::U32)
    } else {
        TensorCodec::Table(CodecIx(codec as u64))
    }
}

/// The words of kind `k`.
closed spec fn kind_words(w: Seq<nat>, k: int) -> Seq<nat> {
    w.subrange(KINDS_FROM + KIND_WORDS * k, KINDS_FROM + KIND_WORDS * k + KIND_WORDS)
}

/// The fourteen words `x` of one kind are well formed: one of the three number formats, and a codec
/// row only for the format that has one; one to four dimensions; each flag 0 or 1; and 0 in every
/// word that does not apply to the kind.
closed spec fn kind_written(x: Seq<nat>) -> bool {
    &&& x[3] <= 2 && (x[3] == 0 || x[4] == 0)
    &&& 1 <= x[5] <= 4 && (x[5] >= 2 || x[7] == 0) && (x[5] >= 3 || x[8] == 0) && (x[5] >= 4 || x[9]
        == 0)
    &&& x[10] <= 1 && x[13] <= 1 && (x[10] == 1 || x[11] == 0 && x[12] == 0 && x[13] == 0)
}

/// Kind `k`, as the words describe it.
pub closed spec fn kind_at(w: Seq<nat>, k: int) -> GhostAuxiliaryInputKind {
    kind_of(kind_words(w, k), k)
}

/// Kind `k`, from its own words `x`.
closed spec fn kind_of(x: Seq<nat>, k: int) -> GhostAuxiliaryInputKind {
    GhostAuxiliaryInputKind {
        name: kind_name(k),
        codec: kind_codec(x[3], x[4]),
        shape: x.subrange(
            6,
            6 + if x[5] <= 4 {
                x[5] as int
            } else {
                4
            },
        ),
        edge: EdgeId(x[0]),
        stage: StageId(x[1]),
        leaf: node(x[2]),
        places: if x[10] != 0 {
            Some(PlaceholderTokens { first: x[11], tokens: x[12], together: x[13] != 0 })
        } else {
            None
        },
    }
}

/// **The kinds of auxiliary input that the words describe.**
pub closed spec fn kinds_in(w: Seq<nat>) -> Seq<GhostAuxiliaryInputKind> {
    Seq::new(kind_count(w), |k: int| kind_at(w, k))
}

/// The edges on which a step keeps the parent of the step before it: those of the kinds.
pub closed spec fn kinds_edges(w: Seq<nat>) -> Seq<EdgeId> {
    Seq::new(kind_count(w), |k: int| kind_at(w, k).edge)
}

/// The graph node with index `n`.
pub closed spec fn node(n: nat) -> GraphNodeId {
    GraphNodeId { base: n, sub: 0 }
}

/// **A token rule's place in the graph**, from its link words. If there are fewer than sixteen,
/// every link is zero.
pub closed spec fn token_links(w: Seq<nat>) -> LinksV {
    if w.len() >= LINK_WORDS {
        LinksV {
            across: EdgeId(w[0]),
            within: EdgeId(w[1]),
            kept: kinds_edges(w),
            input_edge: EdgeId(w[2]),
            input_node: node(w[3]),
            input_first: true,
            input_stage: StageId(w[4]),
            first_stage: StageId(w[5]),
            stage: StageId(w[6]),
            fed: w[7] != 0,
            feed: if w[13] != 0 {
                Some(DeviceFeedLink { edge: EdgeId(w[14]), join: node(w[15]), from: node(w[8]) })
            } else {
                None
            },
            output: node(w[8]),
            leaves: seq![
                (node(w[9]), LeafDependence::ByPlace),
                (node(w[10]), LeafDependence::ByRequestLocal),
            ],
            load_edge: EdgeId(w[11]),
            load_stage: StageId(w[12]),
            aux_input_kinds: kinds_in(w),
        }
    } else {
        LinksV {
            across: EdgeId(0),
            within: EdgeId(0),
            kept: Seq::empty(),
            input_edge: EdgeId(0),
            input_node: node(0),
            input_first: true,
            input_stage: StageId(0),
            first_stage: StageId(0),
            stage: StageId(0),
            fed: false,
            feed: None,
            output: node(0),
            leaves: seq![
                (node(0), LeafDependence::ByPlace),
                (node(0), LeafDependence::ByRequestLocal),
            ],
            load_edge: EdgeId(0),
            load_stage: StageId(0),
            aux_input_kinds: Seq::empty(),
        }
    }
}

/// The name of kind `k`.
fn aux_input_tensor_name(k: usize) -> (r: &'static str)
    ensures
        r@ == kind_name(k as int),
{
    if k == 0 {
        "value-0"
    } else if k == 1 {
        "value-1"
    } else if k == 2 {
        "value-2"
    } else {
        "value-3"
    }
}

/// `kind_codec`, computed.
fn parse_kind_codec(format: u64, codec: u64) -> (r: TensorCodec)
    ensures
        r == kind_codec(format as nat, codec as nat),
{
    if format == 1 {
        TensorCodec::Int(WordKindData::U8)
    } else if format == 2 {
        TensorCodec::Int(WordKindData::U32)
    } else {
        TensorCodec::Table(CodecIx(codec))
    }
}

/// The words of kind `k` lie within the list of `n` words.
proof fn lemma_kind_inside(n: int, k: int)
    requires
        n > KINDS_FROM && 0 <= k < (n - KINDS_FROM) / KIND_WORDS as int,
    ensures
        KINDS_FROM + KIND_WORDS * k + KIND_WORDS <= n,
{
    vstd::arithmetic::div_mod::lemma_fundamental_div_mod(n - KINDS_FROM, KIND_WORDS as int);
    vstd::arithmetic::mul::lemma_mul_inequality(
        k + 1,
        (n - KINDS_FROM) / KIND_WORDS as int,
        KIND_WORDS as int,
    );
}

/// The `rank` words from index `at` on.
fn words_from(w: &[u64], at: usize, rank: usize) -> (r: Vec<u64>)
    requires
        at + rank <= w@.len(),
    ensures
        r@ == w@.subrange(at as int, at + rank),
{
    let len = w.len();
    let mut r: Vec<u64> = Vec::with_capacity(rank);
    let mut i: usize = 0;
    while i < rank
        invariant
            i <= rank && len == w@.len() && at + rank <= len,
            r@ == w@.subrange(at as int, at + i),
        decreases rank - i,
    {
        r.push(w[at + i]);
        assert(r@ =~= w@.subrange(at as int, at + i + 1));
        i += 1;
    }
    r
}

/// `kind_of`, computed.
fn parse_kind(x: &[u64], k: usize) -> (r: AuxInputKindData)
    requires
        x@.len() == KIND_WORDS,
    ensures
        r@ == kind_of(attr_words(x@), k as int),
{
    let rank: usize = if x[5] <= 4 {
        x[5] as usize
    } else {
        4
    };
    let shape = words_from(x, 6, rank);
    let places = if x[10] != 0 {
        Some(PlaceholderTokensData { first: x[11], rows: x[12], together: x[13] != 0 })
    } else {
        None
    };
    let r = AuxInputKindData {
        name: aux_input_tensor_name(k).to_owned(),
        codec: parse_kind_codec(x[3], x[4]),
        shape,
        edge: x[0],
        stage: x[1],
        leaf: NodeIx(x[2]),
        places,
    };
    proof {
        assert(r@.shape =~= kind_of(attr_words(x@), k as int).shape);
    }
    r
}

/// `kind_count`, computed.
pub fn count_kinds(w: &[u64]) -> (n: usize)
    ensures
        n == kind_count(attr_words(w@)),
{
    if w.len() <= KINDS_FROM {
        0
    } else {
        (w.len() - KINDS_FROM) / KIND_WORDS
    }
}

/// `kind_written`, decided.
fn check_kind_well_formed(x: &[u64]) -> (r: bool)
    requires
        x@.len() == KIND_WORDS,
    ensures
        r == kind_written(attr_words(x@)),
{
    let format = x[3] <= 2 && (x[3] == 0 || x[4] == 0);
    let shape = 1 <= x[5] && x[5] <= 4 && (x[5] >= 2 || x[7] == 0) && (x[5] >= 3 || x[8] == 0) && (
    x[5] >= 4 || x[9] == 0);
    let places = x[10] <= 1 && x[13] <= 1 && (x[10] == 1 || x[11] == 0 && x[12] == 0 && x[13] == 0);
    format && shape && places
}

/// `kind_words`, as a slice.
fn words_of_kind(w: &[u64], k: usize) -> (x: &[u64])
    requires
        k < kind_count(attr_words(w@)),
    ensures
        x@.len() == KIND_WORDS && attr_words(x@) == kind_words(attr_words(w@), k as int),
{
    let len = w.len();
    proof {
        lemma_kind_inside(w@.len() as int, k as int);
    }
    let at = KINDS_FROM + KIND_WORDS * k;
    assert(at + KIND_WORDS <= len);
    let x = slice_subrange(w, at, at + KIND_WORDS);
    assert(attr_words(x@) =~= attr_words(w@).subrange(at as int, at + KIND_WORDS));
    x
}

/// `kind_at`, computed.
fn parse_kind_at(w: &[u64], k: usize) -> (r: AuxInputKindData)
    requires
        k < kind_count(attr_words(w@)),
    ensures
        r@ == kind_at(attr_words(w@), k as int),
{
    parse_kind(words_of_kind(w, k), k)
}

/// The kinds that the words describe, and their edges.
fn kinds_exec(w: &[u64]) -> (r: (Vec<AuxInputKindData>, Vec<u64>))
    ensures
        r.0@.len() == kind_count(attr_words(w@)) && r.1@.len() == r.0@.len(),
        forall|k: int| 0 <= k < r.0@.len() ==> (#[trigger] r.0@[k])@ == kind_at(attr_words(w@), k),
        forall|k: int|
            0 <= k < r.1@.len() ==> EdgeId((#[trigger] r.1@[k]) as nat) == kind_at(
                attr_words(w@),
                k,
            ).edge,
{
    let n = count_kinds(w);
    let mut kinds: Vec<AuxInputKindData> = Vec::with_capacity(n);
    let mut edges: Vec<u64> = Vec::with_capacity(n);
    let mut k: usize = 0;
    while k < n
        invariant
            k <= n == kind_count(attr_words(w@)) && kinds@.len() == k && edges@.len() == k,
            forall|x: int| 0 <= x < k ==> (#[trigger] kinds@[x])@ == kind_at(attr_words(w@), x),
            forall|x: int|
                0 <= x < k ==> EdgeId((#[trigger] edges@[x]) as nat) == kind_at(
                    attr_words(w@),
                    x,
                ).edge,
        decreases n - k,
    {
        let b = parse_kind_at(w, k);
        edges.push(b.edge);
        kinds.push(b);
        k += 1;
    }
    (kinds, edges)
}

/// `token_links`, executable.
pub fn token_links_exec(w: &[u64]) -> (l: Links)
    ensures
        l@ == token_links(attr_words(w@)),
{
    let l = if w.len() >= LINK_WORDS {
        let kinds = kinds_exec(w);
        Links {
            across: w[0],
            within: w[1],
            kept: kinds.1,
            input_edge: w[2],
            input_node: NodeIx(w[3]),
            input_first: true,
            input_stage: w[4],
            first_stage: w[5],
            stage: w[6],
            fed: w[7] != 0,
            feed: if w[13] != 0 {
                Some(FeedLink { edge: w[14], join: NodeIx(w[15]), from: NodeIx(w[8]) })
            } else {
                None
            },
            output: NodeIx(w[8]),
            leaves:
                vec![
                LinkedLeaf { node: NodeIx(w[9]), mark: LeafDependence::ByPlace },
                LinkedLeaf { node: NodeIx(w[10]), mark: LeafDependence::ByRequestLocal },
            ],
            load_edge: w[11],
            load_stage: w[12],
            aux_input_kinds: kinds.0,
        }
    } else {
        Links {
            across: 0,
            within: 0,
            kept: Vec::new(),
            input_edge: 0,
            input_node: NodeIx(0),
            input_first: true,
            input_stage: 0,
            first_stage: 0,
            stage: 0,
            fed: false,
            feed: None,
            output: NodeIx(0),
            leaves:
                vec![
                LinkedLeaf { node: NodeIx(0), mark: LeafDependence::ByPlace },
                LinkedLeaf { node: NodeIx(0), mark: LeafDependence::ByRequestLocal },
            ],
            load_edge: 0,
            load_stage: 0,
            aux_input_kinds: Vec::new(),
        }
    };
    assert(l@.kept =~= token_links(attr_words(w@)).kept);
    assert(l@.leaves =~= token_links(attr_words(w@)).leaves);
    assert(l@.aux_input_kinds =~= token_links(attr_words(w@)).aux_input_kinds);
    l
}

/// **Node `n` of the deployment's graph is an op `A` over `vocab` tokens**: its op in the table
/// names `A` with words that `A` accepts, and the first of them is `vocab`. That the graph gives
/// the op `A`'s kind is not said here: the library checks that for every op of the table.
pub closed spec fn op_over<A: OpSpec>(d: DeploymentData, n: nat, vocab: nat) -> bool {
    &&& n < d.reference_graph.nodes@.len()
    &&& d.reference_graph.nodes@[n as int].op < d.policy.ops@.len()
    &&& d.policy.ops@[d.reference_graph.nodes@[n as int].op as int].id@ == A::id()
    &&& A::wf(attr_words(d.policy.ops@[d.reference_graph.nodes@[n as int].op as int].attributes@))
    &&& d.policy.ops@[d.reference_graph.nodes@[n as int].op as int].attributes@[0] == vocab
}

/// **The deployment's output node is a `coral/sample` op over `vocab` tokens**, which the graph
/// marks discrete.
pub closed spec fn emits_sample(d: DeploymentData, n: nat, vocab: nat) -> bool {
    &&& op_over::<Sample>(d, n, vocab)
    &&& d.reference_graph.nodes@[n as int].op < d.reference_graph.kinds@.len()
        && d.reference_graph.kinds@[d.reference_graph.nodes@[n as int].op as int] is Discrete
}

/// Input `x` reads node `n` at the step itself, and at no other step.
pub closed spec fn reads_now(x: InputData, n: nat) -> bool {
    x.source.base.0 == n && x.source.sub == 0 && x.lo == 0 && x.hi == Some(1u64) && x.pick is Each
}

/// Node `n` takes its value from outside the graph, and is not a weight.
pub closed spec fn comes_in(d: DeploymentData, n: nat) -> bool {
    n < d.reference_graph.nodes@.len() && d.reference_graph.nodes@[n as int].op
        < d.reference_graph.kinds@.len()
        && d.reference_graph.kinds@[d.reference_graph.nodes@[n as int].op as int] is ClientInput
}

/// **The sampler reads the request's own settings and position**: output node `n` has three inputs;
/// the second is the leaf `settings` and the third the leaf `position`, each read at the step
/// itself. These are two different leaves whose values come in from outside. The first input is the
/// logits; which node computes them is up to the model. Without this check a graph whose sampler
/// takes its settings from a weight would pass, and the client's temperature would be ignored.
pub closed spec fn samples_own(d: DeploymentData, n: nat, settings: nat, position: nat) -> bool {
    &&& n < d.reference_graph.nodes@.len() && d.reference_graph.nodes@[n as int].inputs@.len() == 3
    &&& reads_now(d.reference_graph.nodes@[n as int].inputs@[1], settings) && reads_now(
        d.reference_graph.nodes@[n as int].inputs@[2],
        position,
    )
    &&& comes_in(d, settings) && comes_in(d, position) && settings != position
}

/// What `samples_own` says of a graph `g`, for a reader outside this module.
// verus-lint: allow(no-new-open-spec): two inputs and two leaves, which the rule's reader takes apart
pub open spec fn sampler_reads(
    g: OperatorGraph,
    out: GraphNodeId,
    settings: GraphNodeId,
    position: GraphNodeId,
) -> bool {
    let x = g.nodes[out].inputs;
    &&& g.nodes.contains_key(out) && x.len() == 3 && x[1].source == settings && x[2].source
        == position
    &&& is_cur(x[1].window) && is_cur(x[2].window)
    &&& is_client_leaf(g, settings) && is_client_leaf(g, position) && settings != position
}

/// `samples_own` of the deployment's data is `sampler_reads` of the graph that the data denotes.
pub proof fn lemma_samples_own(d: DeploymentData, n: nat, settings: nat, position: nat)
    requires
        n < d.reference_graph.nodes@.len() && settings < d.reference_graph.nodes@.len() && position
            < d.reference_graph.nodes@.len(),
    ensures
        samples_own(d, n, settings, position) == sampler_reads(
            d.reference_graph.den(),
            node(n),
            node(settings),
            node(position),
        ),
{
    reveal(coral_graph_ir::data::GraphData::den);
    let g = d.reference_graph.den();
    let y = d.reference_graph.nodes@[n as int].inputs@;
    assert(g.nodes.contains_key(node(n)) && g.nodes[node(n)]
        == d.reference_graph.nodes@[n as int].den());
    assert(g.nodes.contains_key(node(settings)) && g.nodes[node(settings)]
        == d.reference_graph.nodes@[settings as int].den());
    assert(g.nodes.contains_key(node(position)) && g.nodes[node(position)]
        == d.reference_graph.nodes@[position as int].den());
    let x = g.nodes[node(n)].inputs;
    if y.len() == 3 {
        assert(x[1] == y[1].den() && x[2] == y[2].den());
    }
    assert(comes_in(d, settings) == is_client_leaf(g, node(settings)));
    assert(comes_in(d, position) == is_client_leaf(g, node(position)));
}

/// The three nodes that `samples_own` names are in the graph.
pub proof fn lemma_samples_own_nodes(d: DeploymentData, n: nat, settings: nat, position: nat)
    requires
        samples_own(d, n, settings, position),
    ensures
        n < d.reference_graph.nodes@.len() && settings < d.reference_graph.nodes@.len() && position
            < d.reference_graph.nodes@.len(),
{
}

/// **The joining node is a `coral/feed-word` op over `vocab` tokens**: it passes on the output of
/// the step before when it reads one, else the token in the input leaf, and always gives a token of
/// the vocabulary.
pub closed spec fn joins_fed_token(d: DeploymentData, n: nat, vocab: nat) -> bool {
    op_over::<FeedToken>(d, n, vocab)
}

/// What `emits_sample` says, for a reader outside this module.
pub proof fn lemma_emits_sample(d: DeploymentData, n: nat, vocab: nat)
    requires
        emits_sample(d, n, vocab),
    ensures
        n < d.reference_graph.nodes@.len(),
        d.reference_graph.nodes@[n as int].op < d.policy.ops@.len(),
        d.policy.ops@[d.reference_graph.nodes@[n as int].op as int].id@ == Sample::id(),
        Sample::wf(
            attr_words(d.policy.ops@[d.reference_graph.nodes@[n as int].op as int].attributes@),
        ),
        d.policy.ops@[d.reference_graph.nodes@[n as int].op as int].attributes@[0] == vocab,
        d.reference_graph.nodes@[n as int].op < d.reference_graph.kinds@.len(),
        d.reference_graph.kinds@[d.reference_graph.nodes@[n as int].op as int] is Discrete,
{
}

/// What `joins_fed_token` says, for a reader outside this module.
pub proof fn lemma_joins_fed_token(d: DeploymentData, n: nat, vocab: nat)
    requires
        joins_fed_token(d, n, vocab),
    ensures
        n < d.reference_graph.nodes@.len(),
        d.reference_graph.nodes@[n as int].op < d.policy.ops@.len(),
        d.policy.ops@[d.reference_graph.nodes@[n as int].op as int].id@ == FeedToken::id(),
{
}

/// `emits_sample` from its conditions, for a reader outside this module.
pub proof fn lemma_emits_sample_intro(d: DeploymentData, n: nat, vocab: nat)
    requires
        n < d.reference_graph.nodes@.len(),
        d.reference_graph.nodes@[n as int].op < d.policy.ops@.len(),
        d.policy.ops@[d.reference_graph.nodes@[n as int].op as int].id@ == Sample::id(),
        Sample::wf(
            attr_words(d.policy.ops@[d.reference_graph.nodes@[n as int].op as int].attributes@),
        ),
        d.policy.ops@[d.reference_graph.nodes@[n as int].op as int].attributes@[0] == vocab,
        d.reference_graph.nodes@[n as int].op < d.reference_graph.kinds@.len(),
        d.reference_graph.kinds@[d.reference_graph.nodes@[n as int].op as int] is Discrete,
    ensures
        emits_sample(d, n, vocab),
{
}

/// Why a node is not the op over the vocabulary that the rule needs there.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum OpMisfit {
    /// It is not in the graph.
    NoNode,
    /// Its op is not in the table.
    OpNotInTable,
    /// Its op is a different one.
    OtherOp,
    /// The op refuses its words.
    Words,
    /// Its vocabulary is a different one.
    Vocab,
}

/// A check that implies `op_over`, and gives the index of the node's op.
fn op_over_check<A: OpSpec>(d: &DeploymentData, n: u64, vocab: u64) -> (r: Result<u64, OpMisfit>)
    ensures
        r matches Ok(op) ==> op_over::<A>(*d, n as nat, vocab as nat) && op
            == d.reference_graph.nodes@[n as int].op,
{
    if n >= d.reference_graph.nodes.len() as u64 {
        return Err(OpMisfit::NoNode);
    }
    let op = d.reference_graph.nodes[n as usize].op;
    if op >= d.policy.ops.len() as u64 {
        return Err(OpMisfit::OpNotInTable);
    }
    let listed = &d.policy.ops[op as usize];
    if !same_text(listed.id.as_str(), A::id_exec()) {
        return Err(OpMisfit::OtherOp);
    }
    if A::check(listed.attributes.as_slice()).is_none() {
        return Err(OpMisfit::Words);
    }
    if listed.attributes.is_empty() || listed.attributes[0] != vocab {
        return Err(OpMisfit::Vocab);
    }
    Ok(op)
}

/// A check that implies `emits_sample`; the error names what does not fit.
pub fn emits_sample_check(d: &DeploymentData, n: u64, vocab: u64) -> (r: Result<(), &'static str>)
    ensures
        r is Ok ==> emits_sample(*d, n as nat, vocab as nat),
{
    let op = match op_over_check::<Sample>(d, n, vocab) {
        Ok(op) => op,
        Err(OpMisfit::NoNode) => return Err("the rule's output node is not in the graph"),
        Err(OpMisfit::OpNotInTable) => return Err(
            "the rule's output node has an op that is not in the table",
        ),
        Err(OpMisfit::OtherOp) => return Err("the rule's output node is not a coral/sample op"),
        Err(OpMisfit::Words) => return Err("the coral/sample op's words are refused"),
        Err(OpMisfit::Vocab) => return Err("the rule's vocabulary is not the coral/sample op's"),
    };
    if op >= d.reference_graph.kinds.len() as u64 {
        return Err("the rule's output node has an op with no kind");
    }
    match d.reference_graph.kinds[op as usize] {
        OpKindData::Discrete => Ok(()),
        _ => Err("the coral/sample op is not marked discrete in the graph"),
    }
}

/// `reads_now`, decided.
fn reads_now_check(x: &InputData, n: u64) -> (r: bool)
    ensures
        r == reads_now(*x, n as nat),
{
    let whole = match x.hi {
        Some(h) => h == 1,
        None => false,
    };
    x.source.base.0 == n && x.source.sub == 0 && x.lo == 0 && whole && x.pick.is_each()
}

/// `comes_in`, decided.
#[allow(clippy::match_like_matches_macro, reason = "Verus reads a plain match; `matches!` is its own spec syntax")]
fn comes_in_check(d: &DeploymentData, n: u64) -> (r: bool)
    ensures
        r == comes_in(*d, n as nat),
{
    if n >= d.reference_graph.nodes.len() as u64 {
        return false;
    }
    let op = d.reference_graph.nodes[n as usize].op;
    if op >= d.reference_graph.kinds.len() as u64 {
        return false;
    }
    match d.reference_graph.kinds[op as usize] {
        OpKindData::ClientInput => true,
        _ => false,
    }
}

/// A check that implies `samples_own`; the error names what does not fit.
pub fn samples_own_check(d: &DeploymentData, n: u64, settings: u64, position: u64) -> (r: Result<
    (),
    &'static str,
>)
    ensures
        r is Ok ==> samples_own(*d, n as nat, settings as nat, position as nat),
{
    if n >= d.reference_graph.nodes.len() as u64 {
        return Err("the rule's output node is not in the graph");
    }
    let inputs = &d.reference_graph.nodes[n as usize].inputs;
    if inputs.len() != 3 {
        return Err("the coral/sample node does not have three inputs");
    }
    if !reads_now_check(&inputs[1], settings) {
        return Err(
            "the second input of the coral/sample node is not the rule's settings leaf at the step itself",
        );
    }
    if !reads_now_check(&inputs[2], position) {
        return Err(
            "the third input of the coral/sample node is not the rule's position leaf at the step itself",
        );
    }
    if settings == position {
        return Err("the rule's settings leaf and its position leaf are one node");
    }
    if !comes_in_check(d, settings) {
        return Err("the rule's settings leaf is not a value that comes in from outside");
    }
    if !comes_in_check(d, position) {
        return Err("the rule's position leaf is not a value that comes in from outside");
    }
    Ok(())
}

/// A check that implies `joins_fed_token`; the error names what does not fit.
fn joins_fed_token_check(d: &DeploymentData, n: u64, vocab: u64) -> (r: Result<(), &'static str>)
    ensures
        r is Ok ==> joins_fed_token(*d, n as nat, vocab as nat),
{
    match op_over_check::<FeedToken>(d, n, vocab) {
        Ok(_) => Ok(()),
        Err(OpMisfit::NoNode) => Err("the rule's joining node is not in the graph"),
        Err(OpMisfit::OpNotInTable) => Err(
            "the rule's joining node has an op that is not in the table",
        ),
        Err(OpMisfit::OtherOp) => Err("the rule's joining node is not a coral/feed-word op"),
        Err(OpMisfit::Words) => Err("the coral/feed-word op's words are refused"),
        Err(OpMisfit::Vocab) => Err("the rule's vocabulary is not the coral/feed-word op's"),
    }
}

/// If the link words `w` have a feed edge, checks that the joining node they name is a
/// `coral/feed-word` op over `vocab` tokens. Without a feed edge there is nothing to check.
pub fn feed_op_check(d: &DeploymentData, w: &[u64], vocab: u64) -> (r: Result<(), &'static str>)
    requires
        w@.len() >= LINK_WORDS,
    ensures
        r is Ok ==> w@[13] != 0 ==> joins_fed_token(*d, w@[15] as nat, vocab as nat),
{
    let feeds = w[13] != 0;
    if feeds {
        return joins_fed_token_check(d, w[15], vocab);
    }
    Ok(())
}

/// The position `k` as a tensor: one `u32` word, the low 32 bits of `k`.
pub closed spec fn position(k: nat) -> TensorDataV {
    TensorDataV {
        codec: TensorCodec::Int(WordKindData::U32),
        shape: seq![1nat],
        bytes: u32s_bytes(seq![(k % 4294967296) as u32]),
    }
}

/// The position is one well-formed word, the low 32 bits of `k`.
pub proof fn lemma_position(k: nat)
    ensures
        position(k).wf(),
        position(k).codec is Int,
        position(k).words() == seq![(k % 4294967296) as int],
{
    lemma_u32s_words(position(k), seq![(k % 4294967296) as u32]);
    assert(position(k).words() =~= seq![(k % 4294967296) as int]);
}

/// `position`, executable.
pub fn position_exec(k: u64) -> (t: TensorData)
    ensures
        t@ == position(k as nat),
{
    let w: [u32; 1] = [(k % 4294967296) as u32];
    let t = TensorData::of_u32s(&w);
    assert(w@ =~= seq![(k as nat % 4294967296) as u32]);
    assert(t@.shape =~= seq![1nat]);
    t
}

/// The seed the request names, if any: its two `seed` words, low half first.
pub closed spec fn token_client_seed(q: ReqInput) -> Option<u64> {
    match q.param("seed"@) {
        Some(t) => Some((t.words()[0] + t.words()[1] * 4294967296) as u64),
        None => None,
    }
}

/// **A request that names a seed has a client seed**, so admission takes that seed as the request's
/// `resolved_seed` instead of a drawn one, and sampling uses it.
pub proof fn lemma_client_seed_named(q: ReqInput)
    requires
        q.param("seed"@) is Some,
    ensures
        token_client_seed(q) is Some,
{
}

/// The seven settings words that the `Sample` op reads: temperature, top-k, top-p, min-p, the low
/// and high halves of the random stream's number (the request's resolved seed), and the seeded flag
/// (1 when the request named its own seed).
pub closed spec fn settings_words(q: ReqInput, seed: u64) -> Seq<u32> {
    let s = q.param("sampling"@)->0.words();
    seq![
        s[0] as u32,
        s[1] as u32,
        s[2] as u32,
        s[3] as u32,
        (seed % 4294967296) as u32,
        (seed / 4294967296) as u32,
        if token_client_seed(q) is Some {
            1u32
        } else {
            0u32
        },
    ]
}

/// The request's sampling settings as a tensor of seven `u32` words.
pub closed spec fn settings(q: ReqInput, seed: u64) -> TensorDataV {
    TensorDataV {
        codec: TensorCodec::Int(WordKindData::U32),
        shape: seq![7nat],
        bytes: u32s_bytes(settings_words(q, seed)),
    }
}

/// The settings are seven well-formed words.
pub proof fn lemma_settings(q: ReqInput, seed: u64)
    ensures
        settings(q, seed).wf(),
        settings(q, seed).codec is Int,
        settings(q, seed).shape == seq![7nat],
{
    lemma_u32s_words(settings(q, seed), settings_words(q, seed));
}

/// **The value of a token rule's by-place leaf**: the step's position, which is its depth on the
/// input edge.
pub closed spec fn token_place_leaf(l: LinksV, at: Depth) -> TensorDataV {
    position(at(l.input_edge))
}

/// The seed a request names, executable.
#[allow(clippy::manual_map, reason = "a closure would need a specification of its own")]
pub fn token_client_seed_exec(q: &Request) -> (r: Option<u64>)
    requires
        params_ok(q.den()),
    ensures
        r == token_client_seed(q.den()),
{
    proof {
        lemma_params_words(q.den());
    }
    match q.param("seed") {
        Some(t) => {
            let w = t.words()?;
            Some(w.word(0)? as u64 + w.word(1)? as u64 * 4294967296)
        },
        None => None,
    }
}

/// The four words of the `sampling` parameter.
fn four_words(s: &TensorRef<'_>) -> (r: [u32; 4])
    requires
        s@.wf() && s@.codec is Int && s@.count() == 4,
        forall|i: int| 0 <= i < 4 ==> 0 <= #[trigger] s@.words()[i] <= u32::MAX,
    ensures
        forall|i: int| 0 <= i < 4 ==> r@[i] as int == #[trigger] s@.words()[i],
{
    let Some(w) = s.words() else { return [0;4] };
    let (Some(a), Some(b), Some(c), Some(d)) = (w.word(0), w.word(1), w.word(2), w.word(3)) else {
        return [0;4]
    };
    let r: [u32; 4] = [a as u32, b as u32, c as u32, d as u32];
    assert(r@[0] as int == s@.words()[0] && r@[1] as int == s@.words()[1]);
    assert(r@[2] as int == s@.words()[2] && r@[3] as int == s@.words()[3]);
    r
}

/// The seven settings words, executable.
fn settings_array(q: &Request, seed: u64) -> (w: [u32; 7])
    requires
        params_ok(q.den()),
    ensures
        w@ == settings_words(q.den(), seed),
{
    proof {
        lemma_params_words(q.den());
    }
    let s = match q.param("sampling") {
        Some(s) => s,
        None => {
            return [0;7];
        },
    };
    // Only whether the request names a seed: the seed's value is in `seed` already, so its words
    // are not read again at each step.
    let flag: u32 = if q.param("seed").is_some() {
        1
    } else {
        0
    };
    let f = four_words(&s);
    let w: [u32; 7] = [
        f[0],
        f[1],
        f[2],
        f[3],
        (seed % 4294967296) as u32,
        (seed / 4294967296) as u32,
        flag,
    ];
    assert(w@ =~= settings_words(q.den(), seed));
    w
}

/// The sampling settings, executable.
pub fn settings_exec(q: &Request, seed: u64) -> (t: TensorData)
    requires
        params_ok(q.den()),
    ensures
        t@ == settings(q.den(), seed),
{
    let w = settings_array(q, seed);
    let t = TensorData::of_u32s(&w);
    assert(t@.shape =~= seq![7nat]);
    t
}

/// A copy of the words.
pub fn copy_words(w: &[u64]) -> (r: Vec<u64>)
    ensures
        r@ == w@,
{
    let mut r: Vec<u64> = Vec::with_capacity(w.len());
    let mut i: usize = 0;
    while i < w.len()
        invariant
            i <= w@.len(),
            r@ == w@.take(i as int),
        decreases w.len() - i,
    {
        r.push(w[i]);
        assert(r@ =~= w@.take(i + 1));
        i += 1;
    }
    assert(w@.take(w@.len() as int) =~= w@);
    r
}

/// The node that a link word names: base `n`, sub 0.
pub proof fn lemma_node(n: nat)
    ensures
        node(n) == (GraphNodeId { base: n, sub: 0 }),
{
}

/// A token rule's first output step takes in the last prompt row, whatever the rule's words are.
pub proof fn lemma_token_links_input_first()
    ensures
        forall|w: Seq<nat>| #[trigger] token_links(w).input_first,
{
}

/// A token rule keeps no edges but those of its kinds of auxiliary input.
pub proof fn lemma_token_links_kept(w: Seq<nat>)
    ensures
        keeps_values(token_links(w)),
{
    let l = token_links(w);
    reveal(keeps_values);
    assert forall|k: int| 0 <= k < l.kept.len() implies aux_input_edge(l, #[trigger] l.kept[k]) by {
        assert(l.aux_input_kinds[k].edge == l.kept[k]);
    }
}

/// The by-place leaf, for a reader outside this module: the position at the step's depth on the
/// input edge, an integer tensor of one word.
pub proof fn lemma_token_place_leaf(l: LinksV, at: Depth)
    ensures
        token_place_leaf(l, at) == position(at(l.input_edge)),
        token_place_leaf(l, at).wf() && token_place_leaf(l, at).codec is Int,
        token_place_leaf(l, at).shape == seq![1nat],
{
    lemma_position(at(l.input_edge));
}

/// A token rule's links, word by word, for a reader outside this module.
pub proof fn lemma_token_links(w: Seq<nat>)
    requires
        w.len() >= LINK_WORDS,
    ensures
        token_links(w) == (LinksV {
            kept: kinds_edges(w),
            aux_input_kinds: kinds_in(w),
            ..plain_links(w)
        }),
        kind_count(w) == 0 ==> token_links(w) == plain_links(w),
{
    if kind_count(w) == 0 {
        assert(kinds_edges(w) =~= Seq::empty());
        assert(kinds_in(w) =~= Seq::empty());
    }
}

/// The links of a token rule without auxiliary inputs, word by word.
// verus-lint: allow(no-new-open-spec): the rule's links, which its reader takes apart
// verus-lint: allow(closed-by-default-owed): heavy, and each proof that uses it reads its body
pub open spec fn plain_links(w: Seq<nat>) -> LinksV {
    LinksV {
        across: EdgeId(w[0]),
        within: EdgeId(w[1]),
        kept: Seq::empty(),
        input_edge: EdgeId(w[2]),
        input_node: node(w[3]),
        input_first: true,
        input_stage: StageId(w[4]),
        first_stage: StageId(w[5]),
        stage: StageId(w[6]),
        fed: w[7] != 0,
        feed: if w[13] != 0 {
            Some(DeviceFeedLink { edge: EdgeId(w[14]), join: node(w[15]), from: node(w[8]) })
        } else {
            None
        },
        output: node(w[8]),
        leaves: seq![
            (node(w[9]), LeafDependence::ByPlace),
            (node(w[10]), LeafDependence::ByRequestLocal),
        ],
        load_edge: EdgeId(w[11]),
        load_stage: StageId(w[12]),
        aux_input_kinds: Seq::empty(),
    }
}

/// The position `k`, for a reader outside this module: an integer tensor of one word, `k`, which
/// fits 32 bits.
pub proof fn lemma_position_word(k: nat)
    requires
        k <= u32::MAX,
    ensures
        position(k).codec is Int,
        position(k).words() == seq![k as int],
{
    lemma_u32s_words(position(k), seq![(k % 4294967296) as u32]);
    assert(position(k).words() =~= seq![k as int]);
}

/// The seven settings words of a request that names no seed, as integers: `w` are its four
/// `sampling` words.
proof fn lemma_unseeded_ints(w: Seq<int>, seed: u64)
    requires
        w.len() == 4,
        forall|i: int| 0 <= i < 4 ==> 0 <= #[trigger] w[i] <= u32::MAX,
    ensures
        ints(
            seq![
                w[0] as u32,
                w[1] as u32,
                w[2] as u32,
                w[3] as u32,
                (seed % 4294967296) as u32,
                (seed / 4294967296) as u32,
                0u32,
            ],
        ) == w + seq![seed as int % 4294967296, seed as int / 4294967296, 0int],
{
    let (lo, hi) = (seed % 4294967296, seed / 4294967296);
    assert(lo <= u32::MAX && hi <= u32::MAX);
    assert(ints(
        seq![w[0] as u32, w[1] as u32, w[2] as u32, w[3] as u32, lo as u32, hi as u32, 0u32],
    ) =~= w + seq![lo as int, hi as int, 0int]);
}

/// **The row of settings that a session stages for an accepted request has no positive subnormal
/// temperature**: its first word is 0, or the bits of the smallest normal f32 or more. A text that
/// reads such a temperature as another number than `Sample` does (the TPU's) rests on it.
pub proof fn lemma_settings_no_tiny(q: ReqInput, seed: u64)
    requires
        params_ok(q),
    ensures
        settings(q, seed).words().len() == 7,
        !(1 <= settings(q, seed).words()[0] < 0x80_0000),
{
    lemma_params_words(q);
    lemma_no_tiny_temperature(q);
    lemma_u32s_words(settings(q, seed), settings_words(q, seed));
    let s = q.param("sampling"@)->0.words();
    assert(ints(settings_words(q, seed))[0] == settings_words(q, seed)[0] as int);
    assert(0 <= s[0] <= u32::MAX);
}

/// The settings of a request that names no seed, for a reader outside this module: its four
/// `sampling` words, the two halves of the drawn seed, and the flag 0.
pub proof fn lemma_settings_unseeded(q: ReqInput, seed: u64)
    requires
        params_ok(q),
        q.param("seed"@) is None,
    ensures
        token_client_seed(q) is None,
        settings(q, seed).codec is Int,
        settings(q, seed).words() == q.param("sampling"@)->0.words() + seq![
            seed as int % 4294967296,
            seed as int / 4294967296,
            0int,
        ],
{
    lemma_params_words(q);
    lemma_u32s_words(settings(q, seed), settings_words(q, seed));
    let s = q.param("sampling"@)->0;
    assert(s.words().len() == 4);
    lemma_unseeded_ints(s.words(), seed);
}

} // verus!
