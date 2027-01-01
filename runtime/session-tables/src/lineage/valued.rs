//! **The values that a prompt's input tokens read**: the kinds of the graph ([`AuxValueKind`]), the
//! steps that hold a value ([`Lineage::link_value`]), and what a link of prompt tokens adds for
//! them: on the edge of each kind the step that holds the value of the input token's number, and
//! the last step of the input token's group. The input tokens say it themselves, by their keys
//! (`keys`), so the link has no field for it.
//!
//! A piece of a prompt begins and ends outside a value whose input tokens are computed together
//! (`values_ready`). Only the first and the last input token of a link are looked at for that,
//! since a request's input tokens are whole values (`requests::values::input_tokens_whole`).
//! Without a kind of value nothing here runs, and a link adds what it would add without this file
//! (`lemma_no_value_linked`).
mod added;
mod looked;
pub(super) mod same;
mod on_edges;
mod units;

use super::*;
use crate::numbers::{AuxiliaryInput, Named};
#[cfg(verus_keep_ghost)]
use crate::numbers::named_by;
use crate::refused::CallRefusal;
use coral_spec::model::value::{TensorCodec, TensorDataV, WordKindData};
#[cfg(verus_keep_ghost)]
use super::keys::*;
#[cfg(verus_keep_ghost)]
use super::requests::learned::lines_same_shape;
#[cfg(verus_keep_ghost)]
use {added::lemma_names_more, looked::*, units::*};
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::Step;
#[cfg(verus_keep_ghost)]
use vstd::resource::Loc;

mod grown;
mod link_proof;
mod linked;

verus! {

/// A kind of auxiliary input of requests, as the steps read it.
pub struct AuxValueKind {
    /// The id of the edge over which an input token reads the step that holds its value.
    pub id: u64,
    /// The stage of that step.
    pub stage: u64,
    /// The token of the value's first place.
    pub first: u32,
    /// How many input tokens a value has.
    pub tokens: u32,
    /// They are computed together.
    pub together: bool,
}

impl AuxValueKind {
    /// The kind as the record's facts read it.
    // verus-lint: allow(no-new-open-spec): one conversion, field by field
    pub open spec fn link(self) -> ValueLink {
        ValueLink {
            edge: EdgeId(self.id as nat),
            stage: StageId(self.stage as nat),
            first: self.first as nat,
            tokens: self.tokens as nat,
            together: self.together,
        }
    }
}

/// The step that holds the value of one kind and number.
#[derive(Clone, Copy)]
pub struct ValueHolder {
    /// The kind, by its place in `StepSchema::values`.
    pub kind: usize,
    /// The number that names the value's bytes.
    pub number: u32,
    /// The step's number in the run.
    pub step: usize,
    /// Where on the devices the step leaves the value: a unit of the store of the kind's values.
    pub unit: u32,
}

impl StepSchema {
    /// The kinds of value, as the record's facts read them.
    // verus-lint: allow(no-new-open-spec): one conversion of a list
    pub open spec fn links(self) -> Seq<ValueLink> {
        Seq::new(self.values@.len(), |k: int| self.values@[k].link())
    }

    /// Whether the token is below the first token of every kind of value, so that it is a place of
    /// none. Without a kind of value every token is.
    pub fn plain(&self, token_id: u32) -> (b: bool)
        ensures
            b ==> !valued(self.links(), token_id as nat),
    {
        let mut k: usize = 0;
        while k < self.values.len()
            invariant
                k <= self.values@.len(),
                forall|i: int| 0 <= i < k ==> token_id < (#[trigger] self.values@[i]).first,
            decreases self.values@.len() - k,
        {
            if token_id >= self.values[k].first {
                return false;
            }
            k += 1;
        }
        proof {
            lemma_below_all(self.links(), token_id as nat);
        }
        true
    }
}

impl StepSchema {
    /// The lowest place token, and what a number adds to a token (`keys::key_of`).
    pub fn key_range(&self) -> (r: (u32, u32))
        requires
            schema_ok(*self),
        ensures
            r.0 == low(self.links()) && r.1 == span(self.links()),
    {
        proof {
            reveal(value_edges_ok);
            assert forall|k: int| 0 <= k < self.values@.len() implies (
            #[trigger] self.values@[k]).first + self.values@[k].tokens <= u32::MAX by {
                assert(kind_apart(*self, self.values@[k]));
            }
        }
        keys::range_of(self.values.as_slice())
    }

    /// Tests `plain_token_ids`; without a kind of value it looks at nothing.
    #[inline]
    pub fn plain_input_token(&self, b: &[u8]) -> (ok: bool)
        requires
            schema_ok(*self),
        ensures
            ok ==> plain_token_ids(*self, b@),
    {
        if self.values.is_empty() {
            proof {
                lemma_plain_token_ids_none(*self, b@);
            }
            return true;
        }
        let mut i: usize = 0;
        while i < b.len() / 4
            invariant
                i <= b@.len() / 4 && schema_ok(*self) && self.values@.len() > 0,
                tokens_without_value_below(*self, b@, i as int),
            decreases b@.len() / 4 - i,
        {
            let x = keys::key_at(b, i);
            if !self.plain(x) {
                return false;
            }
            proof {
                lemma_byte_key(*self, b@, i as int, x);
            }
            i += 1;
        }
        proof {
            lemma_plain_all(*self, b@);
        }
        true
    }
}

/// Whether the bytes `b` are whole input tokens, none of which is a place of a value. Asked of the
/// tokens that the engine feeds: another request's input tokens may be compared with them, and a
/// place of a value is no token.
#[verifier::opaque]
// verus-lint: allow(bytes): a request's rows as the lineage has them
pub open spec fn plain_token_ids(g: StepSchema, b: Seq<u8>) -> bool {
    g.values@.len() > 0 ==> forall|i: int|
        0 <= i < b.len() / (g.input_form.width as nat) ==> !valued(
            g.links(),
            token_id_in(#[trigger] record::input_token_at(g, b, i)),
        )
}

/// Without a kind of value `plain_token_ids` holds of all bytes.
pub proof fn lemma_plain_token_ids_none(g: StepSchema, b: Seq<u8>)
    requires
        g.values@.len() == 0,
    ensures
        plain_token_ids(g, b),
{
    reveal(plain_token_ids);
}

/// The bytes of one input token that are plain are no place of a value.
pub proof fn lemma_plain_token(g: StepSchema, b: Seq<u8>)
    requires
        schema_ok(g) && plain_token_ids(g, b) && b.len() == g.input_form.width,
    ensures
        !valued(g.links(), token_id_in(record::input_token_at(g, b, 0))),
{
    Lineage::lemma_schema_parts(g);
    reveal(plain_token_ids);
    vstd::arithmetic::div_mod::lemma_div_by_self(g.input_form.width as int);
    if g.values@.len() == 0 {
        lemma_plain_none(g.links(), token_id_in(record::input_token_at(g, b, 0)));
    }
}

/// Edge `e` is the edge of a kind of value.
// verus-lint: allow(no-new-open-spec): a verified policy tells the edges apart with it
// verus-lint: allow(closed-by-default-owed): heavy, and each proof that uses it reads its body
pub open spec fn is_value_kind_edge(g: StepSchema, e: EdgeId) -> bool {
    exists|k: int| 0 <= k < g.values@.len() && EdgeId((#[trigger] g.values@[k]).id as nat) == e
}

/// Kind `a` has an edge and a stage of its own, at least one place, and tokens that fit in 32 bits.
// verus-lint: allow(no-new-open-spec): a clause of value_edges_ok
// verus-lint: allow(closed-by-default-owed): heavy, and each proof that uses it reads its body
pub open spec fn kind_apart(g: StepSchema, a: AuxValueKind) -> bool {
    &&& a.id != g.load_edge && a.stage != g.load_stage && a.stage != g.rule.stage && a.stage
        != g.rule.input_stage && a.stage != g.rule.first_stage
    &&& a.tokens > 0 && a.first + a.tokens <= u32::MAX
    &&& forall|x: int| 0 <= x < g.edges@.len() ==> (#[trigger] g.edges@[x]).id != a.id
}

/// Two kinds share no edge, no stage and no token.
// verus-lint: allow(no-new-open-spec): a clause of value_edges_ok
pub open spec fn two_apart(a: AuxValueKind, b: AuxValueKind) -> bool {
    a.id != b.id && a.stage != b.stage && (a.first + a.tokens <= b.first || b.first + b.tokens
        <= a.first)
}

/// **The kinds of value of a schema are well formed**: each has an edge and a stage of its own, and
/// no two have a token in common. With a kind, an input token is one number of 32 bits, and the
/// steps of one link follow each other along the input edge alone, so input tokens that are
/// computed together read each other over no other edge.
// verus-lint: allow(no-new-open-spec): a clause of schema_ok, which verified startup checks
#[verifier::opaque]
pub open spec fn value_edges_ok(g: StepSchema) -> bool {
    &&& g.values@.len() > 0 ==> g.input_form.codec == TensorCodec::Int(WordKindData::U32)
        && g.input_form.shape@.len() == 0 && g.input_form.width == 4
    &&& g.values@.len() > 0 ==> forall|x: int|
        0 <= x < g.edges@.len() && x != g.input ==> !(#[trigger] g.edges@[x]).chains
    &&& forall|k: int| 0 <= k < g.values@.len() ==> kind_apart(g, #[trigger] g.values@[k])
    &&& forall|k: int, k2: int|
        0 <= k < k2 < g.values@.len() ==> two_apart(
            #[trigger] g.values@[k],
            #[trigger] g.values@[k2],
        )
}

/// `value_edges_ok`, decided.
#[allow(clippy::len_zero, reason = "Verus specifies len, which the proof reads")]
pub(super) fn check_value_edges(g: &StepSchema) -> (ok: bool)
    ensures
        ok == value_edges_ok(*g),
{
    proof {
        reveal(value_edges_ok);
    }
    let n = g.values.len();
    if n == 0 {
        return true;
    }
    let one_token_id = matches!(g.input_form.codec, TensorCodec::Int(WordKindData::U32))
        && g.input_form.shape.len() == 0 && g.input_form.width == 4;
    if !one_token_id {
        return false;
    }
    let mut x: usize = 0;
    while x < g.edges.len()
        invariant
            x <= g.edges@.len() && g.values@.len() > 0,
            forall|i: int| 0 <= i < x && i != g.input ==> !(#[trigger] g.edges@[i]).chains,
        decreases g.edges@.len() - x,
    {
        if x != g.input && g.edges[x].chains {
            assert(!value_edges_ok(*g)) by {
                reveal(value_edges_ok);
                assert(g.edges@[x as int].chains);
            }
            return false;
        }
        x += 1;
    }
    let mut k: usize = 0;
    while k < n
        invariant
            k <= n == g.values@.len(),
            forall|i: int| 0 <= i < k ==> kind_apart(*g, #[trigger] g.values@[i]),
            forall|i: int, j: int|
                0 <= i < j < k ==> two_apart(#[trigger] g.values@[i], #[trigger] g.values@[j]),
        decreases n - k,
    {
        let a = &g.values[k];
        if a.id == g.load_edge || a.stage == g.load_stage || a.stage == g.rule.stage || a.stage
            == g.rule.input_stage || a.stage == g.rule.first_stage || a.tokens == 0 || a.first
            > u32::MAX - a.tokens {
            assert(!value_edges_ok(*g)) by {
                reveal(value_edges_ok);
                assert(!kind_apart(*g, g.values@[k as int]));
            }
            return false;
        }
        let mut x: usize = 0;
        while x < g.edges.len()
            invariant
                x <= g.edges@.len() && k < g.values@.len() && *a == g.values@[k as int],
                forall|i: int| 0 <= i < x ==> (#[trigger] g.edges@[i]).id != a.id,
            decreases g.edges@.len() - x,
        {
            if g.edges[x].id == a.id {
                assert(!value_edges_ok(*g)) by {
                    reveal(value_edges_ok);
                    assert(!kind_apart(*g, g.values@[k as int]));
                }
                return false;
            }
            x += 1;
        }
        assert(kind_apart(*g, g.values@[k as int]));
        let mut i: usize = 0;
        while i < k
            invariant
                i <= k < g.values@.len() && *a == g.values@[k as int],
                kind_apart(*g, *a),
                forall|j: int| 0 <= j < k ==> kind_apart(*g, #[trigger] g.values@[j]),
                forall|j: int| 0 <= j < i ==> two_apart(#[trigger] g.values@[j], *a),
            decreases k - i,
        {
            let b = &g.values[i];
            assert(kind_apart(*g, g.values@[i as int]));
            if a.id == b.id || a.stage == b.stage || !(a.first + a.tokens <= b.first || b.first
                + b.tokens <= a.first) {
                assert(!value_edges_ok(*g)) by {
                    reveal(value_edges_ok);
                    assert(!two_apart(g.values@[i as int], g.values@[k as int]));
                }
                return false;
            }
            i += 1;
        }
        k += 1;
    }
    true
}

/// No edge of the schema is the edge of a kind of value.
pub(super) proof fn lemma_edge_no_value(g: StepSchema, kk: int)
    requires
        value_edges_ok(g),
        0 <= kk < g.edges@.len(),
    ensures
        !is_value_kind_edge(g, edge(g, kk)),
{
    reveal(value_edges_ok);
    if is_value_kind_edge(g, edge(g, kk)) {
        let k = choose|k: int|
            0 <= k < g.values@.len() && EdgeId((#[trigger] g.values@[k]).id as nat) == edge(g, kk);
        assert(kind_apart(g, g.values@[k]));
        assert(g.edges@[kk].id != g.values@[k].id);
    }
}

/// The load edge is not the edge of a kind of value.
pub(super) proof fn lemma_load_no_value(g: StepSchema)
    requires
        schema_ok(g),
    ensures
        !is_value_kind_edge(g, EdgeId(g.load_edge as nat)),
{
    reveal(value_edges_ok);
}

/// A schema without a kind of value has none in its links.
pub(crate) proof fn lemma_kinds_none(g: StepSchema)
    requires
        g.values@.len() == 0,
    ensures
        schema_links(g).values.len() == 0,
{
    lemma_link_kinds(g);
}

/// The schema's kinds, as the links have them.
pub proof fn lemma_link_kinds(g: StepSchema)
    ensures
        schema_links(g).values == g.links() && g.links().len() == g.values@.len(),
{
    reveal(schema_links);
}

// ---------------------------------------------------------------- The steps that hold a value
/// The last step of the lines `t` that holds the value of kind `k` and number `n`.
pub closed spec fn holder_in(t: Seq<StepLine>, k: nat, n: nat) -> Option<StepId>
    decreases t.len(),
{
    if t.len() == 0 {
        None
    } else if t.last().value matches Some(v) && v.kind == k && v.number == n {
        Some(StepId((t.len() - 1) as nat))
    } else {
        holder_in(t.drop_last(), k, n)
    }
}

/// The step that `holder_in` names holds that value.
pub(super) proof fn lemma_holder(t: Seq<StepLine>, k: nat, n: nat)
    ensures
        holder_in(t, k, n) matches Some(e) ==> e.0 < t.len() && (t[e.0 as int].value matches Some(v)
            && v.kind == k && v.number == n),
    decreases t.len(),
{
    if t.len() > 0 && !(t.last().value matches Some(v) && v.kind == k && v.number == n) {
        lemma_holder(t.drop_last(), k, n);
    }
}

/// Steps that hold no value do not change which step holds a value.
pub(super) proof fn lemma_holder_later(t: Seq<StepLine>, t2: Seq<StepLine>, k: nat, n: nat)
    requires
        t.is_prefix_of(t2),
        forall|i: int| t.len() <= i < t2.len() ==> (#[trigger] t2[i]).value is None,
    ensures
        holder_in(t2, k, n) == holder_in(t, k, n),
    decreases t2.len(),
{
    if t2.len() == t.len() {
        assert(t2 =~= t);
    } else {
        assert(t =~= t2.drop_last().subrange(0, t.len() as int));
        lemma_holder_later(t, t2.drop_last(), k, n);
    }
}

/// Two lists of lines with the same values have the same holders.
pub(super) proof fn lemma_holder_same(t: Seq<StepLine>, t2: Seq<StepLine>, k: nat, n: nat)
    requires
        t.len() == t2.len(),
        forall|i: int| 0 <= i < t.len() ==> (#[trigger] t2[i]).value == t[i].value,
    ensures
        holder_in(t2, k, n) == holder_in(t, k, n),
    decreases t.len(),
{
    if t.len() > 0 {
        assert(t2[t.len() - 1].value == t[t.len() - 1].value);
        assert forall|i: int| 0 <= i < t.drop_last().len() implies (
        #[trigger] t2.drop_last()[i]).value == t.drop_last()[i].value by {
            assert(t2[i].value == t[i].value);
        }
        lemma_holder_same(t.drop_last(), t2.drop_last(), k, n);
    }
}

/// Which step's value each unit holds, according to the list.
pub closed spec fn steps_by_unit(list: Seq<ValueHolder>) -> Map<(nat, nat), StepId>
    decreases list.len(),
{
    if list.len() == 0 {
        Map::empty()
    } else {
        steps_by_unit(list.drop_last()).insert(
            (list.last().kind as nat, list.last().unit as nat),
            StepId(list.last().step as nat),
        )
    }
}

/// **Each entry of the list names the last step that holds its value**, and no two are at one unit.
/// If a value has no entry, no input token may be linked to it.
#[verifier::opaque]
pub(super) open spec fn valued_right(list: Seq<ValueHolder>, t: LineageLog) -> bool {
    &&& units_apart(list)
    &&& forall|i: int|
        0 <= i < list.len() ==> holder_in(
            t.steps,
            (#[trigger] list[i]).kind as nat,
            list[i].number as nat,
        ) == Some(StepId(list[i].step as nat))
}

/// Registering a request changes no step, so the list stays right.
pub(super) proof fn lemma_valued_register(
    list: Seq<ValueHolder>,
    t: LineageLog,
    q: ReqId,
    rl: ReqLine,
)
    requires
        valued_right(list, t),
    ensures
        valued_right(
            list,
            register_req(t, q, rl.tokens, rl.input, rl.resolved_seed, rl.aux_inputs, rl.delivered),
        ),
{
    reveal(valued_right);
}

// ---------------------------------------------------------------- What a number names
/// Number `n` names the bytes `data`.
// verus-lint: allow(no-new-open-spec): one entry of a map
pub open spec fn names_one(known: Map<nat, TensorDataV>, n: nat, data: TensorDataV) -> bool {
    known.contains_key(n) && known[n] == data
}

/// The auxiliary inputs of a request are what its numbers name.
#[verifier::opaque]
pub open spec fn names_say(
    known: Map<nat, TensorDataV>,
    aux_inputs: Map<(nat, nat), TensorDataV>,
) -> bool {
    forall|at: (nat, nat)| #[trigger]
        aux_inputs.contains_key(at) ==> names_one(known, at.1, aux_inputs[at])
}

/// The auxiliary inputs of a request that has none are what its numbers name.
pub proof fn lemma_names_none(known: Map<nat, TensorDataV>)
    ensures
        names_say(known, Map::empty()),
{
    reveal(names_say);
}

/// **Every value that a step holds, and every auxiliary input of a request, is what its number
/// names.**
#[verifier::opaque]
pub(super) open spec fn names_right(known: Map<nat, TensorDataV>, t: LineageLog) -> bool {
    &&& forall|s: StepId|
        s.0 < t.steps.len() ==> ((#[trigger] line(t.steps, s)).value matches Some(v) ==> names_one(
            known,
            v.number,
            v.data,
        ))
    &&& forall|q: ReqId| #[trigger]
        t.reqs.contains_key(q) ==> names_say(known, t.reqs[q].aux_inputs)
}

/// The number of `v` names its bytes.
// verus-lint: allow(no-new-open-spec): one entry of a map
pub open spec fn one_named(v: AuxiliaryInput, known: Map<nat, TensorDataV>) -> bool {
    names_one(known, v.value.value_number(), v.value.spec_data())
}

/// The auxiliary inputs of one request that is not over.
pub(super) struct RequestAuxiliaryInputs {
    pub(super) req: ReqId,
    /// The auxiliary inputs, in the order in which they stand in its prompt.
    pub(super) values: Vec<AuxiliaryInput>,
    /// The tokens of its prompt as they came in. The session's own input tokens are their keys. The
    /// two are compared where the tokens are used (`StepSchema::says`).
    pub(super) token_ids: Vec<u8>,
}

/// The number of each auxiliary input of a request that is not over names its bytes.
#[verifier::opaque]
pub(super) open spec fn aux_inputs_named(
    b: Seq<RequestAuxiliaryInputs>,
    known: Map<nat, TensorDataV>,
) -> bool {
    forall|i: int, j: int|
        0 <= i < b.len() && 0 <= j < b[i].values@.len() ==> one_named(
            #[trigger] b[i].values@[j],
            known,
        )
}

/// If each number of a list names its bytes, the list's map agrees with what the numbers name.
proof fn lemma_named_say(vs: Seq<AuxiliaryInput>, known: Map<nat, TensorDataV>)
    requires
        forall|j: int| 0 <= j < vs.len() ==> one_named(#[trigger] vs[j], known),
    ensures
        names_say(known, named_by(vs)),
    decreases vs.len(),
{
    reveal(names_say);
    if vs.len() > 0 {
        assert forall|j: int| 0 <= j < vs.drop_last().len() implies one_named(
            #[trigger] vs.drop_last()[j],
            known,
        ) by {
            assert(one_named(vs[j], known));
        }
        lemma_named_say(vs.drop_last(), known);
        assert(one_named(vs[vs.len() - 1], known));
    }
}

/// The auxiliary inputs of a new request agree with what every step holds.
pub(super) proof fn lemma_names_alike(
    known: Map<nat, TensorDataV>,
    t: LineageLog,
    aux_inputs: Map<(nat, nat), TensorDataV>,
)
    requires
        names_right(known, t) && names_say(known, aux_inputs),
    ensures
        held_alike(t, aux_inputs),
{
    reveal(names_right);
    reveal(names_say);
    reveal(held_alike);
    assert forall|s: StepId| s.0 < t.steps.len() implies ((#[trigger] line(
        t.steps,
        s,
    )).value matches Some(v) ==> aux_inputs.contains_key((v.kind, v.number)) ==> aux_inputs[(
        v.kind,
        v.number,
    )] == v.data) by {
        if let Some(v) = line(t.steps, s).value {
            if aux_inputs.contains_key((v.kind, v.number)) {
                assert(names_one(known, v.number, v.data) && names_one(
                    known,
                    v.number,
                    aux_inputs[(v.kind, v.number)],
                ));
            }
        }
    }
}

/// What a new step holds agrees with the auxiliary inputs of every request.
pub(super) proof fn lemma_name_alike(
    known: Map<nat, TensorDataV>,
    t: LineageLog,
    at: (nat, nat),
    data: TensorDataV,
)
    requires
        names_right(known, t) && names_one(known, at.1, data),
    ensures
        named_alike(t, at, data),
{
    reveal(names_right);
    reveal(names_say);
    reveal(named_alike);
    assert forall|q: ReqId| #[trigger]
        t.reqs.contains_key(q) && t.reqs[q].aux_inputs.contains_key(
            at,
        ) implies t.reqs[q].aux_inputs[at] == data by {
        assert(names_one(known, at.1, t.reqs[q].aux_inputs[at]));
    }
}

/// Registering a request keeps `names_right`.
pub(super) proof fn lemma_names_register(
    known: Map<nat, TensorDataV>,
    t: LineageLog,
    q: ReqId,
    rl: ReqLine,
)
    requires
        names_right(known, t) && names_say(known, rl.aux_inputs),
    ensures
        names_right(
            known,
            register_req(t, q, rl.tokens, rl.input, rl.resolved_seed, rl.aux_inputs, rl.delivered),
        ),
{
    reveal(names_right);
    let t2 = register_req(t, q, rl.tokens, rl.input, rl.resolved_seed, rl.aux_inputs, rl.delivered);
    assert forall|s: StepId| s.0 < t2.steps.len() implies ((#[trigger] line(
        t2.steps,
        s,
    )).value matches Some(v) ==> names_one(known, v.number, v.data)) by {
        assert(line(t2.steps, s) == line(t.steps, s));
    }
}

/// A new session holds no value.
pub(super) proof fn lemma_values_open(g: StepSchema)
    requires
        schema_ok(g),
    ensures
        values_right(load_step_graph(g), schema_links(g), first_record()),
        valued_right(Seq::empty(), first_record()),
{
    reveal(valued_right);
    lemma_apart_none();
    let (d, l, t) = (load_step_graph(g), schema_links(g), first_record());
    reveal(schema_links);
    reveal(values_right);
    assert(values_linked(d, l, t)) by {
        reveal(values_linked);
        assert forall|s: StepId, k: int|
            s.0 < d.steps.len() && 0 <= k < l.values.len() implies #[trigger] reads_right(
            d,
            l,
            t,
            s,
            k,
        ) by {
            assert(line(t.steps, s).token is None && parent(d, s, l.values[k].edge) is None);
        }
        lemma_link_kinds(g);
        assert forall|k: int| 0 <= k < l.values.len() implies d.steps[0].stage != (
        #[trigger] l.values[k]).stage by {
            reveal(value_edges_ok);
            assert(kind_apart(g, g.values@[k]));
            assert(g.links()[k] == g.values@[k].link());
        }
    }
    assert(groups_right(d, l, t)) by {
        reveal(groups_right);
    }
    assert(fed_plain(l, t)) by {
        reveal(fed_plain);
    }
    assert(reqs_keyed(l.values, t)) by {
        reveal(reqs_keyed);
    }
    assert(equal_numbers_equal_bytes(t)) by {
        reveal(equal_numbers_equal_bytes);
    }
}

impl Lineage {
    /// The step that holds the value of kind `k` and number `n`: the last one that was linked for
    /// it.
    pub closed spec fn holder(&self, k: nat, n: nat) -> Option<StepId> {
        holder_in(self.known_requests().steps, k, n)
    }

    /// The ledger that gives the numbers of the session's requests.
    // verus-lint: allow(no-new-open-spec): one field of the graph, which no turn of a session changes
    pub open spec fn ledger(&self) -> Loc {
        self.schema().numbers.id()
    }

    /// **The session learns what a number names**, from `v`, which carries the ledger's fact of it.
    fn learn_name(&mut self, v: &Named)
        requires
            old(self).inv() && v.ledger() == old(self).ledger(),
        ensures
            final(self).inv() && final(self).ledger() == old(self).ledger()
                && final(self).step_in_unit() == old(self).step_in_unit(),
            names_one(final(self).names(), v.value_number(), v.spec_data()) && old(
                self,
            ).names().submap_of(final(self).names()),
            final(self).same_run(*old(self)) && final(self).slots == old(self).slots
                && final(self).claimed == old(self).claimed,
    {
        let Tracked(fact) = v.fact();
        proof {
            self.known.borrow_mut().combine_points_to(fact);
            lemma_names_more(
                old(self).known@@,
                self.known@@,
                self.known_requests@,
                self.aux_inputs@,
            );
        }
    }

    /// **The session learns what the numbers of a request name**, before it registers it.
    pub fn learn_names(&mut self, vs: &[AuxiliaryInput])
        requires
            old(self).inv(),
            forall|i: int|
                0 <= i < vs@.len() ==> (#[trigger] vs@[i]).value.ledger() == old(self).ledger(),
        ensures
            final(self).inv() && final(self).ledger() == old(self).ledger()
                && final(self).step_in_unit() == old(self).step_in_unit(),
            names_say(final(self).names(), named_by(vs@)) && forall|j: int|
                0 <= j < vs@.len() ==> one_named(#[trigger] vs@[j], final(self).names()),
            final(self).same_run(*old(self)) && final(self).all_steps_unchanged(*old(self))
                && final(self).no_old_step_unclaimed(*old(self)),
    {
        proof {
            self.lemma_keeps_self();
        }
        let mut i: usize = 0;
        while i < vs.len()
            invariant
                i <= vs@.len(),
                self.inv() && self.ledger() == old(self).ledger() && self.step_in_unit() == old(
                    self,
                ).step_in_unit(),
                forall|x: int|
                    0 <= x < vs@.len() ==> (#[trigger] vs@[x]).value.ledger() == old(self).ledger(),
                forall|j: int| 0 <= j < i ==> one_named(#[trigger] vs@[j], self.names()),
                self.same_run(*old(self)) && self.slots == old(self).slots && self.claimed == old(
                    self,
                ).claimed,
            decreases vs@.len() - i,
        {
            let ghost was = self.names();
            self.learn_name(&vs[i].value);
            proof {
                assert forall|j: int| 0 <= j < i implies one_named(
                    #[trigger] vs@[j],
                    self.names(),
                ) by {
                    assert(one_named(vs@[j], was));
                }
            }
            i += 1;
        }
        proof {
            lemma_named_say(vs@, self.names());
            self.lemma_keeps_self();
            Lineage::lemma_keeps(*self, *old(self), *self);
            Lineage::lemma_freed_slots(*old(self), *self, old(self).step_graph().steps.len());
        }
    }

    /// **The session keeps the auxiliary inputs of request `q`**, and the tokens of its prompt,
    /// until it is over ([`Self::release_aux_inputs`]).
    pub fn keep_aux_inputs(&mut self, q: ReqId, vs: Vec<AuxiliaryInput>, token_ids: Vec<u8>)
        requires
            old(self).inv() && forall|j: int|
                0 <= j < vs@.len() ==> one_named(#[trigger] vs@[j], old(self).names()),
        ensures
            final(self).inv() && final(self).ledger() == old(self).ledger()
                && final(self).step_in_unit() == old(self).step_in_unit(),
            final(self).same_run(*old(self)) && final(self).all_steps_unchanged(*old(self))
                && final(self).no_old_step_unclaimed(*old(self)),
    {
        proof {
            self.lemma_keeps_self();
        }
        if vs.is_empty() {
            proof {
                Lineage::lemma_freed_slots(*old(self), *self, old(self).step_graph().steps.len());
            }
            return;
        }
        let mut j: usize = 0;
        while j < vs.len()
            decreases vs@.len() - j,
        {
            self.schema.numbers.kept(&vs[j].value);
            j += 1;
        }
        self.aux_inputs.push(RequestAuxiliaryInputs { req: q, values: vs, token_ids });
        proof {
            Lineage::lemma_freed_slots(*old(self), *self, old(self).step_graph().steps.len());
            assert(aux_inputs_named(self.aux_inputs@, self.known@@)) by {
                reveal(aux_inputs_named);
                let k = self.aux_inputs@.len() - 1;
                assert forall|i: int, j: int|
                    0 <= i < self.aux_inputs@.len() && 0 <= j
                        < self.aux_inputs@[i].values@.len() implies one_named(
                    #[trigger] self.aux_inputs@[i].values@[j],
                    self.known@@,
                ) by {
                    if i < k {
                        assert(self.aux_inputs@[i] == old(self).aux_inputs@[i]);
                    } else {
                        assert(self.aux_inputs@[i].values@ == vs@);
                    }
                }
            }
        }
    }

    /// Request `q` is over: its auxiliary inputs are let go. Values that units hold stay there, for
    /// the next request that has them.
    pub fn release_aux_inputs(&mut self, q: ReqId)
        requires
            old(self).inv(),
        ensures
            final(self).inv() && final(self).ledger() == old(self).ledger()
                && final(self).step_in_unit() == old(self).step_in_unit(),
            final(self).same_run(*old(self)) && final(self).all_steps_unchanged(*old(self))
                && final(self).no_old_step_unclaimed(*old(self)),
    {
        proof {
            self.lemma_keeps_self();
        }
        let mut i: usize = 0;
        while i < self.aux_inputs.len()
            invariant
                i <= self.aux_inputs@.len(),
                self.inv() && *self == *old(self) && self.all_steps_unchanged(*old(self)),
            decreases self.aux_inputs@.len() - i,
        {
            if self.aux_inputs[i].req.0 == q.0 {
                let gone = self.aux_inputs.remove(i);
                let mut j: usize = 0;
                while j < gone.values.len()
                    decreases gone.values@.len() - j,
                {
                    self.schema.numbers.over(&gone.values[j].value);
                    j += 1;
                }
                proof {
                    assert(aux_inputs_named(self.aux_inputs@, self.known@@)) by {
                        reveal(aux_inputs_named);
                        assert forall|x: int, j: int|
                            0 <= x < self.aux_inputs@.len() && 0 <= j
                                < self.aux_inputs@[x].values@.len() implies one_named(
                            #[trigger] self.aux_inputs@[x].values@[j],
                            self.known@@,
                        ) by {
                            let y = if x < i {
                                x
                            } else {
                                x + 1
                            };
                            assert(self.aux_inputs@[x] == old(self).aux_inputs@[y]);
                        }
                    }
                    Lineage::lemma_freed_slots(
                        *old(self),
                        *self,
                        old(self).step_graph().steps.len(),
                    );
                }
                return;
            }
            i += 1;
        }
        proof {
            Lineage::lemma_freed_slots(*old(self), *self, old(self).step_graph().steps.len());
        }
    }

    /// The requests whose auxiliary inputs are kept.
    pub fn requests_with_aux_inputs(&self) -> (v: Vec<ReqId>) {
        let mut out: Vec<ReqId> = Vec::with_capacity(self.aux_inputs.len());
        let mut i: usize = 0;
        while i < self.aux_inputs.len()
            decreases self.aux_inputs@.len() - i,
        {
            out.push(ReqId(self.aux_inputs[i].req.0));
            i += 1;
        }
        out
    }

    /// The tokens of the prompt of request `q`, as they came in ([`Self::keep_aux_inputs`]).
    /// `None`: the request is over, or has no auxiliary input, and then its keys are its tokens.
    /// Nothing is promised here about the tokens: a caller compares them with the keys.
    pub fn aux_input_prompt_token_ids(&self, q: ReqId) -> Option<&Vec<u8>> {
        let mut i: usize = 0;
        while i < self.aux_inputs.len()
            decreases self.aux_inputs@.len() - i,
        {
            if self.aux_inputs[i].req.0 == q.0 {
                return Some(&self.aux_inputs[i].token_ids);
            }
            i += 1;
        }
        None
    }

    /// The auxiliary inputs of request `q`, in the order of its prompt. `None`: it is over, or has
    /// none.
    pub fn aux_inputs_of(&self, q: ReqId) -> (r: Option<&Vec<AuxiliaryInput>>)
        requires
            self.inv(),
        ensures
            r matches Some(vs) ==> forall|j: int|
                0 <= j < vs@.len() ==> one_named(#[trigger] vs@[j], self.names()),
    {
        let mut i: usize = 0;
        while i < self.aux_inputs.len()
            invariant
                i <= self.aux_inputs@.len() && self.inv(),
            decreases self.aux_inputs@.len() - i,
        {
            if self.aux_inputs[i].req.0 == q.0 {
                proof {
                    reveal(aux_inputs_named);
                }
                return Some(&self.aux_inputs[i].values);
            }
            i += 1;
        }
        None
    }

    /// Some unit holds the value of kind `k` and number `n`.
    pub closed spec fn has_unit(&self, k: nat, n: nat) -> bool {
        exists|i: int|
            0 <= i < self.valued@.len() && (#[trigger] self.valued@[i]).kind == k
                && self.valued@[i].number == n
    }

    /// The step that holds the value of number `number`, if an input token may be linked to one.
    /// `None`: no unit holds it.
    pub fn value_step(&self, kind: usize, number: u32) -> (s: Option<usize>)
        requires
            self.inv(),
        ensures
            s matches Some(s) ==> self.holder(kind as nat, number as nat) == Some(StepId(s as nat))
                && s < self.step_graph().steps.len(),
            s is None ==> !self.has_unit(kind as nat, number as nat),
    {
        let mut i: usize = 0;
        while i < self.valued.len()
            invariant
                i <= self.valued@.len(),
                self.inv(),
                forall|x: int|
                    0 <= x < i ==> !((#[trigger] self.valued@[x]).kind == kind
                        && self.valued@[x].number == number),
            decreases self.valued@.len() - i,
        {
            let v = self.valued[i];
            if v.kind == kind && v.number == number {
                proof {
                    reveal(valued_right);
                    assert(self.valued@[i as int] == v);
                    lemma_holder(self.known_requests@.steps, kind as nat, number as nat);
                    record::lemma_record_len(
                        self.slots@,
                        self.known_requests@,
                        self.step_graph@,
                        self.schema,
                    );
                }
                return Some(v.step);
            }
            i += 1;
        }
        None
    }

    /// The unit that holds the value of number `number`, and the step that left it there.
    pub fn value_unit(&self, kind: usize, number: u32) -> (r: Option<(u32, usize)>)
        requires
            self.inv(),
        ensures
            r matches Some((u, s)) ==> self.holder(kind as nat, number as nat) == Some(
                StepId(s as nat),
            ) && s < self.step_graph().steps.len(),
            r matches Some((u, s)) ==> self.step_in_unit().contains_key((kind as nat, u as nat))
                && self.step_in_unit()[(kind as nat, u as nat)] == StepId(s as nat),
    {
        let mut i: usize = 0;
        while i < self.valued.len()
            invariant
                i <= self.valued@.len(),
                self.inv(),
            decreases self.valued@.len() - i,
        {
            let v = self.valued[i];
            if v.kind == kind && v.number == number {
                proof {
                    reveal(valued_right);
                    assert(self.valued@[i as int] == v);
                    lemma_unit_at(self.valued@, i as int);
                    lemma_holder(self.known_requests@.steps, kind as nat, number as nat);
                    record::lemma_record_len(
                        self.slots@,
                        self.known_requests@,
                        self.step_graph@,
                        self.schema,
                    );
                }
                return Some((v.unit, v.step));
            }
            i += 1;
        }
        None
    }

    /// The values that the units hold, the one computed first at the front.
    pub fn values_held(&self) -> &[ValueHolder] {
        self.valued.as_slice()
    }

    /// The run is that of `old`, but for what the units hold.
    spec fn same_steps_but_units(&self, old: Lineage) -> bool {
        self.name() == old.name() && self.number() == old.number() && self.schema() == old.schema()
            && self.step_graph() == old.step_graph() && self.next_req() == old.next_req()
            && self.requests() == old.requests() && self.known_requests() == old.known_requests()
            && self.learned() == old.learned()
    }

    /// Lets go the value that unit `unit` holds: no further input token is linked to it.
    fn clear_unit(&mut self, kind: usize, unit: u32)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).same_steps_but_units(*old(self)) && final(self).all_steps_unchanged(
                *old(self),
            ) && final(self).no_old_step_unclaimed(*old(self)) && final(self).names() == old(
                self,
            ).names() && final(self).ledger() == old(self).ledger(),
            final(self).steps == old(self).steps && final(self).given == old(self).given,
            forall|n: nat| #[trigger]
                final(self).holder(kind as nat, n) == old(self).holder(kind as nat, n),
            forall|i: int|
                0 <= i < final(self).valued@.len() ==> !((#[trigger] final(self).valued@[i]).kind
                    == kind && final(self).valued@[i].unit == unit),
            steps_by_unit(final(self).valued@) == steps_by_unit(old(self).valued@).remove(
                (kind as nat, unit as nat),
            ),
            forall|n: nat| #[trigger]
                final(self).has_unit(kind as nat, n) ==> old(self).has_unit(kind as nat, n),
            forall|i: int|
                0 <= i < final(self).valued@.len() ==> old(self).valued@.contains(
                    #[trigger] final(self).valued@[i],
                ),
    {
        let mut left: Vec<ValueHolder> = Vec::with_capacity(self.valued.len());
        let mut i: usize = 0;
        proof {
            reveal(valued_right);
            lemma_cleared_none(self.valued@, kind, unit);
        }
        while i < self.valued.len()
            invariant
                i <= self.valued@.len(),
                *self == *old(self) && self.inv() && units_apart(self.valued@),
                cleared(self.valued@, left@, i as int, kind, unit),
            decreases self.valued@.len() - i,
        {
            let v = self.valued[i];
            proof {
                lemma_cleared_next(self.valued@, left@, i as int, kind, unit);
            }
            if v.kind != kind || v.unit != unit {
                left.push(v);
            }
            i += 1;
        }
        proof {
            lemma_cleared_all(self.valued@, left@, kind, unit, self.known_requests@);
        }
        self.valued = left;
        proof {
            Lineage::lemma_freed_slots(*old(self), *self, old(self).step_graph().steps.len());
        }
    }

    /// The step graph with one more step, which holds a value of kind `kind`: it follows the load
    /// step alone, and is computed alone.
    pub closed spec fn step_graph_with_value(&self, kind: int) -> StepGraph {
        StepGraph {
            steps: self.step_graph().steps.push(
                Step {
                    stage: StageId(self.schema().values@[kind].stage as nat),
                    parents: IMap::empty().insert(
                        EdgeId(self.schema().load_edge as nat),
                        StepId(0),
                    ),
                    last: StepId(self.step_graph().steps.len()),
                },
            ),
            ..self.step_graph()
        }
    }

    /// The line of a step that holds the value `v`.
    // verus-lint: allow(no-new-open-spec): what the run's leaves are read off
    pub open spec fn value_line(&self, v: HeldValue) -> StepLine {
        StepLine {
            req: None,
            token: None,
            fed: false,
            took: None,
            base: StepId(self.step_graph().steps.len()),
            value: Some(v),
        }
    }

    /// `self` is `old` with one more step, which holds `v` and leaves it in unit `unit`.
    pub closed spec fn value_linked(&self, old: Lineage, v: HeldValue, unit: nat) -> bool {
        &&& self.name() == old.name() && self.number() == old.number() && self.schema()
            == old.schema() && self.next_req() == old.next_req() && self.learned() == old.learned()
        &&& self.step_graph() == old.step_graph_with_value(v.kind as int)
            && self.known_requests().reqs == old.known_requests().reqs
        &&& self.known_requests().steps == old.known_requests().steps.push(old.value_line(v))
            && self.requests().steps == old.requests().steps.push(old.value_line(v))
        &&& self.all_steps_unchanged(old) && self.no_old_step_unclaimed(old)
        &&& self.holder(v.kind, v.number) == Some(StepId(old.step_graph().steps.len()))
        &&& self.step_in_unit() == old.step_in_unit().insert(
            (v.kind, unit),
            StepId(old.step_graph().steps.len()),
        )
        &&& self.names() == old.names() && self.ledger() == old.ledger()
    }

    /// **Links a step that computes the value of number `number`, whose bytes are `data`.** The
    /// step is of no request: each request that has these bytes as an auxiliary input may link its
    /// input tokens to it. The number names these bytes (`learn_names`), so they are those of every
    /// request that has it. The step leaves the value in unit `unit`, and what was there is let go.
    /// `Err`: there is no such kind, some unit holds the value already, or the step's number is
    /// past what the host counts. Then nothing changed.
    pub fn link_value(
        &mut self,
        kind: usize,
        number: u32,
        unit: u32,
        Ghost(data): Ghost<TensorDataV>,
    ) -> (r: Result<usize, CallRefusal>)
        requires
            old(self).inv(),
            names_one(old(self).names(), number as nat, data),
        ensures
            final(self).inv(),
            match r {
                Ok(s) => s == old(self).step_graph().steps.len() && kind < old(
                    self,
                ).schema().values@.len() && final(self).value_linked(
                    *old(self),
                    HeldValue { kind: kind as nat, number: number as nat, data },
                    unit as nat,
                ),
                Err(_) => *final(self) == *old(self),
            },
    {
        if kind >= self.schema.values.len() {
            return Err(CallRefusal::OutOfRange);
        }
        let Some(n) = self.steps else {
            return Err(CallRefusal::Full);
        };
        if n == usize::MAX {
            return Err(CallRefusal::Full);
        }
        if self.value_step(kind, number).is_some() {
            return Err(CallRefusal::BadBinding);
        }
        self.clear_unit(kind, unit);
        let ghost cleared = *self;
        let ghost v = HeldValue { kind: kind as nat, number: number as nat, data };
        let ghost (d, t, a) = (
            self.step_graph_with_value(kind as int),
            self.known_requests@,
            self.given@,
        );
        self.steps = Some(n + 1);
        self.step_graph = Ghost(d);
        self.known_requests = Ghost(
            LineageLog { steps: t.steps.push(old(self).value_line(v)), ..t },
        );
        self.given = Ghost(a.push(old(self).value_line(v)));
        self.valued.push(ValueHolder { kind, number, step: n, unit });
        proof {
            let x = ValueHolder { kind, number, step: n, unit };
            assert(!cleared.has_unit(kind as nat, number as nat));
            cleared.lemma_value_added(*self, v, x);
            cleared.lemma_added_value_linked(*old(self), *self, v, x);
        }
        Ok(n)
    }

    // ------------------------------------------------------------ What a link adds
    /// The key of the input token that new step `j` takes in, if it is one of a prompt.
    // verus-lint: allow(no-new-open-spec): one row of the link's input
    pub open spec fn key_new(&self, l: StepsToLink, j: int) -> Option<nat> {
        match l.take {
            LinkInputs::Input { root, lo, hi } => Some(
                keys::token_id_in(
                    record::input_token_at(self.schema(), self.fact_of(*root).input, lo + j),
                ),
            ),
            _ => None,
        }
    }

    /// How many of the link's steps after new step `j` are computed together with it.
    // verus-lint: allow(no-new-open-spec): read off the row's key
    pub open spec fn group_steps_after_new(&self, l: StepsToLink, j: int) -> nat {
        match self.key_new(l, j) {
            Some(x) => keys::input_tokens_computed_after(self.schema().links(), x),
            None => 0,
        }
    }

    /// The step that holds the value of kind `k` which new step `j` reads.
    // verus-lint: allow(no-new-open-spec): read off the row's key
    pub open spec fn value_step_read_by_new(&self, l: StepsToLink, j: int, k: int) -> Option<
        StepId,
    > {
        match self.key_new(l, j) {
            Some(x) => match keys::number_of(self.schema().links(), x, k) {
                Some(n) => self.holder(k as nat, n),
                None => None,
            },
            None => None,
        }
    }

    /// New step `j` reads a value of kind `k`, whose edge is `e`.
    // verus-lint: allow(no-new-open-spec): the clause of linked_parents
    pub open spec fn reads_on(&self, l: StepsToLink, j: int, k: int, e: EdgeId) -> bool {
        0 <= k < self.schema().values@.len() && self.schema().links()[k].edge == e
            && self.value_step_read_by_new(l, j, k) is Some
    }

    /// The parents of new step `j`: those on the graph's edges, the load step, and on the edge of
    /// each kind of value the step that holds the value that its input token reads.
    pub closed spec fn linked_parents(&self, l: StepsToLink, j: int) -> IMap<EdgeId, StepId> {
        let base = self.parents_after(l, j, l.parents@.len()).insert(
            EdgeId(self.schema().load_edge as nat),
            StepId(0),
        );
        if self.schema().values@.len() == 0 {
            base
        } else {
            IMap::new(
                |e: EdgeId|
                    if is_value_kind_edge(self.schema(), e) {
                        exists|k: int| #[trigger] self.reads_on(l, j, k, e)
                    } else {
                        base.contains_key(e)
                    },
                |e: EdgeId|
                    if is_value_kind_edge(self.schema(), e) {
                        self.value_step_read_by_new(
                            l,
                            j,
                            choose|k: int| #[trigger] self.reads_on(l, j, k, e),
                        )->0
                    } else {
                        base[e]
                    },
            )
        }
    }

    /// On an edge that belongs to no kind, a new step has the parent that it has without the
    /// values; and a step that holds a value for it is an earlier step.
    pub(super) proof fn lemma_linked_parent(&self, l: StepsToLink, j: int, e: EdgeId)
        ensures
            !is_value_kind_edge(self.schema(), e) ==> ({
                let base = self.parents_after(l, j, l.parents@.len()).insert(
                    EdgeId(self.schema().load_edge as nat),
                    StepId(0),
                );
                self.linked_parents(l, j).contains_key(e) == base.contains_key(e) && (
                base.contains_key(e) ==> self.linked_parents(l, j)[e] == base[e])
            }),
            is_value_kind_edge(self.schema(), e) && self.linked_parents(l, j).contains_key(e)
                ==> self.linked_parents(l, j)[e].0 < self.known_requests().steps.len() && exists|
                k: int,
            | #[trigger]
                self.reads_on(l, j, k, e) && self.value_step_read_by_new(l, j, k) == Some(
                    self.linked_parents(l, j)[e],
                ),
    {
        if is_value_kind_edge(self.schema(), e) && self.linked_parents(l, j).contains_key(e) {
            let k = choose|k: int| #[trigger] self.reads_on(l, j, k, e);
            assert(self.reads_on(l, j, k, e));
            let n = keys::number_of(self.schema().links(), self.key_new(l, j)->0, k)->0;
            lemma_holder(self.known_requests().steps, k as nat, n);
        }
    }

    /// **Without a kind of value a link adds what it would add without this file**: each new step
    /// is computed alone, and has parents only on the graph's edges and the load edge.
    pub(super) proof fn lemma_no_value_linked(&self, l: StepsToLink)
        requires
            self.schema().values@.len() == 0,
            self.inv(),
        ensures
            steps_lone(self.step_graph_after(l)) && self.step_graph_after(l).group
                == self.step_graph().group,
            forall|j: int| #[trigger] self.group_steps_after_new(l, j) == 0,
    {
        self.lemma_steps_alone();
        let (d, base) = (self.step_graph_after(l), self.step_graph().steps.len());
        assert forall|j: int| #[trigger] self.group_steps_after_new(l, j) == 0 by {
            if let Some(x) = self.key_new(l, j) {
                lemma_no_kind(self.schema().links(), x);
            }
        }
        reveal(steps_lone);
        assert forall|i: int| 0 <= i < d.steps.len() implies (#[trigger] d.steps[i]).last == StepId(
            i as nat,
        ) by {
            if i < base {
                assert(d.steps[i] == self.step_graph().steps[i]);
            } else {
                assert(self.group_steps_after_new(l, i - base) == 0);
            }
        }
    }

    /// The parent of a new step on the edge of a kind of value holds a value of that kind, in the
    /// record after the link.
    pub(super) proof fn lemma_new_value_parent(&self, l: StepsToLink, j: int, e: EdgeId)
        requires
            self.inv(),
            self.live_ok(l),
            shape_ok(self.schema(), l),
            0 <= j < new_steps(self.schema(), l),
            is_value_kind_edge(self.schema(), e),
        ensures
            parent(
                self.step_graph_after(l),
                StepId((self.step_graph().steps.len() + j) as nat),
                e,
            ) matches Some(p) ==> holds_value_for_edge(
                schema_links(self.schema()),
                self.record_after(l),
                e,
                p,
            ),
    {
        let g = self.schema();
        self.lemma_step_graph_after_at(l, j);
        self.lemma_linked_parent(l, j, e);
        lemma_link_kinds(g);
        if self.linked_parents(l, j).contains_key(e) {
            let k = choose|k: int| #[trigger]
                self.reads_on(l, j, k, e) && self.value_step_read_by_new(l, j, k) == Some(
                    self.linked_parents(l, j)[e],
                );
            let n = keys::number_of(g.links(), self.key_new(l, j)->0, k)->0;
            lemma_holder(self.known_requests().steps, k as nat, n);
            lemma_push_all_lines(
                self.known_requests@,
                self.step_graph_after(l),
                input_edge(g)->Some_0,
                self.news(l),
            );
        }
    }

    /// A step that takes in no prompt token reads no value.
    pub(super) proof fn lemma_new_no_value(&self, l: StepsToLink, j: int, e: EdgeId)
        requires
            !(l.take is Input),
            0 <= j < new_steps(self.schema(), l),
            is_value_kind_edge(self.schema(), e),
        ensures
            parent(
                self.step_graph_after(l),
                StepId((self.step_graph().steps.len() + j) as nat),
                e,
            ) is None,
    {
        self.lemma_step_graph_after_at(l, j);
        self.lemma_linked_parent(l, j, e);
    }

    /// **A piece of a prompt is ready for its values**: for each number in its input tokens a step
    /// holds the value, and the piece neither begins nor ends inside a value whose input tokens are
    /// computed together.
    #[verifier::opaque]
    pub open spec fn values_ready(&self, l: StepsToLink) -> bool {
        self.schema().values@.len() > 0 ==> (l.take matches LinkInputs::Input { root, lo, hi } ==> {
            &&& forall|j: int, k: int|
                0 <= j < hi - lo && 0 <= k < self.schema().values@.len()
                    && #[trigger] keys::number_of(
                    self.schema().links(),
                    self.key_new(l, j)->0,
                    k,
                ) is Some ==> self.value_step_read_by_new(l, j, k) is Some
            &&& keys::starts_whole(self.schema().links(), self.key_new(l, 0)->0)
            &&& self.group_steps_after_new(l, hi - lo - 1) == 0
        })
    }

    /// Without a kind of value every piece is ready (`values_ready`).
    pub proof fn lemma_ready_none(&self, l: StepsToLink)
        requires
            self.schema().values@.len() == 0,
        ensures
            self.values_ready(l),
    {
        reveal(Lineage::values_ready);
    }

    /// Tests `values_ready`: nothing without a kind of value, else one look at each input token of
    /// the piece.
    pub(super) fn check_values(&self, l: &StepsToLink) -> (r: Result<(), CallRefusal>)
        requires
            self.inv(),
            self.live_ok(*l),
            shape_ok(self.schema(), *l),
        ensures
            r is Ok ==> self.values_ready(*l),
            r matches Err(why) ==> !(why is Faulted),
    {
        if self.schema.values.is_empty() {
            proof {
                self.lemma_ready_none(*l);
            }
            return Ok(());
        }
        let (root, lo, hi) = match &l.take {
            LinkInputs::Input { root, lo, hi } => (root, lo, hi),
            _ => {
                proof {
                    reveal(Lineage::values_ready);
                }
                return Ok(());
            },
        };
        let Some(token_ids) = self.input_token_ids(root) else {
            return Err(CallRefusal::BadBinding);
        };
        let (from, to) = (*lo as usize, *hi as usize);
        if to > token_ids.len() / 4 {
            return Err(CallRefusal::OutOfRange);
        }
        let mut i = from;
        while i < to
            invariant
                from <= i <= to && to <= token_ids@.len() / 4,
                self.inv() && self.schema().values@.len() > 0,
                forall|j: int|
                    from <= j < i ==> #[trigger] self.input_token_ready(
                        token_ids@,
                        j,
                        from as int,
                        to as int,
                    ),
            decreases to - i,
        {
            let x = keys::key_at(token_ids, i);
            let read = self.schema.value_read_by_key(x);
            if let Some((kind, number, place)) = read {
                if self.value_step(kind, number).is_none() {
                    return Err(CallRefusal::NotStored);
                }
                let v = &self.schema.values[kind];
                if v.together && (i == from && place != 0 || i + 1 == to && place + 1 != v.tokens) {
                    return Err(CallRefusal::BadBinding);
                }
            }
            proof {
                self.lemma_row_looked(token_ids@, i as int, from as int, to as int, x, read);
            }
            i += 1;
        }
        proof {
            self.lemma_ready_all(*l, token_ids@);
        }
        Ok(())
    }

    /// **The values stay right when the host learns the token of a fed step `s`**, or the input
    /// tokens of its chain: a fed input token has no value, whatever is known of it.
    pub(super) proof fn lemma_learned_values(&self, t2: LineageLog, s: StepId)
        requires
            self.inv(),
            t2.reqs == self.known_requests().reqs && t2.steps.len()
                == self.known_requests().steps.len() && s.0 < t2.steps.len(),
            line(self.known_requests().steps, s).fed && lines_same_shape(
                line(t2.steps, s),
                line(self.known_requests().steps, s),
            ),
            line(t2.steps, s).token matches Some(x) ==> !valued(
                self.schema().links(),
                token_id_in(x),
            ),
            forall|x: StepId|
                x != s && x.0 < t2.steps.len() ==> #[trigger] line(t2.steps, x) == line(
                    self.known_requests().steps,
                    x,
                ),
        ensures
            values_right(self.step_graph(), schema_links(self.schema()), t2) && valued_right(
                self.valued@,
                t2,
            ) && names_right(self.known@@, t2),
    {
        let (t, d, l) = (self.known_requests(), self.step_graph(), schema_links(self.schema()));
        let vs = l.values;
        lemma_link_kinds(self.schema());
        record::lemma_record_len(self.slots@, t, d, self.schema);
        assert forall|x: StepId| x.0 < t2.steps.len() implies {
            let (a, b) = (line(t.steps, x), #[trigger] line(t2.steps, x));
            b.value == a.value && group_steps_after(vs, b) == group_steps_after(vs, a) && (x != s
                ==> b == a) && (x == s ==> b.fed && b.req == a.req && b.token is Some
                == a.token is Some) && forall|k: int| #[trigger]
                number_at(vs, b, k) == number_at(vs, a, k)
        } by {}
        reveal(values_right);
        assert(values_linked(d, l, t2)) by {
            reveal(values_linked);
            reveal(holds_alone);
            assert forall|x: StepId, k: int|
                x.0 < d.steps.len() && 0 <= k < vs.len() implies #[trigger] reads_right(
                d,
                l,
                t2,
                x,
                k,
            ) by {
                assert(reads_right(d, l, t, x, k));
                assert(number_at(vs, line(t2.steps, x), k) == number_at(vs, line(t.steps, x), k));
                if let Some(e) = parent(d, x, vs[k].edge) {
                    assert(e.0 < t.steps.len() ==> line(t2.steps, e).value == line(
                        t.steps,
                        e,
                    ).value);
                }
            }
            assert forall|x: StepId| x.0 < d.steps.len() implies ((#[trigger] line(
                t2.steps,
                x,
            )).value matches Some(v) ==> holds_alone(d, l, t2, x, v)) by {
                if let Some(v) = line(t.steps, x).value {
                    assert(holds_alone(d, l, t, x, v));
                }
            }
        }
        assert(groups_right(d, l, t2)) by {
            reveal(groups_right);
            assert forall|i: int| 0 <= i < d.steps.len() implies (#[trigger] d.steps[i]).last
                == StepId((i + group_steps_after(vs, t2.steps[i])) as nat) by {
                let x = StepId(i as nat);
                assert(t2.steps[i] == line(t2.steps, x) && t.steps[i] == line(t.steps, x));
            }
            assert forall|x: StepId|
                x.0 < d.steps.len() && group_steps_after(vs, #[trigger] line(t2.steps, x))
                    > 0 implies goes_with(d, l, t2, x) by {
                assert(group_steps_after(vs, line(t.steps, x)) > 0 && x != s);
                assert(goes_with(d, l, t, x));
                let n = StepId(x.0 + 1);
                assert(n.0 < t2.steps.len() ==> line(t2.steps, n).fed == line(t.steps, n).fed);
                assert(n != s);
                assert(line(t2.steps, n) == line(t.steps, n));
            }
            assert forall|x: StepId|
                x.0 < d.steps.len() && continues_input_value(
                    vs,
                    #[trigger] line(t2.steps, x),
                ) implies follows_previous_step(d, l, x) by {
                assert(x != s && line(t2.steps, x) == line(t.steps, x));
            }
        }
        assert(fed_plain(l, t2)) by {
            reveal(fed_plain);
        }
        assert(reqs_keyed(vs, t2)) by {
            reveal(reqs_keyed);
        }
        assert(equal_numbers_equal_bytes(t2)) by {
            reveal(equal_numbers_equal_bytes);
            reveal(named_alike);
        }
        assert(names_right(self.known@@, t2)) by {
            reveal(names_right);
            assert forall|x: StepId| x.0 < t2.steps.len() implies ((#[trigger] line(
                t2.steps,
                x,
            )).value matches Some(v) ==> names_one(self.known@@, v.number, v.data)) by {
                assert(line(t2.steps, x).value == line(t.steps, x).value);
            }
        }
        assert(valued_right(self.valued@, t2)) by {
            reveal(valued_right);
            assert forall|i: int| 0 <= i < self.valued@.len() implies holder_in(
                t2.steps,
                (#[trigger] self.valued@[i]).kind as nat,
                self.valued@[i].number as nat,
            ) == Some(StepId(self.valued@[i].step as nat)) by {
                assert forall|x: int| 0 <= x < t.steps.len() implies (#[trigger] t2.steps[x]).value
                    == t.steps[x].value by {
                    assert(t2.steps[x] == line(t2.steps, StepId(x as nat)));
                }
                lemma_holder_same(
                    t.steps,
                    t2.steps,
                    self.valued@[i].kind as nat,
                    self.valued@[i].number as nat,
                );
            }
        }
    }

    /// **The values stay right when the steps of `l` are linked.**
    pub(super) proof fn lemma_values_link(&self, l: StepsToLink)
        requires
            self.inv(),
            self.live_ok(l),
            shape_ok(self.schema(), l),
            self.inputs_continue_request(l),
            self.parents_ok(l),
        ensures
            values_right(
                self.step_graph_after(l),
                schema_links(self.schema()),
                self.record_after(l),
            ),
            valued_right(self.valued@, self.record_after(l)) && names_right(
                self.known@@,
                self.record_after(l),
            ),
    {
        self.lemma_units_after(l);
        self.lemma_names_after(l);
        if self.schema().values@.len() == 0 {
            self.lemma_plain_after(l);
        } else {
            self.lemma_values_after(l);
        }
    }
}

impl StepSchema {
    /// Which value the input token with key `x` reads: its kind, its number, and which place of it.
    pub fn value_read_by_key(&self, x: u32) -> (r: Option<(usize, u32, u32)>)
        ensures
            r matches Some((k, n, p)) ==> k < self.values@.len(),
            schema_ok(*self) ==> key_reads_value(self.links(), x as nat, r),
    {
        let mut low = u32::MAX;
        let mut high: u32 = 0;
        let ghost mut a: int = 0;
        let ghost mut b: int = 0;
        let mut k: usize = 0;
        while k < self.values.len()
            invariant
                k <= self.values@.len(),
                schema_ok(*self) ==> value_token_range_below(*self, k as int, low, high, a, b),
            decreases self.values@.len() - k,
        {
            let v = &self.values[k];
            proof {
                if schema_ok(*self) {
                    lemma_range_next(*self, k as int, low, high, a, b);
                }
            }
            if v.first < low {
                low = v.first;
                proof {
                    a = k as int;
                }
            }
            let end = v.first.saturating_add(v.tokens);
            if end > high {
                high = end;
                proof {
                    b = k as int;
                }
            }
            k += 1;
        }
        proof {
            if schema_ok(*self) {
                lemma_key_read(*self, x, low, high, a, b);
            }
        }
        if x < low || high <= low {
            return None;
        }
        assert((x - low) % (high - low) < high - low) by {
            vstd::arithmetic::div_mod::lemma_mod_bound(x - low, high - low);
        }
        let (token_id, number) = (low + (x - low) % (high - low), (x - low) / (high - low));
        k = 0;
        while k < self.values.len()
            invariant
                k <= self.values@.len(),
                schema_ok(*self) ==> key_split(*self, x as nat, token_id as nat, number as nat)
                    && forall|i: int|
                    0 <= i < k ==> !places((#[trigger] self.values@[i]).link(), token_id as nat),
            decreases self.values@.len() - k,
        {
            let v = &self.values[k];
            if v.first <= token_id && token_id - v.first < v.tokens {
                proof {
                    if schema_ok(*self) {
                        lemma_reads_kind(*self, x as nat, k, number, (token_id - v.first) as u32);
                    }
                }
                return Some((k, number, token_id - v.first));
            }
            k += 1;
        }
        None
    }
}

} // verus!
