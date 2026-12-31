//! **Whether the auxiliary inputs of a request fit its prompt**
//! (`coral_spec::serving::aux_inputs::aux_inputs_fit`, decided). Each tensor beside the prompt is a
//! whole value of a kind in the rule's links. The places of a kind stand in whole runs, in order,
//! with a token of the text before and after each run. And there are as many values as runs.
//!
//! It is checked once, when a request comes in, and reads the prompt once for each kind that has
//! places. For a model with no kind it is a single comparison.
use crate::plugin::{NamedTensor, Request, TensorRef, Words};
#[cfg(verus_keep_ghost)]
use crate::plugin::{checkpoint::nats, lemma_row_word, named};
use coral_plan_ir::plugin::links::{AuxInputKindData, Links};
use coral_graph_ir::plugin::text::same_text;
use coral_plan_ir::terms::kind_eq;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::aux_inputs::{
    begun, aux_inputs_fit, count_named, kind_fits, named_from, of_kind, of_some_kind, place_at,
    run_whole, text_at, prompt_token_at, GhostAuxiliaryInputKind,
};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::request::{input_tokens, input_tensor};
use coral_spec::serving::request::ReqInput;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::links::LinksV;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::CodecEnv;
use coral_spec::model::value::TensorCodec;
#[cfg(verus_keep_ghost)]
use coral_spec::model::value::{GhostNamedTensor, TensorDataV};
use vstd::prelude::*;

verus! {

/// Why a request's auxiliary inputs do not fit its prompt.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum AuxiliaryInputRefusal {
    /// The request has no prompt, or it has an auxiliary input and an empty prompt.
    NoPrompt,
    /// A tensor beside the prompt has a name that no kind has. `at`: its place among the inputs.
    UnknownName,
    /// A value has another number format or other dimensions than its kind, or not as many bytes as
    /// those say. `at`: its place among the inputs.
    OtherForm,
    /// The prompt is not a list with one integer in each row.
    NoWords,
    /// A run of places is not whole, or a value stands directly beside another one or at the
    /// prompt's end. `at`: the row of the prompt.
    BrokenRun,
    /// There are more or fewer values than runs, or two values of a kind that belongs to the whole
    /// request. `at`: the kind's place in the rule's links.
    OtherCount,
    /// The session has given out every number that a new value could get. Until it starts anew it
    /// takes only values that it still knows. `at`: the value's place among the inputs.
    NoNumber,
}

/// Why a request's auxiliary inputs do not fit, and where.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct AuxiliaryInputFault {
    /// Why.
    pub why: AuxiliaryInputRefusal,
    /// Where. `why` says what it counts.
    pub at: usize,
}

fn fault(why: AuxiliaryInputRefusal, at: usize) -> (r: AuxiliaryInputFault) {
    AuxiliaryInputFault { why, at }
}

// ---------------------------------------------------------------- One value
/// Both number formats are one.
fn same_codec(a: &TensorCodec, b: &TensorCodec) -> (r: bool)
    ensures
        r ==> *a == *b,
{
    match (a, b) {
        (TensorCodec::Int(x), TensorCodec::Int(y)) => kind_eq(x, y),
        (TensorCodec::Table(x), TensorCodec::Table(y)) => x.0 == y.0,
        _ => false,
    }
}

/// Whether both lists of dimensions are the same.
fn same_dims(a: &[u64], b: &[u64]) -> (r: bool)
    ensures
        r ==> a@ == b@,
{
    if a.len() != b.len() {
        return false;
    }
    let mut i: usize = 0;
    while i < a.len()
        invariant
            i <= a@.len() == b@.len(),
            forall|k: int| 0 <= k < i ==> a@[k] == b@[k],
        decreases a.len() - i,
    {
        if a[i] != b[i] {
            return false;
        }
        i += 1;
    }
    assert(a@ =~= b@);
    true
}

/// The tensor `x` has the number format and the dimensions of the kind `b`, and is whole.
pub fn of_form(x: &TensorRef<'_>, b: &AuxInputKindData) -> (r: bool)
    ensures
        r ==> x@.codec == b@.codec && x@.shape == b@.shape && x@.wf(),
{
    let same = same_codec(&x.codec, &b.codec) && same_dims(x.shape, b.shape.as_slice())
        && x.whole();
    proof {
        if same {
            assert(x@.shape =~= b@.shape);
        }
    }
    same
}

/// The kind that `t` is a value of.
fn kind_of_value(l: &Links, t: &NamedTensor) -> (r: Result<usize, AuxiliaryInputRefusal>)
    ensures
        r matches Ok(k) ==> k < l@.aux_input_kinds.len() && of_kind(
            l@.aux_input_kinds[k as int],
            t@,
        ),
{
    let mut k: usize = 0;
    while k < l.aux_input_kinds.len()
        invariant
            k <= l.aux_input_kinds@.len(),
        decreases l.aux_input_kinds.len() - k,
    {
        let b = &l.aux_input_kinds[k];
        if same_text(t.name.as_str(), b.name.as_str()) {
            let x = t.data.as_ref();
            if !of_form(&x, b) {
                return Err(AuxiliaryInputRefusal::OtherForm);
            }
            proof {
                assert(l@.aux_input_kinds[k as int] == b@);
            }
            return Ok(k);
        }
        k += 1;
    }
    Err(AuxiliaryInputRefusal::UnknownName)
}

/// How many values have the kind's name.
#[allow(clippy::len_zero, reason = "Verus specifies len, which the proof reads")]
fn count_values(q: &Request, name: &str) -> (n: usize)
    ensures
        n == count_named(q.den(), name@),
{
    let ghost s = q.den().inputs;
    let len = q.inputs.len();
    let mut i = len;
    let mut n: usize = 0;
    while i > 1
        invariant
            s == q.den().inputs && s.len() == q.inputs@.len() && s.len() == len,
            i <= len && (len > 0 ==> 1 <= i),
            n <= len - i,
            n == named_from(s, name@, i as nat),
        decreases i,
    {
        i -= 1;
        assert(s[i as int] == q.inputs@[i as int]@);
        if same_text(q.inputs[i].name.as_str(), name) {
            n += 1;
        }
    }
    if q.inputs.len() == 0 {
        assert(named_from(s, name@, 1) == 0);
    }
    n
}

// ---------------------------------------------------------------- The prompt's tokens
/// The tokens of the prompt, one a row, as the claim reads them.
// verus-lint: allow(no-new-open-spec): what `aux_inputs_check` found of the prompt; who walks its words reads it as stated
// verus-lint: allow(closed-by-default-owed): heavy, and each proof that uses it reads its body
pub open spec fn prompt_tokens_are(q: ReqInput, ws: Seq<int>) -> bool {
    ws.len() == input_tokens(q).len() && forall|i: int|
        0 <= i < ws.len() ==> #[trigger] ws[i] == prompt_token_at(q, i)
}

/// The place in a value of kind `b` that token `w` stands for.
pub closed spec fn place_for(b: GhostAuxiliaryInputKind, w: int) -> Option<nat> {
    match b.places {
        Some(p) => if p.first <= w < p.first + p.tokens {
            Some((w - p.first) as nat)
        } else {
            None
        },
        None => None,
    }
}

/// `place_for`, as running code.
fn find_place(b: &AuxInputKindData, w: i128) -> (r: Option<u64>)
    ensures
        match r {
            Some(x) => place_for(b@, w as int) == Some(x as nat),
            None => place_for(b@, w as int) is None,
        },
{
    match &b.places {
        Some(p) => if w >= p.first as i128 && w - (p.first as i128) < p.rows as i128 {
            Some((w - p.first as i128) as u64)
        } else {
            None
        },
        None => None,
    }
}

/// Whether token `w` stands for a place in a value of some kind.
pub fn stands_for(l: &Links, w: i128) -> (r: bool)
    ensures
        r ==> exists|k: int|
            0 <= k < l@.aux_input_kinds.len() && place_for(
                #[trigger] l@.aux_input_kinds[k],
                w as int,
            ) is Some,
{
    let mut k: usize = 0;
    while k < l.aux_input_kinds.len()
        invariant
            k <= l.aux_input_kinds@.len(),
        decreases l.aux_input_kinds.len() - k,
    {
        if find_place(&l.aux_input_kinds[k], w).is_some() {
            assert(l@.aux_input_kinds[k as int] == l.aux_input_kinds@[k as int]@);
            return true;
        }
        k += 1;
    }
    false
}

/// A row of the prompt stands for the place that its token stands for.
pub proof fn lemma_place_of(b: GhostAuxiliaryInputKind, q: ReqInput, i: int)
    requires
        0 <= i < input_tokens(q).len(),
    ensures
        place_at(b, q, i) == place_for(b, prompt_token_at(q, i)),
{
}

/// **A request of tokens alone fits a rule without auxiliary inputs.**
pub proof fn lemma_tokens_alone(l: LinksV, q: ReqInput)
    requires
        l.aux_input_kinds.len() == 0 && q.inputs.len() <= 1,
    ensures
        aux_inputs_fit(l, q),
{
    reveal(aux_inputs_fit);
}

/// Whether row `i` is a token of the text.
fn check_prompt_token(l: &Links, words: &Words<'_>, i: usize, q: Ghost<ReqInput>) -> (r: bool)
    requires
        prompt_tokens_are(q@, words@) && i < words@.len(),
    ensures
        r ==> text_at(l@, q@, i as int),
{
    let Some(w) = words.word(i) else { return false };
    let mut k: usize = 0;
    while k < l.aux_input_kinds.len()
        invariant
            k <= l.aux_input_kinds@.len(),
            prompt_tokens_are(q@, words@) && i < words@.len() && w == words@[i as int],
            forall|x: int|
                0 <= x < k ==> place_at(#[trigger] l@.aux_input_kinds[x], q@, i as int) is None,
        decreases l.aux_input_kinds.len() - k,
    {
        if find_place(&l.aux_input_kinds[k], w).is_some() {
            return false;
        }
        assert(l@.aux_input_kinds[k as int] == l.aux_input_kinds@[k as int]@);
        k += 1;
    }
    true
}

/// `run_whole` of row `i`, which is place `k` of a value of kind `b`.
fn whole_at(
    l: &Links,
    b: &AuxInputKindData,
    words: &Words<'_>,
    at: (usize, u64),
    q: Ghost<ReqInput>,
) -> (r: bool)
    requires
        prompt_tokens_are(q@, words@) && at.0 < words@.len(),
        place_at(b@, q@, at.0 as int) == Some(at.1 as nat),
    ensures
        r ==> run_whole(l@, b@, q@, at.0 as int, at.1 as nat),
{
    let (i, k) = at;
    let len = words.len();
    assert(i < len);
    let Some(p) = &b.places else { return false };
    let before = if k == 0 {
        i == 0 || check_prompt_token(l, words, i - 1, q)
    } else {
        i > 0 && match words.word(i - 1) {
            Some(w) => match find_place(b, w) {
                Some(x) => x == k - 1,
                None => false,
            },
            None => false,
        }
    };
    if !before || i + 1 >= len {
        return false;
    }
    if k == p.rows - 1 {
        check_prompt_token(l, words, i + 1, q)
    } else {
        match words.word(i + 1) {
            Some(w) => match find_place(b, w) {
                Some(x) => x == k + 1,
                None => false,
            },
            None => false,
        }
    }
}

/// Checks that the runs of kind `k` are whole, and counts them.
fn runs_of(l: &Links, k: usize, words: &Words<'_>, q: Ghost<ReqInput>) -> (r: Result<usize, usize>)
    requires
        k < l.aux_input_kinds@.len() && prompt_tokens_are(q@, words@),
    ensures
        r matches Ok(n) ==> {
            let b = l@.aux_input_kinds[k as int];
            &&& n == begun(b, q@, input_tokens(q@).len() - 1)
            &&& forall|i: int|
                (#[trigger] place_at(b, q@, i)) matches Some(p) ==> run_whole(l@, b, q@, i, p)
        },
{
    let b = &l.aux_input_kinds[k];
    let len = words.len();
    let mut n: usize = 0;
    let mut i: usize = 0;
    while i < len
        invariant
            i <= len == words@.len() && n <= i,
            prompt_tokens_are(q@, words@),
            n == begun(b@, q@, i - 1),
            forall|x: int|
                x < i ==> ((#[trigger] place_at(b@, q@, x)) matches Some(p) ==> run_whole(
                    l@,
                    b@,
                    q@,
                    x,
                    p,
                )),
        decreases len - i,
    {
        let Some(w) = words.word(i) else { return Err(i) };
        assert(w == prompt_token_at(q@, i as int));
        let at = find_place(b, w);
        assert(place_at(b@, q@, i as int) == place_for(b@, w as int));
        if let Some(p) = at {
            if !whole_at(l, b, words, (i, p), q) {
                return Err(i);
            }
            if p == 0 {
                n += 1;
            }
        }
        i += 1;
    }
    assert(l@.aux_input_kinds[k as int] == b@);
    Ok(n)
}

// ---------------------------------------------------------------- The format
/// **Each value of the kind has a meaning, whatever its bytes are**, because its format is one of
/// integers. A format of a codec table may have bytes that are no number, such as a NaN, and nobody
/// could say what a step holds that took in such a value.
#[verifier::opaque]
pub open spec fn always_meant(b: GhostAuxiliaryInputKind) -> bool {
    forall|v: TensorDataV, cx: CodecEnv| v.codec == b.codec ==> #[trigger] v.meaning(cx) is Some
}

/// Every auxiliary input that a request may have has a meaning.
// verus-lint: allow(no-new-open-spec): one word over the kinds of the links, which verified startup keeps
// verus-lint: allow(closed-by-default-owed): heavy, and each proof that uses it reads its body
pub open spec fn all_meant(l: LinksV) -> bool {
    forall|k: int|
        0 <= k < l.aux_input_kinds.len() ==> always_meant(#[trigger] l.aux_input_kinds[k])
}

/// `all_meant`, checked once at startup. `Err`: the first kind for which it is false. So the bytes
/// of a request's value need no such check.
pub fn check_formats(l: &Links) -> (r: Result<(), usize>)
    ensures
        r is Ok ==> all_meant(l@),
{
    let mut k: usize = 0;
    while k < l.aux_input_kinds.len()
        invariant
            k <= l.aux_input_kinds@.len(),
            forall|x: int| 0 <= x < k ==> always_meant(#[trigger] l@.aux_input_kinds[x]),
        decreases l.aux_input_kinds.len() - k,
    {
        if !matches!(l.aux_input_kinds[k].codec, TensorCodec::Int(_)) {
            return Err(k);
        }
        proof {
            reveal(always_meant);
            assert(l@.aux_input_kinds[k as int] == l.aux_input_kinds@[k as int]@);
        }
        k += 1;
    }
    Ok(())
}

// ---------------------------------------------------------------- The request
/// The prompt's tokens are what the claim reads.
proof fn lemma_prompt_tokens_are(q: ReqInput, ws: Seq<int>)
    requires
        input_tensor(q).wf() && input_tensor(q).codec is Int && ws == input_tensor(q).words(),
        input_tensor(q).count() == input_tensor(q).rows(),
    ensures
        prompt_tokens_are(q, ws),
{
    let t = input_tensor(q);
    assert forall|i: int| 0 <= i < ws.len() implies #[trigger] ws[i] == prompt_token_at(q, i) by {
        lemma_row_word(t, i);
        assert(input_tokens(q)[i] == t.row(i));
    }
}

/// Each tensor after the prompt is known, and the values of each kind fit: that is
/// `aux_inputs_fit`.
proof fn lemma_aux_inputs_fit(l: LinksV, q: ReqInput)
    requires
        forall|x: int| 1 <= x < q.inputs.len() ==> of_some_kind(l, #[trigger] q.inputs[x]),
        forall|k: int|
            0 <= k < l.aux_input_kinds.len() ==> kind_fits(l, #[trigger] l.aux_input_kinds[k], q),
        q.inputs.len() > 1 ==> input_tokens(q).len() > 0,
    ensures
        aux_inputs_fit(l, q),
{
    reveal(aux_inputs_fit);
}

/// The values of kind `k` fit.
fn check_kind(l: &Links, k: usize, words: &Words<'_>, q: &Request) -> (r: Result<
    (),
    AuxiliaryInputFault,
>)
    requires
        k < l.aux_input_kinds@.len() && prompt_tokens_are(q.den(), words@),
    ensures
        r is Ok ==> kind_fits(l@, l@.aux_input_kinds[k as int], q.den()),
{
    let b = &l.aux_input_kinds[k];
    let count = count_values(q, b.name.as_str());
    assert(l@.aux_input_kinds[k as int] == b@);
    if b.places.is_none() {
        return if count <= 1 {
            Ok(())
        } else {
            Err(fault(AuxiliaryInputRefusal::OtherCount, k))
        };
    }
    match runs_of(l, k, words, Ghost(q.den())) {
        Ok(n) => if n == count {
            Ok(())
        } else {
            Err(fault(AuxiliaryInputRefusal::OtherCount, k))
        },
        Err(row) => Err(fault(AuxiliaryInputRefusal::BrokenRun, row)),
    }
}

/// **`aux_inputs_fit`, decided**: the auxiliary inputs of the request fit its prompt, or the first
/// thing that does not. With a kind of value the prompt is a list of one word a row.
#[allow(clippy::len_zero, reason = "Verus specifies len, which the proof reads")]
pub fn aux_inputs_check(l: &Links, q: &Request) -> (r: Result<(), AuxiliaryInputFault>)
    ensures
        r is Ok ==> aux_inputs_fit(l@, q.den()) && q.inputs@.len() > 0,
        r is Ok && l.aux_input_kinds@.len() > 0 ==> prompt_tokens_are(
            q.den(),
            q.inputs@[0].data@.words(),
        ),
{
    if q.inputs.is_empty() {
        return Err(fault(AuxiliaryInputRefusal::NoPrompt, 0));
    }
    let ghost s = q.den().inputs;
    let mut j: usize = 1;
    while j < q.inputs.len()
        invariant
            1 <= j <= q.inputs@.len(),
            s == q.den().inputs && s.len() == q.inputs@.len(),
            forall|x: int| 1 <= x < j ==> of_some_kind(l@, #[trigger] s[x]),
        decreases q.inputs.len() - j,
    {
        assert(s[j as int] == q.inputs@[j as int]@);
        match kind_of_value(l, &q.inputs[j]) {
            Ok(k) => {
                assert(of_kind(l@.aux_input_kinds[k as int], s[j as int]));
            },
            Err(why) => return Err(fault(why, j)),
        }
        j += 1;
    }
    if l.aux_input_kinds.is_empty() {
        proof {
            assert(l@.aux_input_kinds.len() == l.aux_input_kinds@.len());
            // Without a kind there is no value beside the prompt.
            assert(s.len() > 1 ==> of_some_kind(l@, s[1]));
            lemma_aux_inputs_fit(l@, q.den());
        }
        return Ok(());
    }
    let t = q.inputs[0].data.as_ref();
    let Some(words) = t.words() else { return Err(fault(AuxiliaryInputRefusal::NoWords, 0)) };
    if words.len() as u64 != crate::plugin::rows_of(&q.inputs[0].data) {
        return Err(fault(AuxiliaryInputRefusal::NoWords, 0));
    }
    if q.inputs.len() > 1 && words.len() == 0 {
        return Err(fault(AuxiliaryInputRefusal::NoPrompt, 0));
    }
    proof {
        assert(input_tensor(q.den()) == t@);
        lemma_prompt_tokens_are(q.den(), words@);
    }
    let mut k: usize = 0;
    while k < l.aux_input_kinds.len()
        invariant
            k <= l.aux_input_kinds@.len(),
            prompt_tokens_are(q.den(), words@) && (q.inputs@.len() > 1 ==> words@.len() > 0),
            forall|x: int| 0 <= x < k ==> kind_fits(l@, #[trigger] l@.aux_input_kinds[x], q.den()),
        decreases l.aux_input_kinds.len() - k,
    {
        check_kind(l, k, &words, q)?;
        k += 1;
    }
    proof {
        assert(l@.aux_input_kinds.len() == l.aux_input_kinds@.len());
        lemma_aux_inputs_fit(l@, q.den());
    }
    Ok(())
}

} // verus!
#[cfg(test)]
mod tests {
    use super::*;
    use crate::plugin::TensorData;
    use coral_graph_ir::ids::NodeIx;
    use coral_plan_ir::plugin::links::PlaceholderTokensData;
    use coral_spec::model::value::{CodecIx, RuleIx, WordKindData};

    const ROWS: u64 = 3;

    fn kind(name: &str, first: u64) -> AuxInputKindData {
        AuxInputKindData {
            name: name.into(),
            codec: TensorCodec::Table(CodecIx(4)),
            shape: vec![2, 2],
            edge: 5,
            stage: 3,
            leaf: NodeIx(7),
            places: Some(PlaceholderTokensData {
                first,
                rows: ROWS,
                together: true,
            }),
        }
    }

    fn links(aux_input_kinds: Vec<AuxInputKindData>) -> Links {
        Links {
            across: 0,
            within: 0,
            kept: vec![],
            input_edge: 0,
            input_node: NodeIx(0),
            input_first: true,
            input_stage: 0,
            first_stage: 1,
            stage: 1,
            fed: true,
            feed: None,
            output: NodeIx(1),
            leaves: vec![],
            load_edge: 1,
            load_stage: 2,
            aux_input_kinds,
        }
    }

    fn value(name: &str) -> NamedTensor {
        NamedTensor {
            name: name.into(),
            data: TensorData {
                codec: TensorCodec::Table(CodecIx(4)),
                shape: vec![2, 2],
                bytes: vec![0; 16],
            },
        }
    }

    fn asked(words: &[u32], values: Vec<NamedTensor>) -> Request {
        let mut inputs = vec![NamedTensor {
            name: "prompt".into(),
            data: TensorData::of_u32s(words),
        }];
        inputs.extend(values);
        Request {
            inputs,
            params: vec![],
            rule: RuleIx(0),
        }
    }

    fn check(
        words: &[u32],
        values: Vec<NamedTensor>,
    ) -> Result<(), (AuxiliaryInputRefusal, usize)> {
        aux_inputs_check(
            &links(vec![kind("picture", 100), kind("sound", 200)]),
            &asked(words, values),
        )
        .map_err(|f| (f.why, f.at))
    }

    #[test]
    fn whole_runs_with_their_values_fit() {
        assert_eq!(
            check(&[1, 100, 101, 102, 2], vec![value("picture")]),
            Ok(())
        );
        // At the first row, two of one kind, and one of another kind, each with text between.
        let three = || vec![value("picture"), value("sound"), value("picture")];
        assert_eq!(
            check(
                &[100, 101, 102, 1, 200, 201, 202, 2, 100, 101, 102, 3],
                three()
            ),
            Ok(())
        );
        assert_eq!(check(&[1, 2, 3], vec![]), Ok(()));
        // A model of words alone takes words alone.
        let words = links(vec![]);
        assert_eq!(aux_inputs_check(&words, &asked(&[1, 2], vec![])), Ok(()));
        let aux_inputs = aux_inputs_check(&words, &asked(&[1, 2], vec![value("picture")]));
        assert_eq!(
            aux_inputs,
            Err(fault(AuxiliaryInputRefusal::UnknownName, 1))
        );
    }

    #[test]
    fn a_run_that_is_not_whole_is_refused_at_its_row() {
        let broken = |row| Err((AuxiliaryInputRefusal::BrokenRun, row));
        // Cut short, begun in the middle, out of order, twice the same place.
        assert_eq!(check(&[1, 100, 101, 2], vec![value("picture")]), broken(2));
        assert_eq!(check(&[1, 101, 102, 2], vec![value("picture")]), broken(1));
        assert_eq!(
            check(&[1, 100, 102, 101, 2], vec![value("picture")]),
            broken(1)
        );
        assert_eq!(
            check(&[1, 100, 100, 101, 102, 2], vec![value("picture")]),
            broken(1)
        );
        // At the prompt's end.
        assert_eq!(
            check(&[1, 100, 101, 102], vec![value("picture")]),
            broken(3)
        );
        // Two that touch, of one kind and of two.
        let two = [100, 101, 102, 100, 101, 102, 1];
        assert_eq!(
            check(&two, vec![value("picture"), value("picture")]),
            broken(2)
        );
        let kinds = [100, 101, 102, 200, 201, 202, 1];
        assert_eq!(
            check(&kinds, vec![value("picture"), value("sound")]),
            broken(2)
        );
    }

    #[test]
    fn a_value_without_a_run_or_a_run_without_a_value_is_refused() {
        let count = |kind| Err((AuxiliaryInputRefusal::OtherCount, kind));
        assert_eq!(check(&[1, 2], vec![value("picture")]), count(0));
        assert_eq!(check(&[1, 100, 101, 102, 2], vec![]), count(0));
        assert_eq!(
            check(&[1, 100, 101, 102, 2], vec![value("sound")]),
            count(0)
        );
        // For the whole request there is one at most.
        let whole = links(vec![AuxInputKindData {
            places: None,
            ..kind("adapter", 0)
        }]);
        assert_eq!(
            aux_inputs_check(&whole, &asked(&[1], vec![value("adapter")])),
            Ok(())
        );
        // It stands beside a prompt: with none, no row and so no output would read it.
        assert_eq!(
            aux_inputs_check(&whole, &asked(&[], vec![value("adapter")])),
            Err(fault(AuxiliaryInputRefusal::NoPrompt, 0))
        );
        assert_eq!(aux_inputs_check(&whole, &asked(&[], vec![])), Ok(()));
        let two = aux_inputs_check(
            &whole,
            &asked(&[1], vec![value("adapter"), value("adapter")]),
        );
        assert_eq!(two, Err(fault(AuxiliaryInputRefusal::OtherCount, 0)));
    }

    #[test]
    fn a_kind_whose_format_has_bytes_without_a_meaning_is_named() {
        let bytes = || AuxInputKindData {
            codec: TensorCodec::Int(WordKindData::U8),
            ..kind("picture", 100)
        };
        assert_eq!(check_formats(&links(vec![])), Ok(()));
        assert_eq!(check_formats(&links(vec![bytes()])), Ok(()));
        assert_eq!(
            check_formats(&links(vec![bytes(), kind("sound", 200)])),
            Err(1)
        );
    }

    #[test]
    fn a_value_of_another_form_is_refused() {
        let run = [1, 100, 101, 102, 2];
        let form = Err((AuxiliaryInputRefusal::OtherForm, 1));
        let other = |change: fn(&mut TensorData)| {
            let mut v = value("picture");
            change(&mut v.data);
            check(&run, vec![v])
        };
        assert_eq!(other(|d| d.codec = TensorCodec::Table(CodecIx(5))), form);
        assert_eq!(other(|d| d.shape = vec![4]), form);
        assert_eq!(other(|d| d.bytes.truncate(15)), form);
        assert_eq!(other(|d| d.shape = vec![2, 2, 1]), form);
        assert_eq!(
            check(&run, vec![value("film")]),
            Err((AuxiliaryInputRefusal::UnknownName, 1))
        );
        let none = Request {
            inputs: vec![],
            params: vec![],
            rule: RuleIx(0),
        };
        assert_eq!(
            aux_inputs_check(&links(vec![]), &none),
            Err(fault(AuxiliaryInputRefusal::NoPrompt, 0))
        );
    }
}
