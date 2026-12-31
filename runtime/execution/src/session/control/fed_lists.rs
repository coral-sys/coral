//! **What the step rule is asked about a batched request that feeds tokens**
//! (`StepRule::feed_check`): for each fed token the output that it follows, the fed token that it
//! follows, and the token itself. A step rule that adds one step per record feeds a single token,
//! and its lists need no heap allocation.
#[cfg(verus_keep_ghost)]
use super::{fed_last, fed_rows, fed_up, FedToken, LinkInputs};
use super::StepInputForm;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::checkpoint::nats;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::step_rule::last_views;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::tensor::tensors;
#[cfg(verus_keep_ghost)]
use coral_spec::model::value::TensorDataV;
use coral_runtime_plugin::plugin::tensor::TensorRef;
use vstd::prelude::*;
use vstd::slice::slice_subrange;

verus! {

/// The three lists are those of the tokens `input_tokens`, fed after the output `before`.
pub(super) open spec fn lists_are(
    input_tokens: Seq<TensorDataV>,
    before: TensorDataV,
    last: Seq<Option<TensorRef<'_>>>,
    up: Seq<Option<u32>>,
    fed: Seq<TensorRef<'_>>,
) -> bool {
    last_views(last) == fed_last(before, input_tokens.len()) && up == fed_up(input_tokens.len())
        && tensors(fed) == input_tokens
}

/// The lists for one fed token, with one entry each.
pub(super) type OneFed<'t> = ([Option<TensorRef<'t>>; 1], [Option<u32>; 1], [TensorRef<'t>; 1]);

/// Builds the lists for one fed token.
pub(super) fn one_fed<'t>(form: &'t StepInputForm, w: &'t [u8], before: TensorRef<'t>) -> (r:
    OneFed<'t>)
    requires
        w@.len() == form.width,
    ensures
        lists_are(
            fed_rows(*form, LinkInputs::Fed { token_count: 1, token_id: FedToken::Known(w) }),
            before@,
            r.0@,
            r.1@,
            r.2@,
        ),
{
    let last = [Some(before)];
    let up = [None];
    let fed = [TensorRef { codec: form.codec, shape: form.shape.as_slice(), bytes: w }];
    proof {
        assert(last_views(last@) =~= fed_last(before@, 1));
        assert(up@ =~= fed_up(1));
        assert(w@.subrange(0, form.width as int) =~= w@);
        assert(tensors(fed@) =~= fed_rows(
            *form,
            LinkInputs::Fed { token_count: 1, token_id: FedToken::Known(w) },
        ));
    }
    (last, up, fed)
}

/// Builds the lists for any number of fed tokens.
pub(super) fn all_fed<'t>(
    form: &'t StepInputForm,
    w: &'t [u8],
    before: TensorRef<'t>,
    tokens: u32,
) -> (r: (Vec<Option<TensorRef<'t>>>, Vec<Option<u32>>, Vec<TensorRef<'t>>))
    requires
        w@.len() == tokens * form.width,
    ensures
        lists_are(
            fed_rows(*form, LinkInputs::Fed { token_count: tokens, token_id: FedToken::Known(w) }),
            before@,
            r.0@,
            r.1@,
            r.2@,
        ),
{
    let n = tokens as usize;
    let mut last: Vec<Option<TensorRef<'t>>> = Vec::with_capacity(n);
    let mut up: Vec<Option<u32>> = Vec::with_capacity(n);
    let mut fed: Vec<TensorRef<'t>> = Vec::with_capacity(n);
    let mut j: usize = 0;
    while j < n
        invariant
            j <= n == tokens as nat && n <= u32::MAX,
            w@.len() == n * form.width,
            last@.len() == j,
            forall|x: int|
                0 <= x < j ==> (if x == 0 {
                    #[trigger] last@[x] matches Some(t) && t@ == before@
                } else {
                    last@[x] is None
                }),
            up@ =~= fed_up(j as nat),
            fed@.len() == j,
            forall|x: int|
                0 <= x < j ==> (#[trigger] fed@[x])@ == (TensorDataV {
                    codec: form.codec,
                    shape: nats(form.shape@),
                    bytes: w@.subrange(x * form.width, x * form.width + form.width),
                }),
        decreases n - j,
    {
        if j == 0 {
            last.push(Some(before));
            up.push(None);
        } else {
            last.push(None);
            up.push(Some((j - 1) as u32));
        }
        let total = w.len();
        proof {
            vstd::arithmetic::mul::lemma_mul_inequality(j + 1, n as int, form.width as int);
            vstd::arithmetic::mul::lemma_mul_is_distributive_add_other_way(
                form.width as int,
                j as int,
                1,
            );
            assert(j * form.width + form.width <= total);
        }
        let at = j * form.width;
        fed.push(
            TensorRef {
                codec: form.codec,
                shape: form.shape.as_slice(),
                bytes: slice_subrange(w, at, at + form.width),
            },
        );
        j += 1;
    }
    proof {
        assert(last_views(last@) =~= fed_last(before@, n as nat));
        assert(tensors(fed@) =~= fed_rows(
            *form,
            LinkInputs::Fed { token_count: tokens, token_id: FedToken::Known(w) },
        ));
    }
    (last, up, fed)
}

} // verus!
#[cfg(test)]
mod tests {
    use super::*;
    use coral_runtime_plugin::plugin::tensor::TensorData;
    use coral_spec::model::value::WordKindData;
    use coral_spec::model::value::TensorCodec;

    fn same(a: &[TensorRef<'_>], b: &[TensorRef<'_>]) -> bool {
        a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.same(y))
    }

    /// For one fed token, the lists on the stack equal those on the heap.
    #[test]
    fn one_row_asks_what_the_lists_ask() {
        for shape in [Vec::new(), vec![2]] {
            let width = 4 * shape.iter().product::<u64>() as usize;
            let form = StepInputForm {
                codec: TensorCodec::Int(WordKindData::U32),
                shape,
                width,
            };
            let bytes: Vec<u8> = (1..).take(width).collect();
            let before = TensorData::of_u32s(&[7]);
            let (last, up, fed) = one_fed(&form, &bytes, before.as_ref());
            let (lasts, ups, feds) = all_fed(&form, &bytes, before.as_ref(), 1);
            assert!(same(&fed, &feds) && fed[0].bytes == bytes.as_slice());
            assert_eq!(up.as_slice(), ups.as_slice());
            assert!(
                matches!((&last, lasts.as_slice()), ([Some(a)], [Some(b)]) if a.same(b) && a.same(&before.as_ref()))
            );
        }
    }

    /// Each later token follows the fed token before it, and no output.
    #[test]
    fn later_rows_follow_each_other() {
        let form = StepInputForm {
            codec: TensorCodec::Int(WordKindData::U32),
            shape: Vec::new(),
            width: 4,
        };
        let (bytes, before) = ([1, 0, 0, 0, 2, 0, 0, 0], TensorData::of_u32s(&[7]));
        let (last, up, fed) = all_fed(&form, &bytes, before.as_ref(), 2);
        assert_eq!(up, [None, Some(0)]);
        assert!(last[0].is_some() && last[1].is_none());
        assert_eq!((fed[0].bytes, fed[1].bytes), (&bytes[..4], &bytes[4..]));
    }
}
