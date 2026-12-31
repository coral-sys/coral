//! How a server takes a chat's pictures: a model says the tokens around one, and the decode rule of
//! its plans says all else.
use coral_plan_schema::token_step::{kinds_of, vocab_of, AuxiliaryInputFormatWire, KIND_NAMES};
use crate::web::{PictureForm, PictureSize};

/// A model's image tokens. [`PictureForm`] has each by the same name.
#[derive(Clone, Copy, Debug)]
pub struct PictureTokens {
    /// The token that the chat template writes for a picture.
    pub start: &'static str,
    /// The token of one place.
    pub place: &'static str,
    /// The token after the last place.
    pub end: &'static str,
    /// The text before the start token and again after the end token.
    pub padding: &'static str,
}

/// **How a server takes a chat's pictures**, at most `most` of them: the model's `tokens` around
/// the places, and all else as the decode `rule` of the plans says it, so that the engine and the
/// frontend cannot differ: what the input is called, how large a picture is, and how many places it
/// has. `None`: the rule's one kind of value is no picture, or its places do not begin after the
/// vocabulary.
#[must_use]
pub fn picture_form(rule: &[u64], tokens: PictureTokens, most: usize) -> Option<PictureForm> {
    let kinds = kinds_of(rule)?;
    let ([kind], [input, ..]) = (&kinds[..], KIND_NAMES) else {
        return None;
    };
    let ([3, rows, columns], AuxiliaryInputFormatWire::Bytes, Some(places)) =
        (&kind.shape[..], kind.format, kind.places)
    else {
        return None;
    };
    if places.first_token != u64::from(vocab_of(rule)?) {
        return None;
    }
    let PictureTokens {
        start,
        place,
        end,
        padding,
    } = tokens;
    let size = PictureSize {
        rows: usize::try_from(*rows).ok()?,
        columns: usize::try_from(*columns).ok()?,
    };
    Some(PictureForm {
        start,
        place,
        end,
        padding,
        tokens_per_picture: usize::try_from(places.tokens).ok()?,
        most,
        size,
        input,
    })
}
