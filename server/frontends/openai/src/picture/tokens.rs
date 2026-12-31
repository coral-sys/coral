//! **A picture's tokens**: what stands for a picture in the prompt. A chat template writes one mark
//! for each picture. Before the text is encoded, the authors' processor replaces it with the mark,
//! one token for each place and an end mark, and with the text that the model has around them.

use super::PictureSize;

/// **How a model takes pictures**: the tokens that stand for one, its size, and the engine's name
/// for it. Nothing else in this module is specific to a model. A server whose model has no form
/// refuses pictures.
#[derive(Clone, Copy, Debug)]
pub struct PictureForm {
    /// The token that the chat template writes for a picture. It stays in front of the picture's
    /// places.
    pub start: &'static str,
    /// The token of one place.
    pub place: &'static str,
    /// The token after the last place.
    pub end: &'static str,
    /// The text before the start token and again after the end token, such as a blank line, or
    /// nothing.
    pub padding: &'static str,
    /// How many places a picture has.
    pub tokens_per_picture: usize,
    /// The most pictures that a request may have.
    pub most: usize,
    /// How large the model reads a picture.
    pub size: PictureSize,
    /// The name of the engine's input that takes a picture.
    pub input: &'static str,
}

/// The prompt's marks or places are not those of its pictures: the client's own text contains one
/// of the picture tokens.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct NotPlaces;

/// The rendered chat `text`, with each of its `pictures` marks replaced by the tokens of a picture.
/// Refused: a text with another number of marks, whoever wrote them, or with a place or an end
/// mark. Only a client can have written those, and they would stand where a picture's own do.
pub(crate) fn expand(text: &str, form: &PictureForm, pictures: usize) -> Result<String, NotPlaces> {
    if text.matches(form.start).count() != pictures
        || text.contains(form.place)
        || text.contains(form.end)
    {
        return Err(NotPlaces);
    }
    let PictureForm {
        start,
        place,
        end,
        padding,
        tokens_per_picture: places,
        ..
    } = form;
    Ok(text.replace(
        start,
        &format!("{padding}{start}{}{end}{padding}", place.repeat(*places)),
    ))
}

/// **The prompt as the engine takes it**: the token `place` at place `k` of a picture, counted
/// from 0, becomes `vocab + k`, which names the row of the picture that belongs there. Refused
/// unless the places are exactly `pictures` runs of [`PictureForm::tokens_per_picture`] tokens.
pub(crate) fn place_tokens(
    prompt: &[u32],
    form: &PictureForm,
    place: u32,
    vocab: u32,
    pictures: usize,
) -> Result<Vec<u32>, NotPlaces> {
    let (mut tokens, mut runs) = (Vec::with_capacity(prompt.len()), 0);
    for run in prompt.chunk_by(|a, b| (*a == place) == (*b == place)) {
        if run[0] != place {
            tokens.extend_from_slice(run);
        } else if run.len() == form.tokens_per_picture {
            tokens.extend((vocab..).take(run.len()));
            runs += 1;
        } else {
            return Err(NotPlaces);
        }
    }
    if runs == pictures {
        Ok(tokens)
    } else {
        Err(NotPlaces)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const FORM: PictureForm = PictureForm {
        start: "<b>",
        place: "<p>",
        end: "<e>",
        padding: "\n\n",
        tokens_per_picture: 3,
        most: 2,
        size: PictureSize {
            rows: 4,
            columns: 4,
        },
        input: "picture",
    };

    /// **Each mark becomes the picture's tokens**, with the form's text around them and nothing
    /// else. A mark, a place or an end mark that the client wrote is refused.
    #[test]
    fn a_mark_becomes_a_pictures_tokens() {
        let one = "\n\n<b><p><p><p><e>\n\n";
        assert_eq!(expand("a<b>c<b>", &FORM, 2), Ok(format!("a{one}c{one}")));
        assert_eq!(
            expand(
                "a<b>c",
                &PictureForm {
                    padding: "",
                    ..FORM
                },
                1
            ),
            Ok("a<b><p><p><p><e>c".into())
        );
        for (text, pictures) in [
            ("a<b>", 0),
            ("a", 1),
            ("<b><b>", 1),
            ("<b><p>", 1),
            ("<b><e>", 1),
        ] {
            assert_eq!(expand(text, &FORM, pictures), Err(NotPlaces), "{text}");
        }
    }

    /// **A place's token says which row belongs there**, from 0 again in each picture. A run of
    /// another length and another number of runs are refused.
    #[test]
    fn a_place_names_its_row() {
        let tokens = place_tokens(&[1, 9, 9, 9, 2, 9, 9, 9, 3], &FORM, 9, 100, 2);
        assert_eq!(tokens, Ok(vec![1, 100, 101, 102, 2, 100, 101, 102, 3]));
        for (prompt, pictures) in [
            (&[1, 9, 9][..], 1),
            (&[9, 9, 9, 9, 9, 9], 2),
            (&[9, 9, 9], 0),
            (&[1], 1),
        ] {
            assert_eq!(
                place_tokens(prompt, &FORM, 9, 100, pictures),
                Err(NotPlaces),
                "{prompt:?}"
            );
        }
    }
}
