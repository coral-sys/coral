//! **The tokens that a piece of keys stands for, kept beside the keys** ([`StepSchema::says`]). A
//! session keeps the keys of a prompt. For a request with an auxiliary input it also keeps the
//! tokens as they came in, since the block of a record takes tokens. The two are compared one by
//! one before the tokens go out, so nothing is asked of the code that kept them.
#[cfg(verus_keep_ghost)]
use super::stands::*;
use super::*;
#[cfg(verus_keep_ghost)]
use super::super::record::{input_token_at, input_tokens_of};
#[cfg(verus_keep_ghost)]
use super::super::schema_ok;
use super::super::StepSchema;
#[cfg(verus_keep_ghost)]
use vstd::prelude::*;

verus! {

/// Input token `i` of `token_ids` is the token that key `i` of `keys` stands for, if its token ID
/// `w` is that of the key `x`.
proof fn lemma_row_said(g: StepSchema, keys: Seq<u8>, token_ids: Seq<u8>, i: int, x: u32, w: u32)
    requires
        token_id_form(g) && 0 <= i < keys.len() / 4 && token_ids.len() == keys.len(),
        u32_bytes(x) == keys.subrange(4 * i, 4 * i + 4) && u32_bytes(w) == token_ids.subrange(
            4 * i,
            4 * i + 4,
        ),
        w == token_id_of(g.links(), x as nat),
    ensures
        input_tokens_of(g, token_ids)[i] == token_of_key(g.links(), input_tokens_of(g, keys)[i]),
{
    lemma_token_id_at(g, keys, i);
    lemma_token_id_at(g, token_ids, i);
    lemma_token_id_read(input_token_at(g, keys, i), x);
}

impl StepSchema {
    /// **Input tokens `lo..hi` of `token_ids` are the tokens of the keys at the same places of
    /// `keys`.** Asked only of a session with a kind of value: without one a key is its token.
    pub fn says(&self, keys: &[u8], token_ids: &[u8], lo: usize, hi: usize) -> (ok: bool)
        requires
            schema_ok(*self) && self.values@.len() > 0,
        ensures
            ok ==> token_ids@.len() == keys@.len() && forall|i: int|
                lo <= i < hi ==> #[trigger] input_tokens_of(*self, token_ids@)[i] == token_of_key(
                    self.links(),
                    input_tokens_of(*self, keys@)[i],
                ),
    {
        let (low, span) = self.key_range();
        if token_ids.len() != keys.len() || hi > keys.len() / 4 {
            return false;
        }
        proof {
            lemma_kinds_formed(*self);
        }
        let mut i: usize = lo;
        while i < hi
            invariant
                lo <= i && hi <= keys@.len() / 4 && token_ids@.len() == keys@.len(),
                token_id_form(*self) && self.values@.len() > 0 && low == super::low(self.links())
                    && span == super::span(self.links()),
                forall|j: int|
                    lo <= j < i ==> #[trigger] input_tokens_of(*self, token_ids@)[j]
                        == token_of_key(self.links(), input_tokens_of(*self, keys@)[j]),
            decreases hi - i,
        {
            let (x, w) = (key_at(keys, i), key_at(token_ids, i));
            let said = if span > 0 && x >= low {
                proof {
                    vstd::arithmetic::div_mod::lemma_mod_decreases((x - low) as nat, span as nat);
                }
                low + (x - low) % span
            } else {
                x
            };
            if w != said {
                return false;
            }
            proof {
                lemma_row_said(*self, keys@, token_ids@, i as int, x, w);
            }
            i += 1;
        }
        true
    }
}

} // verus!
