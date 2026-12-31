//! **Judges a request that took proposed tokens** ([`RequestSlotTable::judge_proposed`]). Its
//! record ran the request's last accepted token and some proposed tokens after it, one step each,
//! and each step gave a token. The decode rule says which of these stay: those up to the first one
//! after which a rejected proposed token went in, or up to the one that ends the request.
//!
//! Nothing is taken back here. While the record runs, the request slot stays where it was before
//! the launch. The verdict moves it by the steps that stay, one after the other, by the two moves
//! of a plain token step: [`RequestSlotTable::note_launched_steps`] and
//! [`RequestSlotTable::judge`]. So the request slot ends up as that of a request without proposed
//! tokens that was given the same tokens.
#[cfg(verus_keep_ghost)]
use super::rows::{slot_entry_right, RequestSlotEntry};
use super::rows::{RuleVerdict, RequestSlotTable};
use vstd::prelude::*;

verus! {

/// What became of the tokens that a batched request gave.
#[derive(Clone, Copy, Debug)]
pub struct CountedTokens {
    /// How many of the tokens, counted from the first, became the request's. Fewer than were passed
    /// in only where one of them ended the request.
    pub token_count: usize,
    /// How many pages became full.
    pub full: u32,
    /// What the last token that was looked at did. The client has to be told of an end or a fault
    /// that the rule did not report.
    pub verdict: RuleVerdict,
}

/// The entry `new` is `old` after the tokens `token_ids`, except for its steps so far, its cursor
/// and whether it is over. The invariant says where the cursor stands.
// verus-lint: allow(no-new-open-spec): what a move of one request slot gives
pub open spec fn moved_by(
    old: RequestSlotEntry,
    new: RequestSlotEntry,
    token_ids: Seq<u32>,
) -> bool {
    new == (RequestSlotEntry {
        last_token: if token_ids.len() > 0 {
            token_ids.last()
        } else {
            old.last_token
        },
        old: new.old,
        left: (old.left - token_ids.len()) as u32,
        got: (old.got + token_ids.len()) as u32,
        at: new.at,
        over: new.over,
        ..old
    })
}

impl<S> RequestSlotTable<S> {
    /// Two moves of one request slot leave the others as one move does.
    proof fn lemma_but_twice(&self, mid: RequestSlotTable<S>, was: RequestSlotTable<S>, i: int)
        requires
            self.but(mid, i) && mid.but(was, i),
        ensures
            self.but(was, i) && self.request_slots() == was.request_slots() && self.sizes()
                == was.sizes() && self.form() == was.form(),
    {
        reveal(RequestSlotTable::but);
        assert forall|x: int| 0 <= x < self.request_slots() && x != i implies #[trigger] self.row(x)
            == was.row(x) && self.tokens_of_slot(x) == was.tokens_of_slot(x) by {
            assert(self.row(x) == mid.row(x) && mid.row(x) == was.row(x));
        }
    }

    /// What a live entry says of its counts (`slot_entry_right`), without what it says of its
    /// cursor and of each token of its text.
    proof fn lemma_counts(&self, i: int)
        requires
            self.inv(),
            0 <= i < self.request_slots() && self.row(i).live && self.form().words,
        ensures
            self.tokens_of_slot(i).len() == self.row(i).prompt + self.row(i).got && self.row(
                i,
            ).prompt + self.row(i).got + self.row(i).left < u32::MAX,
            !self.row(i).over ==> self.row(i).left > 0,
    {
        self.lemma_live(i);
        reveal(slot_entry_right);
    }

    /// **Takes in the tokens `outs` that stay of a batched request with proposed tokens**, which
    /// ran for request slot `s`: they are the request's from then on, and the request slot stands
    /// after the steps that gave them. `last`: what the rule says of the last one; the others let
    /// the request go on. An output that is no token is a fault: its step counts, and the output is
    /// not the request's.
    pub fn judge_proposed(&mut self, s: u16, outs: &[u32], last: RuleVerdict) -> (r: CountedTokens)
        requires
            old(self).inv(),
            s < old(self).request_slots() && old(self).row(s as int).live && !old(self).row(
                s as int,
            ).over,
            old(self).form().first && old(self).form().words,
            // Its last token was judged. It has not moved since the launch.
            old(self).row(s as int).old >= old(self).row(s as int).prompt && old(
                self,
            ).tokens_of_slot(s as int).len() == old(self).row(s as int).old + 1,
            outs@.len() > 0,
        ensures
            final(self).inv(),
            final(self).but(*old(self), s as int) && final(self).order() == old(self).order()
                && final(self).free() == old(self).free() && final(self).owns() == old(self).owns(),
            r.token_count <= outs@.len() && r.token_count <= old(self).row(s as int).left,
            final(self).tokens_of_slot(s as int) == old(self).tokens_of_slot(s as int)
                + outs@.subrange(0, r.token_count as int),
            moved_by(
                old(self).row(s as int),
                final(self).row(s as int),
                outs@.subrange(0, r.token_count as int),
            ),
            final(self).row(s as int).at.page == old(self).row(s as int).at.page + r.full,
            final(self).row(s as int).over == !(r.verdict is Goes),
            forall|j: int| 0 <= j < r.token_count ==> #[trigger] outs@[j] < old(self).sizes().1,
            match r.verdict {
                // It goes on, from the last of them.
                RuleVerdict::Goes => last is Goes && r.token_count == outs@.len() && r.token_count
                    < old(self).row(s as int).left && final(self).row(s as int).old == old(
                    self,
                ).row(s as int).old + r.token_count,
                RuleVerdict::Ends => r.token_count > 0 && (r.token_count == outs@.len()
                    && last is Ends || r.token_count == old(self).row(s as int).left)
                    && final(self).row(s as int).old == old(self).row(s as int).old + r.token_count,
                // The step after the tokens that count gave none, and it counts itself.
                RuleVerdict::Fault => r.token_count < outs@.len() && (r.token_count == outs@.len()
                    - 1 && last is Fault || outs@[r.token_count as int] >= old(self).sizes().1)
                    && final(self).row(s as int).old == old(self).row(s as int).old + r.token_count
                    + 1,
            },
    {
        let ghost (was, i) = (*self, s as int);
        let mut m: usize = 0;
        let mut full: u32 = 0;
        proof {
            assert(self.tokens_of_slot(i) =~= was.tokens_of_slot(i) + outs@.subrange(0, 0));
            // A request that is not over may be given a token.
            self.lemma_counts(i);
            reveal(RequestSlotTable::but);
        }
        loop
            invariant
                self.inv(),
                self.but(was, i) && self.order() == was.order() && self.free() == was.free()
                    && self.owns() == was.owns(),
                self.request_slots() == was.request_slots() && self.sizes() == was.sizes()
                    && self.form() == was.form() && was.form().first && was.form().words,
                was == *old(self) && i == s && s < was.request_slots() && was.row(i).live
                    && was.row(i).old >= was.row(i).prompt && was.tokens_of_slot(i).len()
                    == was.row(i).old + 1,
                m < outs@.len() && m < was.row(i).left && !self.row(i).over && was.row(i).got
                    + was.row(i).left < u32::MAX,
                self.tokens_of_slot(i) == was.tokens_of_slot(i) + outs@.subrange(0, m as int),
                moved_by(was.row(i), self.row(i), outs@.subrange(0, m as int)),
                self.row(i).old == was.row(i).old + m && self.row(i).at.page == was.row(i).at.page
                    + full,
                forall|j: int| 0 <= j < m ==> #[trigger] outs@[j] < was.sizes().1,
            decreases outs@.len() - m,
        {
            let ghost (token_ids, before) = (outs@.subrange(0, m as int), *self);
            proof {
                // The counts stay below the largest 32-bit number.
                self.lemma_counts(i);
            }
            let more = self.note_launched_steps(s, 1);
            let ghost mid = *self;
            proof {
                mid.lemma_but_twice(before, was, i);
                // The step that went out waits for its token: the steps give one more output than
                // the request was given.
                mid.lemma_counts(i);
            }
            full += more;
            let token_id = outs[m];
            let v = self.judge(
                s,
                token_id,
                if m + 1 == outs.len() {
                    last
                } else {
                    RuleVerdict::Goes
                },
            );
            proof {
                self.lemma_but_twice(mid, was, i);
            }
            if let RuleVerdict::Fault = v {
                return CountedTokens { token_count: m, full, verdict: v };
            }
            proof {
                let more = outs@.subrange(0, m + 1);
                assert(more =~= token_ids.push(token_id));
                assert(was.tokens_of_slot(i) + more =~= (was.tokens_of_slot(i) + token_ids).push(
                    token_id,
                ));
                assert(self.tokens_of_slot(i) == was.tokens_of_slot(i) + more);
                assert(more.last() == token_id && more.len() == token_ids.len() + 1);
                assert(moved_by(was.row(i), self.row(i), more));
            }
            m += 1;
            let goes = matches!(v, RuleVerdict::Goes);
            if !goes || m == outs.len() {
                return CountedTokens { token_count: m, full, verdict: v };
            }
        }
    }
}

} // verus!
#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, reason = "a test that cannot set up fails")]
    use super::super::rows::{RequestSlotTable, RuleVerdict, StepForm};

    const TOKENS: StepForm = StepForm {
        first: true,
        words: true,
        apart: false,
    };

    /// A verdict as a number that can be compared.
    fn kind(v: RuleVerdict) -> usize {
        match v {
            RuleVerdict::Goes => 0,
            RuleVerdict::Ends => 1,
            RuleVerdict::Fault => 2,
        }
    }

    /// Two lists of request slots are given the same tokens, one up to four at once and the other
    /// one at a time: after each verdict both have the same entry, the same text and the same
    /// cursor.
    #[test]
    fn a_request_slot_after_proposed_tokens_is_like_one_without() {
        let mut seed = 11u64;
        let mut below = |n: u32| {
            seed = seed
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            ((seed >> 33) % u64::from(n)) as u32
        };
        let mut seen = [[0; 5]; 3];
        for _ in 0..3_000 {
            let new = || RequestSlotTable::<()>::new(2, 4, 20, 64, TOKENS);
            let (mut a, mut b) = (new(), new());
            let prompt: Vec<u32> = (0..1 + below(9)).map(|_| below(20)).collect();
            let (most, first) = (2 + below(20), below(20));
            for r in [&mut a, &mut b] {
                let s = r
                    .admit(&mut prompt.clone(), &mut Some(()), most, 0)
                    .unwrap();
                let _full = r.note_launched_steps(s, prompt.len() as u32);
                assert_eq!((s, kind(r.judge(s, first, RuleVerdict::Goes))), (1, 0));
            }
            for _ in 0..12 {
                // One in 21 is no token.
                let outs: Vec<u32> = (0..1 + below(4)).map(|_| below(21)).collect();
                let last = [
                    RuleVerdict::Goes,
                    RuleVerdict::Goes,
                    RuleVerdict::Ends,
                    RuleVerdict::Fault,
                ][below(4) as usize];
                let before = b.request_slot_entry(1).at.page;
                let got = a.judge_proposed(1, &outs, last);
                let (mut token_count, mut verdict) = (0, RuleVerdict::Goes);
                for (j, token_id) in outs.iter().enumerate() {
                    if kind(verdict) != 0 {
                        break;
                    }
                    let _full = b.note_launched_steps(1, 1);
                    verdict = b.judge(
                        1,
                        *token_id,
                        if j + 1 == outs.len() {
                            last
                        } else {
                            RuleVerdict::Goes
                        },
                    );
                    token_count += usize::from(kind(verdict) != 2);
                }
                assert_eq!(
                    (got.token_count, got.full, kind(got.verdict)),
                    (
                        token_count,
                        b.request_slot_entry(1).at.page - before,
                        kind(verdict)
                    )
                );
                let (x, y) = (a.request_slot_entry(1), b.request_slot_entry(1));
                assert_eq!(
                    (x.last_token, x.old, x.left, x.over, x.at.page, x.at.cell),
                    (y.last_token, y.old, y.left, y.over, y.at.page, y.at.cell)
                );
                a.settle(1);
                b.settle(1);
                assert_eq!(a.list(1), b.list(1));
                seen[kind(verdict)][token_count] += 1;
                if kind(verdict) != 0 {
                    break;
                }
            }
        }
        assert!(
            seen[0][1..]
                .iter()
                .chain(&seen[1][1..])
                .chain(&seen[2][..4])
                .all(|n| *n > 30),
            "{seen:?}"
        );
    }
}
