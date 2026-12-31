//! **Draft tokens found in a request's own text** ([`TextDrafts`]): all of them for a model that
//! has no drafter, or those behind the tokens that its drafter proposes. Text often repeats itself:
//! a file that was read is written again, a name comes back. So this looks for an earlier place
//! where the text reads as it does at its end, and proposes the tokens that followed there. The
//! next step of the model verifies them like those of any drafter, so a wrong find costs time and
//! no token.
//!
//! **Only the request's own prompt and answer are searched**, and nothing of one request's text is
//! proposed to another, unless the server is told to search the answers of all requests too
//! ([`answers`]). There a request can still ask for its own alone
//! ([`TextDrafts::propose_from_own`]).
//!
//! For each request slot there are chains of places, one for each hash of the last [`KEY`] tokens,
//! the newest place first, as in Lempel-Ziv compressors. They take 4 bytes a token, and a table of
//! a fixed size. The tokens themselves stay in the session ([`Text`]).

use answers::AllAnswers;
use coral_runtime_requests::RequestSlot;

mod answers;

/// How many tokens select a chain.
const KEY: usize = 1;

/// The most places of a chain that one search looks at. Counted on 24 recorded coding sessions with
/// up to 5 draft tokens: 2.21 tokens a step with 16 places, 2.26 with 64, 2.28 with all.
const PLACES: usize = 64;

/// The longest match that is measured. A longer one counts the same.
const LONGEST: usize = 24;

/// The entries of a request slot's table of chains, a power of two.
const HEADS: usize = 1 << 14;

/// The most tokens, over all texts, that are indexed after one launch, while the devices work. A
/// token takes 4 to 9 ns. Measured on a server's processor: of 32 texts of 114,000 tokens that come
/// at once, a launch takes 0.3 to 0.5 ms, the first one, whose memory is new, up to 1.6 ms, and a
/// launch after which no text lacks a token 0.06 us.
const AT_ONCE: usize = 65_536;

/// The most tokens of a text that a search indexes first. The devices wait for it, so it only takes
/// in what the last steps gave.
const NEWEST: usize = 256;

/// No place: the end of a chain.
const NONE: u32 = u32::MAX;

/// The tokens of a request: those that the session lists, the few that came since, and behind them
/// those that a drafter proposes.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Text<'a> {
    /// The first ones, as the session lists them.
    pub(crate) listed: &'a [u32],
    /// The ones after those.
    pub(crate) last: &'a [u32],
    /// Draft tokens of another drafter that are to be verified in front of the ones that are
    /// searched for. The model may reject them, so they are compared and never indexed.
    pub(crate) draft_tokens: &'a [u32],
}

impl Text<'_> {
    /// How many tokens are the request's own, whatever the model says of the draft tokens.
    fn own(&self) -> usize {
        self.listed.len() + self.last.len()
    }

    fn len(&self) -> usize {
        self.own() + self.draft_tokens.len()
    }

    fn at(&self, i: usize) -> Option<u32> {
        self.listed
            .get(i)
            .or_else(|| self.last.get(i.checked_sub(self.listed.len())?))
            .or_else(|| self.draft_tokens.get(i.checked_sub(self.own())?))
            .copied()
    }
}

/// The chains of one request's text.
#[derive(Clone, Debug, Default)]
struct Chains {
    /// The number of the request that they belong to.
    of: u64,
    /// For each hash of a key, the newest place right after such a key. Empty: no request has used
    /// this slot yet.
    heads: Vec<u32>,
    /// For each place, the one before it on its chain. A place is the number of tokens before it.
    before: Vec<u32>,
    /// How many tokens the request's prompt has, once [`TextDrafts::index`] was told; 0 before.
    /// Those behind them are its answer.
    prompt: usize,
}

/// The table entry for the [`KEY`] tokens before place `at`. `None`: there are fewer tokens.
fn chain(text: Text<'_>, at: usize) -> Option<usize> {
    let first = at.checked_sub(KEY)?;
    let mut hash = 0u64;
    for i in first..at {
        hash = (hash ^ u64::from(text.at(i)?)).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    }
    Some((hash >> 40) as usize & (HEADS - 1))
}

impl Chains {
    /// Starts anew, for request `of`.
    fn starts(&mut self, of: u64) {
        self.of = of;
        self.heads.clear();
        self.heads.resize(HEADS, NONE);
        self.before.clear();
        self.prompt = 0;
    }

    /// Whether they are those of request `of`.
    fn are_of(&self, of: u64) -> bool {
        self.of == of && !self.heads.is_empty()
    }

    /// Indexes the next places of `text` that have a token of its own after them, at most `most`.
    fn takes(&mut self, text: Text<'_>, most: usize) {
        let end = text.own().min(self.before.len() + most);
        for at in self.before.len()..end {
            let was = chain(text, at)
                .and_then(|c| self.heads.get_mut(c))
                .map_or(NONE, |head| {
                    let place = u32::try_from(at).unwrap_or(NONE);
                    std::mem::replace(head, place)
                });
            self.before.push(was);
        }
    }

    /// The place where the most tokens before it are also those at the end of `text`, and how many
    /// they are. Among equals the newest place wins. Looks at the newest [`PLACES`] places of the
    /// chain alone.
    fn find(&self, text: Text<'_>) -> Option<(usize, usize)> {
        let (end, longest) = (text.len(), LONGEST + text.draft_tokens.len());
        let mut place = *self.heads.get(chain(text, end)?)?;
        let mut best: Option<(usize, usize)> = None;
        for _ in 0..PLACES {
            let at = usize::try_from(place).ok().filter(|_| place != NONE)?;
            let same = (1..=longest.min(at))
                .take_while(|i| text.at(at - i) == text.at(end - i))
                .count();
            if same >= KEY && best.is_none_or(|(_, most)| same > most) {
                best = Some((at, same));
            }
            if same >= longest {
                break;
            }
            place = *self.before.get(at)?;
            if place == NONE {
                break;
            }
        }
        best
    }

    /// The length of the longest match, and all places that have it, the newest first. Looks at the
    /// newest [`PLACES`] places of the chain alone.
    fn longest(&self, text: Text<'_>) -> (usize, Vec<usize>) {
        let (end, mut best) = (text.len(), (0, vec![]));
        let mut place = chain(text, end)
            .and_then(|c| self.heads.get(c))
            .map_or(NONE, |p| *p);
        for _ in 0..PLACES {
            if place == NONE {
                break;
            }
            let at = place as usize;
            let same = (1..=LONGEST.min(at))
                .take_while(|i| text.at(at - i) == text.at(end - i))
                .count();
            if same > best.0 {
                best = (same, vec![at]);
            } else if same > 0 && same == best.0 {
                best.1.push(at);
            }
            place = self.before.get(at).map_or(NONE, |p| *p);
        }
        best
    }
}

/// The text search of all request slots.
#[derive(Clone, Debug)]
pub(crate) struct TextDrafts {
    /// The most draft tokens to propose after a request's last token.
    most: u32,
    /// A shorter match proposes nothing. After a match of one token, a quarter of the first draft
    /// tokens are accepted; after eight tokens, four in five.
    least: usize,
    slots: Vec<Chains>,
    /// The answers of all requests. `None`: each request's own text alone is searched.
    answers: Option<AllAnswers>,
}

impl TextDrafts {
    /// Proposes up to `most` draft tokens a request, after a match of at least `least` tokens.
    pub(crate) fn new(most: u32, least: u32) -> TextDrafts {
        TextDrafts {
            most,
            least: least as usize,
            slots: vec![],
            answers: None,
        }
    }

    /// **Searches the answers of all requests too** ([`answers`]). For a server without a drafter:
    /// behind the tokens of one nothing of them is proposed.
    pub(crate) fn search_all_answers(&mut self) {
        self.answers = Some(AllAnswers::new());
    }

    /// The chains of request `of` at `request_slot`. They start anew if another request's are
    /// there.
    fn chains(&mut self, request_slot: RequestSlot, of: u64) -> &mut Chains {
        let slot = request_slot.index();
        if self.slots.len() <= slot {
            self.slots.resize_with(slot + 1, Chains::default);
        }
        let chains = &mut self.slots[slot];
        if !chains.are_of(of) {
            chains.starts(of);
        }
        chains
    }

    /// **Indexes the prompts of the requests that hold a slot**: to be called after each launch,
    /// while the devices work. So a prompt is indexed while it is read, and its request finds draft
    /// tokens from its first token on. At most [`AT_ONCE`] tokens go in, and the texts that lack
    /// some share them evenly. `prompts`: each request's slot, its number and its prompt.
    pub(crate) fn index<'a>(
        &mut self,
        prompts: impl Iterator<Item = (RequestSlot, u64, &'a [u32])> + Clone,
    ) {
        let lacks = |(request_slot, of, prompt): &(RequestSlot, u64, &[u32])| {
            let chains = self.slots.get(request_slot.index());
            let has = chains
                .filter(|c| c.are_of(*of))
                .map_or(0, |c| c.before.len());
            has < prompt.len()
        };
        let mut lacking = prompts.clone().filter(lacks).count();
        if self.answers.is_some() {
            for (request_slot, of, prompt) in prompts.clone() {
                self.chains(request_slot, of).prompt = prompt.len();
            }
        }
        let mut room = AT_ONCE;
        for (request_slot, of, prompt) in prompts {
            if lacking == 0 {
                return;
            }
            let chains = self.chains(request_slot, of);
            let rest = prompt.len().saturating_sub(chains.before.len());
            if rest == 0 {
                continue;
            }
            let part = rest.min(room / lacking);
            (room, lacking) = (room - part, lacking - 1);
            chains.before.reserve(rest);
            let text = Text {
                listed: prompt,
                last: &[],
                draft_tokens: &[],
            };
            chains.takes(text, part);
        }
    }

    /// How many tokens of each slot's text are indexed.
    #[cfg(test)]
    pub(crate) fn indexed_tokens(&self) -> Vec<usize> {
        self.slots.iter().map(|c| c.before.len()).collect()
    }

    /// Puts into `draft_tokens` the tokens that followed the best earlier match of the end of
    /// `text`, which is the text of request `of` at `request_slot`: at most `room`, and at most the
    /// number given to [`Self::new`]. Where they reach the end of `text`, they go on with
    /// themselves, as a text in a loop does. There are none without a match that is long enough.
    /// While a long prompt is still being indexed ([`Self::index`]), only its first part is
    /// searched. Behind draft tokens a match counts as long as it goes on into the request's own
    /// text: one of draft tokens alone proposes nothing. Returns the length of the match, or 0
    /// without one. With the answers of all requests ([`Self::search_all_answers`]) the longest
    /// match in any of them counts.
    pub(crate) fn propose(
        &mut self,
        (request_slot, of): (RequestSlot, u64),
        text: Text<'_>,
        room: u32,
        draft_tokens: &mut Vec<u32>,
    ) -> u32 {
        draft_tokens.clear();
        let prompt = self.takes((request_slot, of), text);
        if let Some(answers) = &mut self.answers {
            if text.draft_tokens.is_empty() && prompt > 0 {
                let own = self.slots[request_slot.index()].longest(text);
                answers.grows(of, text, prompt);
                let most = self.most.min(room) as usize;
                return answers.propose(of, text, own, most, draft_tokens);
            }
        }
        self.follows(request_slot, text, room, draft_tokens)
    }

    /// The same from the request's own text alone, whatever the server searches for others. **Its
    /// answer is not taken in either**, so nothing of it is proposed to another request.
    pub(crate) fn propose_from_own(
        &mut self,
        (request_slot, of): (RequestSlot, u64),
        text: Text<'_>,
        room: u32,
        draft_tokens: &mut Vec<u32>,
    ) -> u32 {
        draft_tokens.clear();
        self.takes((request_slot, of), text);
        self.follows(request_slot, text, room, draft_tokens)
    }

    /// Indexes the newest tokens of `text`, that of request `of`. Returns how many tokens its
    /// prompt has, or 0 if nobody said ([`Self::index`]).
    fn takes(&mut self, (request_slot, of): (RequestSlot, u64), text: Text<'_>) -> usize {
        let chains = self.chains(request_slot, of);
        if chains.before.len() > text.own() {
            chains.starts(of);
        }
        chains.takes(text, NEWEST);
        chains.prompt
    }

    /// Puts what followed the best match in the request's own text into `draft_tokens`.
    fn follows(
        &self,
        request_slot: RequestSlot,
        text: Text<'_>,
        room: u32,
        draft_tokens: &mut Vec<u32>,
    ) -> u32 {
        let found = self.slots[request_slot.index()].find(text);
        let own =
            |(at, same): (usize, usize)| Some((at, same.checked_sub(text.draft_tokens.len())?));
        let Some((at, same)) = found
            .and_then(own)
            .filter(|(_, same)| *same >= self.least.max(1))
        else {
            return 0;
        };
        for i in at..at.saturating_add(self.most.min(room) as usize) {
            let next = text
                .at(i)
                .or_else(|| draft_tokens.get(i.checked_sub(text.len())?).copied());
            draft_tokens.extend(next);
        }
        same as u32
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn found(text: &[u32], most: u32) -> Vec<u32> {
        let mut out = vec![9; 3];
        let (listed, last) = text.split_at(text.len().saturating_sub(3));
        let _same = TextDrafts::new(most, 1).propose(
            (RequestSlot(2), 7),
            Text {
                listed,
                last,
                draft_tokens: &[],
            },
            100,
            &mut out,
        );
        out
    }

    #[test]
    fn it_proposes_what_followed_the_longest_match() {
        assert_eq!(found(&[1, 2, 3, 4, 5, 6, 1, 2], 3), [3, 4, 5]);
        // The newer place agrees in two tokens, the older one in three.
        assert_eq!(found(&[9, 1, 2, 3, 7, 1, 2, 4, 9, 1, 2], 1), [3]);
        // Of two equal matches the newer one wins.
        assert_eq!(found(&[1, 2, 3, 1, 2, 4, 1, 2], 1), [4]);
        // The proposal runs into the end of the text, and goes on with itself.
        assert_eq!(found(&[5, 5, 5, 5], 4), [5; 4]);
        assert_eq!(found(&[7, 1, 2, 1, 2], 5), [1, 2, 1, 2, 1]);
        for text in [&[1, 2, 3, 4][..], &[1], &[]] {
            assert!(found(text, 5).is_empty());
        }
    }

    #[test]
    fn a_match_shorter_than_asked_proposes_none() {
        let text = [1, 2, 3, 4, 8, 2, 3];
        for (least, want) in [(1, vec![4, 8]), (2, vec![4, 8]), (3, vec![])] {
            let mut out = vec![];
            let same = TextDrafts::new(2, least).propose(
                (RequestSlot(0), 1),
                Text {
                    listed: &text,
                    last: &[],
                    draft_tokens: &[],
                },
                9,
                &mut out,
            );
            assert_eq!(
                (same, &out),
                (if out.is_empty() { 0 } else { 2 }, &want),
                "{least}"
            );
        }
    }

    /// Token by token, behind up to six draft tokens or none, and after the slot went to another
    /// request, it finds what a search of the whole text finds.
    #[test]
    fn it_finds_what_a_search_of_the_whole_text_finds() {
        let mut seed = 5u64;
        let mut below = |n: u64| {
            seed = seed
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            ((seed >> 33) % n) as u32
        };
        let (mut all, mut hits, mut behind) = (TextDrafts::new(4, 1), 0, 0);
        for of in 1..40u64 {
            let words = 2 + u64::from(below(30));
            let mut text: Vec<u32> = (0..below(60)).map(|_| below(words)).collect();
            for _ in 0..40 {
                text.push(below(words));
                let (listed, last) = text.split_at(text.len().saturating_sub(below(4) as usize));
                let mut got = vec![];
                // None to six draft tokens: half of the time any words, else what followed the last
                // word where it was before.
                let (many, any) = (below(7) as usize, below(2) == 0);
                let before = text[..text.len() - 1]
                    .iter()
                    .rposition(|w| Some(w) == text.last());
                let draft_tokens: Vec<u32> = match before.filter(|_| !any) {
                    Some(at) => text[at + 1..].iter().take(many).copied().collect(),
                    None => (0..many).map(|_| below(words)).collect(),
                };
                let found = all.propose(
                    (RequestSlot(0), of),
                    Text {
                        listed,
                        last,
                        draft_tokens: &draft_tokens,
                    },
                    100,
                    &mut got,
                );
                // The newest places of the request's own text with the same key, as many as a
                // search looks at.
                let (own, text) = (text.len(), [&text[..], &draft_tokens].concat());
                let n = text.len();
                let same = |at: usize| {
                    (1..=(LONGEST + draft_tokens.len()).min(at))
                        .take_while(|i| text[at - i] == text[n - i])
                        .count()
                };
                let places = (KEY..own)
                    .rev()
                    .filter(|at| n >= KEY && same(*at) >= KEY)
                    .take(PLACES);
                let mut best: Option<(usize, usize)> = None;
                places.for_each(|at| {
                    best = best.filter(|b| b.1 >= same(at)).or(Some((at, same(at))))
                });
                // As many tokens as it goes on into the request's own ones.
                let best = best.map(|(at, same)| (at, same.saturating_sub(draft_tokens.len())));
                let best = best.filter(|(_, same)| *same > 0);
                let mut want = vec![];
                if let Some((at, _)) = best {
                    (at..at + 4).for_each(|i| want.push(if i < n { text[i] } else { want[i - n] }));
                }
                assert_eq!(
                    (found as usize, got),
                    (best.map_or(0, |(_, same)| same), want.clone()),
                    "{text:?}"
                );
                hits += usize::from(!want.is_empty());
                behind += usize::from(!want.is_empty() && !draft_tokens.is_empty());
            }
        }
        assert!(
            hits > 500 && behind > 300,
            "{hits}, {behind} of them behind draft tokens"
        );
    }

    /// Behind tokens that a drafter proposes it proposes what followed them where the text had them
    /// before.
    #[test]
    fn it_goes_on_behind_draft_tokens() {
        let text = [1, 2, 3, 4, 5, 6, 7, 1, 2];
        for (draft_tokens, want) in [
            (vec![], (2, vec![3, 4, 5])),
            (vec![3, 4], (2, vec![5, 6, 7])),
            // The text never had this one here. The last token alone was there before, but no token
            // of the text in front of it.
            (vec![5], (0, vec![])),
            (vec![9], (0, vec![])),
        ] {
            let (whole, mut out) = (
                Text {
                    listed: &text,
                    last: &[],
                    draft_tokens: &draft_tokens,
                },
                vec![],
            );
            let same = TextDrafts::new(3, 1).propose((RequestSlot(0), 1), whole, 100, &mut out);
            assert_eq!((same, out), want, "{draft_tokens:?}");
        }
    }

    /// Behind one launch: the prompts of the first requests by slot, each of the number `of`.
    fn launch(all: &mut TextDrafts, of: u64, prompts: &[&[u32]]) {
        let slots = (0u16..).map(RequestSlot);
        all.index(slots.zip(prompts).map(|(slot, prompt)| (slot, of, *prompt)));
    }

    /// The model may reject draft tokens, so none is indexed: the next step's text goes on in the
    /// same index. Were they in it, this long text would be indexed anew, and only its first part
    /// be searched.
    #[test]
    fn draft_tokens_are_never_indexed() {
        let mut text: Vec<u32> = (0..2 * AT_ONCE as u32).chain([0, 1]).collect();
        let (mut all, mut out) = (TextDrafts::new(2, 1), vec![]);
        for _ in 0..3 {
            launch(&mut all, 1, &[&text]);
        }
        let _same = all.propose(
            (RequestSlot(0), 1),
            Text {
                listed: &text,
                last: &[],
                draft_tokens: &[2, 3, 4, 5, 6, 7],
            },
            100,
            &mut out,
        );
        assert_eq!(out, [8, 9]);
        // The first of them was right, the second not.
        text.extend([2, 70]);
        let _same = all.propose(
            (RequestSlot(0), 1),
            Text {
                listed: &text,
                last: &[],
                draft_tokens: &[],
            },
            100,
            &mut out,
        );
        assert_eq!(out, [71, 72]);
        assert_eq!(all.indexed_tokens(), [text.len()]);
    }

    /// **A long prompt is indexed over several launches, and what is indexed is searched
    /// meanwhile**: an end that the first part has is found behind the first launch, and one that a
    /// later part has behind a later one.
    #[test]
    fn a_long_prompt_goes_in_by_parts() {
        let late = 2 * AT_ONCE as u32 - 9;
        for (end, wants) in [
            ([0, 1], [vec![2, 3], vec![2, 3]]),
            ([late, late + 1], [vec![], vec![late + 2, late + 3]]),
        ] {
            let text: Vec<u32> = (0..2 * AT_ONCE as u32).chain(end).collect();
            let (mut all, mut out) = (TextDrafts::new(2, 1), vec![]);
            let whole = Text {
                listed: &text,
                last: &[],
                draft_tokens: &[],
            };
            for want in wants {
                launch(&mut all, 1, &[&text]);
                let _same = all.propose((RequestSlot(0), 1), whole, 100, &mut out);
                assert_eq!(out, want, "a text that ends in {end:?}");
            }
            let _same = all.propose((RequestSlot(0), 1), whole, 1, &mut out);
            assert_eq!(out.len(), 1);
        }
    }

    /// **The first token of an answer finds the index that was made while the prompt was read**:
    /// the search adds that token to it, and starts nothing anew.
    #[test]
    fn an_answer_goes_on_in_the_index_of_its_prompt() {
        let prompt: Vec<u32> = (0..NEWEST as u32 * 9).collect();
        let (mut all, mut out) = (TextDrafts::new(2, 1), vec![]);
        launch(&mut all, 1, &[&prompt]);
        let answer = Text {
            listed: &prompt,
            last: &[2_000],
            draft_tokens: &[],
        };
        let same = all.propose((RequestSlot(0), 1), answer, 100, &mut out);
        assert_eq!((same, &out[..]), (1, &[2_001, 2_002][..]));
        assert_eq!(all.indexed_tokens(), [prompt.len() + 1]);
        // Launches after it leave what the answer added.
        launch(&mut all, 1, &[&prompt]);
        assert_eq!(all.indexed_tokens(), [prompt.len() + 1]);
        // Another request in the slot starts anew.
        launch(&mut all, 2, &[&prompt[..7]]);
        assert_eq!(all.indexed_tokens(), [7]);
    }

    /// **The bound is over all prompts together, and those that lack some share it evenly**: a long
    /// one keeps no other waiting, and one that is whole takes nothing.
    #[test]
    fn long_prompts_share_a_launch() {
        let long: Vec<u32> = (0..AT_ONCE as u32 - 100).collect();
        let mut all = TextDrafts::new(1, 1);
        let prompts = [&long[..10], &long, &[], &long];
        launch(&mut all, 1, &prompts);
        let half = (AT_ONCE - 10) / 2;
        assert_eq!(all.indexed_tokens(), [10, half, 0, AT_ONCE - 10 - half]);
        launch(&mut all, 1, &prompts);
        assert_eq!(all.indexed_tokens(), [10, long.len(), 0, long.len()]);
    }
}
