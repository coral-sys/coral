//! **The answers of all requests, finished and running, searched for draft tokens**
//! ([`AllAnswers`]), as vLLM's method "suffix" does with its global tree. Agents that work on the
//! same thing say again what others said just before. Prompts do not go in.
//!
//! The model verifies these draft tokens in the next step like all others, so what an answer says
//! is the model's own. But an answer may come sooner where another request's answer held the same
//! words, so whoever counts the time may learn that it did.
//!
//! The newest [`KEPT`] tokens are searched. An answer goes once none of its tokens are among them,
//! so what is held is bounded by those and by the texts of the requests that run.

use super::{Text, LONGEST};
use std::collections::{HashMap, VecDeque};

/// The entries of the table of chains, a power of two.
const HEADS: usize = 1 << 16;

/// So many places in answers are searched, the newest ones. A place takes 24 bytes and a token 4.
const KEPT: usize = 1 << 19;

/// The most places of a chain that one search looks at.
const PLACES: usize = 512;

/// The tokens at the end of a kept answer that are compared with the request's text before it
/// grows: more than one step foresees.
const COMPARED: usize = 16;

/// No place: the end of a chain.
const END: u64 = u64::MAX;

/// A place in an answer that has a token behind it.
#[derive(Clone, Copy, Debug)]
struct Place {
    /// Which of [`AllAnswers::answers`].
    answer: u32,
    /// The number of tokens of the answer before it.
    at: u32,
    /// The one before it on its chain, counted from the first place ever. It may be gone.
    before: u64,
}

/// The answer of one request, as far as it is known here.
#[derive(Clone, Debug, Default)]
struct Answer {
    /// The request's number.
    of: u64,
    tokens: Vec<u32>,
    /// How many of [`AllAnswers::places`] are in it.
    places: usize,
}

/// The table entry for the token before a place.
fn chain(token: u32) -> usize {
    let hash = u64::from(token).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    (hash >> 40) as usize & (HEADS - 1)
}

/// **After how long a match in the request's own text draft tokens are accepted as often** as after
/// one of `same` tokens in others' answers alone, which says less. Counted by a replay of 513
/// answers of DeepSeek-V2-Lite on recorded coding sessions: the first draft token is accepted at
/// 0.37, 0.32, 0.43, 0.52, 0.66, 0.78, 0.74, 0.60 and 0.90 of the times after 1, 2, 3, 4, 6, 8, 12,
/// 16 and 24 equal tokens.
fn worth_of_theirs(same: usize) -> u32 {
    match same {
        0 => 0,
        1..=3 => 2,
        4..=5 => 3,
        6..=23 => 4,
        _ => 8,
    }
}

/// The answers of all requests of a server.
#[derive(Clone, Debug)]
pub(super) struct AllAnswers {
    /// How many places are searched.
    kept: usize,
    answers: Vec<Answer>,
    /// Those of `answers` that belong to no request.
    free: Vec<u32>,
    /// Which answer is that of a request.
    of: HashMap<u64, u32>,
    /// For each hash of a token, the newest place behind it.
    heads: Vec<u64>,
    places: VecDeque<Place>,
    /// How many places went before the first one of `places`.
    gone: u64,
}

impl AllAnswers {
    pub(super) fn new() -> AllAnswers {
        AllAnswers {
            kept: KEPT,
            answers: vec![],
            free: vec![],
            of: HashMap::new(),
            heads: vec![END; HEADS],
            places: VecDeque::new(),
            gone: 0,
        }
    }

    /// The answer of request `of`: an empty one if none is kept.
    fn answer_of(&mut self, of: u64) -> u32 {
        if let Some(answer) = self.of.get(&of) {
            return *answer;
        }
        let answer = self.free.pop().unwrap_or_else(|| {
            self.answers.push(Answer::default());
            self.answers.len() as u32 - 1
        });
        self.answers[answer as usize].of = of;
        self.of.insert(of, answer);
        answer
    }

    /// Takes in what the answer of request `of` has gained: `text` behind its first `prompt`
    /// tokens. An answer of one token has no place yet, so it is not kept.
    pub(super) fn grows(&mut self, of: u64, text: Text<'_>, prompt: usize) {
        if text.own() < prompt.saturating_add(2) {
            return;
        }
        let answer = self.answer_of(of);
        let Answer {
            mut tokens,
            mut places,
            ..
        } = std::mem::take(&mut self.answers[answer as usize]);
        // The last ones may have been foreseen and then not have come.
        let held = tokens.len().min(text.own() - prompt);
        let compared = held.saturating_sub(COMPARED)..held;
        let right = compared
            .clone()
            .take_while(|i| text.at(prompt + i) == tokens.get(*i).copied())
            .count();
        tokens.truncate(compared.start + right);
        for at in prompt + tokens.len()..text.own() {
            let Some(token) = text.at(at) else { break };
            if let Some(last) = tokens.last() {
                let place = self.gone + self.places.len() as u64;
                let before = std::mem::replace(&mut self.heads[chain(*last)], place);
                self.places.push_back(Place {
                    answer,
                    at: tokens.len() as u32,
                    before,
                });
                places += 1;
            }
            tokens.push(token);
        }
        self.answers[answer as usize] = Answer { of, tokens, places };
        self.drops_oldest();
    }

    /// Drops the oldest places above the number that is kept, and each answer that has none left.
    fn drops_oldest(&mut self) {
        while self.places.len() > self.kept {
            let Some(place) = self.places.pop_front() else {
                return;
            };
            self.gone += 1;
            let answer = &mut self.answers[place.answer as usize];
            answer.places -= 1;
            if answer.places == 0 {
                self.of.remove(&answer.of);
                *answer = Answer::default();
                self.free.push(place.answer);
            }
        }
    }

    /// Puts up to `most` tokens into `out` that followed the longest matches of the end of `text`:
    /// those in its own text (`own`: their length and the places behind them, the newest first) and
    /// those in the answers of others. The longer ones count, and both if they are equally long:
    /// each next token is the one that most of them have, its own text's and then the newest at a
    /// tie. Returns the length of the match, 0 without one ([`worth_of_theirs`]).
    pub(super) fn propose(
        &self,
        of: u64,
        text: Text<'_>,
        own: (usize, Vec<usize>),
        most: usize,
        out: &mut Vec<u32>,
    ) -> u32 {
        let (mut same, mut mine) = own;
        let (longest, mut theirs) = self.longest(of, text, same.max(1));
        if longest > same {
            (same, mine) = (longest, vec![]);
        }
        let theirs_alone = mine.is_empty();
        for d in 0..most {
            let of_own = |at: usize, out: &[u32]| {
                let i = at + d;
                text.at(i)
                    .or_else(|| out.get(i.checked_sub(text.len())?).copied())
            };
            let of_theirs = |p: &Place| {
                let said = &self.answers[p.answer as usize].tokens;
                said.get(p.at as usize + d).copied()
            };
            // How often each token stands there, and when it came first.
            let mut said: HashMap<u32, (usize, usize)> = HashMap::new();
            let next = mine.iter().filter_map(|at| of_own(*at, out));
            for (i, token) in next.chain(theirs.iter().filter_map(of_theirs)).enumerate() {
                said.entry(token).or_insert((0, i)).0 += 1;
            }
            let top = said
                .iter()
                .max_by_key(|(_, (count, first))| (*count, std::cmp::Reverse(*first)));
            let Some(token) = top.map(|(token, _)| *token) else {
                break;
            };
            mine.retain(|at| of_own(*at, out) == Some(token));
            theirs.retain(|p| of_theirs(p) == Some(token));
            out.push(token);
        }
        match out.is_empty() {
            true => 0,
            false if theirs_alone => worth_of_theirs(same),
            false => same as u32,
        }
    }

    /// The longest matches of `least` tokens or more in the answers of others, and the places
    /// behind them, the newest first.
    fn longest(&self, of: u64, text: Text<'_>, least: usize) -> (usize, Vec<Place>) {
        let (end, mine, mut best) = (text.len(), self.of.get(&of).copied(), (0, vec![]));
        let last = end.checked_sub(1).and_then(|at| text.at(at));
        let mut place = last.map_or(END, |token| self.heads[chain(token)]);
        for _ in 0..PLACES {
            let kept = place.checked_sub(self.gone).filter(|_| place != END);
            let Some(p) = kept.and_then(|i| self.places.get(i as usize)).copied() else {
                break;
            };
            place = p.before;
            let said = &self.answers[p.answer as usize].tokens;
            // Without a token behind it, it was foreseen and did not come.
            if Some(p.answer) == mine || said.len() <= p.at as usize {
                continue;
            }
            let equal = |i: &usize| {
                let there = (p.at as usize).checked_sub(*i).and_then(|at| said.get(at));
                there.is_some() && there.copied() == end.checked_sub(*i).and_then(|at| text.at(at))
            };
            let same = (1..=LONGEST).take_while(equal).count();
            if same >= least && same > best.0 {
                best = (same, vec![p]);
            } else if same >= least && same == best.0 {
                best.1.push(p);
            }
        }
        best
    }
}

#[cfg(test)]
mod tests {
    use super::super::TextDrafts;
    use super::*;
    use coral_runtime_requests::RequestSlot;

    fn whole(listed: &[u32]) -> Text<'_> {
        Text {
            listed,
            last: &[],
            draft_tokens: &[],
        }
    }

    /// Numbers below `n` that look random, the same in each run.
    fn random(seed: &mut u64, n: u64) -> u32 {
        *seed = seed
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((*seed >> 33) % n) as u32
    }

    /// `text` is request 9 with a prompt of one token, beside the answers of others.
    fn found(others: &[&[u32]], text: &[u32]) -> (u32, Vec<u32>) {
        let (mut all, mut out) = (TextDrafts::new(3, 1), vec![]);
        all.search_all_answers();
        for (i, said) in others.iter().enumerate() {
            let t = [&[1], *said].concat();
            all.index([(RequestSlot(i as u16), i as u64, &t[..1])].into_iter());
            let _same = all.propose((RequestSlot(i as u16), i as u64), whole(&t), 100, &mut out);
        }
        all.index([(RequestSlot(30), 9, &text[..1])].into_iter());
        let same = all.propose((RequestSlot(30), 9), whole(text), 100, &mut out);
        (same, out)
    }

    /// **A request that asked for its own text alone gets nothing of another's answer, and gives
    /// nothing of its own to others.** Request 0 is one that shares, 1 one that does not; both said
    /// the same. A third finds what 0 said, and nothing where only 1 said it.
    #[test]
    fn a_request_apart_neither_takes_nor_gives() {
        let (said, begins): (&[u32], &[u32]) = (&[1, 10, 11, 12, 13], &[1, 10, 11]);
        let (at, mut out) = (|i: u16| (RequestSlot(i), u64::from(i)), vec![]);
        for (shares, want) in [(true, vec![12, 13]), (false, vec![])] {
            let mut all = TextDrafts::new(3, 1);
            all.search_all_answers();
            all.index([(at(0).0, 0, &said[..1])].into_iter());
            let _same = match shares {
                true => all.propose(at(0), whole(said), 100, &mut out),
                false => all.propose_from_own(at(0), whole(said), 100, &mut out),
            };
            all.index([(at(1).0, 1, &begins[..1])].into_iter());
            assert_eq!(all.propose_from_own(at(1), whole(begins), 100, &mut out), 0);
            assert_eq!(out, [0; 0], "it took of another's answer");
            all.index([(at(2).0, 2, &begins[..1])].into_iter());
            let _same = all.propose(at(2), whole(begins), 100, &mut out);
            assert_eq!(out, want, "shares: {shares}");
        }
    }

    #[test]
    fn the_longest_match_wins_and_equal_ones_vote() {
        let said: &[u32] = &[10, 11, 12, 13, 14, 15];
        let own_first = [10, 11, 12, 7, 8, 10, 11, 12];
        for (others, text, want, why) in [
            (
                &[said][..],
                &[1, 10, 11, 12][..],
                (2, vec![13, 14, 15]),
                "three equal tokens there are worth two",
            ),
            (
                &[said],
                &[11, 12, 7, 8, 9, 10, 11, 12],
                (2, vec![13, 14, 15]),
                "theirs is longer",
            ),
            (
                &[said],
                &[9, 10, 11, 12, 7, 8, 9, 10, 11, 12],
                (4, vec![7, 8, 9]),
                "its own is longer",
            ),
            (&[said], &own_first, (3, vec![7, 8, 10]), "its own at a tie"),
            (
                &[said, said],
                &own_first,
                (3, vec![13, 14, 15]),
                "two others against its own",
            ),
            (
                &[&[2, 3, 4, 5], &[2, 3, 4, 6]],
                &[9, 2, 3, 4],
                (2, vec![6]),
                "the newer one at a tie",
            ),
            (&[], &[1, 10, 11, 12], (0, vec![]), "nobody said it"),
            (
                &[],
                &[7, 1, 2, 1, 2],
                (2, vec![1, 2, 1]),
                "without others it goes on with itself",
            ),
        ] {
            assert_eq!(found(others, text), want, "{why}");
        }
    }

    /// A running answer is found as far as it goes, and grows on. What was foreseen and did not
    /// come goes. A request's own answer is not another's.
    #[test]
    fn a_running_answer_is_found_as_far_as_it_goes() {
        let mut s = AllAnswers::new();
        let tried = |s: &AllAnswers, of, text: &[u32]| {
            let mut out = vec![];
            let _same = s.propose(of, whole(text), (0, vec![]), 5, &mut out);
            out
        };
        s.grows(1, whole(&[7, 20, 21, 22]), 1);
        assert_eq!(tried(&s, 2, &[8, 20, 21]), [22]);
        s.grows(1, whole(&[7, 20, 21, 22, 23, 24, 90]), 1);
        assert_eq!(tried(&s, 2, &[8, 20, 21]), [22, 23, 24, 90]);
        s.grows(1, whole(&[7, 20, 21, 22, 23, 24]), 1);
        s.grows(1, whole(&[7, 20, 21, 22, 23, 24, 25]), 1);
        assert_eq!(tried(&s, 2, &[8, 20, 21]), [22, 23, 24, 25], "90 is gone");
        assert!(
            tried(&s, 2, &[8, 7]).is_empty(),
            "a prompt's token is not there"
        );
        s.grows(2, whole(&[8, 20, 21, 22, 23, 9]), 1);
        let again = [7, 20, 21, 22, 23, 24, 25, 20, 21];
        assert_eq!(
            tried(&s, 1, &again),
            [22, 23, 9],
            "the other's, not its own"
        );
    }

    /// Token by token it finds the longest match that any other answer has, and proposes what
    /// stands behind one.
    #[test]
    fn it_finds_what_a_search_of_all_answers_finds() {
        let (mut seed, mut hits) = (5, 0);
        let (mut s, mut texts) = (AllAnswers::new(), vec![vec![0u32]; 6]);
        for _ in 0..120 {
            let who = random(&mut seed, 6) as usize;
            (0..1 + random(&mut seed, 3)).for_each(|_| texts[who].push(1 + random(&mut seed, 4)));
            s.grows(who as u64, whole(&texts[who]), 1);
            let (mut got, t) = (vec![], &texts[who]);
            let told = s.propose(who as u64, whole(t), (0, vec![]), 4, &mut got);
            let same = s.longest(who as u64, whole(t), 1).0;
            assert_eq!(told, worth_of_theirs(same));
            let mut most = 0;
            for (_, o) in texts.iter().enumerate().filter(|(i, _)| *i != who) {
                for at in 2..o.len() {
                    let equal = (1..at).take_while(|k| {
                        *k <= LONGEST && t.len() > *k && o[at - k] == t[t.len() - k]
                    });
                    most = most.max(equal.count());
                }
            }
            assert_eq!(same, most, "{texts:?} {who}");
            if same > 0 {
                hits += 1;
                let want = [&t[t.len() - same..], &got[..1]].concat();
                let other = |(i, o): (usize, &Vec<u32>)| {
                    i != who && o.windows(want.len()).any(|w| w == want)
                };
                assert!(texts.iter().enumerate().any(other));
            }
        }
        assert!(hits > 80, "{hits}");
    }

    /// The oldest places go, and an answer with its request's line once it has none left; what is
    /// still kept is found.
    #[test]
    fn it_holds_no_more_than_the_newest_answers() {
        let mut s = AllAnswers {
            kept: 100,
            ..AllAnswers::new()
        };
        let mut seed = 5;
        for of in 0..2_000 {
            let n = 1 + random(&mut seed, 30) as usize;
            let text: Vec<u32> = (0..=n as u32).map(|i| 1_000 * of as u32 + i).collect();
            s.grows(of, whole(&text), 1);
            assert!(s.places.len() <= 100);
            let places: usize = s.answers.iter().map(|a| a.places).sum();
            assert_eq!(places, s.places.len());
            let kept: Vec<_> = s.answers.iter().filter(|a| a.places > 0).collect();
            assert_eq!(s.of.len(), kept.len());
            assert_eq!(s.answers.len(), kept.len() + s.free.len());
            assert!(kept.iter().map(|a| a.tokens.len()).sum::<usize>() <= 100 + 30 + kept.len());
            let mut out = vec![];
            if n > 2 {
                s.propose(u64::MAX, whole(&text[..2]), (0, vec![]), 2, &mut out);
                assert_eq!(out, text[2..n.min(3) + 1]);
            }
        }
        assert!(s.gone > 10_000 && s.answers.len() < 101, "{}", s.gone);
        let mut out = vec![];
        s.propose(u64::MAX, whole(&[0, 1]), (0, vec![]), 2, &mut out);
        assert!(out.is_empty(), "the first answer is gone");
    }
}
