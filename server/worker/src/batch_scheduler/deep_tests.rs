//! **Several batches in flight, over random loads**, with a prefix cache and with models that keep
//! a recurrent state. The made-up session ([`Made`]) has the tokens as the GPU has them: a part can
//! take in a token that the host has not read only from the last batch, and a state that is kept
//! is that of the last token sent. Every client hears the tokens that follow its own prompt, no
//! page is written while somebody reads it, and none is lost.
use super::*;

/// Random numbers, the same for each seed.
pub(super) struct Dice(pub(super) u64);

impl Dice {
    pub(super) fn pick(&mut self, n: usize) -> usize {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (self.0 >> 33) as usize % n
    }
}

/// A chat: what it asks after its last answer, how many tokens it wants each time, and whether it
/// sends the answer back.
struct Chat {
    comes: usize,
    asks: Vec<(Vec<u32>, usize)>,
    back: bool,
    text: Vec<u32>,
    round: usize,
    runs: Option<u64>,
}

/// One load, but for its chats.
#[derive(Clone, Copy, Debug)]
struct Load {
    depth: usize,
    recurrent_states: bool,
    pages: usize,
    /// Some clients leave in the middle, and some take no token for a while. With an even seed some
    /// answers also end early, at a stop token.
    rough: bool,
    /// The answers go into the cache even where the GPU fed their tokens
    /// ([`BlockOrigin::keeps_fed`]).
    answers: bool,
    seed: u64,
}

fn chats(d: &mut Dice, all: usize) -> Vec<Chat> {
    let mut comes = 0;
    (0..all)
        .map(|i| {
            comes += d.pick(6);
            // Some begin alike.
            let first = [
                tokens(1_000 * (1 + d.pick(3) as u32), d.pick(13) as u32),
                tokens(50_000 + 100 * i as u32, 1 + d.pick(14) as u32),
            ]
            .concat();
            let (mut asks, mut long) = (vec![], 0);
            for r in 0..1 + d.pick(4) {
                let new = if r == 0 {
                    first.clone()
                } else {
                    tokens(
                        70_000 + 1_000 * i as u32 + 50 * r as u32,
                        1 + d.pick(9) as u32,
                    )
                };
                let outputs = 1 + d.pick(9);
                long += new.len() + outputs;
                if long > 64 {
                    break;
                }
                asks.push((new, outputs));
            }
            Chat {
                comes,
                asks,
                back: d.pick(2) == 0,
                text: vec![],
                round: 0,
                runs: None,
            }
        })
        .collect()
}

/// Serves the load to its end. Returns how many tokens were found in the cache, and how many
/// batches were sent.
fn play(l: Load) -> (usize, usize) {
    let mut d = Dice(l.seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1);
    let mut h = Made {
        recurrent_states: l.recurrent_states,
        depth: l.depth,
        keeps_fed: l.answers,
        some_stop: l.rough && l.seed.is_multiple_of(2),
        ..Made::new(l.pages)
    };
    let mut scheduler = h.scheduler();
    let clients = Clients::default();
    let mut all = chats(&mut d, 9);
    let (mut gone, mut left) = (vec![], BTreeSet::new());
    let mut quiet_until = 0;
    for t in 0.. {
        assert!(t < 4_000, "{l:?}: they are not served");
        let mut new = vec![];
        for c in &mut all {
            if let Some(q) = c.runs {
                if h.asked[&q].ended.is_none() {
                    continue;
                }
                c.runs = None;
                if c.back {
                    c.text.extend(&h.asked[&q].heard);
                }
                c.comes = t + d.pick(4);
            }
            if c.round < c.asks.len() && c.comes <= t {
                let (text, outputs) = &c.asks[c.round];
                c.text.extend(text);
                let q = h.ask(c.text.clone(), *outputs);
                (c.runs, c.round) = (Some(q), c.round + 1);
                new.push(root(q));
            }
        }
        h.knocks = d.pick(3) == 0;
        if l.rough {
            let on: Vec<u64> = all.iter().filter_map(|c| c.runs).collect();
            if d.pick(12) == 0 && !on.is_empty() {
                let q = on[d.pick(on.len())];
                // Its client left: the loop ends it and says so.
                if h.asked[&q].ended.is_none() && !new.contains(&root(q)) {
                    h.end_request(req(q), ServerEndReason::Cancelled);
                    left.insert(q);
                    gone.push(req(q));
                }
            }
            if t >= quiet_until {
                h.full = None;
                if d.pick(10) == 0 && !on.is_empty() {
                    (h.full, quiet_until) = (Some(on[d.pick(on.len())]), t + 1 + d.pick(5));
                }
            }
        }
        scheduler
            .schedule(&mut h, &clients, new, &std::mem::take(&mut gone))
            .expect("the session goes on");
        counts_no_page_too_many(&h, &scheduler, &format!("{l:?}, iteration {t}"));
        comes_back_once(&h, &mut scheduler, &format!("{l:?}, iteration {t}"));
        if all
            .iter()
            .all(|c| c.runs.is_none_or(|q| h.asked[&q].ended.is_some()) && c.round == c.asks.len())
        {
            break;
        }
    }
    h.full = None;
    for _ in 0..l.depth + 1 {
        scheduler
            .schedule(&mut h, &clients, vec![], &[])
            .expect("the session goes on");
    }
    for (q, a) in &h.asked {
        let told = h.stops.get(q).copied().unwrap_or(a.outputs);
        let whole = story(&a.prompt, told);
        if left.contains(q) {
            assert_eq!(
                a.heard,
                whole[..a.heard.len()],
                "{l:?}: request {q}, whose client left"
            );
        } else {
            assert_eq!(
                (a.ended, &a.heard),
                (Some(EndWire::Done), &whole),
                "{l:?}: request {q}"
            );
        }
    }
    for e in 0..STORES {
        assert!(
            h.pool[e].iter().all(|p| p.readers == 0),
            "{l:?}: a page is still read"
        );
        assert_eq!(
            h.pool[e].iter().filter(|p| p.cached).count(),
            h.cache.len(),
            "{l:?}: a page is lost"
        );
    }
    let held = |x: &Did| {
        if let Did::Hold(q, at) = x {
            Some((*q, *at))
        } else {
            None
        }
    };
    for (q, at) in h.did.iter().filter_map(held) {
        assert!(
            at < h.asked[&q].prompt.len(),
            "{l:?}: request {q} keeps a state at {at}, behind its prompt"
        );
    }
    let found = |x: &Did| {
        if let Did::Begin(_, PrefixReuse::Hit(n)) = x {
            *n as usize
        } else {
            0
        }
    };
    (
        h.did.iter().map(found).sum(),
        h.did.iter().filter(|x| **x == Did::Go).count(),
    )
}

fn number(name: &str, or: u64) -> u64 {
    std::env::var(name)
        .ok()
        .and_then(|n| n.parse().ok())
        .unwrap_or(or)
}

/// All loads of some seeds, with one, two and three batches in flight. `answers`:
/// [`Load::answers`].
fn hunt(recurrent_states: bool, answers: bool) {
    let (from, n) = (number("DEEP_FROM", 0), number("DEEP_SEEDS", 60));
    let kinds = [(24, false), (24, true), (60, false), (60, true)];
    let mut sums = [[[0; 2]; 3]; 4];
    let mut worst: Vec<(usize, u64, usize, usize)> = vec![];
    for seed in from..from + n {
        for ((pages, rough), sums) in kinds.into_iter().zip(&mut sums) {
            let mut one = 0;
            for (depth, sum) in (1..).zip(sums) {
                let (found, batches) = play(Load {
                    depth,
                    recurrent_states,
                    pages,
                    rough,
                    answers,
                    seed,
                });
                *sum = [sum[0] + found, sum[1] + batches];
                one = if depth == 1 { found } else { one };
                if !rough && depth == 2 && found < one {
                    worst.push((one - found, seed, pages, one));
                }
            }
        }
    }
    worst.sort_unstable();
    let worst: Vec<_> = worst.iter().rev().take(8).collect();
    println!("states {recurrent_states}, answers kept {answers}: tokens found again and batches, with 1, 2 and 3 on their way");
    kinds
        .iter()
        .zip(&sums)
        .for_each(|(k, s)| println!("  pages, rough {k:?}: {s:?}"));
    println!("  least with two (fewer by, seed, pages, with one): {worst:?}");
    // Whoever comes back finds with several batches in flight nearly what it finds with one.
    // Checked only with room in the pool and the same requests at the same ends: a rough load
    // differs with each depth.
    let even = &sums[2];
    for deep in even[1..].iter().filter(|_| answers) {
        assert!(deep[0] * 100 >= even[0][0] * 97, "{even:?}");
    }
}

/// **The number of batches in flight changes no token and loses no page**, whatever the clients do.
#[test]
fn several_on_their_way_serve_every_load() {
    [true, false]
        .into_iter()
        .for_each(|answers| hunt(false, answers));
}

/// The same for a model that keeps a recurrent state: each state that is kept is the one after the
/// tokens that the scheduler means.
#[test]
fn several_on_their_way_keep_the_right_states() {
    [true, false]
        .into_iter()
        .for_each(|answers| hunt(true, answers));
}

/// **A request that passes one whose input is kept has room for its own end.** One runs, the next
/// one waits for the tokens that both begin with, and the third, which needs few pages now and many
/// later, passes it. If the third were admitted with its input alone, it would take what is free,
/// lack the rest, and keep the one that it passed from its last page.
#[test]
fn who_passes_a_kept_place_can_come_to_its_end() {
    let mut h = Made {
        recurrent_states: true,
        ..Made::new(22)
    };
    let mut scheduler = h.scheduler();
    let common = tokens(100, 36);
    let first = [common.clone(), tokens(900, 1)].concat();
    let second = [common, tokens(800, 8)].concat();
    serve(
        &mut h,
        &mut scheduler,
        &[(0, first, 1), (0, second, 8), (1, tokens(5_000, 4), 60)],
    );
}

/// **The same with three that each fit alone, in a pool of 40 pages.** The first has 20 pages and
/// needs 21, the one that waits for its tokens has 11 and needs 13, and the one that passes has 5
/// and needs all 40. If it were admitted with its 5, the second would get a request slot after it,
/// lack a page in the middle of its answer while the third holds the rest, and be ended there:
/// nobody could go on.
#[test]
fn three_that_fit_alone_all_come_to_their_ends() {
    let mut h = Made {
        recurrent_states: true,
        ..Made::new(40)
    };
    let mut scheduler = h.scheduler();
    // The third one's text is as long as the pool.
    scheduler.knobs.places = 160;
    let common = tokens(100, 40);
    let first = [common.clone(), tokens(900, 40)].concat();
    let second = [common, tokens(800, 4)].concat();
    let who = serve(
        &mut h,
        &mut scheduler,
        &[(0, first, 4), (1, second, 8), (1, tokens(5_000, 20), 140)],
    );
    // The second one did wait, and went on after the tokens of the first.
    assert_eq!(began(&h, who[1]), Some(40), "{:?}", h.did);
}
