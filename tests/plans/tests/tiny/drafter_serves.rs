//! **A server with a draft model of its own, on the CPU**: the session that runs, the server's
//! scheduler, its writer of passes and the plans of a small network. It is every link of the chain
//! but a GPU, its kernels and the published network.
//!
//! What it shows: each client hears the tokens of a separate program, whatever the draft model
//! proposes; no pass is refused; and each draft token that goes into a record is the one that the
//! separate program's network makes of that request's own tokens, over many rounds, behind pieces
//! of prompts, rejected draft tokens and the ends of pages.
//!
//! **A test run, not verified**: the declarations of its kernels are made up.
use crate::cpu_open::table;
use crate::cpu_server::open;
use crate::drafter::{drafts_from, drafts_over, ends_a_page, told_behind};
use crate::reference::{greedy, greedy_behind, last_rows, last_rows_behind, Row};
use crate::seen::Event;
use crate::server::{How, Shares};
use crate::wide_rule::{with_steps, Wide, WideRule};
use coral_server_scheduling_policy::SchedulingPolicy;
use coral_simulated_driver::device::KernelTable;
use coral_planner_lm::plan::{PlanRole, Plans};
use coral_plan_schema::kernel::BatchBucketWire;
use coral_plan_schema::model::ModelWire;
use coral_plan_schema::token_step::{PromptForm, TokenRule};
use coral_server_worker::{Executor, Clients, Scheduler, BatchExecutor};
use coral_test_plans::tiny::drafter::{drafted, windowed, Apart, Drafted, PASSES};
use coral_test_plans::tiny::paged::PAGE_ROWS;
use coral_test_plans::tiny::{StoredTensor, CLIENTS};
use coral_runtime_requests::{
    CallErrWire, EndWire, NamedTensorWire, ReqIdWire, RequestWire, ServerEndReason, StoreIdWire,
    StreamItemWire, CallRefusalWire,
};
use std::collections::{BTreeMap, BTreeSet};
use std::num::{NonZeroU32, NonZeroU64};

/// The steps that the rule judges at once.
const WIDTH: u32 = 4;
/// The most tokens of a request: the separate program is sure of so many after the prompts 0, 2, 3
/// and 7.
const TOKENS: usize = 20;

/// A client: its prompt, after how many records it comes, or sooner if nobody is left, and how many
/// tokens it wants.
#[derive(Clone, Copy)]
pub(crate) struct Arrival<'p> {
    pub(crate) prompt: &'p [u32],
    pub(crate) turn: usize,
    pub(crate) tokens: usize,
}

/// Clients by their prompt among [`CLIENTS`] and their turn, who want all the tokens.
pub(crate) fn all<const N: usize>(of: [(usize, usize); N]) -> [Arrival<'static>; N] {
    of.map(|(prompt, turn)| Arrival {
        prompt: CLIENTS[prompt].prompt,
        turn,
        tokens: TOKENS,
    })
}

fn request(prompt: &[u32], tokens: usize) -> RequestWire {
    let u32s = |name: &str, words: &[u32]| NamedTensorWire {
        name: name.into(),
        data: coral_runtime_requests::tensor::of_u32s(words),
    };
    let params = vec![
        u32s("max_new", &[tokens as u32]),
        u32s("sampling", &[0, 0, 1f32.to_bits(), 0]),
    ];
    RequestWire {
        inputs: vec![u32s("prompt", prompt)],
        params,
        rule: 0,
        label: 0,
    }
}

/// The draft model of a server, and where.
pub(crate) struct Network {
    /// A change of its tensors.
    pub(crate) change: fn(&mut [StoredTensor]),
    /// The classes of records, each with the passes behind it and the most draft tokens in a row of
    /// it. Prompts go into the first.
    pub(crate) classes: &'static [(BatchBucketWire, u64, u64)],
    /// So many records with draft tokens are refused, one after another: the store of states is
    /// full.
    pub(crate) full: usize,
}

/// The class that takes prompts.
pub(crate) const LARGE: BatchBucketWire = BatchBucketWire {
    requests: 32,
    tokens: 64,
};
/// One for eight requests with three draft tokens each.
pub(crate) const EIGHT: BatchBucketWire = BatchBucketWire {
    requests: 8,
    tokens: 32,
};

/// The network of [`drafted`], which is seldom right. As in a real deployment, there is one pass
/// after the class that takes prompts, and all of them after a class for requests that run.
const SELDOM: Network = Network {
    change: |_| {},
    classes: &[(LARGE, 1, 3), (EIGHT, PASSES, 3)],
    full: 0,
};

/// One that is often right, with a small class of four requests.
const OFTEN: Network = Network {
    change: habits,
    classes: &[
        (LARGE, 1, 3),
        (
            BatchBucketWire {
                requests: 4,
                tokens: 16,
            },
            PASSES,
            3,
        ),
    ],
    full: 0,
};

/// The records after which ten more requests come beside those that run ([`TO_EIGHT`]).
const WAVES: [usize; 3] = [9, 20, 32];

/// The classes of a deployment with draft tokens for up to eight requests: the large one takes any
/// number, no draft token, and has the one pass that keeps the network's cache whole.
const TO_EIGHT: &[(BatchBucketWire, u64, u64)] = &[(LARGE, 1, 0), (EIGHT, PASSES, 3)];

/// Those of the word norm of a network that is often right.
const NORM: [i16; 16] = [
    19, -5, -40, -38, -15, -2, 45, 10, -38, -48, -23, -2, 44, -17, -37, -39,
];

/// The draft model goes by the last token alone: its layer adds nothing, and the model's row counts
/// nothing. These sixteen numbers of its norm were searched for: with them its draft token behind a
/// token is often the one that the model gives, whose own words depend on all before them. So a
/// mistake in the network's cache does not show here; that is what [`SELDOM`] is for.
pub(crate) fn habits(all: &mut [StoredTensor]) {
    by_the_last_word(all, &NORM)
}
/// The same with other numbers.
pub(crate) fn by_the_last_word(all: &mut [StoredTensor], norm: &[i16; 16]) {
    let mut found = 0;
    for t in all.iter_mut().filter(|t| t.name.starts_with("mtp.")) {
        if t.name == "mtp.word_norm.weight" {
            t.values = norm.iter().map(|n| f32::from(*n) / 32.0).collect();
        } else if ["row_norm.weight", "o_proj.weight", "down_proj.weight"]
            .iter()
            .any(|end| t.name.ends_with(end))
        {
            t.values.fill(0.0);
        } else {
            continue;
        }
        found += 1;
    }
    assert_eq!(found, 4, "the network's tensors");
}

/// What happened to one request: its client, and how many tokens it was told.
struct Told {
    client: usize,
    tokens: usize,
    /// The plan of its last record.
    plan: usize,
    /// The draft tokens of its row on the way.
    draft_tokens: Vec<u32>,
}

/// One client alone, with prompts of 13, 5, 3 and 40 tokens. That of 3 leaves less room in its page
/// than the draft tokens take. That of 40 goes in by three records, and behind the first two nobody
/// wants a draft token: the network's cache has their rows too.
#[test]
fn the_draft_model_proposes_for_one_client() {
    for prompt in [3, 0, 2, 7] {
        drafts_go_round(&SELDOM, &all([(prompt, 0)]));
    }
}

/// Prompts of 3, 13 and 40 tokens side by side, one of them after running requests, and one that
/// has been there before. Then eight, six of them after others.
#[test]
fn the_draft_model_proposes_for_clients_side_by_side() {
    drafts_go_round(&SELDOM, &all([(2, 0), (3, 0), (7, 3), (3, 9)]));
    // Eight, by the four prompts whose twenty tokens the separate program is sure of. Some draft
    // tokens are right, so requests go on several tokens at once.
    let kept = drafts_go_round(
        &SELDOM,
        &all([
            (0, 0),
            (2, 0),
            (3, 0),
            (7, 1),
            (0, 3),
            (2, 4),
            (3, 5),
            (7, 6),
        ]),
    );
    assert!(kept[1..].iter().sum::<usize>() > 0, "no draft token stayed");
}

/// **One, two and three draft tokens stay at once**, for one client and for several side by side,
/// with a class of one pass and one of several in a session: a request goes from one to the other
/// and back, and the network's cache has its rows from both.
#[test]
fn a_network_that_is_often_right_brings_several_tokens_at_once() {
    let alone = [0, 2, 3, 7].map(|prompt| drafts_go_round(&OFTEN, &all([(prompt, 0)])));
    let kept = |n: usize| alone.iter().map(|k| k[n]).sum::<usize>();
    assert!(
        (0..=3).all(|n| kept(n) > 0),
        "how often none, one, two and three stayed: {alone:?}"
    );
    let four = drafts_go_round(&OFTEN, &all([(0, 0), (2, 0), (3, 2), (7, 5)]));
    assert!(four.iter().all(|n| *n > 0), "{four:?}");
    // Eight do not fit the small class while all of them run.
    drafts_go_round(
        &OFTEN,
        &all([
            (0, 0),
            (2, 0),
            (3, 0),
            (7, 1),
            (0, 3),
            (2, 4),
            (3, 5),
            (7, 6),
        ]),
    );
}

/// **Where the store of states is full, the rows go at once without their draft tokens**: each
/// client hears the same tokens, no request ends for it, each refusal is counted, and with the next
/// record that has room the draft tokens are back.
#[test]
fn draft_tokens_that_find_no_room_for_their_states_are_left_out_of_one_record() {
    let net = Network { full: 3, ..OFTEN };
    drafts_go_round(&net, &all([(0, 0)]));
    drafts_go_round(&net, &all([(0, 0), (2, 0), (3, 2), (7, 5)]));
}

/// **More requests than the class with draft tokens holds**: twelve and more of different lengths,
/// who run without draft tokens while more than eight are there, and with them again when eight are
/// left. The line is crossed several times both ways. The network's cache is whole each time: its
/// draft tokens are the separate program's again at once.
#[test]
fn draft_tokens_stop_above_eight_requests_and_come_back() {
    // Twelve who are there from the start, and three waves of ten short ones, each when eight or
    // fewer are left. So the line is crossed once down at first, and up and down by each wave.
    let first = [20, 5, 18, 6, 20, 7, 16, 8, 19, 6, 17, 9].map(|tokens| (0, tokens));
    let wave = |turn| [4, 5, 6, 7, 8, 4, 5, 6, 7, 8].map(|tokens| (turn, tokens));
    let come = first
        .into_iter()
        .chain(WAVES.into_iter().flat_map(wave))
        .zip([0, 2, 3].into_iter().cycle());
    let comes: Vec<_> = come
        .map(|((turn, tokens), prompt)| Arrival {
            prompt: CLIENTS[prompt].prompt,
            turn,
            tokens,
        })
        .collect();
    for change in [SELDOM.change, OFTEN.change] {
        drafts_go_round(
            &Network {
                change,
                classes: TO_EIGHT,
                full: 0,
            },
            &comes,
        );
    }
}

/// **Every request slot taken**: thirty-two requests in one record, as many as the server has
/// request slots for. Eight of them outlast the others, so the class with draft tokens has them at
/// the end, with draft tokens at once.
#[test]
fn thirty_two_requests_run_in_one_record() {
    let long = [(2, 17); 8];
    let short = [(0, 8), (2, 9), (0, 10), (2, 11)]
        .into_iter()
        .cycle()
        .take(24);
    let comes: Vec<_> = long
        .into_iter()
        .chain(short)
        .map(|(prompt, tokens)| Arrival {
            prompt: CLIENTS[prompt].prompt,
            turn: 0,
            tokens,
        })
        .collect();
    for change in [SELDOM.change, OFTEN.change] {
        drafts_go_round(
            &Network {
                change,
                classes: TO_EIGHT,
                full: 0,
            },
            &comes,
        );
    }
}

fn as_is(_: &mut [StoredTensor]) {}

/// A small model with a network, as this file serves it.
pub(crate) trait Small {
    /// The plans of `classes`, with so many passes after each, for a rule that judges `width` steps
    /// at once.
    fn plans(&self, classes: &[BatchBucketWire], after: &[u64], width: NonZeroU64) -> Plans;
    /// The model's data.
    fn data(&self) -> ModelWire;
    /// The checkpoint.
    fn stored(&self) -> Vec<StoredTensor>;
    /// Its kernels' programs.
    fn table(&self) -> fn() -> KernelTable;
    /// The separate program's tokens behind `prompt`.
    fn tokens(&self, prompt: &[u32], n: usize) -> Vec<u32>;
    /// The draft tokens that the separate program is sure of behind `tokens`, by the numbers `all`
    /// of the checkpoint.
    fn sure(&self, all: &[Row], tokens: &[u32]) -> Vec<u32>;
    /// A row at a page's last place is told 0 for the token behind it. A network whose first draft
    /// token comes from that row proposes nothing there; one that makes it in a pass of its own is
    /// told the real one.
    fn drafts_behind_a_page(&self) -> bool {
        false
    }
    /// Beside each plan of several passes stands one of the first pass alone, for records behind
    /// which nobody wants a draft token. Every served target has them.
    fn keeps_alone(&self) -> bool {
        true
    }
    /// The draft tokens that so many passes give.
    fn given(&self, passes: u64) -> u64 {
        passes
    }
    /// What later requests find of those before them. The rows of the network that they find are
    /// those that their own passes would have made, so each draft token is still the separate
    /// program's.
    fn shares(&self) -> Shares {
        Shares::Nothing
    }
    /// Whether each request's own text is searched beside the network, and when its draft tokens
    /// are taken.
    fn beside(&self) -> Option<&'static After> {
        None
    }
}

/// Takes the draft tokens of a request's own text behind a match of at least so many tokens.
#[derive(Clone, Copy)]
pub(crate) struct After(u32);

impl SchedulingPolicy for After {
    fn describe(&self) -> Vec<String> {
        vec![]
    }
    fn text_before_drafter(&self) -> Option<u32> {
        Some(self.0)
    }
}

/// Whether `drafts` stand in `tokens` behind an earlier place where its last `same` tokens stand
/// too. At the end of `tokens` they go on with themselves, as a text in a loop does.
fn from_its_text(tokens: &[u32], drafts: &[u32], same: usize) -> bool {
    let Some(end) = tokens.len().checked_sub(same).map(|at| &tokens[at..]) else {
        return false;
    };
    let on = [tokens, drafts].concat();
    !drafts.is_empty()
        && (same..tokens.len())
            .any(|at| tokens[..at].ends_with(end) && on[at..].starts_with(drafts))
}

/// The one without a state.
impl Small for Drafted {
    fn plans(&self, classes: &[BatchBucketWire], after: &[u64], width: NonZeroU64) -> Plans {
        // A step whose requests all stand at a page's last place wants no draft token: its rows are
        // written by a plan of the first pass alone.
        let alone: Vec<bool> = after.iter().map(|n| *n > 1).collect();
        self.plans_alone(&self.proposer(), classes, (after, &alone), width)
            .expect("plans")
    }
    fn data(&self) -> ModelWire {
        self.reference.data.clone()
    }
    fn stored(&self) -> Vec<StoredTensor> {
        self.tensors().expect("tensors")
    }
    fn table(&self) -> fn() -> KernelTable {
        table
    }
    fn tokens(&self, prompt: &[u32], n: usize) -> Vec<u32> {
        greedy(prompt, n, &as_is)
    }
    fn sure(&self, all: &[Row], tokens: &[u32]) -> Vec<u32> {
        let (w, own) = all.split_at(22);
        drafts_from(
            w,
            own,
            told_behind(tokens),
            last_rows(w, &tokens[..tokens.len() - 1], None),
        )
    }
}

/// The same model and network, with what a target may choose.
struct Chosen {
    of: Drafted,
    /// The network is in two parts, as a trained draft head: the first keeps its rows alone, the
    /// second drafts for one row a request.
    two: bool,
    /// The first pass behind every step only keeps keys and values, and the next one reads its row.
    keeps_first: bool,
    /// How far back the second part looks; 0: over the whole text.
    window: usize,
    /// How many places the model's last layer sees, whose rows and the network's then lie in a
    /// store that gives old pages back. `None`: all.
    sees: Option<usize>,
    shares: Shares,
    beside: Option<&'static After>,
}

/// How far back a network with a window looks here. Its pages have 4 places.
const WINDOW: usize = 8;

/// The classes of a network in two parts, both of which stand behind each class.
const IN_TWO: &[(BatchBucketWire, u64, u64)] = &[(LARGE, PASSES + 1, 3), (EIGHT, PASSES + 1, 3)];

impl Chosen {
    fn new(two: bool, window: usize, shares: Shares) -> Chosen {
        Chosen {
            of: drafted().expect("the model and its network"),
            two,
            keeps_first: false,
            window,
            sees: None,
            shares,
            beside: None,
        }
    }

    /// The network in two parts, whose rows lie with those of the model's last layer in a store
    /// that gives a page back once [`WINDOW`] places follow it.
    fn behind_the_window(shares: Shares) -> Chosen {
        let apart = Apart {
            steps: WINDOW as u64,
            pages: 161,
        };
        Chosen {
            of: windowed(apart).expect("the model and its network"),
            sees: Some(WINDOW),
            ..Chosen::new(true, WINDOW, shares)
        }
    }

    /// The rows of the model for all of `tokens` but the last.
    fn rows_of(&self, w: &[Row], tokens: &[u32]) -> Vec<Row> {
        let before = &tokens[..tokens.len() - 1];
        match self.sees {
            None => last_rows(w, before, None),
            Some(steps) => last_rows_behind(w, before, steps),
        }
    }

    /// The networks to serve it with: one that goes by all rows, and one that is often right.
    fn nets(&self) -> [Network; 2] {
        [SELDOM, OFTEN].map(|net| {
            if self.two {
                Network {
                    classes: IN_TWO,
                    ..net
                }
            } else {
                net
            }
        })
    }
}

impl Small for Chosen {
    fn plans(&self, classes: &[BatchBucketWire], after: &[u64], width: NonZeroU64) -> Plans {
        if self.keeps_first {
            return self
                .of
                .plans_keeping(&self.of.proposer(), classes, after, width)
                .expect("plans");
        }
        if !self.two {
            return Small::plans(&self.of, classes, after, width);
        }
        let parts = self.of.proposer_in_two().expect("two parts");
        let mut plans = self
            .of
            .plans_alone(&parts, classes, (after, &vec![true; classes.len()]), width)
            .expect("plans");
        for p in &mut plans.plans {
            let PlanRole::Proposes { passes, .. } = &mut p.role else {
                continue;
            };
            for w in passes {
                assert_eq!(
                    w.reach,
                    if w.tokens == TokenRule::Every {
                        None
                    } else {
                        Some(0)
                    },
                    "which part looks back"
                );
                w.reach = w.reach.map(|_| self.window as u64);
            }
        }
        plans
    }
    fn data(&self) -> ModelWire {
        self.of.data()
    }
    fn stored(&self) -> Vec<StoredTensor> {
        self.of.stored()
    }
    fn table(&self) -> fn() -> KernelTable {
        table
    }
    fn tokens(&self, prompt: &[u32], n: usize) -> Vec<u32> {
        match self.sees {
            None => Small::tokens(&self.of, prompt, n),
            Some(steps) => greedy_behind(prompt, n, steps),
        }
    }
    /// The network in two parts drafts from its last row once more, one place behind it. Its window
    /// ends with the last pass, which is [`PASSES`] places behind that row.
    fn sure(&self, all: &[Row], tokens: &[u32]) -> Vec<u32> {
        if !self.two {
            return self.of.sure(all, tokens);
        }
        let (w, own) = all.split_at(22);
        let (mut behind, mut hidden) = (told_behind(tokens), self.rows_of(w, tokens));
        behind.extend(tokens.last());
        hidden.extend(hidden.last().cloned());
        let ends = tokens.len() - 1 + PASSES as usize;
        let from = if self.window == 0 {
            0
        } else {
            ends.saturating_sub(self.window).next_multiple_of(4)
        };
        drafts_over(w, own, (behind, hidden), from)
    }
    fn drafts_behind_a_page(&self) -> bool {
        self.two
    }
    fn given(&self, passes: u64) -> u64 {
        passes - u64::from(self.two)
    }
    fn shares(&self) -> Shares {
        self.shares
    }
    fn beside(&self) -> Option<&'static After> {
        self.beside
    }
}

/// **Requests share pages beside a network that makes a row from the token behind it too**: one
/// asks the same again, and one goes on with the chat behind an answer that ends inside a page,
/// right at its end or one word behind it. Each hears the model's tokens, fewer tokens of prompts
/// run than were asked, and **every draft token is the separate program's, which knows no page**:
/// so no row that a request finds is another than its own passes would have made, and none is
/// missing.
#[test]
fn beside_a_network_that_reads_the_next_token_chats_go_on_behind_their_pages() {
    chats_go_on(&Chosen::new(false, 0, Shares::Pages));
}

/// **The same of a network in two parts, and with a window**, as a trained draft head has them.
#[test]
fn beside_a_network_in_two_parts_chats_go_on_behind_their_pages() {
    for window in [0, WINDOW] {
        chats_go_on(&Chosen::new(true, window, Shares::Pages));
    }
}

/// **The same where old pages leave**: the network's rows lie with those of a layer that sees the
/// last places alone, in a store whose pages leave a request while it runs. Prompts end and answers
/// go on at each place of a page, so passes run right before a page leaves and right behind it.
/// Every draft token is still the separate program's, no pass is refused, and as many are taken as
/// where every page stays.
#[test]
fn a_networks_rows_may_lie_where_old_pages_leave() {
    let m = Chosen::behind_the_window(Shares::Nothing);
    for net in &m.nets() {
        for prompt in [3, 0, 2, 7] {
            go_round(&m, net, &all([(prompt, 0)]));
        }
        go_round(
            &m,
            net,
            &all([
                (0, 0),
                (2, 0),
                (3, 0),
                (7, 1),
                (0, 3),
                (2, 4),
                (3, 5),
                (7, 6),
            ]),
        );
    }
}

/// **Chats that come back find their pages there too**: the last pages of an earlier text, whose
/// rows the network's passes made for that text, and its passes go on from them.
#[test]
fn chats_go_on_where_old_pages_leave() {
    chats_go_on(&Chosen::behind_the_window(Shares::Pages));
}

/// **The same where each request's own text is searched too**, and its draft tokens are taken
/// behind any match, behind one of two tokens, or never. A pass from which nobody wants a draft
/// token, in the middle of an answer, keeps the network's rows as any other: each draft token that
/// does not come from the text is still the separate program's.
#[test]
fn chats_go_on_behind_their_pages_where_texts_are_searched_too() {
    for choice in [&After(1), &After(2), &After(u32::MAX)] {
        for two in [false, true] {
            chats_go_on(&Chosen {
                beside: Some(choice),
                ..Chosen::new(two, if two { WINDOW } else { 0 }, Shares::Pages)
            });
        }
    }
}

/// **The same where the first pass only keeps keys and values, behind every step**: the pass with
/// one row a request reads what is kept of its row, so a later pass finds each row of the chat.
/// With a row left out of what counts, the draft tokens would be those of a network that forgot the
/// text in front of it.
#[test]
fn behind_a_first_pass_that_only_keeps_no_row_of_a_chat_is_forgotten() {
    chats_go_on(&Chosen {
        keeps_first: true,
        ..Chosen::new(false, 0, Shares::Pages)
    });
}

/// Serves chats of the model `m` that end at each place of a page.
fn chats_go_on(m: &Chosen) {
    for net in &m.nets() {
        for (prompt, tokens) in [(0, 17), (0, 18), (0, 19), (0, 20), (3, 12), (3, 13)] {
            let first = CLIENTS[prompt].prompt;
            let chat = [first, &m.tokens(first, tokens)[..], &[3, 9, 27, 5, 2]].concat();
            let come = [
                (first, 0, tokens),
                (first, 1_000, tokens),
                (&chat[..], 2_000, 8),
            ];
            go_round(
                m,
                net,
                &come.map(|(prompt, turn, tokens)| Arrival {
                    prompt,
                    turn,
                    tokens,
                }),
            );
        }
    }
}

/// **A network that attends to the last places alone reads from the start of a page inside its
/// window**, in each pass of each record, behind pieces of prompts that are longer than the window
/// too, for one client and for several side by side: its draft tokens are those of the separate
/// program with that window, and not those that the whole text gives.
#[test]
fn a_network_with_a_window_proposes_by_its_last_places() {
    let (m, whole) = (
        Chosen::new(true, WINDOW, Shares::Nothing),
        Chosen::new(true, 0, Shares::Nothing),
    );
    let [seldom, _] = m.nets();
    for prompt in [3, 0, 2, 7] {
        go_round(&m, &seldom, &all([(prompt, 0)]));
    }
    go_round(
        &m,
        &seldom,
        &all([
            (0, 0),
            (2, 0),
            (3, 0),
            (7, 1),
            (0, 3),
            (2, 4),
            (3, 5),
            (7, 6),
        ]),
    );
    let numbers: Vec<Row> = m
        .stored()
        .iter()
        .map(|t| t.values.iter().map(|x| f64::from(*x)).collect())
        .collect();
    let text = [CLIENTS[7].prompt, &m.tokens(CLIENTS[7].prompt, TOKENS)[..]].concat();
    let others = (20..text.len())
        .filter(|n| m.sure(&numbers, &text[..*n]) != whole.sure(&numbers, &text[..*n]))
        .count();
    assert!(
        others > 5,
        "{others} places of the longest text at which the window changes a draft token"
    );
}

/// Serves the clients `comes` with the draft tokens of `net`, and holds their tokens and every
/// draft token against the separate program. Gives how often none, one, two and three draft tokens
/// of a row stayed.
fn drafts_go_round(net: &Network, comes: &[Arrival<'_>]) -> [usize; WIDTH as usize] {
    go_round(&drafted().expect("the model and its network"), net, comes)
}

/// The same with the model `m`.
pub(crate) fn go_round(
    m: &dyn Small,
    net: &Network,
    comes: &[Arrival<'_>],
) -> [usize; WIDTH as usize] {
    let classes: Vec<_> = net.classes.iter().map(|c| c.0).collect();
    let passes_after: Vec<_> = net.classes.iter().map(|c| c.1).collect();
    let width = NonZeroU64::from(NonZeroU32::new(WIDTH).expect("some steps"));
    let mut plans = m.plans(&classes, &passes_after, width);
    for (q, plan) in plans.plans.iter_mut().enumerate().take(classes.len()) {
        // The builder says how many draft tokens the plan has room for.
        assert!(
            net.classes[q].2 <= plan.draft_tokens && plan.draft_tokens < u64::from(WIDTH),
            "plan {q}: {}",
            plan.draft_tokens
        );
        (plan.draft_tokens, plan.takes_prompts) = (net.classes[q].2, q == 0);
    }
    let mut model = m.data();
    for specs in [&mut plans.deployment.policy.decode, &mut model.decode] {
        assert_eq!(specs.len(), 1, "one decode rule");
        with_steps(&mut specs[0].attributes);
    }
    let mut stored = m.stored();
    (net.change)(&mut stored);
    let numbers = |name: &str| {
        stored
            .iter()
            .find(|w| w.name == name)
            .expect("a weight")
            .values
            .clone()
    };
    let how = How {
        slots: 32,
        width: WIDTH,
        piece: Some(16),
        prompt: PromptForm::Pieces,
        drafts: true,
        shares: m.shares(),
        values: None,
    };
    let mut s = open::<Wide, WideRule, _, _>(&plans, &model, &numbers, m.table(), &how);

    if let Some(choice) = m.beside() {
        s.scheduler = s.scheduler.with_policy(Box::new(*choice));
    }
    s.session.no_states = net.full;

    let want: Vec<Vec<u32>> = comes.iter().map(|c| m.tokens(c.prompt, c.tokens)).collect();
    let (wakers, queue) = (Clients::default(), s.session.intake().expect("a queue"));
    let mut streams = vec![];
    let mut heard: Vec<(Vec<u32>, Option<EndWire>)> =
        comes.iter().map(|_| (vec![], None)).collect();
    let mut of: BTreeMap<u64, Told> = BTreeMap::new();
    let mut served: Vec<ReqIdWire> = vec![];
    let mut there = vec![false; comes.len()];
    for _ in 0..500 {
        let sent = s
            .session
            .events
            .iter()
            .filter(|e| matches!(e, Event::Sent { .. }))
            .count();
        let next = (0..comes.len())
            .filter(|c| !there[*c])
            .map(|c| comes[c].turn)
            .min();
        let now = if served.is_empty() {
            next.unwrap_or(0).max(sent)
        } else {
            sent
        };
        let come: Vec<usize> = (0..comes.len())
            .filter(|c| !there[*c] && comes[*c].turn <= now)
            .collect();
        come.iter().for_each(|c| there[*c] = true);
        let answers: Vec<_> = come
            .iter()
            .map(|c| queue.ask(request(comes[*c].prompt, comes[*c].tokens)))
            .collect();
        let new = s.session.admit_waiting().roots();
        assert_eq!(new.len(), come.len(), "all are let in");
        for ((c, root), mut answer) in come.iter().zip(&new).zip(answers) {
            let name = s.session.request_of(*root).expect("the root's request");
            served.push(name);
            of.insert(
                name.number,
                Told {
                    client: *c,
                    tokens: 0,
                    plan: 0,
                    draft_tokens: vec![],
                },
            );
            streams.push((*c, answer.take().expect("an answer").expect("it is let in")));
        }
        let (on, gone): (Vec<_>, Vec<_>) = served.drain(..).partition(|q| s.session.is_live(*q));
        for q in &gone {
            let _nobody_sleeps = s.session.end_request(*q, ServerEndReason::Cancelled);
        }
        served = on;
        let _next = s
            .scheduler
            .schedule(&mut s.session, &wakers, new, &gone)
            .expect("the session goes on");
        for (c, stream) in &mut streams {
            while let Some(x) = stream.try_next() {
                match x {
                    StreamItemWire::Chunk(x) => {
                        let tokens =
                            coral_runtime_requests::tensor::words(&x.data).expect("tokens");
                        heard[*c]
                            .0
                            .extend(tokens.map(|w| u32::try_from(w).expect("a word")));
                    }
                    StreamItemWire::End(e) => heard[*c].1 = Some(e),
                }
            }
        }
        if streams.len() == comes.len() && heard.iter().all(|h| h.1.is_some()) && served.is_empty()
        {
            break;
        }
    }
    let right: Vec<_> = want
        .iter()
        .map(|w| (w.clone(), Some(EndWire::Done)))
        .collect();
    assert_eq!(heard, right, "each client's words and its end");

    // Every draft token that went into a record, against the separate program's network.
    let all: Vec<Row> = stored
        .iter()
        .map(|t| t.values.iter().map(|x| f64::from(*x)).collect())
        .collect();
    let (mut records, mut passes, mut same, mut stayed) = (0, 0, 0, [0; WIDTH as usize]);
    let mut by_plan = vec![0; classes.len()];
    // Each record: its plan, its requests, and its draft tokens.
    let mut held: Vec<(u32, usize, usize)> = vec![];
    // What is wrong, looked at after the walk: so one run shows every row.
    let mut wrong: Vec<String> = vec![];
    // Records refused for want of room, and whether the last one was: its rows go again without
    // draft tokens.
    let (mut refused, mut again) = (0, false);
    // The tokens of prompts that records ran, and the draft tokens that came from a request's own
    // text.
    let (mut taken_in, mut of_text) = (0, 0);
    for event in &s.session.events {
        match event {
            Event::Sent { plan, rows } => {
                records += 1;
                by_plan[*plan as usize] += 1;
                let without = std::mem::take(&mut again);
                held.push((
                    *plan,
                    rows.len(),
                    rows.iter().map(|(_, r)| r.draft_tokens.len()).sum(),
                ));
                for (q, asked) in rows {
                    let t = of.get_mut(q).expect("a request");
                    t.draft_tokens.clone_from(&asked.draft_tokens);
                    let before = std::mem::replace(&mut t.plan, *plan as usize);
                    if let Some((from, to)) = asked.input {
                        taken_in += (to - from) as usize;
                        continue;
                    }
                    let tokens = [comes[t.client].prompt, &want[t.client][..t.tokens]].concat();
                    if m.beside()
                        .is_some_and(|c| from_its_text(&tokens, &asked.draft_tokens, c.0 as usize))
                    {
                        of_text += asked.draft_tokens.len();
                        continue;
                    }
                    let sure = m.sure(&all, &tokens);
                    let n = sure.len().min(asked.draft_tokens.len());
                    let at = format!(
                        "client {}, word {}: draft tokens {:?}, the program's {sure:?}",
                        t.client, t.tokens, asked.draft_tokens
                    );
                    if asked.draft_tokens[..n] != sure[..n] {
                        wrong.push(format!("another draft token, {at}"));
                    }
                    same += n;
                    // As many as the passes after its last record gave and this class takes, and
                    // none past the request's last token.
                    let given =
                        m.given(passes_after[before])
                            .min(net.classes[*plan as usize].2) as usize;
                    let most = if without || (!m.drafts_behind_a_page() && ends_a_page(&tokens)) {
                        0
                    } else {
                        given.min(comes[t.client].tokens.saturating_sub(t.tokens + 1))
                    };
                    // One fewer where the last would stand at a page's last place: behind that one
                    // the network proposes nothing.
                    let last_ends_a_page = (tokens.len() + most).is_multiple_of(PAGE_ROWS as usize);
                    let most = most
                        - usize::from(!m.drafts_behind_a_page() && most > 0 && last_ends_a_page);
                    if asked.draft_tokens.len() != most {
                        wrong.push(format!("{most} wanted, {at}"));
                    }
                }
            }
            Event::Passed { said } => {
                if said.is_err() {
                    wrong.push(format!("a pass is refused: {said:?}"));
                }
                passes += 1;
            }
            Event::Judged { request, .. } => {
                let t = of.get_mut(request).expect("a request");
                let tokens = &want[t.client][t.tokens..];
                let kept = t
                    .draft_tokens
                    .iter()
                    .zip(tokens)
                    .take_while(|(g, w)| g == w)
                    .count();
                if !t.draft_tokens.is_empty() {
                    stayed[kept] += 1;
                }
                t.tokens = (t.tokens + kept + 1).min(comes[t.client].tokens);
            }
            Event::Refused {
                why: CallErrWire::Refused(CallRefusalWire::StatesUnkept),
                rows,
            } if refused < net.full => {
                assert!(
                    !again && rows.iter().any(|(_, r)| !r.draft_tokens.is_empty()),
                    "no draft token, and refused: {rows:#?}"
                );
                (refused, again) = (refused + 1, true);
            }
            Event::Refused { why, rows } => panic!("a record is refused: {why:?}: {rows:#?}"),
            Event::Left { .. } => {}
        }
    }
    let free = s.session.free_page_count(StoreIdWire(0));
    assert!(
        free.is_some_and(|n| n > 0),
        "{free:?} pages of the request slots are free behind the last request"
    );
    println!("{:?}", s.scheduler.went());
    assert_eq!(refused, net.full, "refused for want of room");
    let counts = Scheduler::counts(&s.scheduler).expect("it counts");
    let line = coral_server_worker::line(&counts.list(), "");
    let said = if refused == 0 {
        "batches_retried_without_drafts=0".into()
    } else {
        format!("batches_retried_without_drafts[StatesUnkept]={refused}")
    };
    assert!(line.split(' ').any(|c| c == said), "{}", line);
    println!("records by class {by_plan:?}, {passes} passes, {same} draft tokens as the separate program's; none, one, two and three stayed {stayed:?} times");
    assert!(wrong.is_empty(), "{wrong:#?}");
    let asked: usize = comes.iter().map(|c| c.prompt.len()).sum();
    println!("{taken_in} of {asked} words of prompts ran");
    assert!(
        (taken_in < asked) == (m.shares() != Shares::Nothing),
        "{taken_in} of {asked} words of prompts ran"
    );
    // After every record but one from which nobody goes on, or, without a plan that keeps rows and
    // proposes nothing, one from which nobody wants a draft token: a request's last two.
    let none = comes.len() * if m.keeps_alone() { 1 } else { 2 };
    assert!(
        passes + none >= records && passes > 5,
        "{passes} passes behind {records} records"
    );
    assert!(
        by_plan.iter().all(|n| *n > 0),
        "a class without a record: {by_plan:?}"
    );
    // How many draft tokens each row has to have was asked above. Of all that there were, the
    // separate program was sure of most, and those were compared.
    let given = held.iter().map(|h| h.2).sum::<usize>() - of_text;
    let searched = m.beside().is_some_and(|c| c.0 == 1);
    println!("{of_text} draft tokens from the requests' own texts, {given} from the network");
    assert!(!searched || of_text > 0, "no draft token came from a text");
    assert!(2 * same > given, "{same} draft tokens compared of {given}");
    assert!(of.values().all(|t| t.tokens == comes[t.client].tokens));
    if net.classes == TO_EIGHT {
        let above = |h: &(u32, usize, usize)| h.1 > EIGHT.requests as usize;
        let crossed = held
            .windows(2)
            .filter(|w| above(&w[0]) != above(&w[1]))
            .count();
        println!("plan, requests and draft tokens by record: {held:?}");
        // The large class has no draft token. The first record of the small one behind it has some
        // again: the pass behind the large one gave them. If each of its requests is about to end a
        // page, the second has.
        assert!(held.iter().all(|h| h.0 != 0 || h.2 == 0), "{held:?}");
        let again =
            |i: usize| held[i].2 > 0 || held.get(i + 1).is_some_and(|h| h.0 == 1 && h.2 > 0);
        assert!(
            (1..held.len()).all(|i| (held[i - 1].0, held[i].0) != (0, 1) || again(i)),
            "{held:?}"
        );
        // Down once at first, and up and down again by each wave that comes later.
        let waves: BTreeSet<_> = comes.iter().map(|c| c.turn).filter(|t| *t > 0).collect();
        assert_eq!(
            crossed,
            1 + 2 * waves.len(),
            "how often the line is crossed: {held:?}"
        );
        // All who are there from the start run side by side in some record.
        let start = comes.iter().filter(|c| c.turn == 0).count();
        assert!(
            held.iter().any(|h| h.1 >= start),
            "{start} at the start: {held:?}"
        );
    }
    stayed
}
