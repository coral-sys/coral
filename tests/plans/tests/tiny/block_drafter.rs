//! **A draft model of a block and a chain** (`coral_test_plans::tiny::block_drafter`), over the
//! same road as the one that goes on token by token: the plans, the server's writer, and a session
//! that runs on the simulated device. Its draft tokens are those of a separate program.
use crate::cpu_open::table;
use crate::drafter::{draft_plans, judged, refusal, batch_of, run_pass, writer, Asked};
use crate::drafter_serves::{all, go_round, Arrival, Network, Small, EIGHT, LARGE};
use crate::server::Shares;
use crate::reference::{greedy, last_rows, layer, normed, sum, times, token_row, Row};
use crate::token_engine::{Engine, Part};
use coral_simulated_driver::device::KernelTable;
use coral_planner_lm::plan::frame::Home;
use coral_planner_lm::plan::{BuildError, PlanRole, Plans};
use coral_plan_schema::kernel::BatchBucketWire;
use coral_plan_schema::model::ModelWire;
use coral_plan_schema::token_step::{ProposerSampling, Proposer, ProposerPart, TokenRule};
use coral_server_worker::wire::{PassPositionsWire, PassWire, PassValue};
use coral_test_plans::read::ReadPlans;
use coral_test_plans::tiny::block_drafter::{blocked, FILL, PASSES, ROWS};
use coral_test_plans::tiny::drafter::{drafted, Drafted};
use coral_test_plans::tiny::{StoredTensor, PROMPTS};
use std::num::NonZeroU64;

/// The model with that network, what its requests share, and whether a plan of the first pass alone
/// stands after each class beside the other one.
struct Blocked(Drafted, Proposer, Shares, bool);

fn network() -> Blocked {
    let d = drafted().expect("the model and its tensors");
    let p = blocked(&d).expect("the network");
    Blocked(d, p, Shares::Nothing, false)
}

/// The network's draft tokens behind `tokens`, up to the first one at which two tokens are too
/// close to say which a kernel's rounding takes.
fn sure_drafts(w: &[Row], own: &[Row], tokens: &[u32]) -> Vec<u32> {
    let (last, before) = tokens.split_last().expect("a word");
    let mut h: Vec<Row> = last_rows(w, before, None)
        .iter()
        .map(|row| normed(row, &own[11]))
        .collect();
    let tokens = std::iter::once(*last).chain(std::iter::repeat_n(FILL, ROWS as usize - 1));
    h.extend(tokens.map(|t| normed(&token_row(w, t), &own[10])));
    layer(own, &mut h, [false; 2]);
    let (mut out, mut token) = (vec![], *last);
    for row in &h[before.len()..] {
        let l = sum(
            &times(&w[20], &normed(row, &own[9])),
            &times(&w[20], &token_row(w, token)),
        );
        let mut order: Vec<usize> = (0..l.len()).collect();
        order.sort_by(|a, b| l[*b].total_cmp(&l[*a]));
        if l[order[0]] - l[order[1]] <= 1e-3 {
            break;
        }
        token = order[0] as u32;
        out.push(token);
    }
    out
}

/// The tensors as they are. With these numbers the token before weighs more in the chain's pick
/// than the block's row does.
fn as_is(_: &mut [StoredTensor]) {}

/// The block's rows lead: the network's last norm gives them eight times as large. Without this a
/// chain that takes another row would propose the same tokens.
fn the_rows_lead(all: &mut [StoredTensor]) {
    let last = all
        .iter_mut()
        .find(|t| t.name == "mtp.model.norm.weight")
        .expect("the network's last norm");
    last.values.iter_mut().for_each(|x| *x *= 8.0);
}

impl Small for Blocked {
    fn plans(&self, classes: &[BatchBucketWire], after: &[u64], width: NonZeroU64) -> Plans {
        // A plan of one pass is that of the first pass already.
        let alone: Vec<bool> = after.iter().map(|n| self.3 && *n > 1).collect();
        self.0
            .plans_alone(&self.1, classes, (after, &alone), width)
            .expect("plans")
    }
    fn data(&self) -> ModelWire {
        self.0.reference.data.clone()
    }
    fn stored(&self) -> Vec<StoredTensor> {
        self.0.tensors().expect("tensors")
    }
    fn table(&self) -> fn() -> KernelTable {
        table
    }
    fn tokens(&self, prompt: &[u32], n: usize) -> Vec<u32> {
        greedy(prompt, n, &as_is)
    }
    fn sure(&self, all: &[Row], tokens: &[u32]) -> Vec<u32> {
        let (w, own) = all.split_at(22);
        sure_drafts(w, own, tokens)
    }
    fn drafts_behind_a_page(&self) -> bool {
        true
    }
    fn keeps_alone(&self) -> bool {
        self.3
    }
    fn given(&self, passes: u64) -> u64 {
        passes.saturating_sub(PASSES - ROWS)
    }
    fn shares(&self) -> Shares {
        self.2
    }
}

/// The past alone stands after the class that takes prompts, all parts after the one for requests
/// that run.
const CLASSES: &[(BatchBucketWire, u64, u64)] = &[(LARGE, 1, ROWS), (EIGHT, PASSES, ROWS)];

/// **The tokens are the model's and each draft token is the separate program's**, for one client
/// and for several, whose prompts go in by pieces and beside those that run: the past has no hole,
/// and what a block kept after a request's last token is written over by the rows that come there.
#[test]
fn the_draft_model_proposes_by_a_block_and_a_chain() {
    for change in [as_is, the_rows_lead] {
        drafts_go_round(&Network {
            change,
            classes: CLASSES,
            full: 0,
        });
    }
}

/// Each of four clients alone, then eight, some of them after others.
fn drafts_go_round(net: &Network) {
    for prompt in [3, 0, 2, 7] {
        go_round(&network(), net, &all([(prompt, 0)]));
    }
    let come: [Arrival<'_>; 8] = all([
        (0, 0),
        (2, 0),
        (3, 0),
        (7, 1),
        (0, 3),
        (2, 4),
        (3, 5),
        (7, 6),
    ]);
    go_round(&network(), net, &come);
}

/// **Requests share the pages of equal beginnings beside this network**, since what it keeps of a
/// token goes by the model's row alone: one that asks the same again, and one that goes on with a
/// chat after its answer, which ended inside a block of draft tokens. Each hears the model's
/// tokens, and fewer tokens of prompts run than were asked. Behind an answer's last record that
/// fills a page the first pass alone goes, so that each draft token of the chat is the separate
/// program's too.
#[test]
fn beside_a_network_whose_rows_go_by_no_token_beginnings_are_shared() {
    let m = Blocked(
        drafted().expect("the model"),
        network().1,
        Shares::Pages,
        true,
    );
    for change in [as_is, the_rows_lead] {
        for (prompt, tokens) in [(0, 20), (0, 17), (3, 12)] {
            let first = coral_test_plans::tiny::CLIENTS[prompt].prompt;
            let chat = [first, &m.tokens(first, tokens)[..], &[3, 9, 27, 5, 2]].concat();
            let come = [
                (first, 0, tokens),
                (first, 1_000, tokens),
                (&chat[..], 2_000, 8),
            ];
            let come = come.map(|(prompt, turn, tokens)| Arrival {
                prompt,
                turn,
                tokens,
            });
            go_round(
                &m,
                &Network {
                    change,
                    classes: CLASSES,
                    full: 0,
                },
                &come,
            );
        }
    }
}

/// **Behind a step with prompts in it, a request that has a token gets draft tokens too**, where
/// all parts and the first alone stand behind each class: each row takes in as many draft tokens as
/// the network makes, behind its own prompt and beside those of others, each draft token is the
/// separate program's, and what a prompt that goes on leaves has no hole.
#[test]
fn behind_a_step_with_prompts_there_are_draft_tokens_too() {
    const BOTH: &[(BatchBucketWire, u64, u64)] = &[(LARGE, PASSES, ROWS), (EIGHT, PASSES, ROWS)];
    let m = Blocked(
        drafted().expect("the model"),
        network().1,
        Shares::Nothing,
        true,
    );
    for change in [as_is, the_rows_lead] {
        let net = Network {
            change,
            classes: BOTH,
            full: 0,
        };
        for prompt in [3, 0, 2, 7] {
            go_round(&m, &net, &all([(prompt, 0)]));
        }
        let come: [Arrival<'_>; 8] = all([
            (0, 0),
            (2, 0),
            (3, 0),
            (7, 1),
            (0, 3),
            (2, 4),
            (3, 5),
            (7, 6),
        ]);
        go_round(&m, &net, &come);
    }
}

/// The plans of the network after both classes.
fn plans(m: &Blocked) -> ReadPlans {
    let mut p = Small::plans(m, &[LARGE, EIGHT], &[1, PASSES], NonZeroU64::MIN);
    p.plans[1].takes_prompts = false;
    p.into()
}

/// The run of `pass` that is the table `role`.
fn run_of(p: &ReadPlans, pass: &PassWire, role: &str) -> usize {
    let staged = &p.plans[pass.plan as usize].staged;
    let of = staged
        .iter()
        .find(|(_, h, ..)| *h == Home::Shared(role.into()))
        .expect("the table");
    let mut at = 0;
    let mut last = None;
    for (i, run) in pass.runs.iter().enumerate() {
        if last.replace(run.buffer) != Some(run.buffer) {
            at = 0;
        }
        if (run.buffer, at) == (of.2 .0, of.3) {
            return i;
        }
        at += run.words.len() as u64
            * if run.kind == coral_server_worker::wire::IntKind::I64 {
                8
            } else {
                4
            };
    }
    panic!("no run is {role}")
}

/// **The verifier takes both plans, and the engine takes the writer's block of a batch**: the past
/// has the record's rows, the block its three behind the last token, and the chain keeps none, so
/// nothing is said of it. The same block with a row or a slot of the block one place too far is
/// refused.
#[test]
fn the_engine_takes_the_block_and_none_that_is_one_place_too_far() {
    let m = network();
    let p = plans(&m);
    assert_eq!(refusal(&m.0, &p.deployment), None);
    let q = draft_plans(&p);
    let PlanRole::Proposes { passes, .. } = &p.plans[q[1]].role else {
        panic!("a draft plan")
    };
    assert_eq!(
        passes
            .iter()
            .map(|w| w.proposed_tokens.is_some())
            .collect::<Vec<_>>(),
        [false, false, true, true, true]
    );
    let w = writer(&p);
    let pages = [0, 0, 0, 0];
    let asked = [Asked {
        pages: &pages,
        old: 0,
        tokens: vec![5],
        counts: 1,
    }];
    let right = w
        .prepare_draft_pass(1, &batch_of(&asked, |_| true))
        .expect("it fits")
        .expect("a pass")
        .clone();
    let said: Vec<Vec<(u32, u32)>> = right
        .stages
        .iter()
        .map(|s| s.requests.iter().map(|r| (r.old, r.count)).collect())
        .collect();
    assert_eq!(said, [[(0, 1)], [(1, ROWS as u32)]]);
    assert_eq!(
        right.params[5..],
        [ROWS as i64],
        "a parameter counts the rows of the block"
    );
    assert!(judged(&p, &right).is_ok(), "{:?}", judged(&p, &right).err());
    for change in [
        |r: &mut PassPositionsWire| r.old += 1,
        |r: &mut PassPositionsWire| r.count -= 1,
    ] {
        let mut wrong = right.clone();
        change(&mut wrong.stages[1].requests[0]);
        assert!(judged(&p, &wrong).is_err(), "{:?}", wrong.stages[1]);
    }
    let slots = run_of(&p, &right, "slots, pass 2");
    let mut wrong = right.clone();
    // From the first row's place to that of the next: two rows of the block in one place.
    let PassValue::Cell { at, .. } = &mut wrong.runs[slots].words[0] else {
        panic!("a slot")
    };
    *at += 1;
    assert!(judged(&p, &wrong).is_err());
    let mut wrong = right.clone();
    wrong.params[5] -= 1;
    assert!(judged(&p, &wrong).is_err(), "a row less than the block has");
}

/// **The chain takes the block's rows in order**: with its first two tables exchanged the draft
/// tokens are others, and with the right ones they are the separate program's. Beside a request
/// that wants none, whose rows the block has not got, the other's are the same.
#[test]
fn the_chain_takes_the_blocks_rows_in_order() {
    let m = network();
    let p = plans(&m);
    let mut tensors = m.stored();
    the_rows_lead(&mut tensors);
    let numbers: Vec<Row> = tensors
        .iter()
        .map(|t| t.values.iter().map(|x| f64::from(*x)).collect())
        .collect();
    let mut e = Engine::with(&p, &tensors, false, true);
    let pages: [Vec<i32>; 2] = [vec![7, 3, 12, 9], vec![1, 20, 5, 2]];
    let mut told: Vec<Vec<u32>> = PROMPTS.iter().map(|x| x.prompt.to_vec()).collect();
    let lens: Vec<usize> = told.iter().map(Vec::len).collect();
    let parts: Vec<Part<'_>> = told
        .iter()
        .zip(&pages)
        .map(|(t, pages)| Part {
            pages,
            start: 0,
            tokens: t,
        })
        .collect();
    let next = e.record(0, &parts);
    told.iter_mut().zip(&next).for_each(|(t, n)| t.push(*n));
    let w = writer(&p);
    // The past of the prompts, which leaves nothing for the host.
    assert!(!w.proposes_draft_tokens(0) && w.proposes_draft_tokens(1));
    let asked: Vec<Asked<'_>> = (0..2)
        .map(|s| Asked {
            pages: &pages[s],
            old: 0,
            tokens: told[s][1..].to_vec(),
            counts: lens[s],
        })
        .collect();
    let pass = w
        .prepare_draft_pass(0, &batch_of(&asked, |_| true))
        .expect("it fits")
        .expect("a pass")
        .clone();
    run(&mut e, &p, &pass, &asked);
    // A step of one token each, and its draft batch.
    let tokens: Vec<[u32; 1]> = next.iter().map(|n| [*n]).collect();
    let parts: Vec<Part<'_>> = (0..2)
        .map(|s| Part {
            pages: &pages[s],
            start: lens[s],
            tokens: &tokens[s],
        })
        .collect();
    let next = e.record(1, &parts);
    told.iter_mut().zip(&next).for_each(|(t, n)| t.push(*n));
    let asked: Vec<Asked<'_>> = (0..2)
        .map(|s| Asked {
            pages: &pages[s],
            old: lens[s],
            tokens: vec![next[s]],
            counts: 1,
        })
        .collect();
    let want: Vec<Vec<u32>> = told.iter().map(|t| m.sure(&numbers, t)).collect();
    assert!(
        want.iter().all(|g| g.len() == ROWS as usize),
        "two words are too close: {want:?}"
    );
    let mut heard = |wants: &dyn Fn(usize) -> bool, change: &dyn Fn(&mut PassWire)| {
        let batch = batch_of(&asked, wants);
        let mut pass = w
            .prepare_draft_pass(1, &batch)
            .expect("it fits")
            .expect("a pass")
            .clone();
        change(&mut pass);
        let left = run_pass(&mut e, &p, &pass, &asked);
        let mut said = vec![vec![]; 2];
        w.read_draft_outputs(1, &batch, &left, &mut |i, g| {
            let i = i.index();
            if batch.requests[i].resume_step.is_some() {
                said[i] = g.token_ids;
            }
        });
        said
    };
    assert_eq!(heard(&|_| true, &|_| {}), want);
    assert_eq!(
        heard(&|s| s == 1, &|_| {}),
        [vec![], want[1].clone()],
        "one of two"
    );
    let others = heard(&|_| true, &|pass| {
        let [a, b] = ["pick_rows, pass 3", "pick_rows, pass 4"].map(|role| run_of(&p, pass, role));
        let first = std::mem::take(&mut pass.runs[a].words);
        pass.runs[a].words = std::mem::replace(&mut pass.runs[b].words, first);
    });
    assert_ne!(
        others, want,
        "the chain with the block's first two rows exchanged"
    );
}

/// Runs a pass that leaves the host nothing.
fn run(e: &mut Engine<'_>, p: &ReadPlans, pass: &PassWire, asked: &[Asked<'_>]) {
    crate::drafter::write(e, p, pass, asked);
    assert!(p.plans[pass.plan as usize]
        .homes
        .iter()
        .all(|(_, h, _)| !matches!(h, Home::Outbox(_))));
}

/// What does not fit together is refused by its reason.
#[test]
fn a_block_that_does_not_fit_is_refused() {
    let m = network();
    let refused = |change: &dyn Fn(&mut Proposer)| {
        let mut p = m.1.clone();
        change(&mut p);
        match m
            .0
            .plans_of(&p, &[LARGE, EIGHT], &[1, PASSES], NonZeroU64::MIN)
        {
            Err(BuildError::Proposer(why)) => why,
            Err(other) => panic!("{other:?}"),
            Ok(_) => panic!("built"),
        }
    };
    let of_none = |p: &mut Proposer| {
        p.parts[1].tokens = TokenRule::Block {
            tokens: 0,
            token: FILL,
        }
    };
    assert!(refused(&of_none).starts_with("a block has a row at least"));
    let draft_tokens = |p: &mut Proposer| {
        let block = &mut p.parts[1];
        let settings = block.position.expect("a place");
        block.pick = Some(ProposerSampling {
            settings,
            proposed_token: block.output_node,
            vocab: 32,
        });
    };
    assert!(refused(&draft_tokens).contains("gives no draft token"));
    assert!(refused(&|p| p.parts[0].region_by_node.fill(None))
        .contains("for a later part has no region"));
    let hands_its_own = |p: &mut Proposer| {
        p.parts[2].output_node = p.parts[2].pick.expect("it picks").proposed_token
    };
    assert!(refused(&hands_its_own).contains("one slice of the whole row"));
    // A pass more than the block has rows would take the next request's row, and one in front of
    // the block or after a second one another place's.
    let short = |p: &mut Proposer| {
        p.parts[1].tokens = TokenRule::Block {
            tokens: ROWS - 1,
            token: FILL,
        }
    };
    assert!(refused(&short).contains("as many passes as it has rows at most"));
    let of_no_row = |p: &Proposer| ProposerPart {
        input_node: None,
        ..p.parts[2].clone()
    };
    for at in [1, 2] {
        assert!(refused(&|p| p.parts.insert(at, of_no_row(p)))
            .contains("goes on from the row and the draft token before it"));
    }
    assert!(refused(&|p| p.parts.insert(1, p.parts[1].clone())).contains("one block at most"));
    let silent = |p: &mut Proposer| p.parts[2].pick = None;
    assert!(refused(&silent).contains("and proposes one"));
    // A draft token in front of the block would go to a pass behind it, past the block.
    let early = |p: &mut Proposer| {
        let past = &mut p.parts[0];
        let settings = past.position.expect("a place");
        past.pick = Some(ProposerSampling {
            settings,
            proposed_token: past.output_node,
            vocab: 32,
        });
    };
    assert!(refused(&early).contains("in front of a block no pass proposes a token"));
    // What is kept is stored once: a node named twice, and one that no step computes.
    let twice = |p: &mut Proposer| {
        p.parts[0].stored_nodes = [&p.parts[0].stored_nodes[..1], &p.parts[0].stored_nodes].concat()
    };
    assert!(refused(&twice).contains("has kept nowhere else"));
    let of_a_weight = |p: &mut Proposer| {
        let past = &mut p.parts[0];
        let region = past.stored_nodes[0].0 as usize;
        let (weight, _) = past.weights[0];
        past.region_by_node[weight.0 as usize] = past.region_by_node[region];
        past.stored_nodes.push(weight);
    };
    assert!(refused(&of_a_weight).contains("no value that it computes"));
    let loaded = |p: &mut Proposer| p.parts[0].graph.loaded = vec![p.parts[0].output_node];
    assert!(refused(&loaded).contains("made by a load step"));
}
