//! A step's line says what the step is: every reader's answer is compared with a plain list of the
//! steps, on graphs whose steps fit in a line and on graphs whose steps do not.
#![allow(clippy::cast_possible_truncation, reason = "small numbers")]
use super::*;

/// What a step is, according to the links that were made.
struct Is {
    at: StepHandle,
    req: usize,
    number: usize,
    parents: Vec<Option<usize>>,
    len: usize,
    stage: u64,
    fed: Option<Vec<u8>>,
    token_ids: Vec<u8>,
    input_rows: Option<usize>,
}

/// A schema of `edges` parent edges and input tokens of `words` numbers each. The first edge
/// chains; on every other one a step that takes a token in has no parent.
fn wide(edges: u64, words: u64) -> StepSchema {
    let mut g = StepSchema {
        load_edge: 9,
        ..chain_schema()
    };
    g.edges = (0..edges)
        .map(|id| StepEdge {
            id,
            chains: id == 0,
            kept: false,
        })
        .collect();
    g.input_form.shape = if words == 1 { vec![] } else { vec![words] };
    g.input_form.width = usize::try_from(4 * words).unwrap();
    g
}

fn says(s: &Lineage, x: &Is, root: &StepHandle) {
    let t = &x.at;
    assert!(s.is_live(t));
    assert_eq!(s.request(t).map(|q| q.0), Some(x.req as u64));
    assert_eq!(
        (s.step_number(t), s.position(t), s.step_stage(t)),
        (Some(x.number), Some(x.len - 1), Some(x.stage))
    );
    assert_eq!(s.step_parents(t).unwrap().as_slice(), x.parents);
    assert_eq!(s.input_parent_number(t), Some(x.parents[0]));
    assert_eq!(
        (s.fed_input_token(t), s.token_ids_of(t)),
        (x.fed.as_deref(), Some(x.token_ids.clone()))
    );
    assert!(s.took(t, &x.token_ids) && !s.took(t, &x.token_ids[1..]));
    assert_eq!(
        (s.input_token_count(t, root), s.input_token_ids(t)),
        (x.input_rows, None)
    );
}

/// Requests come, take in their input and further tokens, go on twice from one step, and let steps
/// go; slots are used again.
#[test]
fn a_line_says_what_its_step_is_whatever_the_graph_asks_of_it() {
    for (edges, words) in [(1, 1), (2, 1), (2, 2), (3, 1), (1, 3), (3, 3)] {
        let mut s = Lineage::open(wide(edges, words), 1);
        let w = s.step_input_bytes();
        let (mut roots, mut inputs, mut live, mut gone): (
            Vec<StepHandle>,
            Vec<Vec<u8>>,
            Vec<Is>,
            Vec<StepHandle>,
        ) = (vec![], vec![], vec![], vec![]);
        let (mut next, mut dice) = (1usize, 7usize);
        for turn in 0..400usize {
            dice = (dice * 1_103_515_245 + 12_345) % (1 << 31);
            let pick = dice >> 8;
            let bytes: Vec<u8> = (0..4 * w)
                .map(|i| ((turn * 31 + i * 7) % 251) as u8)
                .collect();
            if live.len() < 4 || pick % 5 == 0 {
                let rows = 1 + pick % 4;
                let input = bytes[..rows * w].to_vec();
                let root = s
                    .register(
                        ReqId(roots.len() as u64),
                        input.clone(),
                        Ghost::assume_new(),
                        Ghost::assume_new(),
                        Ghost::assume_new(),
                    )
                    .ok()
                    .unwrap();
                assert_eq!(
                    (s.input_token_ids(&root), s.step_number(&root)),
                    (Some(&input[..]), None)
                );
                assert!(
                    s.step_parents(&root).is_none()
                        && s.position(&root).is_none()
                        && s.fed_input_token(&root).is_none()
                );
                let on: Vec<(u64, [&StepHandle; 1])> = (0..edges).map(|e| (e, [&root])).collect();
                let on: Vec<(u64, &[&StepHandle])> = on.iter().map(|(e, t)| (*e, &t[..])).collect();
                let marks: Vec<u32> = (0..rows as u32 - 1).collect();
                let l = StepsToLink {
                    parents: &on,
                    take: LinkInputs::Input {
                        root: &root,
                        lo: 0,
                        hi: rows as u32,
                    },
                    marks: &marks,
                };
                assert!(s.check_link(&l).is_ok());
                for (i, at) in s.link(&l).into_iter().enumerate() {
                    let mut parents = vec![None; on.len()];
                    parents[0] = (i > 0).then(|| next - 1);
                    let stage = if i + 1 == rows { 3 } else { 2 };
                    let token_ids = input[..(i + 1) * w].to_vec();
                    let req = roots.len();
                    live.push(Is {
                        at,
                        req,
                        number: next,
                        parents,
                        len: i + 1,
                        stage,
                        fed: None,
                        token_ids,
                        input_rows: Some(i + 1),
                    });
                    next += 1;
                }
                roots.push(root);
                inputs.push(input);
            } else if pick % 5 == 1 {
                let x = live.swap_remove(pick % live.len());
                let name = StepHandle {
                    session: x.at.session,
                    slot: x.at.slot,
                    generation: x.at.generation,
                };
                assert!(s.forget_live_step(x.at).is_ok());
                gone.push(name);
            } else {
                let from = pick % live.len();
                let x = &live[from];
                if x.token_ids.len() < inputs[x.req].len() {
                    continue;
                }
                let rows = 1 + pick % 3;
                let on: Vec<(u64, [&StepHandle; 1])> = (0..edges)
                    .map(|e| (e, [if e == 0 { &x.at } else { &roots[x.req] }]))
                    .collect();
                let on: Vec<(u64, &[&StepHandle])> = on.iter().map(|(e, t)| (*e, &t[..])).collect();
                let marks: Vec<u32> = (0..rows as u32 - 1).collect();
                let take = LinkInputs::Fed {
                    token_count: rows as u32,
                    token_id: FedToken::Known(&bytes[..rows * w]),
                };
                let l = StepsToLink {
                    parents: &on,
                    take,
                    marks: &marks,
                };
                assert!(s.check_link(&l).is_ok());
                let mut new = vec![];
                for (i, at) in s.link(&l).into_iter().enumerate() {
                    let mut parents = vec![None; on.len()];
                    parents[0] = Some(if i > 0 { next - 1 } else { x.number });
                    let token_ids = [&x.token_ids[..], &bytes[..(i + 1) * w]].concat();
                    let fed = Some(bytes[i * w..(i + 1) * w].to_vec());
                    new.push(Is {
                        at,
                        req: x.req,
                        number: next,
                        parents,
                        len: x.len + i + 1,
                        stage: 0,
                        fed,
                        token_ids,
                        input_rows: None,
                    });
                    next += 1;
                }
                live.extend(new);
            }
            live.iter().for_each(|x| says(&s, x, &roots[x.req]));
            assert!(gone.iter().all(|t| !s.is_live(t)
                && s.step_number(t).is_none()
                && s.token_ids_of(t).is_none()));
        }
        let came = next - 1 + roots.len();
        assert!(
            gone.len() > 20 && s.slots.len() < came,
            "{} let go, {} slots for {came}",
            gone.len(),
            s.slots.len()
        );
    }
}

/// For a step with two or three parents each parent is reported, whether the line holds them or a
/// list beside it.
#[test]
fn every_parent_of_a_step_is_told() {
    for edges in [2u64, 3] {
        let mut g = block_schema();
        if edges == 3 {
            g.edges.push(StepEdge {
                id: 2,
                chains: false,
                kept: false,
            });
        }
        let mut s = Lineage::open(g, 1);
        let r = s
            .register(
                ReqId(0),
                vec![7, 0, 0, 0, 8, 0, 0, 0],
                Ghost::assume_new(),
                Ghost::assume_new(),
                Ghost::assume_new(),
            )
            .ok()
            .unwrap();
        let go = |s: &mut Lineage, on: [&StepHandle; 3], take: LinkInputs<'_>| {
            let all: [(u64, &[&StepHandle]); 3] = [(0, &on[..1]), (1, &on[1..2]), (2, &on[2..])];
            add(s, &link(&all[..if edges == 3 { 3 } else { 2 }], take))
        };
        let p1 = go(
            &mut s,
            [&r, &r, &r],
            LinkInputs::Input {
                root: &r,
                lo: 0,
                hi: 1,
            },
        );
        let p2 = go(
            &mut s,
            [&p1, &r, &r],
            LinkInputs::Input {
                root: &r,
                lo: 1,
                hi: 2,
            },
        );
        let a = go(&mut s, [&p2, &r, &r], LinkInputs::Parent);
        let b = go(&mut s, [&p2, &a, &p2], LinkInputs::Parent);
        let c = go(&mut s, [&p2, &b, &a], LinkInputs::Parent);
        let n = if edges == 3 { 3 } else { 2 };
        let delivered = |t: &StepHandle| s.step_parents(t).unwrap().as_slice().to_vec();
        assert_eq!(delivered(&p1), [None, None, None][..n]);
        assert_eq!(delivered(&p2), [Some(1), None, None][..n]);
        assert_eq!(delivered(&a), [Some(2), None, None][..n]);
        assert_eq!(delivered(&b), [Some(2), Some(3), Some(2)][..n]);
        assert_eq!(delivered(&c), [Some(2), Some(4), Some(3)][..n]);
        assert!(s.token_ids_of(&c).is_none() && s.fed_input_token(&c).is_none());
    }
}
