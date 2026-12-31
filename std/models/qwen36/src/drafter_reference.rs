//! The drafter's graph against vLLM's forward (v0.34.0,
//! `vllm/model_executor/models/qwen3_5_mtp.py`), written out by tensor name, in 64 bits, on the
//! tiny model with a different weight in every role. **This is not the authors' forward**: the
//! authors' code does not run the drafter. One way walks the plan data of the graph, the other
//! takes all rows at once as vLLM's module does, and both make the draft tokens of a request in the
//! three passes of vLLM's proposer. With a planted mistake they differ.
use crate::config::Qwen36Config;
use crate::graph::drafter::{self, Drafter, ROW};
use crate::graph::{MixerNodes, StoredLeaf};
use crate::reference::{
    chain, config, fp8_config, walk_with, weights, weights_of, with, worst, Authors, Row, TOKENS,
};
use coral_plan_schema::data::GraphWire;
use coral_plan_schema::ids::NodeIxWire;
use coral_plan_schema::read_config::read_config;
use coral_plan_schema::token_step::slot;
use std::collections::BTreeMap;

/// What the drafter gives at each position: its logits, and the row that a next step continues
/// from.
type Steps = Vec<(Row, Row)>;

fn add(a: &[f64], b: &[f64]) -> Row {
    a.iter().zip(b).map(|(a, b)| a + b).collect()
}

/// `Qwen3_5MultiTokenPredictor.forward` (148-193) over whole sequences, then `compute_logits`
/// (303-308). Its layer is `Qwen3NextDecoderLayer.forward` (`qwen3_next.py` 583-656), whose norms
/// take the sum of the row and the residual.
fn by_vllm(a: &Authors<'_>, tokens: &[u64], rows: &[Row]) -> Steps {
    let h = a.c.hidden as usize;
    // 161-166: `pre_fc_norm_embedding` of the token, `pre_fc_norm_hidden` of the row,
    // `cat([inputs_embeds, hidden_states])`, `fc`.
    let joined = |(word, row): (&u64, &Row)| {
        let word = &a.t("embed_tokens.weight")[*word as usize * h..][..h];
        [
            a.norm("mtp.pre_fc_norm_embedding", word),
            a.norm("mtp.pre_fc_norm_hidden", row),
        ]
        .concat()
    };
    let x = a.linear(
        "mtp.fc",
        &tokens.iter().zip(rows).map(joined).collect::<Vec<_>>(),
    );
    let p = |name: &str| format!("mtp.layers.0.{name}");
    let n: Vec<Row> = x.iter().map(|x| a.norm(&p("input_layernorm"), x)).collect();
    let x: Vec<Row> = x
        .iter()
        .zip(a.attention(&p("self_attn"), &n))
        .map(|(x, y)| add(x, &y))
        .collect();
    let experts = |x: &Row| {
        add(
            x,
            &a.moe(&p("mlp"), &a.norm(&p("post_attention_layernorm"), x)),
        )
    };
    let out = x.iter().map(experts).map(|x| a.norm("mtp.norm", &x));
    // The head is the model's own (`load_weights`, 323-335); with `draft_lm_head_quantization: fp8`
    // it is a copy of it in FP8, which multiplies a rounded row. The row is rounded here as before
    // the other FP8 products. In this test the copy has other numbers than the head, so a graph
    // that reads one for the other is caught.
    let shared = |x: &Row| {
        a.w["lm_head.weight"]
            .chunks(h)
            .map(|w| w.iter().zip(x).map(|(w, x)| w * x).sum())
            .collect()
    };
    let head = |x: &Row| match &a.c.fp8 {
        None => shared(x),
        Some(_) => a
            .linear("mtp.lm_head", std::slice::from_ref(x))
            .swap_remove(0),
    };
    out.map(|x| (head(&x), x)).collect()
}

/// The same by the graph `g` of `m`, step by step.
fn by_graph(m: &Drafter, g: &GraphWire, w: &[Row], tokens: &[u64], rows: &[Row]) -> Steps {
    let input = |of: u64, p: usize| match of {
        slot::TOKEN => Some(vec![tokens[p] as f64]),
        slot::POSITION => Some(vec![p as f64]),
        ROW => Some(rows[p].clone()),
        _ => None,
    };
    let mut all = walk_with(
        (&m.graph, &m.weights),
        g,
        w,
        &chain(tokens.len()),
        0,
        &input,
    );
    let rows = std::mem::take(&mut all[m.norm_out.0 as usize]);
    std::mem::take(&mut all[m.logits.0 as usize])
        .into_iter()
        .zip(rows)
        .collect()
}

fn best(logits: &[f64]) -> u64 {
    (0..logits.len())
        .max_by(|a, b| logits[*a].total_cmp(&logits[*b]))
        .expect("a token") as u64
}

/// **Three draft tokens, as vLLM's proposer makes them** (speculator.py): pass 1 runs every step so
/// far, each on its row and the token after it (483-492); passes 2 and 3 run one step each, on the
/// draft token and the drafter's own last row, one position on (597-616, 653-689). `tokens` are the
/// request's, the last one just picked, and `rows` the model's rows of all but that. Each draft
/// token comes with its logits.
fn draft_tokens(
    run: &dyn Fn(&[u64], &[Row]) -> Steps,
    tokens: &[u64],
    rows: &[Row],
) -> Vec<(u64, Row)> {
    let (mut tokens, mut rows) = (tokens[1..].to_vec(), rows.to_vec());
    let mut out = vec![];
    for _ in 0..3 {
        let (logits, row) = run(&tokens, &rows).pop().expect("a step");
        let draft_token = best(&logits);
        out.push((draft_token, logits));
        tokens.push(draft_token);
        rows.push(row);
    }
    out
}

/// The tiny FP8 checkpoint with what the published one's list says of the drafter.
fn fp8() -> Qwen36Config {
    let mut c = fp8_config();
    let kept = [
        "mtp.fc",
        "mtp.layers.0.mlp.gate",
        "mtp.layers.0.mlp.shared_expert_gate",
    ];
    c.fp8
        .as_mut()
        .expect("an FP8 checkpoint")
        .unconverted_modules
        .extend(kept.map(String::from));
    c
}

struct Tiny {
    m: Drafter,
    g: GraphWire,
    /// By leaf.
    w: Vec<Row>,
    by_name: BTreeMap<String, Row>,
    /// The model's rows after its last norm at each of [`TOKENS`] but the last.
    rows: Vec<Row>,
}

/// The tiny drafter, on made-up rows in place of the model's: what the model computes is no part of
/// the drafter.
fn tiny_of(c: Qwen36Config) -> Tiny {
    let mut by_name = weights(&c);
    by_name.extend(weights_of(&c, drafter::tensors(&c)));
    let m = Drafter::new(c.clone()).expect("graph");
    let g = m.step().graph_data(&m.graph).expect("plan data");
    let leaf = |l: &StoredLeaf| {
        l.tensors
            .iter()
            .flat_map(|t| by_name[&t.name].clone())
            .collect()
    };
    let w = drafter::tensors(&c).iter().map(leaf).collect();
    let h = c.hidden as usize;
    let table = &by_name["lm_head.weight"];
    let rows = (0..TOKENS.len() - 1)
        .map(|p| table[(p + 9) * h..][..h].iter().map(|x| 3.0 * x).collect())
        .collect();
    Tiny {
        m,
        g,
        w,
        by_name,
        rows,
    }
}

impl Tiny {
    fn vllm(&self) -> Vec<(u64, Row)> {
        let a = Authors {
            c: &self.m.config,
            w: &self.by_name,
        };
        draft_tokens(
            &|tokens, rows| by_vllm(&a, tokens, rows),
            &TOKENS,
            &self.rows,
        )
    }

    fn graph(&self, g: &GraphWire, w: &[Row]) -> Vec<(u64, Row)> {
        draft_tokens(
            &|tokens, rows| by_graph(&self.m, g, w, tokens, rows),
            &TOKENS,
            &self.rows,
        )
    }
}

fn far(a: &[(u64, Row)], b: &[(u64, Row)]) -> f64 {
    let logits = |x: &[(u64, Row)]| x.iter().map(|(_, l)| l.clone()).collect::<Vec<_>>();
    worst(&logits(a), &logits(b))
}

#[test]
fn the_graph_proposes_vllms_three_draft_tokens() {
    for (name, c) in [("f32", config()), ("FP8", fp8())] {
        let t = tiny_of(c);
        let (graph, vllm) = (t.graph(&t.g, &t.w), t.vllm());
        let err = far(&graph, &vllm);
        println!(
            "{name}: the graph and vLLM's forward differ by {err:e}, draft tokens {:?}",
            vllm.iter().map(|g| g.0).collect::<Vec<_>>()
        );
        assert!(err < 1e-9, "{name}: {err}");
        assert!(
            graph.iter().zip(&vllm).all(|(a, b)| a.0 == b.0),
            "{name}: the same tokens"
        );
    }
}

/// **The FP8 drafter's head**: the model's head in place of its own, and the product on the row
/// that is not rounded.
#[test]
fn each_mistake_in_the_fp8_head_is_caught() {
    let t = tiny_of(fp8());
    let vllm = t.vllm();
    let at = drafter::tensors(&t.m.config)
        .iter()
        .position(|l| l.tensors[0].name == drafter::OWN_HEAD)
        .expect("a head");
    let mut w = t.w.clone();
    w[at] = t.by_name["lm_head.weight"].clone();
    let shared = far(&t.graph(&t.g, &w), &vllm);
    let mut g = t.g.clone();
    g.nodes[t.m.logits.0 as usize].inputs[0].source.base = t.m.norm_out;
    let exact = far(&t.graph(&g, &t.w), &vllm);
    println!("the model's head: {shared:.4}; the row as it is: {exact:.4}");
    assert!(shared > 1e-3 && exact > 1e-3, "{shared} {exact}");
}

/// A list that converts the projection into the layer is refused by its name: the graph does not
/// round what it reads.
#[test]
fn a_list_that_converts_the_projection_is_refused() {
    let mut c = fp8();
    c.fp8
        .as_mut()
        .expect("an FP8 checkpoint")
        .unconverted_modules
        .retain(|k| k != "mtp.fc");
    assert_eq!(
        Drafter::new(c).err(),
        Some("quantization_config.modules_to_not_convert: mtp.fc".to_string())
    );
    let c = Qwen36Config {
        drafter: false,
        ..config()
    };
    assert!(Drafter::new(c).is_err_and(|why| why.contains("mtp_num_hidden_layers")));
}

/// The stacks of the drafter's layer are checked as the model's are: refused if the second matrix
/// would begin inside a block, or if the shared expert has another width than the others.
#[test]
fn a_stack_that_no_kernel_reads_is_refused() {
    let refused = |change: (&str, &str)| {
        let text = with(
            include_str!("../../configs/qwen36_35b_a3b_fp8.config.json"),
            &[change],
        );
        let c = Qwen36Config::read(&mut read_config(text.as_bytes()).expect("config.json"))
            .expect("config");
        Drafter::new(c).expect_err("refused")
    };
    assert_eq!(
        refused(("\"weight_block_size\":[128,128]", "\"weight_block_size\":[96,128]")),
        "quantization_config.weight_block_size: mtp.layers.0.self_attn.q_proj.weight has 8192 rows, no whole blocks of 96"
    );
    assert_eq!(
        refused((
            "\"shared_expert_intermediate_size\":512",
            "\"shared_expert_intermediate_size\":1024"
        )),
        "shared_expert_intermediate_size: 1024 numbers, and the other experts have 512"
    );
}

/// Two tensors of one shape, bound the other way round.
#[test]
fn each_swap_of_two_weights_is_caught() {
    let t = tiny_of(config());
    let vllm = t.vllm();
    let names: Vec<String> = drafter::tensors(&t.m.config)
        .into_iter()
        .flat_map(|t| t.tensors)
        .map(|t| t.name)
        .collect();
    let at = |name: &str| names.iter().position(|n| n.ends_with(name)).expect(name);
    for (a, b) in [
        (
            "mtp.pre_fc_norm_embedding.weight",
            "mtp.pre_fc_norm_hidden.weight",
        ),
        ("mtp.norm.weight", "mtp.layers.0.input_layernorm.weight"),
        (
            "mtp.layers.0.input_layernorm.weight",
            "mtp.layers.0.post_attention_layernorm.weight",
        ),
        ("self_attn.k_proj.weight", "self_attn.v_proj.weight"),
        ("self_attn.q_norm.weight", "self_attn.k_norm.weight"),
        (
            "shared_expert.gate_proj.weight",
            "shared_expert.up_proj.weight",
        ),
        ("embed_tokens.weight", "lm_head.weight"),
    ] {
        let mut w = t.w.clone();
        w.swap(at(a), at(b));
        let err = far(&t.graph(&t.g, &w), &vllm);
        println!("{a} for {b}: {err:.4}");
        assert!(err > 1e-3, "{a} for {b}: {err}");
    }
}

/// The parts that the drafter has beside a layer of the model, and what a step continues from.
#[test]
fn each_mistake_in_the_graph_is_caught() {
    let t = tiny_of(config());
    let (m, vllm) = (&t.m, t.vllm());
    let MixerNodes::Attention(a) = m.layer.mixer else {
        panic!("the layer attends")
    };
    type Plant = (&'static str, NodeIxWire, usize, NodeIxWire);
    let plants: [Plant; 7] = [
        ("the row's half first", m.joined, 0, m.normed[1]),
        ("the token's half twice", m.joined, 1, m.normed[0]),
        ("the token without its norm", m.joined, 0, m.embed),
        ("the row without its norm", m.joined, 1, m.row),
        (
            "the layer on the row before the projection",
            m.layer.norm_in,
            0,
            m.normed[0],
        ),
        (
            "the head on the row before the last norm",
            m.logits,
            0,
            m.layer.sum_experts,
        ),
        ("attention without its gate", a.out, 0, a.attention),
    ];
    for (what, node, input, source) in plants {
        let mut g = t.g.clone();
        g.nodes[node.0 as usize].inputs[input].source.base = source;
        let err = far(&t.graph(&g, &t.w), &vllm);
        println!("{what}: {err:.4}");
        assert!(err > 1e-3, "{what}: {err}");
    }
    let mut g = t.g.clone();
    g.nodes[a.attention.0 as usize].inputs[1..]
        .iter_mut()
        .for_each(|i| i.hi = Some(1));
    let err = far(&t.graph(&g, &t.w), &vllm);
    assert!(err > 1e-3, "attention to its own step alone: {err}");
}

/// The proposer's part: a token too early, and a later pass on the model's last row in place of the
/// drafter's own.
#[test]
fn each_mistake_in_the_passes_is_caught() {
    let t = tiny_of(config());
    let vllm = t.vllm();
    let run = |tokens: &[u64], rows: &[Row]| by_graph(&t.m, &t.g, &t.w, tokens, rows);
    let early = draft_tokens(
        &run,
        &[&[TOKENS[0]][..], &TOKENS[..TOKENS.len() - 1]].concat(),
        &t.rows,
    );
    let stale = |tokens: &[u64], rows: &[Row]| {
        let last = t.rows.last().expect("a row");
        let rows: Vec<Row> = rows
            .iter()
            .enumerate()
            .map(|(p, r)| if p < t.rows.len() { r } else { last }.clone())
            .collect();
        run(tokens, &rows)
    };
    let stale = draft_tokens(&stale, &TOKENS, &t.rows);
    let (early, stale) = (far(&early, &vllm), far(&stale, &vllm));
    println!("each step on the token before its own: {early:.4}; passes 2 and 3 on the model's row: {stale:.4}");
    assert!(early > 1e-3 && stale > 1e-3, "{early} {stale}");
}

/// The tensors of the published checkpoints, read from the headers of their files: 19 of the 16-bit
/// one, 1,560 of the FP8 one with their scales.
#[test]
fn the_tensors_are_the_published_checkpoints() {
    let read = |text: &str| {
        let mut r = read_config(text.as_bytes()).expect("config.json");
        Qwen36Config::read(&mut r).expect("config")
    };
    let c = read(include_str!("../../configs/qwen36_35b_a3b.config.json"));
    let own = |c: &Qwen36Config| -> Vec<(String, Vec<u64>, usize)> {
        let of = |t: StoredLeaf| {
            let (first, scales) = (&t.tensors[0], t.scales.as_ref().map_or(0, Vec::len));
            (
                first.name.clone(),
                first.shape.clone(),
                t.tensors.len() + scales,
            )
        };
        // The one tensor that no checkpoint has: `coral pin` makes it.
        let published = |t: &(String, _, _)| t.0.starts_with("mtp.") && t.0 != drafter::OWN_HEAD;
        drafter::tensors(c)
            .into_iter()
            .map(of)
            .filter(published)
            .collect()
    };
    let bf16 = own(&c);
    let shape = |name: &str| {
        bf16.iter()
            .find(|t| t.0 == format!("mtp.{name}"))
            .map(|t| t.1.clone())
    };
    assert_eq!(bf16.iter().map(|t| t.2).sum::<usize>(), 19);
    assert_eq!(shape("fc.weight"), Some(vec![2048, 4096]));
    assert_eq!(
        shape("layers.0.self_attn.q_proj.weight"),
        Some(vec![8192, 2048])
    );
    assert_eq!(
        shape("layers.0.mlp.experts.gate_up_proj"),
        Some(vec![256, 1024, 2048])
    );
    assert_eq!(
        shape("layers.0.mlp.experts.down_proj"),
        Some(vec![256, 2048, 512])
    );
    let c = read(include_str!("../../configs/qwen36_35b_a3b_fp8.config.json"));
    assert_eq!(own(&c).iter().map(|t| t.2).sum::<usize>(), 1560);
    // Its layer has the weights of an attention layer of the model: three products of a row, and
    // the matrices of 257 experts twice.
    let stacks: Vec<usize> = own(&c).iter().map(|t| t.2).filter(|n| *n > 2).collect();
    assert_eq!(stacks, [2 * 3, 2 * 2 * 257, 2 * 257]);
    // The projection into the layer stays as it is; the layer's own products are converted.
    let whole = |name: &str| {
        own(&c)
            .iter()
            .any(|t| t.0 == format!("mtp.{name}") && t.2 == 1)
    };
    assert!(
        whole("fc.weight")
            && whole("layers.0.mlp.gate.weight")
            && !whole("layers.0.self_attn.q_proj.weight")
    );
    assert!(
        Drafter::new(c).is_ok(),
        "the checkpoint's own list converts the products whose rows are rounded"
    );
}
