//! What each contract says of each chip, and the operators of a step of DeepSeek-V4-Flash.
use crate::catalog::v4::{FEEDS, row_of, HEADS, PICKED_HEADS, PRODUCTS_4096_64};
use crate::contracts::ranks;
use crate::pools::v4;
use coral_plan_contract_builders::WhyNot;
use coral_plan_schema::contract_data::OperandWire;
use coral_plan_schema::declared::{DeclaredWire, DeclaredWords};

type Said = fn(u64, &[i64]) -> Result<DeclaredWire, WhyNot>;

/// Each contract with its number of rows.
const ALL: &[(Said, u64)] = &[
    (super::all_embeds_of_one_table::said, 1),
    (super::all_norms_of_one_weight::said, 3),
    (super::all_copies::said, 1),
    (super::all_mix_in::said, 1),
    (super::all_mix_out_in::said, 1),
    (super::all_mix_out::said, 1),
    (super::all_mix_last::said, 1),
    (super::all_rounded_rows::said, 3),
    (super::all_raw_products::said, 1),
    (super::all_raw_products_of_own::said, 3),
    (super::all_products_in_codes_summed::said, 1),
    (super::all_grouped_products::said, 1),
    (super::all_queries::said, 1),
    (super::all_turned_back::said, 1),
    (super::all_routes_biased::said, 1),
    (super::all_routes_named::said, 1),
    (super::all_cut_gates_mul::said, 1),
    (super::all_experts_and_product::said, 1),
];

fn made(said: Said, variant: u64, rows: usize) -> DeclaredWire {
    said(variant, &[rows as i64]).unwrap_or_else(|e| panic!("row {variant}, {rows} rows: {e:?}"))
}

/// The words of an operator, all of which stand in the contract.
fn numbers(op: &DeclaredWords) -> Vec<u64> {
    let known = |w: &Option<u64>| w.expect("a word that the contract knows");
    op.1.iter().map(known).collect()
}

/// The operators that one node computes for all chips: a sum over them, and a choice.
fn once_for_all(op: &str, args: usize) -> bool {
    op == "coral/routed-choice" || (op == "coral/add" && args == 8)
}

/// Operand `of`, down to the arrays that it is made of, as chip `chip` has it: `#` for the chip's
/// number behind a name, and for its first expert among the words. Below a node that is one for all
/// chips each name keeps its number.
fn told(d: &DeclaredWire, of: &OperandWire, chip: Option<usize>) -> String {
    match of {
        OperandWire::Input(p) => {
            let port = &d.contract.inputs[*p as usize];
            let mut view = port.view.clone();
            let names: Vec<_> = view
                .cells
                .iter_mut()
                .map(|c| {
                    let name = d.buffers[c.buffer.0 as usize].name;
                    c.buffer.0 = 0;
                    match chip.and_then(|k| name.strip_suffix(&k.to_string()[..])) {
                        Some(own) => format!("{own}#"),
                        None => name.to_string(),
                    }
                })
                .collect();
            format!("{names:?} {view:?} {:?}", port.members)
        }
        OperandWire::Body(n) => {
            let node = &d.contract.body[*n as usize];
            let op = &d.ops[node.op as usize];
            let chip = chip.filter(|_| !once_for_all(op.0, node.args.len()));
            let mut words: Vec<_> = numbers(op).iter().map(u64::to_string).collect();
            if let ("coral/rounded-experts-and-product", Some(k)) = (op.0, chip) {
                assert_eq!(
                    words[9],
                    (32 * k).to_string(),
                    "the first expert of chip {k}"
                );
                words[9] = "#".into();
            }
            let args: Vec<_> = node.args.iter().map(|a| told(d, a, chip)).collect();
            format!("{} {words:?} {:?} {args:?}", op.0, node.len)
        }
        OperandWire::Carry { .. } | OperandWire::Extended { .. } => {
            panic!("no contract here carries")
        }
    }
}

/// The results of a chip: the array without its number, and what it is made of.
fn results(d: &DeclaredWire, chip: usize) -> Vec<(String, String)> {
    let of = |o: &coral_plan_schema::contract_data::OutputWire| {
        let name = d.buffers[o.view.cells[0].buffer.0 as usize].name;
        let own = name.strip_suffix(&chip.to_string()[..])?;
        Some((own.to_string(), told(d, &o.source, Some(chip))))
    };
    d.contract.outputs.iter().filter_map(of).collect()
}

/// **Each chip computes from its own arrays what chip 0 computes from its own**, but for a sum over
/// the chips and a choice, which are one node for all.
#[test]
fn each_chip_does_what_chip_0_does() {
    let mut seen = 0;
    // All that no builder takes, told at once.
    let each = ALL.iter().enumerate();
    let refused: Vec<_> = each
        .flat_map(|(at, &(said, n))| (0..n).map(move |v| (at, v, said(v, &[32]))))
        .filter_map(|(at, v, d)| Some((at, v, d.err()?)))
        .collect();
    assert!(refused.is_empty(), "place in ALL, row, why: {refused:?}");
    for &(said, variants) in ALL {
        for (variant, rows) in (0..variants).flat_map(|v| [(v, 32), (v, v4::ROWS)]) {
            let d = made(said, variant, rows);
            let first = results(&d, 0);
            assert_eq!(d.contract.outputs.len(), 8 * first.len());
            for chip in 1..8 {
                assert_eq!(results(&d, chip), first, "chip {chip}");
            }
            seen += first.len();
        }
    }
    assert_eq!(seen, 2 * 31, "one for each result of a chip and step size");
    // Planted: chip 3 mixes what chip 2 has; chip 5 weighs experts by another chip's logits.
    let mut d = made(super::all_mix_out::said, 0, 32);
    let of_2 = d.contract.outputs[2].source.clone();
    d.contract.outputs[3].source = of_2;
    assert_ne!(results(&d, 3), results(&d, 0));
    let mut d = made(super::all_routes_biased::said, 0, 32);
    let at = |d: &DeclaredWire, name: &str| {
        let of = |o: &coral_plan_schema::contract_data::OutputWire| {
            d.buffers[o.view.cells[0].buffer.0 as usize].name == name
        };
        d.contract.outputs.iter().position(of).expect("a result")
    };
    let (of_4, to) = (at(&d, "weights4"), at(&d, "weights5"));
    d.contract.outputs[to].source = d.contract.outputs[of_4].source.clone();
    assert_ne!(results(&d, 5), results(&d, 0));
}

/// The nodes that chip 0's results are made of, each once in the order of the contract, with those
/// for all chips: `name words`.
fn nodes(d: &DeclaredWire) -> Vec<String> {
    fn below(d: &DeclaredWire, of: &OperandWire, at: &mut std::collections::BTreeSet<u64>) {
        if let OperandWire::Body(n) = of {
            let node = &d.contract.body[*n as usize];
            at.insert(*n);
            let args = if node.args.len() == 8 && d.ops[node.op as usize].0 == "coral/add" {
                &node.args[..1]
            } else {
                &node.args[..]
            };
            args.iter().for_each(|a| below(d, a, at));
        }
    }
    let mut at = std::collections::BTreeSet::new();
    for o in &d.contract.outputs {
        if d.buffers[o.view.cells[0].buffer.0 as usize]
            .name
            .ends_with('0')
        {
            below(d, &o.source, &mut at);
        }
    }
    let said = |n: &u64| {
        let op = &d.ops[d.contract.body[*n as usize].op as usize];
        let name = op.0.strip_prefix("coral/").expect("an operator of ours");
        format!("{name} {:?}", numbers(op))
    };
    at.iter().map(said).collect()
}

/// **The operators are those that the plan of a step asks for**, by their names and words, as the
/// plan builder listed them for this model over eight chips.
#[test]
fn the_operators_are_those_of_a_step() {
    let weights = "hyper-weights [4, 4096, 20, 1, 1000000, 1, 1000000, 1]";
    let cut = [
        "slice [1, 24, 0, 4]",
        "slice [1, 24, 4, 4]",
        "slice [1, 24, 8, 16]",
    ];
    let (mixed, normed) = ("hyper-in [4, 4096, 0]", "rms-norm [1, 4096, 1, 1000000, 0]");
    let out = "hyper-out [4, 4096, 0]";
    let angles = [
        "lookup [1, 40960, 64]",
        "slice [1, 64, 0, 32]",
        "slice [1, 64, 32, 32]",
    ];
    let parts = ["slice [8, 512, 0, 448]", "slice [8, 512, 448, 64]"];
    let whole = "concat [8, 448, 64]";
    let shares = "routed-weights [256, 6, 15, 10, 1]";
    let asked: &[(Said, u64, Vec<&str>)] = &[
        (super::all_embeds_of_one_table::said, 0, vec!["lookup [1, 129280, 4096]"]),
        (super::all_copies::said, 0, vec!["repeat-slice [4096, 0, 4096, 4]"]),
        (super::all_mix_in::said, 0, [&[weights][..], &cut, &[mixed, normed]].concat()),
        (super::all_mix_out_in::said, 0, [&[out, out, weights][..], &cut, &[mixed, normed]].concat()),
        (super::all_mix_out::said, 0, vec![out]),
        (super::all_mix_last::said, 0, vec!["hyper-last [4, 4096, 1, 1000000, 1, 1000000, 1]", mixed]),
        (super::all_rounded_rows::said, 0, vec!["quant-mx [256, 128, 8, 33]"]),
        (super::all_rounded_rows::said, 1, vec!["quant-mx [1024, 128, 8, 33]"]),
        (super::all_rounded_rows::said, 2, vec!["quant-mx [4096, 128, 8, 33]"]),
        (super::all_raw_products::said, 0, vec!["matmul [1, 256, 4096, 1]"]),
        (super::all_raw_products_of_own::said, 0, vec!["matmul [1, 64, 4096, 1]"]),
        (super::all_raw_products_of_own::said, 1, vec!["matmul [1, 128, 4096, 1]"]),
        (super::all_raw_products_of_own::said, 2, vec!["matmul [1, 32, 4096, 1]"]),
        (super::all_grouped_products::said, 0, vec!["grouped-matmul [1, 1024, 4096, 0]"]),
        (
            super::all_queries::said,
            0,
            [&angles[..], &["rms-scale [8, 512, 1, 1000000, 0]"], &parts, &["rotate-pairs [1, 8, 64, 0]", whole]].concat(),
        ),
        (
            super::all_turned_back::said,
            0,
            [&angles[..], &parts, &["unrotate-pairs [8, 64, 0]", whole, "quant-mx [4096, 128, 8, 42]"]].concat(),
        ),
        (super::all_routes_biased::said, 0, vec!["routed-choice [256, 6]", shares]),
        (super::all_routes_named::said, 0, vec!["lookup [1, 129280, 6]", shares]),
        (super::all_cut_gates_mul::said, 0, vec!["cut-gated-silu [256, 10, 1, 0]"]),
        (
            super::all_experts_and_product::said,
            0,
            vec![
                "rounded-experts-and-product [256, 6, 4096, 2048, 10, 1, 128, 33, 32, 0, 32, 0, 0, 117, 256]",
                "add [4096, 8, 0]",
            ],
        ),
        (super::all_products_in_codes_summed::said, 0, vec!["matmul [1, 4096, 1024, 0]", "add [4096, 8, 0]"]),
        (ranks::coded::all_products_in_codes::said, 0, vec!["matmul [1, 4096, 1024, 0]"]),
        (ranks::coded::all_products_in_codes::said, 1, vec!["matmul [1, 1024, 4096, 0]"]),
        (ranks::coded::all_products_in_codes::said, 2, vec!["matmul [1, 512, 4096, 0]"]),
        (ranks::coded::all_products_in_codes::said, 3, vec!["matmul [1, 256, 4096, 0]"]),
        (ranks::coded::all_products_in_codes::said, 4, vec!["matmul [1, 8192, 1024, 0]"]),
        (ranks::all_products::said, PRODUCTS_4096_64 as u64, vec!["matmul [1, 64, 4096, 0]"]),
        (super::all_norms_of_one_weight::said, 0, vec![normed]),
        (super::all_norms_of_one_weight::said, 1, vec!["rms-norm [1, 1024, 1, 1000000, 0]"]),
        (super::all_norms_of_one_weight::said, 2, vec!["rms-norm [1, 512, 1, 1000000, 0]"]),
    ];
    for (at, (said, variant, words)) in asked.iter().enumerate() {
        for rows in [32, v4::ROWS] {
            let mut left = nodes(&made(*said, *variant, rows));
            let mut words: Vec<_> = words.iter().map(|w| w.to_string()).collect();
            // The order of two nodes that do not read each other is the contract's own.
            left.sort();
            words.sort();
            assert_eq!(left, words, "line {at}, {rows} rows");
        }
    }
}

/// The two heads, at the 32 picks that a step of either size has.
#[test]
fn the_heads_have_the_model_s_words() {
    let whole = ranks::all_heads_once::said(HEADS as u64, &[32]).expect("a head");
    let picked = ranks::all_picked_heads_once::said(PICKED_HEADS as u64, &[32, v4::ROWS as i64])
        .expect("a head");
    for d in [whole, picked] {
        let words = |name: &str| {
            let of = |b: &coral_plan_schema::contract_data::BodyNodeWire| {
                let op = &d.ops[b.op as usize];
                (op.0 == name).then(|| format!("{:?}", numbers(op)))
            };
            d.contract.body.iter().filter_map(of).collect::<Vec<_>>()
        };
        assert_eq!(words("coral/matmul"), vec!["[1, 16160, 4096, 0]"; 8]);
        let joined = format!("{:?}", [&[1_u64][..], &[16160; 8]].concat());
        assert_eq!(words("coral/concat"), vec![joined]);
        assert_eq!(words("coral/sample"), vec!["[129280]"]);
    }
}

/// The weights that all chips read as copies of chip 0's: the port of each other chip, by its
/// array, with the array whose numbers it holds.
fn copied(d: &DeclaredWire) -> Vec<(&'static str, &'static str)> {
    let array = |p: usize| {
        let v = &d.contract.inputs[p].view;
        d.buffers[v.cells[0].buffer.0 as usize].name
    };
    let ports = d.contract.inputs.iter().enumerate();
    ports
        .filter_map(|(p, port)| Some((array(p), array(port.mirror? as usize))))
        .collect()
}

/// **A weight that every chip has whole is one weight**: chips 1 to 7 read copies of chip 0's, each
/// of the weight of its own name. Planted: a copy of another weight.
#[test]
fn a_whole_weight_is_chip_0_s_on_each_chip() {
    let mixing = &["matrix", "scale", "base", "w"][..];
    for (said, weights) in [
        (super::all_mix_in::said as Said, mixing),
        (super::all_mix_out_in::said, mixing),
        (super::all_mix_last::said, &mixing[..3]),
        (super::all_routes_biased::said, &["bias"]),
        (super::all_embeds_of_one_table::said, &["table"]),
        (super::all_norms_of_one_weight::said, &["w"]),
        (super::all_raw_products::said, &["w"]),
        (super::all_raw_products_of_own::said, &[]),
        (super::all_routes_named::said, &["table"]),
        (super::all_experts_and_product::said, &[]),
    ] {
        let mut due: Vec<_> = (1..8)
            .flat_map(|k| {
                weights
                    .iter()
                    .map(move |w| (format!("{w}{k}"), format!("{w}0")))
            })
            .collect();
        let mut d = made(said, 0, 32);
        let told = |d: &DeclaredWire| -> Vec<_> {
            let mut all: Vec<_> = copied(d)
                .iter()
                .map(|(a, b)| (a.to_string(), b.to_string()))
                .collect();
            all.sort();
            all
        };
        due.sort();
        assert_eq!(told(&d), due);
        if let Some(port) = d.contract.inputs.iter_mut().find(|p| p.mirror.is_some()) {
            port.mirror = Some(port.mirror.expect("a copy") ^ 1);
            assert_ne!(told(&d), due);
        }
    }
}

/// What of a copy the plan verifier or the start would refuse, by its first word; and the copies.
fn wrong_copy(d: &DeclaredWire) -> Result<usize, &'static str> {
    let ports = &d.contract.inputs;
    let mut copies = 0;
    for (p, port) in ports.iter().enumerate() {
        let Some(first) = port.mirror.map(|q| q as usize) else {
            continue;
        };
        if first >= p {
            return Err("the first port does not stand before its copy");
        }
        let of = &ports[first];
        if of.mirror.is_some() {
            return Err("a copy of a copy");
        }
        if of.members != port.members {
            return Err("other members");
        }
        if !of.zero.is_empty() || !port.zero.is_empty() {
            return Err("zeros in place of numbers");
        }
        let mut view = port.view.clone();
        for (cell, whole) in view.cells.iter_mut().zip(&of.view.cells) {
            cell.buffer = whole.buffer;
        }
        if view != of.view {
            return Err("a piece of a weight");
        }
        copies += 1;
    }
    Ok(copies)
}

/// **A copy is one as the plan verifier and the start take it** (`mirror_ok` of the core), in every
/// row: it names the first port, which stands before it and is no copy, and reads the same cells of
/// its own array for the same rows, with no zeros. Planted: one fault against each.
#[test]
fn a_copy_names_the_first_port_and_reads_what_it_reads() {
    let mut copies = 0;
    for &(said, rows) in ALL {
        for variant in 0..rows {
            copies += wrong_copy(&made(said, variant, 32)).expect("no fault");
        }
    }
    assert_eq!(copies, 126);

    type Fault = fn(&mut DeclaredWire, usize, usize);
    let planted: [(Fault, &str); 5] = [
        (
            |d, _, p| d.contract.inputs[p].mirror = Some(p as u64 + 1),
            "the first port does not stand before its copy",
        ),
        (
            |d, _, p| d.contract.inputs.last_mut().expect("a port").mirror = Some(p as u64),
            "a copy of a copy",
        ),
        (
            |d, _, p| d.contract.inputs[p].members.linear.constant += 1,
            "other members",
        ),
        (
            |d, q, _| {
                let zero = d.contract.inputs[q].members.clone();
                d.contract.inputs[q].zero.push(zero);
            },
            "zeros in place of numbers",
        ),
        (
            |d, _, p| d.contract.inputs[p].view.codec += 1,
            "a piece of a weight",
        ),
    ];
    for (fault, why) in planted {
        let mut d = made(super::all_norms_of_one_weight::said, 0, 32);
        let p = d.contract.inputs.iter().position(|p| p.mirror.is_some());
        let p = p.expect("a copy");
        let first = d.contract.inputs[p].mirror.expect("a copy") as usize;
        fault(&mut d, first, p);
        assert_eq!(wrong_copy(&d), Err(why));
    }
}

/// **What a weight's bytes are numbers in is the model's own format**: an expert's scale is a byte
/// from the one above the operator's shift to the twelfth, its codes are plain bytes, and the table
/// of experts names 0 to 255. In another format no plan binds the weight.
#[test]
fn a_weight_is_read_in_the_format_of_its_file() {
    let read = |d: &DeclaredWire, name: &str| {
        let port = d.contract.inputs.iter().find(|p| {
            let of = p.view.cells[0].buffer.0 as usize;
            d.buffers[of].name == name
        });
        let codec = port.expect(name).view.codec;
        let of = d.codecs.iter().find(|c| c.0 == codec).expect("a format");
        (of.1 .0, numbers(&of.1))
    };
    let experts = made(super::all_experts_and_product::said, 0, 32);
    let node = experts
        .ops
        .iter()
        .find(|o| o.0 == "coral/rounded-experts-and-product");
    let shift = numbers(node.expect("the experts"))[13];
    for name in ["gate_up_scales0", "down_scales7"] {
        let bounds = vec![shift + 1, shift + 12];
        assert_eq!(read(&experts, name), ("coral/u8-within", bounds), "{name}");
    }
    assert_eq!(read(&experts, "gate_up3"), ("coral/u8", vec![]));
    assert_eq!(read(&experts, "down3"), ("coral/u8", vec![]));
    let named = made(super::all_routes_named::said, 0, 32);
    assert_eq!(read(&named, "table5"), ("coral/i64-within", vec![0, 255]));
}

/// **All chips have one word**: both heads give their picks to chip 0, and the feed of the next
/// step reads them there, by one node whose word goes to every chip. So all that a step makes of
/// the word is made of one value. Planted: a chip whose word is another node's.
#[test]
fn one_word_goes_to_all_chips() {
    let named = |d: &DeclaredWire, b: u64| d.buffers[b as usize].name;
    let whole = ranks::all_heads_once::said(HEADS as u64, &[32]).expect("a head");
    let picked = ranks::all_picked_heads_once::said(PICKED_HEADS as u64, &[32, v4::ROWS as i64]);
    for d in [whole, picked.expect("a head")] {
        let picks = d.contract.outputs.iter();
        let picks = picks.map(|o| named(&d, o.view.cells[0].buffer.0));
        assert!(picks.filter(|n| !n.starts_with('k')).eq(["out0"]));
    }
    for rows in [32, v4::ROWS] {
        let sizes = [rows as i64, v4::REQUESTS as i64];
        let d = ranks::all_feeds_once::said(FEEDS as u64, &sizes).expect("a feed");
        let one = |d: &DeclaredWire| {
            let words = &d.contract.outputs;
            (words.len(), d.contract.body.len()) == (8, 1)
                && words.iter().all(|o| o.source == OperandWire::Body(0))
        };
        assert!(one(&d));
        let mut of = d.contract.inputs.iter().flat_map(|p| &p.view.cells);
        assert!(of.any(|c| named(&d, c.buffer.0) == "last0"));
        let mut other = d.clone();
        other.contract.outputs[6].source = OperandWire::Body(1);
        assert!(!one(&other));
    }
}

/// A row is found by its programs, wherever it stands; a list that no row has is refused.
#[test]
fn a_row_is_found_by_its_programs() {
    let all = ranks::all_products::LAUNCHES;
    for (at, list) in all.iter().enumerate() {
        assert_eq!(row_of(all, list), at);
    }
    let of_another = crate::binaries::ranks::v4_rows::HEADS_ONCE_129280;
    let refused = std::panic::catch_unwind(|| row_of(all, of_another));
    assert!(refused.is_err());
}
