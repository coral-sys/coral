use crate::inputs::shown::{all_shown, Made};
use crate::inputs::{of, plain, PortNumbers, InputCase, Set};
use crate::judge::stored::Elem;
use crate::mistakes::sample::{no_mistake, MISTAKES, MORE};
use crate::mistakes::{Items, Operands};
use crate::oracle::{judge_node_by, node, Members, Op, Term};

const VOCAB: u64 = 128_256;

/// By row, whether the right pick passes, and the mistakes that are refused: by the judge, or as a
/// pick that the row was not built for.
fn refused(sets: &[Set]) -> Vec<(String, bool, Vec<&'static str>)> {
    let words = [VOCAB];
    let (op, _) = Op::from_attributes("coral/sample", &words).expect("the words");
    let rel = crate::judge::ops::relation(&op, Elem::I32).expect("a rule");
    let rows: Vec<&InputCase> = sets.iter().flat_map(|s| &s.cases).collect();
    let held = |r: &&InputCase| {
        r.items[0]
            .iter()
            .map(|x| {
                if let PortNumbers::Of(x) = x {
                    x.clone()
                } else {
                    vec![]
                }
            })
            .collect()
    };
    let held: Vec<Vec<Vec<f64>>> = rows.iter().map(held).collect();
    let member = |x| {
        Members(vec![Term {
            values: x,
            bounds: &[],
        }])
    };
    let all: Vec<Operands<'_>> = held
        .iter()
        .map(|r| Operands(r.iter().map(|x| member(x)).collect()))
        .collect();
    let numbers: Vec<usize> = (0..all.len()).collect();
    let one = |i: usize| {
        let right = node(&op, &all[i].0).expect("a value");
        let items = Items::new(&all, &numbers, i, &right.values).expect("an item");
        let inputs: Vec<[&[f64]; 1]> = held[i].iter().map(|x| [x.as_slice()]).collect();
        let inputs: Vec<&[&[f64]]> = inputs.iter().map(|x| &x[..]).collect();
        let bad = |pick: Vec<f64>| {
            let bytes = Elem::I32.encode(pick[0]);
            let other = !rows[i].one_of.is_empty() && !rows[i].one_of.contains(&pick[0]);
            other
                || judge_node_by(rel, &op, Elem::I32, &bytes, &right, &inputs, None)
                    .refusal
                    .is_some()
        };
        let wrong = MISTAKES
            .iter()
            .chain(MORE)
            .filter(|m| (m.wrong)(&words, &items).is_ok_and(bad));
        (
            rows[i].name.clone(),
            !no_mistake(&words, &items).map(bad).expect("a pick"),
            wrong.map(|m| m.name).collect(),
        )
    };
    numbers.iter().map(|i| one(*i)).collect()
}

#[test]
fn each_mistake_of_a_sampler_is_refused_and_plain_scores_hide_a_cut_one_token_off() {
    let made = Made {
        id: "coral/sample",
        words: vec![VOCAB],
        ports: vec![],
        out: Elem::I32,
        largest: None,
    };
    let sets = of("coral/sample", &[VOCAB], &made).expect("rows");
    let all = refused(&sets);
    for (name, right, by) in &all {
        println!("coral/sample {name}: {by:?}");
        assert!(right, "{name}: a right pick");
    }
    let open: Vec<&str> = MISTAKES
        .iter()
        .chain(MORE)
        .map(|m| m.name)
        .filter(|m| !all.iter().any(|(_, _, by)| by.contains(m)))
        .collect();
    assert_eq!(open, [""; 0], "no row refuses these");
    // Plain scores and settings.
    let settings = |at: u32| {
        [
            0.7f32.to_bits(),
            50,
            0.9f32.to_bits(),
            0.05f32.to_bits(),
            at,
            7,
            1,
        ]
        .map(f64::from)
        .to_vec()
    };
    let row = |at: usize| {
        let scores = plain(at, 0, VOCAB as usize)
            .into_iter()
            .map(|x| 8.0 * x)
            .collect();
        let ports = vec![
            PortNumbers::Of(scores),
            PortNumbers::Of(settings(at as u32)),
            PortNumbers::Of(vec![40.0]),
        ];
        InputCase::one("plain", &[], ports)
    };
    let plain = refused(&[Set::of(vec![row(1), row(2)])]);
    assert!(
        plain
            .iter()
            .all(|(_, right, by)| *right && !by.contains(&"top-k-one-more")),
        "{plain:?}"
    );
}

#[test]
fn each_mistake_of_the_word_of_a_step_is_refused() {
    let ports = vec![(Elem::I32, None), (Elem::I64, None)];
    let unit = Made {
        id: "coral/feed-word",
        words: vec![VOCAB],
        ports,
        out: Elem::I32,
        largest: None,
    };
    let shown = all_shown(&unit, &[]);
    assert!(!shown.refuses("the-hosts-word", "the-leafs-word-always"));
}

/// **A kernel's right pick is one that the row and the judge allow**: a draw has no one exact
/// value, so what stands in a kernel's place where none runs is made by the sampler without a
/// fault.
#[test]
fn the_pick_that_stands_for_a_right_kernel_is_right_in_every_row() {
    use crate::fused::{kernel, Hidden, UnitStep};
    use crate::oracle::OpArg;
    use crate::unit::{judge, UnitInputs, UnitItem, UnitOutput};
    let made = Made {
        id: "coral/sample",
        words: vec![VOCAB],
        ports: vec![],
        out: Elem::I32,
        largest: None,
    };
    let rows: Vec<InputCase> = of("coral/sample", &[VOCAB], &made)
        .expect("rows")
        .into_iter()
        .flat_map(|set| set.cases)
        .collect();
    let numbers = |x: &PortNumbers| {
        if let PortNumbers::Of(x) = x {
            x.clone()
        } else {
            panic!("numbers")
        }
    };
    let held: Vec<Vec<Vec<f64>>> = rows
        .iter()
        .map(|r| r.items[0].iter().map(numbers).collect())
        .collect();
    let args = vec![OpArg::Input(0), OpArg::Input(1), OpArg::Input(2)];
    let step = [UnitStep {
        id: "coral/sample".into(),
        words: vec![VOCAB],
        args,
    }];
    let outputs = [UnitOutput {
        of: OpArg::Body(0),
        elem: Elem::I32,
    }];
    let inputs: Vec<UnitInputs<'_>> = held
        .iter()
        .map(|r| UnitInputs::of_tensors(&r.iter().map(Vec::as_slice).collect::<Vec<_>>()))
        .collect();
    let stored = kernel(&step, &outputs, &inputs, Hidden::Rounded, None).expect("a kernel");
    let nodes = [step[0].node().expect("words")];
    for (k, row) in rows.iter().enumerate() {
        let bytes = &stored[k].0[0].0;
        let item = UnitItem {
            number: k,
            inputs: inputs[k].clone(),
            stored: vec![bytes],
        };
        let said = judge(&nodes, &outputs, &[item]).expect("judged");
        let pick = Elem::I32.values(bytes)[0];
        assert!(
            said[0].right() && (row.one_of.is_empty() || row.one_of.contains(&pick)),
            "{}: {pick}, {said:?}",
            row.name
        );
    }
}
