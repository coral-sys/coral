//! **A unit over the experts that its rows take gives what the whole unit gives**: the same bytes,
//! right and with each listed mistake that stays inside a row's own experts, and the same answers
//! of the judge.
use super::*;
use crate::fused::{kernel, mistakes, Hidden, KernelOutputs};
use crate::judge::stored::Elem;
use crate::mistakes::Mistake;
use crate::oracle::OpNode;
use crate::unit::{judge, OutputAnswer, UnitInputs, UnitItem, UnitOutput};

/// Experts, picks of a row, and the lengths of a row and inside an expert.
const E: usize = 12;
const K: usize = 3;
const H: usize = 8;
const I: usize = 6;
/// The picks of three rows: neighbours, the first and the last expert, and one that two rows take.
const PICKS: [[usize; K]; 3] = [[4, 5, 11], [0, 7, 4], [9, 5, 2]];

fn a_step(id: &str, words: &[usize], args: &[OpArg]) -> UnitStep {
    UnitStep {
        id: id.into(),
        words: words.iter().map(|w| *w as u64).collect(),
        args: args.to_vec(),
    }
}

/// **The experts' weighted sum**, over the matrices of experts `from` on, `count` of them in
/// `parts` ports. The ports: row, picks, weights, then gate and up of each part in one port, then
/// down of each part.
fn body(from: usize, count: usize, parts: usize) -> Vec<UnitStep> {
    use OpArg::{Body as B, Input as P};
    let each = count / parts;
    let half = |first: usize, k: usize| {
        a_step("coral/slice", &[each, 2 * I * H, first, I * H], &[P(3 + k)])
    };
    let mut all: Vec<UnitStep> = (0..parts)
        .map(|k| half(0, k))
        .chain((0..parts).map(|k| half(I * H, k)))
        .collect();
    let product = |sizes: [usize; 3], x: OpArg, of: &dyn Fn(usize) -> OpArg| {
        let [inner, out, own] = sizes;
        let args: Vec<OpArg> = [x, P(1)].into_iter().chain((0..parts).map(of)).collect();
        a_step(
            "coral/expert-product",
            &[E, K, inner, out, own, from, count, parts, 0],
            &args,
        )
    };
    all.push(product([H, I, 0], P(0), &B));
    all.push(product([H, I, 0], P(0), &|k| B(parts + k)));
    all.push(a_step(
        "coral/gated-silu",
        &[K * I, 0],
        &[B(2 * parts), B(2 * parts + 1)],
    ));
    all.push(product([I, H, 1], B(2 * parts + 2), &|k| P(3 + parts + k)));
    all.push(a_step(
        "coral/expert-sum",
        &[K, H, 0],
        &[P(2), B(2 * parts + 3)],
    ));
    all
}

fn drawn(seed: u64, n: usize) -> Vec<f64> {
    crate::inputs::plain(seed as usize, 7, n)
}

/// The ports of the row with the picks `ids`.
fn ports(
    (from, count, parts): (usize, usize, usize),
    row: usize,
    ids: [usize; K],
) -> Vec<Vec<f64>> {
    let each = count / parts;
    let halves = (0..parts).map(|k| drawn((100 + from + k) as u64, each * 2 * I * H));
    let downs = (0..parts).map(|k| drawn((200 + from + k) as u64, each * H * I));
    let own = [
        drawn(row as u64, H),
        ids.map(|e| e as f64).to_vec(),
        vec![0.5, 0.25, 0.125],
    ];
    own.into_iter().chain(halves).chain(downs).collect()
}

/// The same for the unit over some of the experts: the ports cut, and the new picks behind them.
fn less(few: &SomeExperts, whole: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let cut = |(p, x): (usize, &Vec<f64>)| match few.numbers(p) {
        Some(all) => all.iter().flat_map(|r| x[r.clone()].to_vec()).collect(),
        None => x.clone(),
    };
    let mut all: Vec<Vec<f64>> = whole.iter().enumerate().map(cut).collect();
    let OpArg::Input(ids) = few.ids() else {
        panic!("the picks are a port here")
    };
    all.push(few.picks(&whole[ids]).expect("picks that stay"));
    all
}

fn tensors(row: &[Vec<f64>]) -> UnitInputs<'_> {
    UnitInputs::of_tensors(&row.iter().map(Vec::as_slice).collect::<Vec<_>>())
}

/// What a kernel stores for `rows`, and what the judge says of the bytes `of`, or of its own.
fn ran(
    steps: &[UnitStep],
    rows: &[Vec<Vec<f64>>],
    wrong: Option<(usize, &Mistake)>,
    of: Option<&Vec<KernelOutputs>>,
) -> (Vec<KernelOutputs>, Vec<OutputAnswer>) {
    ran_with(
        &[UnitOutput {
            of: OpArg::Body(steps.len() - 1),
            elem: Elem::Bf16,
        }],
        steps,
        rows,
        wrong,
        of,
    )
}

/// The same of a unit that stores `outputs`.
fn ran_with(
    outputs: &[UnitOutput],
    steps: &[UnitStep],
    rows: &[Vec<Vec<f64>>],
    wrong: Option<(usize, &Mistake)>,
    of: Option<&Vec<KernelOutputs>>,
) -> (Vec<KernelOutputs>, Vec<OutputAnswer>) {
    let inputs: Vec<UnitInputs<'_>> = rows.iter().map(|row| tensors(row)).collect();
    let own = kernel(steps, outputs, &inputs, Hidden::Kept, wrong).expect("a kernel");
    let nodes: Vec<OpNode> = steps.iter().map(|s| s.node().expect("words")).collect();
    let items: Vec<UnitItem<'_>> = (inputs.iter().zip(of.unwrap_or(&own)).enumerate())
        .map(|(number, (inputs, bytes))| UnitItem {
            number,
            inputs: inputs.clone(),
            stored: bytes.0.iter().map(|b| &b.0[..]).collect(),
        })
        .collect();
    let said = judge(&nodes, outputs, &items).expect("judged");
    (own, said)
}

fn taken() -> Vec<usize> {
    PICKS.concat()
}

#[test]
fn the_unit_over_the_taken_experts_stores_and_is_judged_as_the_whole_one() {
    // All experts in one port; those of a second device, where other picks give zeros; and in two
    // ports.
    for (from, count, parts) in [(0, E, 1), (4, 8, 1), (0, E, 2), (4, 8, 2)] {
        let whole = body(from, count, parts);
        let few = SomeExperts::of(&whole, 3 + 2 * parts, &taken())
            .expect("experts")
            .expect("fewer");
        println!(
            "{count} experts from {from} in {parts}: {:?} stay",
            few.kept()
        );
        assert!(few.kept().len() < E && taken().iter().all(|e| few.kept().contains(e)));
        let all: Vec<_> = (0..3)
            .map(|t| ports((from, count, parts), t, PICKS[t]))
            .collect();
        let cut: Vec<_> = all.iter().map(|x| less(&few, x)).collect();
        assert!(
            few.numbers(3).is_some()
                && few.numbers(0).is_none()
                && cut[0][3].len() < all[0][3].len()
        );
        let right = ran(&whole, &all, None, None);
        assert!(right.1[0].right() && right == ran(few.steps(), &cut, None, None));
        for ((j, mistake), of) in mistakes(&whole, 3)
            .expect("a list")
            .into_iter()
            .zip(mistakes(few.steps(), 3).expect("a list"))
        {
            assert_eq!((j, mistake.name), (of.0, of.1.name));
            let (one, two) = (
                ran(&whole, &all, Some((j, mistake)), None),
                ran(few.steps(), &cut, Some(of), None),
            );
            // Bytes of a kernel over all experts, judged over few: what the runner does.
            assert_eq!(
                ran(few.steps(), &cut, None, Some(&one.0)).1,
                one.1,
                "step {j}: {}",
                mistake.name
            );
            // These read the matrix behind the row's own, and that is another one here.
            if ["next-experts-matrix", "one-column-off"].contains(&mistake.name) {
                assert!(
                    !one.1[0].right() && !two.1[0].right(),
                    "step {j}: {}",
                    mistake.name
                );
            } else {
                assert_eq!(one, two, "step {j}: {}", mistake.name);
            }
        }
    }
}

/// A model's own size: 256 experts, of which two rows take ten different ones.
#[test]
fn few_of_many_experts_are_a_small_part_of_the_numbers() {
    let mut steps = body(0, E, 1);
    for step in &mut steps {
        match step.id.as_str() {
            SLICE => step.words[0] = 256,
            PRODUCT => (step.words[0], step.words[6]) = (256, 256),
            _ => {}
        }
    }
    let few = SomeExperts::of(&steps, 5, &[255, 3, 90, 91, 3, 17, 200, 0, 128, 129, 64])
        .expect("experts")
        .expect("fewer");
    assert_eq!(few.kept(), [0, 3, 17, 64, 90, 91, 128, 129, 200, 255]);
    let read: usize = few
        .numbers(3)
        .expect("cut")
        .iter()
        .map(ExactSizeIterator::len)
        .sum();
    assert_eq!(read, 10 * 2 * I * H);
    assert_eq!(few.picks(&[255.0, 3.0, -1.0]), Ok(vec![9.0, 1.0, -1.0]));
    assert!(
        few.picks(&[4.0])
            .is_err_and(|e| e.contains("is not among the 10"))
            && few.picks(&[2.5]).is_err()
    );
    // One expert alone keeps a second one, so that a wrong matrix is there to be taken.
    assert_eq!(
        SomeExperts::of(&steps, 5, &[7])
            .expect("experts")
            .expect("fewer")
            .kept(),
        [0, 7]
    );
}

/// The operator of the picks' weights reads the logits by the old numbers, at the old port.
#[test]
fn another_reader_of_the_picks_keeps_the_old_numbers() {
    let mut steps = body(0, E, 1);
    let weights = a_step(
        "coral/expert-weights",
        &[E, K, 0, 1, 1, 1, 1],
        &[OpArg::Input(5), OpArg::Input(1)],
    );
    steps.push(weights.clone());
    let few = SomeExperts::of(&steps, 6, &taken())
        .expect("experts")
        .expect("fewer");
    let last = few.steps().last().expect("a step");
    assert_eq!((&last.words, &last.args), (&weights.words, &weights.args));
    let of_products: Vec<OpArg> = few
        .steps()
        .iter()
        .filter(|s| s.id == PRODUCT)
        .map(|s| s.args[1])
        .collect();
    assert_eq!(of_products, [OpArg::Input(6); 3]);
}

/// [`body`] over all experts, which chooses them itself: port 1 has the scores, and no port the
/// weights.
fn choosing() -> Vec<UnitStep> {
    let mut steps = vec![
        a_step("coral/expert-choice", &[E, K, 0, 1, 1], &[OpArg::Input(1)]),
        a_step(
            "coral/expert-weights",
            &[E, K, 0, 1, 1, 1, 0],
            &[OpArg::Input(1), OpArg::Body(0)],
        ),
    ];
    for step in body(0, E, 1) {
        let args = step.args.iter().map(|a| match *a {
            OpArg::Input(1) => OpArg::Body(0),
            OpArg::Input(2) => OpArg::Body(1),
            OpArg::Body(j) => OpArg::Body(j + 2),
            port @ OpArg::Input(_) => port,
        });
        steps.push(UnitStep {
            args: args.collect(),
            ..step
        });
    }
    steps
}

/// **A unit that chooses the experts itself is cut to those that it stored**, and the judge says of
/// its bytes what it says over all experts: right with the reference's choice and with another
/// right one, wrong with each listed mistake. Where the choice is right the answers are the same,
/// number by number. A wrong one is refused at its own output.
#[test]
fn a_unit_that_chooses_the_experts_itself_is_cut_to_the_stored_ones() {
    let whole = choosing();
    let outputs = [
        (0, Elem::I32),
        (0, Elem::I32),
        (whole.len() - 1, Elem::Bf16),
    ];
    let outputs = outputs.map(|(j, elem)| UnitOutput {
        of: OpArg::Body(j),
        elem,
    });
    // The best expert of a row first. In the last row its third one ties with expert 3, which the
    // reference leaves out for the lower number.
    let scores = |t: usize| {
        let mut scores = vec![-1.0; E];
        PICKS[t]
            .iter()
            .enumerate()
            .for_each(|(k, e)| scores[*e] = 3.0 - k as f64);
        if t == 2 {
            scores[3] = 1.0;
        }
        scores
    };
    let all: Vec<_> = (0..3)
        .map(|t| {
            let mut row = ports((0, E, 1), t, PICKS[t]);
            row[1] = scores(t);
            row
        })
        .collect();
    let stored = |x: &KernelOutputs| -> Vec<f64> {
        x.0[0]
            .0
            .chunks(4)
            .map(|b| f64::from(i32::from_le_bytes([b[0], b[1], b[2], b[3]])))
            .collect()
    };
    // What the judge says of `bytes` over the experts that they name.
    let over_few = |bytes: &Vec<KernelOutputs>| {
        let taken: Vec<usize> = bytes.iter().flat_map(&stored).map(|e| e as usize).collect();
        let few = SomeExperts::of(&whole, 5, &taken)
            .expect("experts")
            .expect("fewer");
        assert_eq!(
            (few.ids(), few.numbers(1)),
            (OpArg::Body(0), None),
            "the scores stay whole"
        );
        assert_eq!(
            (&few.steps()[0].words, &few.steps()[1].words),
            (&whole[0].words, &whole[1].words)
        );
        let rows = all.iter().zip(bytes).map(|(row, bytes)| {
            let cut = |(p, x): (usize, &Vec<f64>)| match few.numbers(p) {
                Some(all) => all.iter().flat_map(|r| x[r.clone()].to_vec()).collect(),
                None => x.clone(),
            };
            let picks = few.picks(&stored(bytes)).expect("picks that stay");
            row.iter().enumerate().map(cut).chain([picks]).collect()
        });
        ran_with(
            &outputs,
            few.steps(),
            &rows.collect::<Vec<_>>(),
            None,
            Some(bytes),
        )
        .1
    };
    let right = |said: &[OutputAnswer]| said.iter().map(OutputAnswer::right).collect::<Vec<_>>();
    let (own, said) = ran_with(&outputs, &whole, &all, None, None);
    assert_eq!(
        own.iter().map(&stored).collect::<Vec<_>>(),
        PICKS.map(|p| p.map(|e| e as f64).to_vec())
    );
    assert_eq!((right(&said), over_few(&own)), (vec![true; 3], said));
    // The kernel takes expert 3 in the place of 2: what it stores is what the reference stores of a
    // row where 3 is the better one.
    let mut other = all.clone();
    other[2][1][2] = 0.999;
    let tied = ran_with(&outputs, &whole, &other, None, None).0;
    assert_eq!(stored(&tied[2]), [9.0, 5.0, 3.0]);
    let said = ran_with(&outputs, &whole, &all, None, Some(&tied)).1;
    assert_eq!((right(&said), over_few(&tied)), (vec![true; 3], said));
    let mut of_the_choice = 0;
    for (j, mistake) in mistakes(&whole, 3).expect("a list") {
        let (bytes, said) = ran_with(&outputs, &whole, &all, Some((j, mistake)), None);
        let few = over_few(&bytes);
        assert_eq!(
            right(&said).contains(&false),
            right(&few).contains(&false),
            "step {j}: {}",
            mistake.name
        );
        if j == 0 {
            of_the_choice += 1;
            // Both lists are refused. The numbers behind a wrong choice are held to the reference's
            // weights, so what is said of them means nothing.
            assert_eq!(
                (&right(&said)[..2], &right(&few)[..2]),
                (&[false; 2][..], &[false; 2][..]),
                "{}",
                mistake.name
            );
        } else {
            assert_eq!(few, said, "step {j}: {}", mistake.name);
        }
    }
    assert_eq!(of_the_choice, 3, "the listed mistakes of a choice");
}

#[test]
fn a_unit_that_cannot_be_cut_is_judged_whole() {
    let whole = |steps: &[UnitStep], taken: &[usize]| {
        SomeExperts::of(steps, 5, taken).expect("experts").is_none()
    };
    let own = body(0, E, 1);
    assert!(!whole(&own, &taken()));
    assert!(whole(&own, &(0..E).collect::<Vec<_>>()), "all are taken");
    assert!(
        whole(
            &[a_step(
                "coral/add",
                &[4, 2, 0],
                &[OpArg::Input(0), OpArg::Input(1)]
            )],
            &[]
        ),
        "no experts"
    );
    let with = |change: &dyn Fn(&mut Vec<UnitStep>)| {
        let mut steps = own.clone();
        change(&mut steps);
        whole(&steps, &taken())
    };
    assert!(
        with(&|s| [2, 3, 5]
            .iter()
            .for_each(|j| s[*j].args[1] = OpArg::Body(0))),
        "picks from a step that is no choice"
    );
    let mut two = choosing();
    two.push(two[0].clone());
    two[4].args[1] = OpArg::Body(two.len() - 1);
    assert!(whole(&two, &taken()), "two choices");
    assert!(
        with(&|s| s[3].args[1] = OpArg::Input(2)),
        "two ports of picks"
    );
    assert!(
        with(&|s| s.push(a_step(
            "coral/add",
            &[4, 2, 0],
            &[OpArg::Input(3), OpArg::Input(0)]
        ))),
        "a reader of a port"
    );
    assert!(
        with(&|s| s.push(a_step(
            "coral/add",
            &[4, 2, 0],
            &[OpArg::Body(0), OpArg::Input(0)]
        ))),
        "one of a slice"
    );
    assert!(
        with(&|s| (s[5].words[5], s[5].words[6]) = (2, 8)),
        "parts that overlap"
    );
    assert!(with(&|s| s[0].words[0] = 5), "a slice of other experts");
    assert!(with(&|s| s[5].words[5] = 3), "experts behind the last one");
    let why = SomeExperts::of(&own, 5, &[E]).expect_err("no such expert");
    assert!(why.contains("12 is no expert of 12"), "{why}");
}

/// **The unit with a shared expert behind the routed ones in the same ports**, its row and the
/// inner numbers rounded to codes, as FP8's folded experts have it. The ports: the row, picks,
/// weights, gate and up of all experts, down of all.
fn body_with_shared() -> Vec<UnitStep> {
    use OpArg::{Body as B, Input as P};
    let (both, one) = (2 * I * H, H * I);
    let run = |total: usize, first: usize, count: usize, port: usize| {
        a_step("coral/slice", &[1, total, first, count], &[P(port)])
    };
    let codes = |rows: usize, width: usize, of: OpArg| {
        a_step("coral/quant-fp8-e4m3", &[rows, width, 2, 0], &[of])
    };
    let product = |[inner, out, own]: [usize; 3], x: OpArg, of: OpArg| {
        a_step(
            "coral/expert-product",
            &[E, K, inner, out, own, 0, E, 1, 0],
            &[x, P(1), of],
        )
    };
    vec![
        codes(1, H, P(0)),
        run((E + 1) * both, 0, E * both, 3),
        a_step("coral/slice", &[E, both, 0, one], &[B(1)]),
        a_step("coral/slice", &[E, both, one, one], &[B(1)]),
        product([H, I, 0], B(0), B(2)),
        product([H, I, 0], B(0), B(3)),
        a_step("coral/gated-silu", &[K * I, 0], &[B(4), B(5)]),
        codes(K, I, B(6)),
        run((E + 1) * one, 0, E * one, 4),
        product([I, H, 1], B(7), B(8)),
        a_step("coral/expert-sum", &[K, H, 0], &[P(2), B(9)]),
        run((E + 1) * both, E * both, both, 3),
        a_step("coral/slice", &[1, both, 0, one], &[B(11)]),
        a_step("coral/slice", &[1, both, one, one], &[B(11)]),
        a_step("coral/matmul", &[1, I, H, 0], &[B(0), B(12)]),
        a_step("coral/matmul", &[1, I, H, 0], &[B(0), B(13)]),
        a_step("coral/gated-silu", &[I, 0], &[B(14), B(15)]),
        codes(1, I, B(16)),
        run((E + 1) * one, E * one, one, 4),
        a_step("coral/matmul", &[1, H, I, 0], &[B(17), B(18)]),
        a_step("coral/add", &[H, 2, 0], &[B(10), B(19)]),
    ]
}

/// The shared expert's matrices stay behind those that are taken, and the unit gives and is told
/// what the whole one is.
#[test]
fn a_shared_expert_behind_the_routed_ones_stays() {
    let whole = body_with_shared();
    let few = SomeExperts::of(&whole, 5, &taken())
        .expect("experts")
        .expect("fewer");
    let ports = |t: usize| {
        let own = [
            drawn(t as u64, H),
            PICKS[t].map(|e| e as f64).to_vec(),
            vec![0.5, 0.25, 0.125],
        ];
        let matrices = [drawn(300, (E + 1) * 2 * I * H), drawn(400, (E + 1) * H * I)];
        own.into_iter().chain(matrices).collect::<Vec<_>>()
    };
    let all: Vec<_> = (0..3).map(ports).collect();
    let cut: Vec<_> = all.iter().map(|x| less(&few, x)).collect();
    let stay = few.kept().len();
    assert!(stay < E);
    for (port, one) in [(3, 2 * I * H), (4, H * I)] {
        assert_eq!(cut[0][port].len(), (stay + 1) * one, "port {port}");
        assert_eq!(
            cut[0][port][stay * one..],
            all[0][port][E * one..],
            "the shared expert's of port {port}"
        );
    }
    let right = ran(&whole, &all, None, None);
    assert!(right.1[0].right() && right == ran(few.steps(), &cut, None, None));
    let lists = [&whole[..], few.steps()].map(|steps| mistakes(steps, 3).expect("a list"));
    let mut seen = 0;
    for (of, one) in lists[0].iter().zip(&lists[1]) {
        assert_eq!((of.0, of.1.name), (one.0, one.1.name));
        let bytes = ran(&whole, &all, Some(*of), None);
        assert_eq!(
            ran(few.steps(), &cut, None, Some(&bytes.0)).1,
            bytes.1,
            "step {}: {}",
            of.0,
            of.1.name
        );
        seen += usize::from(!bytes.1[0].right());
    }
    println!(
        "FEW: {stay} of {E} experts and the shared one, {seen} of {} mistakes refused alike",
        lists[0].len()
    );
    assert!(seen > lists[0].len() / 2);
}

/// A second reader of the port is let through only where it reads none of the matrices.
#[test]
fn a_run_that_reaches_into_the_matrices_is_no_shared_expert() {
    let whole = |change: &dyn Fn(&mut Vec<UnitStep>)| {
        let mut steps = body_with_shared();
        change(&mut steps);
        SomeExperts::of(&steps, 5, &taken())
            .expect("experts")
            .is_none()
    };
    assert!(!whole(&|_| ()));
    let both = (2 * I * H) as u64;
    assert!(
        whole(&|s| s[11].words[2] -= both),
        "a run that begins at the last routed expert"
    );
    assert!(
        whole(&|s| s.push(a_step(
            "coral/slice",
            &[1, E * H * I, 0, 4],
            &[OpArg::Body(8)]
        ))),
        "a slice of the run"
    );
    assert!(
        whole(&|s| s[1].words[3] -= both),
        "a run of fewer experts than the products take"
    );
}

/// Of a unit that chooses the experts itself, the choice stands alone with what it rests on, and no
/// matrix of an expert is read for it.
#[test]
fn a_choice_stands_without_the_experts() {
    use OpArg::{Body as B, Input as P};
    let said = |steps: &[UnitStep]| -> Vec<(String, Vec<u64>, Vec<OpArg>)> {
        let one = |s: &UnitStep| (s.id.clone(), s.words.clone(), s.args.clone());
        steps.iter().map(one).collect()
    };
    let steps = [
        a_step("coral/slice", &[1, 8, 0, 4], &[P(1)]),
        a_step("coral/matmul", &[1, E, H, 1], &[P(0), P(2)]),
        a_step("coral/slice", &[1, 8, 4, 4], &[P(1)]),
        a_step("coral/expert-choice", &[E, K, 0, 1, 1], &[B(1)]),
        a_step(
            "coral/expert-weights",
            &[E, K, 0, 1, 1, 1, 1],
            &[B(1), B(3)],
        ),
    ];
    let mut own = vec![steps[1].clone(), steps[3].clone()];
    own[1].args = vec![B(0)];
    assert_eq!(said(&steps_up_to(&steps, 3)), said(&own));
    own.push(steps[4].clone());
    own[2].args = vec![B(0), B(1)];
    assert_eq!(said(&steps_up_to(&steps, 4)), said(&own));
    assert_eq!(said(&steps_up_to(&steps, 0)), said(&steps[..1]));
}
