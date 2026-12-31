//! The rule's formula, and that its table covers the judge's.
use super::*;
use crate::judge::ops::{OpRule, OPS};
use crate::judge::relation::{allowance, judge, judged, Extras, ToleranceClass};
use crate::judge::stored::Elem;

/// Every operator that the judge takes within a bound has a row; no exact one and no decision has.
#[test]
fn the_table_covers_the_rounded_operators_and_no_other() {
    for op in OPS {
        let has = rule(op.id).is_some();
        assert_eq!(has, matches!(op.rule, OpRule::Within { .. }), "{}", op.id);
        if let OpRule::Within { class, .. } = op.rule {
            assert!(
                Some(&class.0) == rule(op.id),
                "{} is judged by another operator's line",
                op.id
            );
        }
    }
    for (id, _) in RULES {
        assert!(OPS.iter().any(|op| op.id == *id), "{id} is no operator");
    }
    assert!(
        RULES.windows(2).all(|w| w[0].0 < w[1].0),
        "in order, so each once"
    );
}

/// How far an input moves is one number for every rule that lets one move.
#[test]
fn every_moved_share_is_the_oracles() {
    let moved: Vec<f64> = RULES
        .iter()
        .flat_map(|(_, r)| r.shares)
        .filter(|s| s.of == Size::Moved)
        .map(|s| s.rate())
        .collect();
    assert_eq!(moved, [MOVED_SHARE; 3]);
}

/// The formula, by hand, in the one place that adds it up: 1 is at 2^-7 a unit in bf16, its row's
/// largest number is 4, and the oracle adds 1/64.
#[test]
fn the_allowance_is_units_and_rates_of_sizes() {
    let taken = |id: &str, also: f64, off: f64| {
        let (class, exact) = (ToleranceClass(*rule(id).expect("a row")), [1.0, 4.0]);
        let got: Vec<u8> = [1.0 + off / 128.0, 4.0]
            .iter()
            .flat_map(|&x| Elem::Bf16.encode(x))
            .collect();
        let extras = Extras {
            also: &[also, 0.0],
            ..Extras::default()
        };
        judged(class, Elem::Bf16, 0, &got, &exact, &extras)
            .map(|(share, near)| (share, near.ulp, near.row, near.added))
    };
    // 2 units; 1 unit and 2^-8 of 4, which are 3 units; and 2 units more by what the oracle adds.
    assert_eq!(
        taken("coral/add", 0.0, 2.0),
        Ok((1.0, 2.0, 2.0 / 512.0, f64::INFINITY))
    );
    assert!(taken("coral/add", 0.0, 3.0).is_err());
    assert_eq!(taken("coral/matmul", 0.0, 3.0).map(|t| t.0), Ok(1.0));
    assert!(taken("coral/matmul", 0.0, 4.0).is_err());
    assert_eq!(
        taken("coral/matmul", 1.0 / 64.0, 5.0),
        Ok((1.0, 5.0, 5.0 / 512.0, 2.5))
    );
    assert!(taken("coral/matmul", 1.0 / 64.0, 6.0).is_err());
}

/// **The floor beside a convolution is `2^-121` and no more**: where the sum is -80 the exact
/// result is about -1.4e-33, and a stored 0 has to fall. With a floor of `2^-60` it would pass.
#[test]
fn a_wider_floor_would_take_a_zero_where_the_result_counts() {
    let taken = |floor: f64| {
        let class = ToleranceClass(*rule("coral/conv-step").expect("a row"));
        let (exact, extras) = (
            [-80.0 * (-80.0f64).exp()],
            Extras {
                also: &[floor],
                ..Extras::default()
            },
        );
        judged(
            class,
            Elem::Bf16,
            0,
            &Elem::Bf16.encode(0.0),
            &exact,
            &extras,
        )
        .is_ok()
    };
    let floor = rule("coral/conv-step")
        .expect("a row")
        .rate_of(Size::Beside);
    assert_eq!(floor, 2f64.powi(-121));
    assert!(!taken(floor) && taken(2f64.powi(-60)));
}

/// The worst of each kind is kept by itself, and shows a pass only where one part of the rule
/// covers it alone.
#[test]
fn margins_show_a_pass_only_where_one_part_covers_the_worst() {
    let summed = rule("coral/matmul").expect("a row");
    assert_eq!(
        Margins::of(0.0, 1.0, 0.0, 0.0),
        Margins::default(),
        "no error is no margin, whatever the size"
    );
    let wide = Margins::of(3.0, 1.0, 1024.0, 0.0);
    assert_eq!(
        (wide.ulp, wide.row, wide.added),
        (3.0, 3.0 / 1024.0, f64::INFINITY)
    );
    assert!(wide.show(summed, 1.0), "3 units, and under 2^-8 of its row");
    // A second one of 1/2 unit in a small row: each passes, the two together do not show it.
    let small = Margins::of(0.5, 1.0, 2.0, 0.0);
    assert!(small.show(summed, 1.0) && !wide.worse(small).show(summed, 1.0));
    // Half of what the rule added: shown while that part stays at least half as large.
    let added = Margins::of(3.0, 1.0, 1.0, 6.0);
    assert!(added.show(summed, 0.5) && !added.show(summed, 0.4));
    // An error where nothing may be off is never a pass, nor is one that is no number.
    for none in [
        Margins::of(1.0, 0.0, 0.0, 0.0),
        Margins::of(f64::NAN, 1.0, 1.0, 1.0),
    ] {
        assert!(!none.show(summed, 1.0) && none.ulp.is_infinite());
    }
}

/// The digest is of the text, and the text of every number and every required mistake: a changed
/// one changes it.
#[test]
fn the_digest_is_of_every_number() {
    let text = text();
    let all = text.clone() + &since(&|_| true);
    assert_eq!(
        all.lines().count(),
        RULES.len() + 2 + mistakes::REQUIRED.len() + COPIED.len() + mistakes::NEEDS.len()
    );
    assert!(
        text.contains("\nwhat the FP8 quantizer reads: 1/256 of its value\n"),
        "{text}"
    );
    assert!(
        text.contains("coral/attention: 1 units + 5/2^10 Terms\n"),
        "{text}"
    );
    assert_eq!(digest(), sha256(text.as_bytes()));
}

/// **The table is the one that is written here** (SHA-256 of [`text`]). A changed number is seen
/// here, and a log of a run under the older table counts as one of an older rule.
#[test]
fn the_table_is_the_one_written_here() {
    let hex: String = digest().iter().map(|b| format!("{b:02x}")).collect();
    assert_eq!(
        hex,
        "5b1ef84f59f4ed1878553016e4205dded9e7eaaffaa162bddae8dc62545e1123"
    );
}

/// **An operator that came later** changes the text of the contracts that have it, by its rule and
/// its mistakes, and of no other.
#[test]
fn an_operator_that_came_later_is_in_the_text_of_its_own_contracts_alone() {
    let of = |ops: &[(&str, &[u64])]| text_of(ops.iter().copied(), RulesBeside::default());
    let (norm, sum) = (
        ("coral/layer-norm", &[8u64, 1152, 1, 1_000_000, 0][..]),
        ("coral/add", &[8u64, 2, 0][..]),
    );
    assert_eq!(of(&[sum]), text());
    let with = of(&[sum, norm]);
    let more: Vec<&str> = with
        .strip_prefix(&text())
        .expect("the table first")
        .lines()
        .collect();
    assert!(
        matches!(more[..], [rule, wrong] if rule.starts_with("coral/layer-norm: 1 units") && wrong.contains("mean-left-in"))
    );
    let auxiliary = of(&[("coral/lookup-or-auxiliary", &[64, 8, 147, 2, 16, 0])]);
    assert!(
        auxiliary.contains("\ncoral/lookup-or-auxiliary: a row of an auxiliary input of the request: every bit of it, asked with every pattern of 16 bits but the 126 of a signalling NaN\n"),
        "{auxiliary}"
    );
    for id in SINCE {
        assert!(
            !text().contains(id) && unit_text().contains(&format!("\n{id}:")),
            "{id}"
        );
    }
}

/// The unit's rules are the table and more: DeepSeek's norm, and every rule of a step that no
/// output holds, a line each.
#[test]
fn the_units_rules_are_the_table_and_more() {
    let (table, unit) = (text(), unit_text());
    let of_families: usize = family::operators()
        .map(|row| family_lines(row).lines().count())
        .sum();
    let more = since(&|_| true).lines().count()
        + SIZED.len()
        + mistakes::NONE_WHERE_ALIKE.len()
        + of_families
        + 10;
    assert!(
        unit.starts_with(&table) && unit.lines().count() == table.lines().count() + more,
        "{unit}"
    );
}

/// **The two ends of a convolution's result move the digest of its own contracts alone**, and a log
/// by the text without the line on both ends is none of today's for them. The text that the older
/// lines name says nothing of them.
#[test]
fn the_two_ends_of_a_convolution_move_its_digest_alone() {
    let step: [(&str, &[u64]); 1] = [("coral/conv-step", &[8192, 3, 0])];
    let (today, before) = (unit_text(), unit_text().replace(EACH_WAY, ""));
    assert!(today.len() == before.len() + EACH_WAY.len() && !text().contains(EACH_WAY));
    let part = |whole: &str, ops: &[(&str, &[u64])]| part_of(whole, ops, false).expect("readable");
    assert_eq!(
        part(&today, &step).replace(EACH_WAY, ""),
        part(&before, &step)
    );
    assert_ne!(part(&today, &step), part(&before, &step));
    let others: [&[(&str, &[u64])]; 4] = [
        &NORM,
        &PRODUCT,
        &[("coral/conv-shift", &[8192, 3])],
        &[("coral/gated-delta-read", &[2, 4, 32, 32, 1, 1_000_000, 0])],
    ];
    for other in others {
        assert_eq!(part(&today, other), part(&before, other), "{other:?}");
    }
    assert_eq!(
        also_judged_by(&step, false).expect("readable"),
        Vec::<[u8; 32]>::new()
    );
}

/// The words of three contracts: Llama's product, its norm, and a product over FP8 codes, whose
/// part has the lines on FP8 too.
const NORM: [(&str, &[u64]); 1] = [("coral/rms-norm", &[1, 4096, 1, 100_000, 0])];
const PRODUCT: [(&str, &[u64]); 1] = [("coral/matmul", &[1, 4096, 4096])];

/// [`part_of`] of a text whose lines can all be read.
fn own_part(whole: &str, ops: &[(&str, &[u64])], codes: bool) -> String {
    part_of(whole, ops, codes).expect("the sizes are read")
}

/// How many of `whole` count for the operators `ops` beside the text `today`.
fn counted(whole: &[(&str, &str)], today: &str, ops: &[(&str, &[u64])], codes: bool) -> usize {
    alike(whole, today, ops, codes)
        .expect("the sizes are read")
        .len()
}

/// **What is asked of a group is a line for the contracts whose rows may see one both ways**, and
/// for no other: a text's attention, of either kind, and an encoder's, whose item is the whole
/// step, go by what they went by.
#[test]
fn the_line_on_groups_is_for_rows_without_an_order() {
    let has = |id: &str, words: &[u64]| {
        part_of(&unit_text(), &[(id, words)], false)
            .expect("a part")
            .contains("groups-last-place-left-out")
    };
    assert!(has(
        "coral/attention-scaled",
        &[1, 16, 8, 128, 0, 0, 0, 0, 168]
    ));
    for words in [
        [1, 16, 8, 128, 1, 0, 0, 0, 168],
        [1, 16, 8, 128, 2, 1024, 0, 0, 168],
        [4096, 16, 16, 72, 0, 0, 0, 0, 72],
    ] {
        assert!(!has("coral/attention-scaled", &words), "{words:?}");
    }
    assert!(!has("coral/attention", &[1, 32, 8, 128, 0, 0, 0, 0]));
}

/// **A contract's rules are the lines of its own operators, and the general ones**: another
/// operator's line moves no digest but its own, a line on FP8 those with codes, a general one all.
#[test]
fn a_contracts_rules_are_its_own_lines() {
    let whole = unit_text();
    let (norm, product) = (
        own_part(&whole, &NORM, false),
        own_part(&whole, &PRODUCT, false),
    );
    let named: Vec<_> = norm.lines().filter(|l| l.starts_with("coral/")).collect();
    assert!(
        matches!(named[..], ["coral/add: 2 units", a, b] if [a, b].iter().all(|l| l.starts_with("coral/rms-norm: ")))
    );
    assert!(!norm.contains("FP8"));
    // DeepSeek's norm has the line of its sizes beside them.
    let sized: [(&str, &[u64]); 1] = [("coral/rms-norm", &[1, 2048, 1, 1_000_000, 0])];
    assert_eq!(
        own_part(&whole, &sized, false).lines().count(),
        norm.lines().count() + 1
    );
    assert!(
        own_part(&whole, &PRODUCT, true).contains("a product whose row is FP8")
            && !product.contains("FP8")
    );
    assert_eq!(unit_digest_of(&NORM, false), Ok(sha256(norm.as_bytes())));

    let of = |text: &str| {
        [
            own_part(text, &NORM, false),
            own_part(text, &PRODUCT, false),
            own_part(text, &PRODUCT, true),
        ]
    };
    let now = of(&whole);
    let moved = |from: &str, to: &str| {
        assert!(whole.contains(from), "{from}");
        let then = of(&whole.replace(from, to));
        [0, 1, 2].map(|i| then[i] != now[i])
    };
    assert_eq!(
        moved("coral/rms-norm: 1 units", "coral/rms-norm: 2 units"),
        [true, false, false]
    );
    assert_eq!(
        moved(
            "no-epsilon weight-left-out sum-for-mean",
            "weight-left-out sum-for-mean"
        ),
        [true, false, false]
    );
    assert_eq!(
        moved("last-term-left-out twice-the-result", "twice-the-result"),
        [false, true, true]
    );
    assert_eq!(
        moved("rows-codes-read-as-signed", "x"),
        [false, false, true]
    );
    assert_eq!(
        moved("coral/attention: 1 units", "coral/attention: 9 units"),
        [false; 3]
    );
    assert_eq!(
        moved(
            "in place of the line for a step",
            "in place of each line for a step"
        ),
        [true; 3]
    );
    // A sum's rounding is every contract's, and what is asked of a sum its own. An attention scaled
    // by its heads' size is judged by the plain one's numbers.
    assert_eq!(moved("coral/add: 2 units", "coral/add: 3 units"), [true; 3]);
    assert_eq!(
        moved("coral/add: last-addend-left-out ", "coral/add: "),
        [false; 3]
    );
    let scaled: [(&str, &[u64]); 1] = [("coral/attention-scaled", &[1, 4, 2, 8, 2, 3, 0, 0, 8])];
    let plain = whole.replace("coral/attention: 1 units", "coral/attention: 9 units");
    assert_ne!(
        own_part(&plain, &scaled, false),
        own_part(&whole, &scaled, false)
    );
    // An id that another one begins with is another operator's.
    assert_eq!(
        moved(
            "coral/rms-norm-plus-one: 1 units",
            "coral/rms-norm-plus-one: 9 units"
        ),
        [false; 3]
    );
}

/// **A line for sizes that cannot be read is refused by the contracts of its operator**, whether or
/// not they have those sizes, and moves no other: today's text, and an earlier one that a log
/// names.
#[test]
fn a_line_whose_sizes_cannot_be_read_is_refused() {
    let (whole, sizes) = (
        unit_text(),
        "where word is [(1, 2048), (2, 1), (3, 1000000)]:",
    );
    let sized: [(&str, &[u64]); 1] = [("coral/rms-norm", &[1, 2048, 1, 1_000_000, 0])];
    for other in [
        "where words are [(1, 2048), (2, 1), (3, 1000000)]:",
        "where word is [(1, 2048), (2, 1), (3, 1e6)]:",
        "where word is [(1, 2048), (2), (3, 1000000)]:",
        "where word is [(1, 2048), (2, 1), (3, 1000000)",
        "where word is []:",
        "of 2048 numbers:",
    ] {
        assert_eq!(whole.matches(sizes).count(), 1);
        let text = whole.replace(sizes, other);
        for norm in [&NORM, &sized] {
            assert!(
                part_of(&text, norm, false).is_err_and(|why| why.contains(other)),
                "{other}"
            );
        }
        assert_eq!(
            part_of(&text, &PRODUCT, true),
            part_of(&whole, &PRODUCT, true),
            "{other}"
        );
        let name: String = sha256(text.as_bytes())
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect();
        assert!(
            alike(&[(&name, &text)], &whole, &NORM, false).is_err(),
            "{other}, in an earlier text"
        );
    }
}

/// **What a contract without FP8 does not go by speaks of FP8 alone**: four general lines, by their
/// first words, and of the last, which has several lists, each one. Whoever adds a list there for
/// another kind of kernel makes this red, and has to give it a line of its own.
#[test]
fn the_lines_left_out_without_fp8_are_of_fp8_alone() {
    let whole = unit_text();
    let without = own_part(&whole, &NORM, false);
    let with = own_part(&whole, &NORM, true);
    let out: Vec<&str> = with
        .lines()
        .filter(|l| !without.lines().any(|x| x == *l))
        .collect();
    let begin = [
        "what the FP8 quantizer reads: ",
        "an FP8 quantizer that no output holds: ",
        "an FP8 quantizer whose codes are stored of a number that no output holds, or by a copy alone: ",
        "asked of a unit beside the lists above: a product whose row is FP8: ",
    ];
    assert_eq!(out.len(), begin.len(), "{out:#?}");
    assert!(
        out.iter().zip(begin).all(|(l, b)| l.starts_with(b)),
        "{out:#?}"
    );
    // Three lists: of a product whose row is FP8, of such a product with one weight, and of the
    // quantizer.
    let lists = [
        ", such a product with one weight for all rows: ",
        ", an FP8 quantizer that a step reads: ",
    ];
    assert!(
        lists.iter().all(|l| out[3].matches(l).count() == 1) && out[3].matches(": ").count() == 4,
        "{}",
        out[3]
    );
}

/// **Where the judge reads the table by a fixed name**, and not by the operator that it judges:
/// each such place is told here, and is either of that operator's own code or in [`READ_TOO`]. A
/// new one makes this red, since a contract's part of the text would lack the line.
#[test]
fn each_read_of_the_table_by_a_name_is_known() {
    let src = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let (mut folders, mut found) = (vec![src.clone()], vec![]);
    while let Some(folder) = folders.pop() {
        for f in std::fs::read_dir(&folder).expect("a folder of the crate") {
            let path = f.expect("a file").path();
            let name = path
                .strip_prefix(&src)
                .expect("a file of the crate")
                .to_string_lossy()
                .into_owned();
            // The table itself, and the judge's list of operators, which is built from it by each
            // one's own id.
            if name == "policy" || name == "judge/ops.rs" || name.ends_with("_tests.rs") {
                continue;
            }
            if path.is_dir() {
                folders.push(path);
                continue;
            }
            let text = std::fs::read_to_string(&path).expect("a source");
            for l in text.lines().filter(|l| !l.trim_start().starts_with("//")) {
                for of in ["rule(", "rule_at(", "rate(", "entry("] {
                    let calls = l.match_indices(of).filter(|(at, _)| {
                        !l[..*at].ends_with(|c: char| c == '_' || c == '.' || c.is_alphanumeric())
                    });
                    let args =
                        calls.filter_map(|(at, _)| l[at + of.len()..].split([',', ')']).next());
                    found.extend(
                        args.filter(|a| !a.ends_with(".id("))
                            .map(|a| (name.clone(), a.to_string())),
                    );
                }
            }
        }
    }
    found.sort();
    let known = [
        // The plain attention's name for one that is scaled by its own heads' size: in READ_TOO.
        ("oracle/attention.rs", "id"),
        // A product's own.
        ("oracle/dense.rs", "\"coral/matmul\""),
        // Of every hidden number that is stored once more: in READ_TOO.
        ("oracle/hidden.rs", "\"coral/add\""),
        // Its own.
        ("oracle/mla.rs", "\"coral/mla-attend-latent\""),
    ];
    assert_eq!(
        found,
        known.map(|(file, of)| (file.to_string(), of.to_string()))
    );
}

/// **A log that names a whole text counts where the contract's part of it is today's**, and in no
/// other case: a word less in the contract's own line, a contract with codes by the text from
/// before FP8's lines, a kept text that is not the one its name says, and a general line that has
/// changed since, which is every contract's.
#[test]
fn an_earlier_whole_text_counts_by_the_contracts_part() {
    let kept = WHOLE.map(|(_, text)| sha256(text.as_bytes()));
    assert_eq!(also_judged_by(&NORM, false).as_deref(), Ok(&kept[..]));
    assert_eq!(also_judged_by(&PRODUCT, false).as_deref(), Ok(&kept[..]));
    assert_eq!(
        also_judged_by(&PRODUCT, true).as_deref(),
        Ok(&[][..]),
        "the card's own sums came behind both"
    );
    let today = unit_text();
    let by = |whole: &[(&str, &str)], today: &str| counted(whole, today, &NORM, false);
    let less = today.replace("coral/rms-norm: no-epsilon ", "coral/rms-norm: ");
    assert_ne!(less, today);
    assert_eq!(
        (by(&WHOLE, &less), counted(&WHOLE, &less, &PRODUCT, false)),
        (0, 2),
        "one word of its own line"
    );
    assert_eq!(
        by(&[(WHOLE[0].0, WHOLE[1].1), WHOLE[1]], &today),
        1,
        "another text under the first one's name"
    );
    let general = today.replace(
        "such a norm that has a line by its sizes: refused",
        "such a norm: refused",
    );
    assert_ne!(general, today);
    assert_eq!(
        (
            by(&WHOLE, &general),
            counted(&WHOLE, &general, &PRODUCT, true)
        ),
        (0, 0),
        "a line of every contract"
    );
}

/// **A line for certain sizes is in the digest of the contracts that have them, and of no other**:
/// every other contract's is the table's own.
#[test]
fn a_line_of_certain_sizes_moves_no_other_contracts_digest() {
    let ops = |width: u64| {
        [
            ("coral/rms-norm", vec![1, width, 1, 1_000_000, 0]),
            ("coral/slice", vec![1, 2048, 0, 512]),
        ]
    };
    let of = |ops: &[(&'static str, Vec<u64>)]| {
        digest_of(
            ops.iter().map(|(id, words)| (*id, &words[..])),
            RulesBeside::default(),
        )
    };
    assert_eq!([of(&ops(4096)), of(&ops(512)), of(&[])], [digest(); 3]);
    assert_ne!(of(&ops(2048)), digest());
    let whole = ops(2048);
    let text = text_of(
        whole.iter().map(|(id, words)| (*id, &words[..])),
        RulesBeside::default(),
    );
    assert_eq!(
        text.strip_prefix(&super::text()),
        Some("coral/rms-norm where word is [(1, 2048), (2, 1), (3, 1000000)]: 1 units + 1/2^8 Row, at most 2 units\n")
    );
}

/// **The room for a square of 64 rows is in the digest of a contract with such a launch, and of no
/// other.**
#[test]
fn the_squares_of_a_run_move_its_own_digest_alone() {
    let delta = [("coral/gated-delta", &[16, 32, 128, 128, 1, 1_000_000][..])];
    assert_eq!(
        digest_of(delta.into_iter(), RulesBeside::default()),
        digest()
    );
    let own = [SQUARES, NOTES].concat();
    assert_eq!(
        text_of(
            delta.into_iter(),
            RulesBeside {
                squares: true,
                fp8_sums: false
            }
        )
        .strip_prefix(&text()),
        Some(own.as_str())
    );
    assert!(SQUARES.contains(&format!(
        "square of {} rows",
        crate::oracle::recurrent::SQUARE
    )));
    assert_eq!([SQUARES, NOTES].map(|t| t.lines().count()), [1, 1]);
}

/// **DeepSeek's norm is held to the stricter of two limits at each number**, two units and the
/// other norms' line: at a row's largest number that line, one and a half units at 1.0, and at a
/// small one beside it the two units. So it passes nothing that the other norms' line refuses.
#[test]
fn deepseeks_norm_has_the_stricter_of_two_limits_at_each_number() {
    let own =
        ToleranceClass(*rule_at("coral/rms-norm", &[1, 2048, 1, 1_000_000, 0]).expect("a line"));
    let (general, two) = (
        ToleranceClass(*rule("coral/rms-norm").expect("a row")),
        ToleranceClass::ELEMENTWISE,
    );
    let unit = Elem::Bf16.ulp(1.0);
    // At the row's largest, 1.0: one unit and a half. Between: one unit and the share. Far below:
    // two units.
    for (x, largest, units) in [
        (1.0, 1.0, 1.5),
        (1.5, 1.5, 1.75),
        (1.0, 1.75, 1.875),
        (1.0, 2.0, 2.0),
        (1.0, 64.0, 2.0),
    ] {
        let of = |class| allowance(class, Elem::Bf16, x, largest);
        assert_eq!(of(own), units * unit, "{x} beside {largest}");
        assert_eq!(of(own), of(general).min(of(two)));
    }
    let judged = |class, row: [f64; 2], off: f64| {
        let got = [row[0] + off * Elem::Bf16.ulp(row[0]), row[1]];
        let got: Vec<u8> = got.iter().flat_map(|x| Elem::Bf16.encode(*x)).collect();
        judge(class, Elem::Bf16, 0, &got, &row).is_ok()
    };
    // The largest number of a row that is 1.8 units off, and two: two units would take it.
    let near = 1.0 + 0.2 * unit;
    assert_eq!(
        [own, general, two].map(|class| judged(class, [near, 0.25], 1.8)),
        [false, false, true]
    );
    assert_eq!(
        [own, general, two].map(|class| judged(class, [1.0, 0.25], 2.0)),
        [false, false, true]
    );
    // A right one, rounded once, passes there; and a small number beside 64 may be two units off,
    // not three.
    assert!(judged(own, [near, 0.25], -0.2) && judged(own, [1.0 + 0.5 * unit, 0.25], 0.5));
    assert_eq!(
        [own, general].map(|class| judged(class, [1.0, 64.0], 2.0)),
        [true, true]
    );
    assert_eq!(
        [own, general].map(|class| judged(class, [1.0, 64.0], 3.0)),
        [false, true]
    );
    // Of the kinds of margins, the row's share shows a pass only within the two units.
    let three = Margins::of(3.0 * unit, unit, 1024.0, 0.0);
    assert!(three.show(&general.0, 1.0) && !three.show(&own.0, 1.0));
    assert!(
        Margins::of(1.4 * unit, unit, 1.0, 0.0).show(&general.0, 1.0)
            == Margins::of(1.4 * unit, unit, 1.0, 0.0).show(&own.0, 1.0)
    );
}

/// **DeepSeek's norm alone has its own line.** The words are places, width, epsilon and format, as
/// the catalogs state them; Qwen3.6's recurrent norm has the same epsilon over 128 numbers.
#[test]
fn no_other_served_norm_has_deepseeks_line() {
    let summed = rule("coral/rms-norm");
    let own = rule_at("coral/rms-norm", &[1, 2048, 1, 1_000_000, 0]).expect("a line");
    assert_eq!(Some(PolicyRule { most: None, ..*own }), summed.copied());
    assert_eq!(own.most, Some(2));
    for (name, words) in [
        ("Llama's", [1, 4096, 1, 100_000, 0]),
        ("Qwen3.6's recurrent one", [32, 128, 1, 1_000_000, 0]),
        ("its half", [16, 128, 1, 1_000_000, 0]),
        ("DeepSeek's of the latent", [1, 512, 1, 1_000_000, 0]),
    ] {
        assert_eq!(rule_at("coral/rms-norm", &words), summed, "{name}");
    }
    // Qwen3.6's own norm of 2,048 numbers is another operator.
    assert_eq!(
        rule_at("coral/rms-norm-plus-one", &[1, 2048, 1, 1_000_000, 0]),
        rule("coral/rms-norm-plus-one")
    );
    // A line of certain sizes is of an operator that has a row, and says other than that.
    assert!(SIZED
        .iter()
        .all(|(id, at, line)| !at.is_empty() && rule(id).is_some_and(|row| row != line)));
}

/// **An H100's sum of FP8 numbers has a line for the contracts with such a product, and moves the
/// digest of no other**: not of a product, a fold, a norm or a square of rows in 16 bits, nor of
/// the rounding to FP8 by itself.
#[test]
fn an_h100s_sum_of_fp8_numbers_moves_the_digest_of_its_products_alone() {
    let with =
        |beside: RulesBeside| text_of([("coral/matmul", &[1, 4096, 4096][..])].into_iter(), beside);
    assert_eq!(with(RulesBeside::default()), text());
    assert_eq!(
        with(RulesBeside {
            squares: false,
            fp8_sums: true
        })
        .strip_prefix(&text()),
        Some(FP8_SUMS)
    );
    assert_eq!(
        with(RulesBeside {
            squares: true,
            fp8_sums: false
        })
        .strip_prefix(&text()),
        Some([SQUARES, NOTES].concat().as_str())
    );
    assert_eq!(FP8_SUMS.lines().count(), 1);
    // Of no other card: neither the GPU that is served beside it nor a newer one of its maker.
    let fp8 = RulesBeside {
        squares: false,
        fp8_sums: true,
    };
    assert_eq!(fp8.on("cuda:sm_90"), Ok(()));
    assert!(["hip:gfx90a", "cuda:sm_100"]
        .iter()
        .all(|t| fp8.on(t).is_err() && RulesBeside::default().on(t).is_ok()));
}

/// **A run that is its whole operand has none beside it**, so that mistake is not asked there, and
/// the rules say so for such a contract and for no other: the part of one whose run is half its
/// operand is the same with that line and without it.
#[test]
fn a_run_that_is_its_whole_operand_is_not_asked_for_the_one_beside_it() {
    let names =
        |words: &[u64]| mistakes::required("coral/repeat-slice", words, 1).expect("the list");
    assert_eq!(names(&[1152, 0, 1152, 4096]), ["one-element-late"]);
    assert_eq!(
        names(&[64, 0, 32, 2]),
        ["run-beside-it-read", "one-element-late"]
    );
    let line = "coral/repeat-slice where words 0 and 2 are one: without run-beside-it-read\n";
    let (whole, without) = (unit_text(), unit_text().replace(line, ""));
    assert!(whole.contains(line) && !text().contains("are one"));
    let half: &[(&str, &[u64])] = &[("coral/repeat-slice", &[64, 0, 32, 2])];
    let all: &[(&str, &[u64])] = &[("coral/repeat-slice", &[1152, 0, 1152, 4096])];
    assert_eq!(part_of(&whole, half, false), part_of(&without, half, false));
    assert!(part_of(&whole, all, false)
        .expect("the sizes are read")
        .contains(line));
}

/// **In the rules of a whole unit the card's own sums are a line of the contracts with FP8 numbers
/// and a product, and of no other**: every other contract's part, and so its digest, is that of the
/// text without the line. Without codes no contract has it; with them a product, an experts'
/// product and a unit that has one among other steps do, and a rounding by itself does not.
#[test]
fn the_cards_own_sums_are_in_the_units_rules_of_fp8_products_alone() {
    let whole = unit_text();
    let before = whole.strip_suffix(FP8_SUMS).expect("the last line");
    assert!(!before.contains("wgmma"));
    let product: (&str, &[u64]) = ("coral/matmul", &[1, 4096, 4096, 0]);
    let experts: (&str, &[u64]) = (
        "coral/expert-product",
        &[256, 8, 2048, 512, 0, 0, 256, 1, 0],
    );
    let rounding: (&str, &[u64]) = ("coral/quant-fp8-e4m3", &[1, 2048, 128, 0]);
    let norm = NORM[0];
    let silu: (&str, &[u64]) = ("coral/gated-silu", &[512, 0]);
    let units: [&[(&str, &[u64])]; 7] = [
        &[norm],
        &[silu],
        &[rounding],
        &[norm, rounding],
        &[product],
        &[experts],
        &[rounding, product, silu],
    ];
    for (n, ops) in units.into_iter().enumerate() {
        for codes in [false, true] {
            let (now, then) = (own_part(&whole, ops, codes), own_part(before, ops, codes));
            let has = codes && n >= 4;
            assert_eq!(
                now.strip_suffix(FP8_SUMS),
                has.then_some(then.as_str()),
                "{ops:?}, codes {codes}"
            );
            assert_eq!(now == then, !has, "{ops:?}, codes {codes}");
        }
    }
}

/// **What is let go for an operand that never has a member is in the rules**, of the contracts with
/// that operator and of no other: with another list a line would name another digest. Each name of
/// the list stands among the operator's own.
#[test]
fn what_an_absent_operand_lets_go_is_in_the_rules() {
    let whole = unit_text();
    for (id, operands, names) in mistakes::NEEDS {
        let line = mistakes::needs_text(id);
        assert!(
            names.iter().all(|name| line.contains(name)) && line.contains(&format!("{operands:?}")),
            "{line}"
        );
        assert!(whole.contains(&line) && !text().contains(&line), "{line}");
        let words: &[u64] = &[64, 8, 147, 2, 16, 0];
        assert!(own_part(&whole, &[(*id, words)], false).contains(&line));
        assert!(text_of([(*id, words)].into_iter(), RulesBeside::default()).contains(&line));
        assert!(
            !own_part(&whole, &NORM, true).contains(&line)
                && !own_part(&whole, &PRODUCT, true).contains(&line)
        );
        let all = mistakes::required(id, words, 2).expect("the list");
        assert!(
            names.iter().all(|name| all.contains(name)),
            "{names:?} of {all:?}"
        );
    }
    assert_eq!(mistakes::needs_text("coral/matmul"), "");
}
