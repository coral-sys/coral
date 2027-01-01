//! An attention that sees the last positions alone, and one whose scores are divided by the root of
//! a number of the model: by plain operations, and by a pinned kernel that says that it is just so.
//!
//! The limit is that of [`Heads::tolerance`]. It holds here too: a window has fewer positions, and
//! a divisor above [`DIM`] makes the scores, and what they are off, smaller.
use super::*;
use crate::calls::believed::sighted::WINDOWED_READINGS;

/// Gemma 3's divisor.
const DIVISOR: u64 = 168;

/// The words with a window, 0 for none, and the divisor behind them where it is not the head's
/// size.
fn words(z: Heads, window: u64, divisor: u64) -> Vec<u64> {
    let mut words = z.words().to_vec();
    (words[4], words[5]) = (if window > 0 { 2 } else { 1 }, window);
    words.extend((divisor != DIM as u64).then_some(divisor));
    words
}

/// The places that a row sees through a window.
fn through(window: u64) -> impl Fn(usize, usize) -> Vec<usize> {
    move |r, own| {
        let least = match window {
            0 => 0,
            n => (own + 1).saturating_sub(n as usize),
        };
        (least..=own).map(|j| STEP.place(r, j)).collect()
    }
}

const WINDOWS: [(u64, u64); 5] = [
    (0, DIVISOR),
    (3, DIVISOR),
    (5, DIVISOR),
    (5, DIM as u64),
    // Longer than each request.
    (100, DIVISOR),
];

/// Every place that no row sees holds anything, as every place that nobody wrote does: a NaN of
/// them would show in a row that sees one position more.
#[test]
fn a_row_sees_the_last_positions_up_to_its_own() {
    for z in [
        heads(Element::Bf16, 4, 2),
        heads(Element::F32, 4, 2),
        heads(Element::F32, 4, 1),
    ] {
        for (window, divisor) in WINDOWS {
            let none = crate::calls::plain();
            let m = module(&z.arrays(), false, |b| {
                let words = words(z, window, divisor);
                Ok(vec![attend(b, &words, Val(1), OVER, &none)?.0])
            });
            let sees = through(window);
            let rows = STEP.rows();
            let seen: Vec<usize> = rows.iter().flat_map(|(r, own)| sees(*r, *own)).collect();
            let [pages, lens, starts] = STEP.tables();
            let given = [z.pool(&seen), z.queries(rows.len()), pages, lens, starts];
            let wanted = z.attended_over(&STEP, divisor as f64, sees, |g| g);
            write_case(
                &format!("attend-window-{window}-over-{divisor}-{}", z.name()),
                &m.expect("fits"),
                &given.map(|x| vec![x]),
                &[vec![wanted]],
                z.tolerance(),
            );
        }
    }
}

/// The faults that these cases are there for, on numbers that are all finite: a window one position
/// wider, one narrower, none; the head's size for the divisor; and the two key heads exchanged.
#[test]
fn each_fault_of_a_window_is_far_past_the_tolerance() {
    for (z, least) in [
        (heads(Element::Bf16, 4, 2), 10.0),
        (heads(Element::F32, 4, 2), 10_000.0),
    ] {
        let by = DIVISOR as f64;
        let right = z.attended_over(&STEP, by, through(5), |g| g);
        let faults = [
            ("wider", z.attended_over(&STEP, by, through(6), |g| g)),
            ("narrower", z.attended_over(&STEP, by, through(4), |g| g)),
            ("without", z.attended_over(&STEP, by, through(0), |g| g)),
            (
                "divisor",
                z.attended_over(&STEP, DIM as f64, through(5), |g| g),
            ),
            ("heads", z.attended_over(&STEP, by, through(5), |g| 1 - g)),
        ];
        for (name, wrong) in faults {
            let off = right.iter().zip(&wrong);
            let off = off.map(|(a, b)| (a - b).abs() / a.abs().max(1.0));
            let past = off.filter(|o| o.is_finite()).fold(0.0, f64::max) / z.tolerance();
            assert!(past > least, "{name}, {}: {past}", z.name());
        }
    }
}

/// A kernel for the pool as it lies is taken where it names the operator's divisor, its window and
/// the order of the pool, each as the operator has it, and no other number.
#[test]
fn a_kernel_with_a_window_says_all_three_numbers() {
    let ty = |element, shape: &[u64]| Type {
        element,
        shape: shape.to_vec(),
    };
    let calls_of = |z: Heads, words: &[u64], shape: &[u64], constants: &[(&str, u64, u64)]| {
        let row = ty(z.number, &[12, z.heads as u64, 6]);
        let ints = |shape: &[u64]| ty(Element::I32, shape);
        let pool = ty(kept(z.number), shape);
        let inputs = vec![row.clone(), pool, ints(&[6, 3]), ints(&[6]), ints(&[7])];
        let own = constants.iter().map(|(n, a, b)| (n.to_string(), *a, *b));
        let call = PinnedCall {
            constants: own.collect(),
            ..kernel(inputs, vec![row])
        };
        let calls = PinnedCalls::of(Generation::V5e, vec![call]);
        let m = module(&z.arrays(), false, |b| {
            Ok(vec![attend(b, words, Val(1), OVER, &calls)?.0])
        });
        // Where none fits the module is refused, and says which role has no kernel.
        match m {
            Ok(m) => m.calls.len(),
            Err(why) => {
                assert_eq!(missing_in(&why), CallRole::AttendPagedRead);
                0
            }
        }
    };
    let (two, one) = (heads(Element::Bf16, 4, 2), heads(Element::Bf16, 4, 1));
    let scale = ("score_scale_squared", 1, DIVISOR);
    let (window, ours) = (("window", 5, 1), ("keys_before_values", 1, 1));
    let none = ("window", 0, 1);
    let taken = |window: u64, constants: &[(&str, u64, u64)]| {
        calls_of(
            two,
            &words(two, window, DIVISOR),
            &[10, 4, 2, 2, 6],
            constants,
        )
    };
    assert_eq!(taken(5, &[scale, window, ours]), 1);
    assert_eq!(taken(5, &[ours, window, scale]), 1);
    assert_eq!(taken(0, &[scale, none, ours]), 1);
    // Another divisor, a window one wider, one narrower and none, and the library's own order.
    let faults = [
        [("score_scale_squared", 1, 6), window, ours],
        [("score_scale_squared", 1, 169), window, ours],
        [scale, ("window", 6, 1), ours],
        [scale, ("window", 4, 1), ours],
        [scale, none, ours],
        [scale, window, ("keys_before_values", 0, 1)],
        [scale, window, ("epsilon", 1, 1)],
    ];
    for constants in faults {
        assert_eq!(taken(5, &constants), 0, "{constants:?}");
    }
    // With a window behind one that has none, and the reverse.
    assert_eq!(taken(0, &[scale, window, ours]), 0);
    // One that leaves a number out, and one that says another.
    for left_out in [
        &[scale, window][..],
        &[scale, ours],
        &[window, ours],
        &[scale],
    ] {
        assert_eq!(taken(5, left_out), 0, "{left_out:?}");
        assert_eq!(taken(0, left_out), 0, "{left_out:?}");
    }
    assert_eq!(taken(5, &[scale, window, ours, ("epsilon", 1, 6)]), 0);

    // With one key head, no window and the head's own scale the library's shape is taken, and the
    // scale says all; with a window or another scale the pool goes in as it lies.
    let (as_its_library, as_it_lies) = ([10, 4, 1, 2, 6], [10, 4, 2, 1, 6]);
    let own = ("score_scale_squared", 1, DIM as u64);
    let plain = words(one, 0, DIM as u64);
    assert_eq!(calls_of(one, &plain, &as_its_library, &[own]), 1);
    assert_eq!(
        calls_of(one, &plain, &as_its_library, &[own, none, ours]),
        0
    );
    assert_eq!(calls_of(one, &plain, &as_it_lies, &[own, none, ours]), 0);
    for (words, all) in [
        (words(one, 0, DIVISOR), [scale, none, ours]),
        (words(one, 5, DIVISOR), [scale, window, ours]),
    ] {
        assert_eq!(calls_of(one, &words, &as_its_library, &[scale]), 0);
        assert_eq!(calls_of(one, &words, &as_its_library, &all), 0);
        assert_eq!(calls_of(one, &words, &as_it_lies, &all), 1);
    }
}

#[test]
fn a_divisor_or_a_window_that_is_none_is_refused() {
    let z = heads(Element::Bf16, 4, 2);
    let none = crate::calls::plain();
    let refused = |words: &[u64], why: &str| {
        let m = module(&z.arrays(), false, |b| {
            Ok(vec![attend(b, words, Val(1), OVER, &none)?.0])
        });
        assert!(
            matches!(m, Err(EmitError::Shape { at: "attend", why: w }) if w.contains(why)),
            "{why}: {m:?}"
        );
    };
    refused(&words(z, 5, 0), "no divisor");
    refused(&words(z, 5, 1 << 63), "no divisor");
    let long = [&words(z, 5, DIVISOR)[..], &[1]].concat();
    refused(&long, "no divisor");
    refused(&words(z, 1 << 31, DIVISOR), "a window");
}

/// One chip's part of Gemma 3 27B on eight: 4 query heads over 2 of 128, a window of 1,024 over 16
/// listed pages. By plain operations, and by a kernel for these very sizes.
#[test]
fn a_ranks_part_has_a_text_at_the_published_sizes() {
    let z = Element::Bf16;
    let words = [1, 4, 2, 128, 2, 1024, 0, 0, DIVISOR];
    for rows in [32, 512] {
        let given = [
            array(Element::U16, &[512, 128, 2, 2, 128]),
            array(z, &[rows, 512]),
            array(Element::I32, &[32, 16]),
            array(Element::I32, &[32]),
            array(Element::I32, &[33]),
        ];
        let ty = |element, shape: &[u64]| Type {
            element,
            shape: shape.to_vec(),
        };
        let by_head = ty(z, &[rows, 4, 128]);
        let mut inputs: Vec<Type> = given.iter().map(|a| ty(a.element, &a.shape)).collect();
        inputs.swap(0, 1);
        inputs[0] = by_head.clone();
        let constants = [
            ("score_scale_squared", 1, DIVISOR),
            ("window", 1024, 1),
            ("keys_before_values", 1, 1),
        ];
        let call = PinnedCall {
            constants: constants.map(|(n, a, b)| (n.to_string(), a, b)).to_vec(),
            ..kernel(inputs, vec![by_head])
        };
        let pinned = PinnedCalls::of(Generation::V5e, vec![call]);
        for (calls, taken) in [(crate::calls::plain(), 0), (pinned, 1)] {
            let m = module_on(8, &given, false, |b| {
                Ok(vec![attend(b, &words, Val(1), OVER, &calls)?.0])
            });
            let m = m.expect("fits");
            assert_eq!(m.calls.len(), taken);
            if taken == 0 {
                crate::cases::write_text(&format!("size-window-r{rows}-on-8"), &m);
            }
        }
    }
}

/// A note says what a kernel computes, so it is written only for one that the signed list has, with
/// the window and the divisor that the words ask for. The text is the same with the note and
/// without it.
#[test]
fn a_kernel_is_noted_only_as_the_signed_list_has_it() {
    let z = heads(Element::Bf16, 4, 2);
    let ty = |element, shape: &[u64]| Type {
        element,
        shape: shape.to_vec(),
    };
    let ints = |shape: &[u64]| ty(Element::I32, shape);
    let row = ty(Element::Bf16, &[12, 4, 6]);
    let pool = ty(Element::U16, &[10, 4, 2, 2, 6]);
    let inputs = vec![row.clone(), pool, ints(&[6, 3]), ints(&[6]), ints(&[7])];
    // What the list has, and what the call says of itself, which no note is written by.
    let of_list = |window: u64| {
        let entry = WINDOWED_READINGS.iter().find(|s| s.window == window);
        entry.expect("a listed attention").sha256
    };
    let made = |sha256: [u8; 32], window: u64, divisor: u64| {
        let call = PinnedCall {
            sha256,
            constants: vec![
                ("score_scale_squared".into(), 1, divisor),
                ("window".into(), window, 1),
                ("keys_before_values".into(), 1, 1),
            ],
            ..kernel(inputs.clone(), vec![row.clone()])
        };
        let calls = PinnedCalls::of(Generation::V5e, vec![call]);
        let mut notes = 0;
        let m = module(&z.arrays(), false, |b| {
            let out = attend(b, &words(z, window, divisor), Val(1), OVER, &calls)?.0;
            notes = b.notes_made();
            Ok(vec![out])
        });
        (notes, m.expect("fits").text())
    };
    let whole = made(of_list(0), 0, DIVISOR);
    assert_eq!(whole.0, 1);
    assert_eq!(made(of_list(1024), 1024, DIVISOR).0, 1);
    // A digest that is not on the list, those of the other window, and another divisor.
    let unlisted = made([0; 32], 0, DIVISOR);
    assert_eq!(unlisted.0, 0);
    assert_eq!(made(of_list(1024), 0, DIVISOR).0, 0);
    assert_eq!(made(of_list(0), 1024, DIVISOR).0, 0);
    assert_eq!(made(of_list(0), 0, DIVISOR + 1).0, 0);
    assert_eq!(whole.1, unlisted.1);
}

/// A kernel that attends as it lies, whose text can be run: the plain operations for these words,
/// as a function of its own that takes the queries by their heads.
fn kernel_of_plain_operations(z: Heads, window: u64, divisor: u64) -> PinnedCall {
    let ty = |a: &ProgramArrayWire| Type {
        element: a.element,
        shape: a.shape.clone(),
    };
    let kv_heads = z.kv_heads as u64;
    let by_head = array(z.number, &[ROWS as u64, z.heads as u64, DIM as u64]);
    let mut taken = z.arrays();
    taken[1] = by_head.clone();
    taken.swap(0, 1);
    let m = module(&taken, false, |b| {
        let over = KeyValuePages {
            pool: Val(1),
            ..OVER
        };
        let rows = b.reshape(Val(0), &[ROWS as u64, (z.heads * DIM) as u64])?;
        let words = words(z, window, divisor);
        let out = attend(b, &words, rows, over, &crate::calls::plain())?.0;
        Ok(vec![b.reshape(out, &by_head.shape)?])
    });
    let name = "attends_as_it_lies";
    let text = crate::cases::shown(&m.expect("plain operations"));
    let (_, function) = (text.split_once("func.func public @main")).expect("a function");
    let function = function.trim_end().strip_suffix('}').expect("the module");
    let inputs: Vec<Type> = taken.iter().map(ty).collect();
    assert_eq!(inputs[1].shape[2..], [2, kv_heads, DIM as u64]);
    PinnedCall {
        name: name.into(),
        text: format!("func.func private @{name}{function}"),
        constants: vec![
            ("score_scale_squared".into(), 1, divisor),
            ("window".into(), window, 1),
            ("keys_before_values".into(), 1, 1),
        ],
        ..kernel(inputs, vec![ty(&by_head)])
    }
}

/// The call itself in numbers, for each way that a pool lies: no served text has one key head with
/// a window or with another scale than its head's, so nothing else runs that way.
#[test]
fn a_kernel_that_takes_the_pool_as_it_lies_gives_the_rows() {
    for z in [
        heads(Element::Bf16, 4, 1),
        heads(Element::F32, 4, 1),
        heads(Element::Bf16, 4, 2),
        heads(Element::F32, 4, 2),
    ] {
        for window in [0, 5] {
            let call = kernel_of_plain_operations(z, window, DIVISOR);
            let calls = PinnedCalls::of(Generation::V5e, vec![call]);
            let m = module(&z.arrays(), false, |b| {
                let words = words(z, window, DIVISOR);
                Ok(vec![attend(b, &words, Val(1), OVER, &calls)?.0])
            });
            let m = m.expect("fits");
            assert_eq!(m.calls.len(), 1);
            let sees = through(window);
            let rows = STEP.rows();
            let seen: Vec<usize> = rows.iter().flat_map(|(r, own)| sees(*r, *own)).collect();
            let [pages, lens, starts] = STEP.tables();
            let given = [z.pool(&seen), z.queries(rows.len()), pages, lens, starts];
            let wanted = z.attended_over(&STEP, DIVISOR as f64, sees, |g| g);
            write_case(
                &format!("attend-by-a-kernel-as-it-lies-window-{window}-{}", z.name()),
                &m,
                &given.map(|x| vec![x]),
                &[vec![wanted]],
                z.tolerance(),
            );
        }
    }
}

/// **The kernel that stores too says its form in full**: with two key heads a pool in the other
/// order has the same types, and through a window it loses the first rows of a prompt that is
/// longer than the window. So one that names another order, window or scale for just these arrays,
/// or none, is refused by name, and so is a step of more rows than the window.
#[test]
fn a_kernel_that_stores_through_a_window_names_its_form() {
    let z = heads(Element::Bf16, 4, 2);
    let ty = |element, shape: &[u64]| Type {
        element,
        shape: shape.to_vec(),
    };
    let rows = ROWS as u64;
    let stores = |constants: &[(&str, u64, u64)]| {
        let (row, new) = (
            ty(Element::Bf16, &[rows, 4, 6]),
            ty(Element::Bf16, &[rows, 2, 6]),
        );
        let pool = ty(Element::U16, &[10, 4, 2, 2, 6]);
        let ints = |shape: &[u64]| ty(Element::I32, shape);
        let tables = [ints(&[6, 3]), ints(&[6]), ints(&[7])];
        let given = [row.clone(), new.clone(), new, pool.clone()];
        let named = constants.iter().map(|(n, a, b)| (n.to_string(), *a, *b));
        PinnedCall {
            role: CallRole::AttendPaged,
            generation: Generation::V6e,
            name: "attend_paged".into(),
            constants: named.collect(),
            ..kernel([&given[..], &tables].concat(), vec![row, pool])
        }
    };
    let form = |window| {
        [
            ("score_scale_squared", 1, DIVISOR),
            ("window", window, 1),
            ("keys_before_values", 1, 1),
        ]
    };
    let of = |window: u64, call: PinnedCall| {
        let calls = PinnedCalls::of(Generation::V6e, vec![call]);
        let m = module(&both(z), true, |b| {
            let words = words(z, window, DIVISOR);
            let of = (rows, OVER.pool);
            let call = storing_call(b, &words, of, [6, 3], &calls)?.expect("a kernel");
            let new = [NEW.1, NEW.2, NEW.0];
            let (out, pool) = attend_and_keep(b, call, &words, Val(1), new, OVER)?;
            Ok(vec![pool, out])
        });
        m.map(|m| (m.calls.len(), String::from_utf8(m.text()).expect("a text")))
            .map_err(|why| format!("{why:?}"))
    };
    for window in [0, rows, 100] {
        let (calls, text) = of(window, stores(&form(window))).expect("its own form");
        assert_eq!((calls, text.contains("stablehlo.scatter")), (1, false));
    }
    let [scale, window, order] = form(100);
    for named in [
        // Upstream's order, which has nothing to name, or says so.
        vec![scale, window],
        vec![scale, window, ("keys_before_values", 0, 1)],
        // Another window, none, and another scale.
        vec![scale, ("window", 99, 1), order],
        vec![scale, order],
        vec![("score_scale_squared", 1, 6), window, order],
    ] {
        let why = of(100, stores(&named)).expect_err("a refusal");
        let other = "but in another order of keys and values, or with another window or scale";
        assert!(why.contains(other), "{named:?}: {why}");
    }
    for window in [1, rows - 1] {
        let why = of(window, stores(&form(window))).expect_err("a refusal");
        assert!(
            why.contains("for more rows than its window"),
            "{window}: {why}"
        );
    }
}
