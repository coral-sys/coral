//! The list of served kernels: each text is the one that its hash pins, and each kernel is found by
//! what it is.
use super::believed::grouped::{group_sight, GROUP, GROUPED_READINGS, RUNS_MORE};
use super::believed::sighted::{sight, Sighted, WINDOWED_READINGS, WINDOWED_STORINGS};
use super::believed::{
    listed, listed_attention, signed, BELIEVED, BELIEVED_EPSILON, READINGS, STORINGS,
};
use super::served::SERVED;
use super::*;
use crate::builder::kernels::names_apart;
use coral_tcb::digest::sha256;

mod believed_counts;

/// The kernels whose text is another than their hash says.
fn with_another_text<'a>(list: &[Served], text: impl Fn(&Served) -> &'a [u8]) -> Vec<&'static str> {
    let changed = list.iter().filter(|s| sha256(text(s)) != s.sha256);
    changed.map(|s| s.name).collect()
}

#[test]
fn each_served_text_is_the_one_that_its_hash_pins() {
    assert_eq!(
        with_another_text(SERVED, |s| s.text.as_bytes()),
        Vec::<&str>::new()
    );
    // One wrong byte, the last, in each of them and in one whose hash is that of the standard's own
    // example.
    let example = Served {
        role: CallRole::RecurrentStep,
        generation: Generation::V5e,
        name: "example",
        sha256: [
            0xba, 0x78, 0x16, 0xbf, 0x8f, 0x01, 0xcf, 0xea, 0x41, 0x41, 0x40, 0xde, 0x5d, 0xae,
            0x22, 0x23, 0xb0, 0x03, 0x61, 0xa3, 0x96, 0x17, 0x7a, 0x9c, 0xb4, 0x10, 0xff, 0x61,
            0xf2, 0x00, 0x15, 0xad,
        ],
        inputs: &[],
        outputs: &[],
        constants: &[],
        text: "abc",
    };
    let all = [&[example], SERVED].concat();
    assert_eq!(
        with_another_text(&all, |s| s.text.as_bytes()),
        Vec::<&str>::new()
    );
    let wrong = |s: &Served| -> &[u8] {
        let mut bytes = s.text.as_bytes().to_vec();
        *bytes.last_mut().expect("a text") ^= 1;
        bytes.leak()
    };
    let names: Vec<&str> = all.iter().map(|s| s.name).collect();
    assert_eq!(with_another_text(&all, wrong), names);
}

/// **No recurrent kernel is believed**, since none is listed: of the role, types and constant of
/// such a call nothing follows, whatever its digest is.
#[test]
fn no_recurrent_kernel_is_believed() {
    let served = SERVED.iter().filter(|s| s.role == CallRole::RecurrentStep);
    assert_eq!((served.count(), BELIEVED.len()), (0, 0));
    let (over, under) = BELIEVED_EPSILON;
    for sha256 in [[0; 32], SERVED[0].sha256, READINGS[0].sha256] {
        let call = PinnedCall {
            role: CallRole::RecurrentStep,
            sha256,
            constants: vec![("epsilon".to_owned(), over, under)],
            ..SERVED[0].call()
        };
        assert!(!listed(&call) && !signed(&call), "{sha256:?}");
    }
}

/// **An attention is believed by its role and by the digest of its text, and of no other.** Those
/// that are listed are the ones that Llama's texts call, each with the digest that its text has; a
/// kernel for sizes that no served step has is pinned and not listed. No digest is listed twice, so
/// none stands under two roles.
#[test]
fn the_listed_attentions_are_the_ones_that_llama_calls() {
    let called = [
        "attend_paged_read_h4g1d128_c256r32q32m512p6400_bf16_v6e",
        "attend_paged_read_h4g1d128_c256r64q64m512p6400_bf16_v6e",
        "attend_paged_read_h4g1d128_c256r128q128m512p6400_bf16_v6e",
        "attend_paged_read_h4g1d128_c256r256q256m512p6400_bf16_v6e",
        "attend_paged_read_h4g1d128_c256r512q256m512p6400_bf16_v6e",
        "attend_paged_read_h4g1d128_c256r1024q256m512p6400_bf16_v6e",
        "attend_paged_read_h4g1d128_c256r2048q256m512p6400_bf16_v6e",
        "attend_paged_read_h4g1d128_c128r32q32m64p2048_bf16_v5e",
        "attend_paged_read_h4g1d128_c128r512q32m64p2048_bf16_v5e",
        "attend_paged_h4g1d128_c256r512q32m512p6400_bf16_v6e",
        "attend_paged_h4g1d128_c256r1024q32m512p6400_bf16_v6e",
        "attend_paged_h4g1d128_c256r2048q32m512p6400_bf16_v6e",
    ];
    let own = |s: &&Served| listed(&s.call());
    let own: Vec<&Served> = SERVED.iter().filter(own).collect();
    let head = |s: &Served| s.inputs[0].1[2];
    let of = |d: u64| -> std::collections::BTreeSet<&str> {
        let own = own.iter().filter(|s| head(s) == d);
        own.map(|s| s.name).collect()
    };
    assert_eq!(of(128), called.into_iter().collect());
    assert_eq!(called.len(), own.len());
    // Each sees all of a request, takes heads of the listed length, and scales by one over it.
    let all = || READINGS.iter().chain(&STORINGS);
    assert!(all().all(|s| (s.window, s.divisor) == (0, 128)));
    assert_eq!(all().count(), 12);
    for s in &own {
        let call = s.call();
        assert!(listed_attention(&call), "{}", s.name);
        let scale = &call.constants[..];
        assert!(
            matches!(scale, [(name, 1, d)] if name == "score_scale_squared" && *d == head(s)),
            "{}: {scale:?}",
            s.name
        );
    }
    for s in &own {
        assert_eq!(sha256(s.text.as_bytes()), s.sha256, "{}", s.name);
    }
    // The digest under another role, or one bit further.
    for s in own {
        let mut other = s.call();
        for role in [
            CallRole::AttendPaged,
            CallRole::AttendPagedRead,
            CallRole::RecurrentStep,
            CallRole::AttendRunsRead,
            CallRole::ExpertsTiled,
        ] {
            other.role = role;
            assert_eq!(listed(&other), role == s.role, "{} as {role:?}", s.name);
        }
        let mut other = s.call();
        other.sha256[31] ^= 1;
        assert!(!listed(&other), "{}", s.name);
    }
    let one_head = READINGS.iter().chain(&STORINGS);
    let own: Vec<_> = one_head.map(|s| s.sha256).collect();
    let all = [&BELIEVED[..], &own[..]].concat();
    let apart: std::collections::BTreeSet<_> = all.iter().collect();
    assert_eq!(apart.len(), all.len(), "a digest is listed twice");
}

/// **Each listed attention is believed for heads of its own length alone**: Llama's for 128
/// numbers, whatever scale the call says. One of twice the length is refused of each, and so is one
/// number more or less.
#[test]
fn a_listed_attention_is_believed_for_heads_of_its_own_length_alone() {
    let ty = |shape: [u64; 3]| Type {
        element: Element::Bf16,
        shape: shape.to_vec(),
    };
    for (role, list) in [
        (CallRole::AttendPagedRead, &READINGS[..]),
        (CallRole::AttendPaged, &STORINGS[..]),
    ] {
        for s in list {
            for head in [128, 256, s.divisor - 1, s.divisor + 1] {
                let call = PinnedCall {
                    role,
                    sha256: s.sha256,
                    inputs: vec![ty([32, 2, head])],
                    constants: vec![("score_scale_squared".to_owned(), 1, head)],
                    ..SERVED[0].call()
                };
                assert!(listed(&call));
                assert_eq!(listed_attention(&call), head == s.divisor, "{head}: {s:?}");
            }
        }
    }
}

/// **A windowed attention is believed by its role and its digest, with the window and the scale
/// that the list has for it.** What the call says of them is not read. A module may call each
/// of them; none passes for an attention that sees all of a request, and none is on two
/// lists. That each digest is that of its text is asked where the texts are served.
#[test]
fn a_windowed_attention_has_the_window_of_its_text() {
    let of = |role, sha256| PinnedCall {
        role,
        sha256,
        constants: vec![("window".to_owned(), 7, 1)],
        ..SERVED[0].call()
    };
    let told = |c: &PinnedCall| sight(c).map(|s| (s.window, s.divisor));
    let both = [
        (
            CallRole::AttendPagedRead,
            CallRole::AttendPaged,
            &WINDOWED_READINGS[..],
            (2, 2),
        ),
        (
            CallRole::AttendPaged,
            CallRole::AttendPagedRead,
            &WINDOWED_STORINGS[..],
            (4, 4),
        ),
    ];
    for (role, other, list, of_each) in both {
        for s in list {
            let call = of(role, s.sha256);
            assert_eq!(told(&call), Some((s.window, s.divisor)));
            assert!(!listed(&call));
            assert!(signed(&call));
            assert!(!signed(&of(other, s.sha256)));
            assert_eq!(told(&of(other, s.sha256)), None);
            assert_eq!(told(&of(CallRole::RecurrentStep, s.sha256)), None);
            let mut changed = s.sha256;
            changed[31] ^= 1;
            assert_eq!(told(&of(role, changed)), None);
            assert!(!signed(&of(role, changed)));
        }
        let windows = |w: u64| list.iter().filter(|s| s.window == w).count();
        assert_eq!((windows(0), windows(1024)), of_each);
        assert!(list.iter().all(|s| s.divisor == 168));
    }
    let own = |s: &Sighted| s.sha256;
    let lists = [
        &READINGS[..],
        &STORINGS[..],
        &WINDOWED_READINGS[..],
        &WINDOWED_STORINGS[..],
    ];
    let seen: Vec<_> = lists.into_iter().flatten().map(own).collect();
    let all = [&BELIEVED[..], &seen[..]].concat();
    let apart: std::collections::BTreeSet<_> = all.iter().collect();
    assert_eq!(apart.len(), all.len(), "a digest is listed twice");
}

/// The listed attentions over a picture are the served texts of that role, no more and no fewer,
/// each with the window and the divisor that its call names. A step of as many rows as each has
/// holds no more whole pictures than the text has places for. **No check takes such a call yet**:
/// nothing rests on this list.
#[test]
fn the_listed_attentions_over_a_picture_are_the_served_ones() {
    let role = CallRole::AttendRunsRead;
    let calls: Vec<PinnedCall> = SERVED.iter().map(Served::call).collect();
    let own: Vec<_> = calls.iter().filter(|c| c.role == role).collect();
    assert_eq!(own.len(), GROUPED_READINGS.len());
    for call in own {
        let said = |name: &str| {
            let of = call.constants.iter().find(|c| c.0 == name);
            of.map(|c| (c.1, c.2))
        };
        let s = group_sight(call).expect("a listed text");
        assert_eq!(said("window"), Some((s.window, 1)), "{}", call.name);
        assert_eq!(said("score_scale_squared"), Some((1, s.divisor)));
        assert_eq!(said("keys_before_values"), Some((1, 1)));
        assert_eq!(call.inputs[5].shape, [call.inputs[0].shape[0]]);
        assert!(call.inputs[0].shape[0] / GROUP * 2 <= RUNS_MORE);
        // By its role and its digest alone; and no other list has it.
        for other in [CallRole::AttendPagedRead, CallRole::AttendPaged] {
            let taken = PinnedCall {
                role: other,
                ..call.clone()
            };
            assert!(group_sight(&taken).is_none() && !signed(&taken));
        }
        let mut changed = call.clone();
        changed.sha256[31] ^= 1;
        assert!(group_sight(&changed).is_none() && !signed(call));
    }
}

/// **The windowed attentions that are listed are the twelve that Gemma's texts call**, by their
/// names: two a step size, one with a window of 1,024 positions and one without. Each has the
/// digest of its text, and the window and the scale that stand in the list are those of the text's
/// own constants. Those that only read for a step of 128 rows or more are pinned and not listed.
#[test]
fn the_windowed_attentions_that_are_listed_are_gemmas() {
    let steps = [
        (32, 32),
        (64, 64),
        (128, 64),
        (256, 64),
        (512, 64),
        (1024, 64),
    ];
    let pools = ["m1024p11264s168", "m32p1408w1024s168"];
    let names = steps.iter().flat_map(|(r, q)| {
        let role = if *r < 128 {
            "attend_paged_read"
        } else {
            "attend_paged"
        };
        pools.map(|pool| format!("{role}_h4g2d128_c128r{r}q{q}{pool}_bf16_v6e"))
    });
    let own: Vec<(&Served, Sighted)> = SERVED
        .iter()
        .filter_map(|s| sight(&s.call()).map(|seen| (s, seen)))
        .collect();
    let has: std::collections::BTreeSet<_> = own.iter().map(|(s, _)| s.name.to_owned()).collect();
    assert_eq!(has, names.collect());
    assert_eq!(WINDOWED_READINGS.len() + WINDOWED_STORINGS.len(), own.len());
    for (s, seen) in own {
        assert_eq!(sha256(s.text.as_bytes()), s.sha256, "{}", s.name);
        let said = [
            ("keys_before_values", 1, 1),
            ("score_scale_squared", 1, seen.divisor),
            ("window", seen.window, 1),
        ];
        assert_eq!(s.constants, said, "{}", s.name);
    }
}

/// A text calls a kernel by its name alone, so two texts under one name are refused. Of the served
/// kernels no two have one name.
#[test]
fn two_texts_under_one_name_are_refused() {
    let own = SERVED[0].call();
    let mut other = own.clone();
    other.text.push('\n');
    assert!(names_apart(&[own.clone(), own.clone()]));
    assert!(!names_apart(&[own, other]));
    let all: Vec<PinnedCall> = SERVED.iter().map(Served::call).collect();
    assert!(names_apart(&all));
    let names: std::collections::BTreeSet<_> = SERVED.iter().map(|s| s.name).collect();
    assert_eq!(names.len(), SERVED.len());
}

/// **No two served kernels fit one call**: each is asked for by what it is and given, where a
/// second one for the same chips would be an error.
#[test]
fn each_served_kernel_is_the_one_that_is_found_by_what_it_is() {
    let mut found_alone = 0;
    for served in SERVED {
        let list = pinned(served.generation);
        assert_eq!(list.calls.len(), SERVED.len());
        let call = served.call();
        let found = list.fitting(served.role, served.constants, &call.inputs, &call.outputs);
        let found = found.expect("one for its own chips");
        assert_eq!(found.map(|c| &c.name), Some(&call.name));
        found_alone += 1;
        // The name ends with the chips that it is for.
        let ends = match served.generation {
            Generation::V5e => "_v5e",
            Generation::V6e => "_v6e",
        };
        assert!(call.name.ends_with(ends), "{}: not {ends}", call.name);
        let head = format!("func.func private @{}(", call.name);
        assert!(
            call.text.starts_with(&head),
            "{}: its text is another function",
            call.name
        );
    }
    println!(
        "{found_alone} of {} kernels are found, each alone",
        SERVED.len()
    );
    assert!(found_alone > 0);
}

/// Every kernel for TPU v5e, a line each: its name, the digest of its text, its role, what it
/// takes, what it gives, its constants. The programs of v5e that a server runs are files with
/// digests, and nobody builds them anew, so no kernel for v5e may change, and none may come or go.
/// The tool that writes the list of kernels compares it with the texts that it makes, and says
/// nothing when both move together.
const FROZEN: &str = include_str!("frozen_v5e.txt");

/// A kernel as a line of [`FROZEN`].
fn line(s: &Served) -> String {
    let digest: String = s.sha256.iter().map(|b| format!("{b:02x}")).collect();
    let types = |all: &[ServedType]| -> Vec<String> {
        all.iter()
            .map(|(of, dims)| format!("{of:?}{dims:?}"))
            .collect()
    };
    let (takes, gives) = (types(s.inputs).join(" "), types(s.outputs).join(" "));
    let (name, role, constants) = (s.name, s.role, s.constants);
    format!("{name} {digest} {role:?} | {takes} | {gives} | {constants:?}")
}

/// The lines that only one of the two has: the kernels of `list` for v5e, and `frozen`.
fn apart(list: &[Served], frozen: &str) -> Vec<String> {
    let of_v5e = list.iter().filter(|s| s.generation == Generation::V5e);
    let own: Vec<String> = of_v5e.map(line).collect();
    let frozen: Vec<&str> = frozen.lines().collect();
    let new = own.iter().filter(|l| !frozen.contains(&l.as_str()));
    let gone = frozen.iter().filter(|l| !own.iter().any(|o| o == *l));
    let new = new.map(|l| format!("not frozen: {l}"));
    new.chain(gone.map(|l| format!("not listed: {l}")))
        .collect()
}

#[test]
fn no_kernel_for_v5e_is_another_than_the_frozen_one() {
    assert_eq!(apart(SERVED, FROZEN), Vec::<String>::new());
    let own: Vec<usize> = (0..SERVED.len())
        .filter(|k| SERVED[*k].generation == Generation::V5e)
        .collect();
    assert_eq!((own.len(), FROZEN.lines().count()), (8, 8));

    // Each of them with another digest, type or constant, or for other chips; then one that is left
    // out, and one more.
    let changes: [fn(&mut Served); 5] = [
        |s| s.sha256[31] ^= 1,
        |s| s.inputs = &s.inputs[1..],
        |s| s.outputs = &s.outputs[1..],
        |s| s.constants = &[("epsilon", 1, 2)],
        |s| s.generation = Generation::V6e,
    ];
    for k in own {
        let name = SERVED[k].name;
        for (at, change) in changes.iter().enumerate() {
            let mut list = SERVED.to_vec();
            change(&mut list[k]);
            let said = apart(&list, FROZEN);
            assert_eq!(said.len(), if at == 4 { 1 } else { 2 }, "{name}: {at}");
            assert!(said.iter().all(|l| l.contains(name)), "{said:?}");
        }
        let mut list = SERVED.to_vec();
        list.remove(k);
        assert_eq!(apart(&list, FROZEN).len(), 1, "{name}");
        list.push(SERVED[k]);
        assert_eq!(apart(&list, FROZEN).len(), 0, "{name}: in another order");
    }
    let one_fewer: Vec<&str> = FROZEN.lines().skip(1).collect();
    assert_eq!(apart(SERVED, &one_fewer.join("\n")).len(), 1);
}

/// Two kernels that differ in nothing that an operator says, one for each generation. A program
/// gets its own whichever comes first, and none where the list has only the other: neither that
/// one nor plain operations in its place.
#[test]
fn a_kernel_for_other_chips_is_not_taken() {
    use Generation::{V5e, V6e};
    let of = |generation: Generation, name: &str| PinnedCall {
        generation,
        name: name.into(),
        ..SERVED[0].call()
    };
    let (old, new) = (of(V5e, "for_v5e"), of(V6e, "for_v6e"));
    let found = |program: Generation, calls: &[&PinnedCall]| {
        let calls = calls.iter().map(|c| (*c).clone()).collect();
        let list = PinnedCalls::of(program, calls);
        let found = list.fitting(old.role, SERVED[0].constants, &old.inputs, &old.outputs);
        found.map(|c| c.map(|c| c.name.clone()))
    };
    for list in [[&old, &new], [&new, &old]] {
        assert_eq!(found(V5e, &list), Ok(Some("for_v5e".into())));
        assert_eq!(found(V6e, &list), Ok(Some("for_v6e".into())));
    }
    for (program, alone) in [(V6e, &old), (V5e, &new)] {
        let refused = EmitError::OtherChips {
            kernel: alone.name.clone(),
            of: alone.generation,
            wanted: Some(program),
        };
        assert_eq!(found(program, &[alone]), Err(refused));
        let missing = EmitError::NoKernel {
            role: old.role,
            inputs: old.inputs.clone(),
        };
        assert_eq!(found(program, &[]), Err(missing));
    }
}

/// **A served kernel that is missing is told**, by what it computes and its sizes: each is taken
/// out of the list in turn, and asked for. With no list at all it is not wanted.
#[test]
fn a_kernel_that_is_missing_in_the_list_is_told() {
    let mut told = 0;
    for (at, served) in SERVED.iter().enumerate() {
        let call = served.call();
        let find = |list: &PinnedCalls| {
            let found = list.fitting(served.role, served.constants, &call.inputs, &call.outputs);
            found.map(|c| c.map(|c| c.name.clone()))
        };
        let mut list = pinned(served.generation);
        assert_eq!(find(&list), Ok(Some(call.name.clone())));
        list.calls.remove(at);
        let why = find(&list).expect_err("a refusal");
        let missing = EmitError::NoKernel {
            role: served.role,
            inputs: call.inputs.clone(),
        };
        // The other generation may have one of these very types: then that one is named.
        let of_other = matches!(why, EmitError::OtherChips { .. });
        assert!(why == missing || of_other, "{}: {why:?}", call.name);
        told += 1;
        assert_eq!(find(&plain()), Ok(None));
        let by_name = plain_on(served.generation);
        assert_eq!(find(&by_name), Ok(None));
        let empty = PinnedCalls::of(served.generation, vec![]);
        assert_eq!(find(&empty), Err(missing), "an empty list is no plain form");
    }
    assert_eq!(told, SERVED.len());
    assert!(told > 0);
}

/// Two kernels for the same chips that fit one call are told by both names, whichever stands first.
/// Planted for each served kernel: its copy under another name, with another text, before it and
/// behind it.
#[test]
fn two_kernels_that_fit_one_call_are_refused() {
    let mut told = 0;
    for (at, served) in SERVED.iter().enumerate() {
        let call = served.call();
        let second = PinnedCall {
            name: format!("second_{}", call.name),
            text: String::new(),
            sha256: [0; 32],
            ..call.clone()
        };
        for (place, one, other) in [(at, &second, &call), (at + 1, &call, &second)] {
            let mut list = pinned(served.generation);
            list.calls.insert(place, second.clone());
            let found = list.fitting(served.role, served.constants, &call.inputs, &call.outputs);
            let both = EmitError::TwoKernels {
                one: one.name.clone(),
                other: other.name.clone(),
            };
            assert_eq!(found, Err(both));
            told += 1;
        }
    }
    assert_eq!(told, 2 * SERVED.len());
    assert!(told > 0);
}
