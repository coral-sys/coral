// Upstream: https://github.com/openxla/xla @ 7569bb963f908ae63e616c4f6b3ff959b4b8190f
// xla/pjrt/proto/compile_options.proto (Apache-2.0)
//
// Changes: The numbers of the fields that this file writes; the writer is Coral's.
//! XLA's compile options, written by hand as the bytes of their protocol buffer
//! (`xla/pjrt/proto/compile_options.proto`).

fn number(out: &mut Vec<u8>, mut value: u64) {
    while value >= 0x80 {
        out.push(value.to_le_bytes()[0] | 0x80);
        value >>= 7;
    }
    out.push(value.to_le_bytes()[0]);
}

fn number_field(out: &mut Vec<u8>, field: u64, value: u64) {
    number(out, field << 3);
    number(out, value);
}

fn bytes_field(out: &mut Vec<u8>, field: u64, value: &[u8]) {
    number(out, field << 3 | 2);
    number(out, value.len() as u64);
    out.extend_from_slice(value);
}

/// **The options of a program that runs as one replica on each of `devices`**, which are ids of the
/// plugin, in the replicas' order. There is one partition, so XLA divides nothing: each chip runs
/// the text itself, on arguments of its own.
///
/// They are the bytes that jaxlib 0.12.2 makes for the same, without its debug options: so the
/// plugin takes its own defaults for those.
pub fn replicas_on(devices: &[i32]) -> Vec<u8> {
    let count = devices.len() as u64;

    let mut ids = Vec::new();
    for id in devices {
        number(&mut ids, i64::from(*id).cast_unsigned());
    }
    // The devices of the one partition: replica_device_ids.
    let mut computation = Vec::new();
    bytes_field(&mut computation, 1, &ids);

    // The assignment: replica_count, computation_count, computation_devices.
    let mut assignment = Vec::new();
    number_field(&mut assignment, 1, count);
    number_field(&mut assignment, 2, 1);
    bytes_field(&mut assignment, 3, &computation);

    // The build's options: device_ordinal (-1: not set; 0 would name a device), num_replicas,
    // num_partitions, device_assignment; then, as jaxlib writes them, no freedom to divide the
    // outputs and the inputs (12, 18), and one process (23).
    let mut build = Vec::new();
    number_field(&mut build, 1, u64::MAX);
    number_field(&mut build, 4, count);
    number_field(&mut build, 5, 1);
    bytes_field(&mut build, 9, &assignment);
    bytes_field(&mut build, 12, &[0]);
    bytes_field(&mut build, 18, &[0]);
    number_field(&mut build, 23, 1);

    // The whole: executable_build_options.
    let mut options = Vec::new();
    bytes_field(&mut options, 3, &build);
    options
}

/// The value of an option that is laid over the library's own default.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Override {
    /// Yes or no.
    Yes(bool),
    /// Text.
    Text(String),
}

/// **The overrides that the trust page describes, and no other**: each by its name and with the
/// kind of value that the page speaks of. Another one could change what a program computes, and no
/// premise covers that.
pub fn is_described(name: &str, value: &Override) -> bool {
    matches!(
        (name, value),
        ("xla_allow_excess_precision", Override::Yes(false))
            | (
                "xla_tpu_msa_tensor_overrides" | "xla_dump_to",
                Override::Text(_)
            )
            | ("xla_dump_hlo_as_text", Override::Yes(true))
    )
}

/// `options` with each of `over` laid over the library's own default of that name, in this order
/// (`env_option_overrides`). **All other options keep their defaults.** Debug options of our own
/// would not do that: the library takes them in the place of all its defaults, so every option that
/// they leave out falls to zero. A name that the library does not know is an error of the compile.
pub fn with_overrides(mut options: Vec<u8>, over: &[(&str, Override)]) -> Vec<u8> {
    for (name, value) in over {
        let mut told = Vec::new();
        match value {
            Override::Text(text) => bytes_field(&mut told, 1, text.as_bytes()),
            Override::Yes(yes) => number_field(&mut told, 2, u64::from(*yes)),
        }
        let mut entry = Vec::new();
        bytes_field(&mut entry, 1, name.as_bytes());
        bytes_field(&mut entry, 2, &told);
        bytes_field(&mut options, 7, &entry);
    }
    options
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Each line: the devices, and the bytes of jaxlib 0.12.2's own compile options, serialized,
    /// with that many replicas, one partition and those devices assigned.
    const JAXLIB: &str = include_str!("options-jaxlib-0.12.2.txt");

    fn take_number(from: &mut &[u8]) -> u64 {
        let mut value = 0;
        for shift in (0..64).step_by(7) {
            let (first, rest) = from.split_first().expect("a byte");
            *from = rest;
            value |= u64::from(first & 0x7f) << shift;
            if first & 0x80 == 0 {
                return value;
            }
        }
        panic!("a number of more than 64 bits");
    }

    /// `message` without its fields of number `field`, each of which holds bytes.
    fn without(mut message: &[u8], field: u64) -> Vec<u8> {
        let mut kept = Vec::new();
        while !message.is_empty() {
            let before = message;
            let key = take_number(&mut message);
            let value = take_number(&mut message);
            if key & 7 == 2 {
                message = &message[usize::try_from(value).unwrap()..];
            } else {
                assert_eq!(key & 7, 0, "a number or bytes");
            }
            if key >> 3 != field {
                kept.extend_from_slice(&before[..before.len() - message.len()]);
            }
        }
        kept
    }

    #[test]
    fn the_bytes_are_jaxlibs_without_its_debug_options() {
        let mut seen = 0;
        for line in JAXLIB.lines() {
            let (devices, hex) = line.split_once(' ').unwrap();
            let devices: Vec<i32> = devices.split(',').map(|d| d.parse().unwrap()).collect();
            let theirs: Vec<u8> = (0..hex.len())
                .step_by(2)
                .map(|at| u8::from_str_radix(&hex[at..at + 2], 16).unwrap())
                .collect();
            // The one field of the whole is the build's options: open it, cut field 3, close it.
            let mut inside = theirs.as_slice();
            assert_eq!(take_number(&mut inside), 3 << 3 | 2);
            assert_eq!(take_number(&mut inside), inside.len() as u64);
            let mut expected = Vec::new();
            bytes_field(&mut expected, 3, &without(inside, 3));
            assert!(
                expected.len() + 600 < theirs.len(),
                "the debug options were there"
            );
            assert_eq!(replicas_on(&devices), expected, "{devices:?}");
            // One device more is told apart.
            let more: Vec<i32> = devices.iter().copied().chain([9]).collect();
            assert_ne!(replicas_on(&more), expected);
            seen += 1;
        }
        assert_eq!(seen, 3);
        assert_ne!(replicas_on(&[0, 1]), replicas_on(&[1, 0]));
    }

    #[test]
    fn an_option_that_the_page_does_not_describe_is_refused() {
        use crate::library::{compile_options, Laid};
        let text = || Override::Text("a".into());
        let described = [
            ("xla_allow_excess_precision", Override::Yes(false)),
            ("xla_tpu_msa_tensor_overrides", text()),
            ("xla_dump_to", text()),
            ("xla_dump_hlo_as_text", Override::Yes(true)),
        ];
        let laid = |over: &[(&'static str, Override)]| -> Vec<Laid> {
            let one = |(name, value): &(&'static str, Override)| Laid {
                name,
                value: value.clone(),
            };
            over.iter().map(one).collect()
        };
        assert_eq!(
            compile_options(&[0, 1], &laid(&described)),
            Ok(with_overrides(replicas_on(&[0, 1]), &described))
        );
        for (name, value) in [
            ("xla_cpu_enable_fast_math", Override::Yes(true)),
            ("xla_allow_excess_precision", Override::Yes(true)),
            ("xla_allow_excess_precision", text()),
            ("xla_dump_hlo_as_text", Override::Yes(false)),
            ("xla_dump_to ", text()),
        ] {
            // The one that is not described stands behind four that are.
            let all = [&described[..], &[(name, value)]].concat();
            let why = compile_options(&[0, 1], &laid(&all)).expect_err(name);
            assert_eq!(why.code, 0);
            assert!(why.message.contains(name), "{}", why.message);
        }
    }

    #[test]
    fn an_override_stands_behind_the_options_in_the_order_given() {
        let over = [
            ("a", Override::Yes(false)),
            ("bc", Override::Text("de".into())),
            ("f", Override::Yes(true)),
        ];
        let expected = [
            &[9, 9][..],
            // field 7: { 1: "a", 2: { 2: false } }, the no written out
            &[0x3a, 7, 0x0a, 1, b'a', 0x12, 2, 0x10, 0],
            &[0x3a, 10, 0x0a, 2, b'b', b'c', 0x12, 4, 0x0a, 2, b'd', b'e'],
            &[0x3a, 7, 0x0a, 1, b'f', 0x12, 2, 0x10, 1],
        ]
        .concat();
        assert_eq!(with_overrides(vec![9, 9], &over), expected);
        assert_eq!(with_overrides(vec![9], &[]), [9]);
    }
}
