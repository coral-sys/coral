//! **What programs need on a chip beside the arrays of the plans**: their code, and the values that
//! a program has inside itself while it runs. The plans name neither. A target keeps a fixed part
//! of each chip free for them ([`TargetConstants::max_plan_device_bytes`]); here they are added up
//! from what the compiler said of each program, which its manifest has as `code_bytes` and
//! `temporary_bytes`.
//!
//! **How a chip holds the inner values of programs that are under way at one time, and what the
//! driver library takes for itself, is the kind of chip's to say** ([`BesideArrays`]), from what
//! runners read of it. Where nobody has read it, the inner values count once for each batch in
//! flight, which is the most that they can be.
//!
//! Nothing rests on this check: without it a chip that is full ends the server by the driver's
//! error at some launch.
use crate::chips::BesideArrays;
use coral_plan_schema::open::{NamedFile, TargetConstants};

/// The programs whose inner values are counted: a step with a prompt is a program and its head.
/// With more launches, one runs behind the other all the same.
const LAUNCHES: usize = 2;

/// What the programs of a start need on each chip, in bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Inside {
    /// The programs that were counted.
    programs: usize,
    /// The code of all of them: each is loaded once and stays.
    code: u64,
    /// The largest inner values, of [`LAUNCHES`] programs.
    inner: u64,
    /// How often they are there at one time.
    times: u32,
    /// What the driver library is taken to need.
    library: u64,
}

/// The number that the manifest `text` gives as `name`. `None`: it has none of that name, more
/// than one, or no number there.
fn number(text: &str, name: &str) -> Option<u64> {
    let key = format!("\"{name}\": ");
    let mut behind = text.split(key.as_str()).skip(1);
    let (Some(rest), None) = (behind.next(), behind.next()) else {
        return None;
    };
    let end = rest.find(|c: char| !c.is_ascii_digit())?;
    rest[..end].parse().ok()
}

impl Inside {
    /// Adds up what `manifests` say, with `batches` in flight, on chips that hold it as `on` says.
    /// Refused: a manifest that does not say it, by its name.
    pub(crate) fn of(
        manifests: &[NamedFile],
        batches: u32,
        on: &BesideArrays,
    ) -> Result<Inside, String> {
        let (mut code, mut inner) = (0_u64, vec![]);
        for file in manifests {
            let text = String::from_utf8_lossy(&file.bytes);
            let said = |name: &str| {
                number(&text, name).ok_or_else(|| {
                    format!(
                        "{}: the manifest gives no one number as {name}, so nobody knows what the program needs on a chip",
                        file.name
                    )
                })
            };
            code = code.saturating_add(said("code_bytes")?);
            inner.push(said("temporary_bytes")?);
        }
        inner.sort_unstable_by(|a, b| b.cmp(a));
        let largest = inner.iter().take(LAUNCHES);
        Ok(Inside {
            programs: inner.len(),
            code,
            inner: largest.fold(0, |sum: u64, n| sum.saturating_add(*n)),
            times: if on.inner_shared { 1 } else { batches },
            library: on.library,
        })
    }

    /// What a chip has to have for them and for the library, beside the plans.
    fn needs(&self) -> u64 {
        let inner = self.inner.saturating_mul(u64::from(self.times));
        self.code.saturating_add(inner).saturating_add(self.library)
    }

    /// The line for the server to print.
    pub(crate) fn line(&self) -> String {
        format!(
            "beside the plans a chip needs {} bytes: {} for the code of {} programs, {} for the values inside {LAUNCHES} of them, which are there {} at one time, {} for the driver library",
            self.needs(),
            self.code,
            self.programs,
            self.inner,
            if self.times == 1 {
                "once".to_string()
            } else {
                format!("{} times", self.times)
            },
            self.library
        )
    }

    /// The constants `fixed` with less room for the plans, for a device of `chips` chips. `None`:
    /// what the target keeps free is enough.
    pub(crate) fn less_room(
        &self,
        fixed: TargetConstants,
        chips: usize,
    ) -> Option<TargetConstants> {
        let all = self.needs().saturating_mul(chips as u64);
        let left = fixed.device_memory_bytes.saturating_sub(all);
        (left < fixed.max_plan_device_bytes).then_some(TargetConstants {
            max_plan_device_bytes: left,
            ..fixed
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn manifest(name: &str, more: &str) -> NamedFile {
        NamedFile {
            name: format!("{name}.manifest"),
            bytes: format!("a b\n{{\n \"mesh\": \"v6e-8\",\n{more}}}\n").into_bytes(),
        }
    }

    fn says(inner: u64, code: u64) -> String {
        format!(" \"temporary_bytes\": {inner},\n \"code_bytes\": {code},\n")
    }

    const MB: u64 = 1_000_000;

    /// A target on `chips` chips of `bytes` each, of which it keeps 1 GiB of each free.
    fn constants(chips: u64, bytes: u64) -> TargetConstants {
        TargetConstants {
            device_kind: "chip:8".to_string(),
            backend: "chip".to_string(),
            first_gpu: 1,
            max_requests: 32,
            device_memory_bytes: chips * bytes,
            max_plan_device_bytes: chips * (bytes - (1 << 30)),
            copy_digest: vec![0; 32],
            host_copy_digest: [0; 32],
            host_slice_digest: [0; 32],
            host_read_digest: [0; 32],
        }
    }

    /// Chips on which batches under way share their inner values, or do not.
    fn on(inner_shared: bool) -> BesideArrays {
        BesideArrays {
            inner_shared,
            library: 1_000,
        }
    }

    /// All code counts once, and the inner values of the two largest once, or once for each batch
    /// where the chips do not share them.
    #[test]
    fn inner_values_count_for_each_batch_unless_the_chips_share_them() {
        let files = [(5, 100), (70, 20), (30, 3)];
        let files = files.map(|(inner, code)| manifest("m", &says(inner, code)));
        for (batches, shared, inner, times) in [
            (1, false, 100, "once"),
            (2, false, 200, "2 times"),
            (1, true, 100, "once"),
            (2, true, 100, "once"),
        ] {
            let of = Inside::of(&files, batches, &on(shared)).expect("each says both");
            assert_eq!((of.code, of.inner), (123, 100));
            assert_eq!(of.needs(), 123 + inner + 1_000);
            let line = of.line();
            assert!(line.contains("the code of 3 programs"), "{line}");
            assert!(line.contains(&format!("there {times} at")), "{line}");
        }
    }

    /// **DeepSeek-V4-Flash with two steps under way**, by its reckoned numbers: programs with 370
    /// MB of code, 631 and 220 MB inside the largest two, and arrays of 31.17 GB a chip. Eight v6e
    /// chips, which share the inner values, have room for these and not for 1.2 GB more; where each
    /// step had its own there would be none for these either.
    #[test]
    fn two_steps_of_a_large_model_fit_where_they_share_their_inner_values() {
        const CHIP: u64 = 33_546_039_296;
        const ARRAYS: u64 = 31_170_000_000;
        let files = [(631, 280), (220, 80), (0, 10)];
        let files = files.map(|(inner, code)| manifest("m", &says(inner * MB, code * MB)));
        let room = |inner_shared, library| {
            let on = BesideArrays {
                inner_shared,
                library,
            };
            let of = Inside::of(&files, 2, &on).expect("each says both");
            let less = of.less_room(constants(8, CHIP), 8).expect("less room");
            less.max_plan_device_bytes / 8
        };
        let shared = room(true, 128 << 20);
        assert!((ARRAYS..ARRAYS + 1_200 * MB).contains(&shared), "{shared}");
        let own = room(false, 420 << 20);
        assert!(own < ARRAYS, "{own}");
    }

    /// The plans get less room only when what the target keeps free is not enough, on every chip.
    #[test]
    fn the_plans_get_less_room_when_the_part_kept_free_is_too_small() {
        const CHIPS: u64 = 8;
        let of = |code| {
            let file = manifest("m", &says(0, code));
            Inside::of(&[file], 1, &on(true)).expect("it says both")
        };
        let fixed = constants(CHIPS, 1 << 34);
        let enough = (1 << 30) - 1_000;
        assert_eq!(of(enough).less_room(fixed.clone(), 8), None);
        let less = of(enough + 1).less_room(fixed.clone(), 8).expect("less");
        assert_eq!(
            less.max_plan_device_bytes,
            fixed.max_plan_device_bytes - CHIPS
        );
        let none = of(u64::MAX).less_room(fixed, 8).expect("nothing is left");
        assert_eq!(none.max_plan_device_bytes, 0);
    }

    /// A manifest without one of the two numbers, with one of them twice, or with a word in its
    /// place is refused by its name.
    #[test]
    fn a_manifest_that_does_not_say_it_is_refused_by_name() {
        let twice = says(1, 2) + &says(1, 2);
        for (more, name) in [
            ("", "code_bytes"),
            (" \"code_bytes\": 2,\n", "temporary_bytes"),
            (" \"temporary_bytes\": 1,\n", "code_bytes"),
            (
                " \"temporary_bytes\": 1,\n \"code_bytes\": null,\n",
                "code_bytes",
            ),
            (twice.as_str(), "code_bytes"),
        ] {
            let files = [manifest("one", &says(1, 1)), manifest("two", more)];
            let why = Inside::of(&files, 1, &on(true));
            let why = why.expect_err(more);
            assert!(
                why.starts_with("two.manifest: ") && why.contains(name),
                "{why}"
            );
        }
    }
}
