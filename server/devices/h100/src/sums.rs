//! **Whether four H100s have room for the plans' sums.** On four cards a sum runs by our own
//! kernels, which are part of NCCL's tuner plug-in
//! (`std/kernels/h100/kernels/nccl/tuner/sum_four/sum_four.c`). That file has a fixed number of
//! places for captured sums of up to 32 rows. When they are used up it hands the next sum to NCCL,
//! which may add the four parts in another order, and no plan would notice. A larger sum takes no
//! place, but a group may make only a fixed number of them, and one more ends with an error. So a
//! start counts the sums of all its plans before it opens a card, and refuses too many of either
//! kind.
//!
//! The count holds only if each plan is captured, so that it takes its places once and not in every
//! step. The session checks that when it captures (`PlansNotCaptured::LooseCollective`). This is
//! plain Rust, tested and not proved; the trust assumption `std/drivers/cuda` (premise
//! h100-sums-of-four) names it.
use coral_kernel_h100::launch_digests::LAUNCH_DIGESTS;
use coral_plan_schema::data::{ArgWire, ContractWire, DeploymentWire, LaunchWire};

/// The kernels' entry in the table of launches.
const SUM: &str = "nccl_all_reduce_sum_w4_h4096_bf16";
/// The numbers in a row.
const ROW: i64 = 4_096;
/// Each size of a small sum: the most rows, and the number of places (`SIZE` in the C file).
const SMALL: [(i64, usize); 3] = [(1, 192), (8, 192), (32, 96)];
/// Large sums, from 33 rows on: the most rows, and how many a group may make (`LARGE_ROWS`,
/// `LARGE_CALLS`).
const LARGE: (i64, usize) = (4_096, 16_384);
/// The large sums that a new group makes before those of a plan: the first call that NCCL needs for
/// the line of the band table that begins at 128 rows.
const FIRST: usize = 1;
/// The bytes of all workspaces together on each card (`BYTES`). The C file refuses to open a group
/// if its own total differs.
pub(crate) const BYTES: u64 = 385_875_968;

/// The launches of a sum over four cards in the units with these contracts, one for each rank.
///
/// # Errors
/// The card's table of launches has no such sum.
fn sums_of_four<'a>(
    units: impl Iterator<Item = &'a ContractWire>,
) -> Result<Vec<&'a LaunchWire>, String> {
    let ours = LAUNCH_DIGESTS
        .iter()
        .find(|(entry, _)| *entry == SUM)
        .map(|(_, digest)| *digest);
    let ours = ours.ok_or("the table of launches has no sum of four")?;
    let hex = |digest: &[u8]| {
        digest
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect::<String>()
    };
    let launches = units.flat_map(|c| &c.events).flat_map(|e| &e.launches);
    Ok(launches
        .filter(|l| l.comm.is_some() && hex(&l.digest) == ours)
        .collect())
}

/// The number of rows of the sum `launch`. Its count is its last argument, which must be the same
/// for all steps of the plan. `None`: it is not a sum of whole rows, or has more than the C file
/// takes.
fn rows(launch: &LaunchWire) -> Option<i64> {
    let Some(ArgWire::Scalar { value, .. }) = launch.args.last() else {
        return None;
    };
    let (n, fixed) = (
        value.linear.constant,
        value.words.is_empty() && value.linear.terms.is_empty(),
    );
    let whole = fixed && value.linear.stride_terms.is_empty() && n > 0 && n % ROW == 0;
    (whole && n / ROW <= LARGE.0).then_some(n / ROW)
}

/// How many sums of each size the units with these contracts make on a card: first the sizes of
/// [`SMALL`], then the large ones.
///
/// # Errors
/// A sum of any other size.
fn asked<'a>(
    units: impl Iterator<Item = &'a ContractWire>,
) -> Result<[usize; SMALL.len() + 1], String> {
    let mut all = [0; SMALL.len() + 1];
    // Each rank of the group has a launch of its own.
    for launch in sums_of_four(units)?.into_iter().filter(|l| l.rank == 0) {
        let n = rows(launch)
            .ok_or("a plan has a sum of four cards that is not of 1 to 4,096 whole rows")?;
        all[SMALL
            .iter()
            .position(|(most, _)| n <= *most)
            .unwrap_or(SMALL.len())] += 1;
    }
    Ok(all)
}

/// Says how many of the places these sums take.
///
/// # Errors
/// More sums of a size than there are places.
fn taken(all: [usize; SMALL.len() + 1]) -> Result<String, String> {
    let sizes = SMALL.into_iter().chain([LARGE]);
    let of: Vec<_> = all
        .into_iter()
        .zip(sizes)
        .map(|(n, (rows, places))| (n, rows, places))
        .collect();
    let [_, _, _, (large, ..)] = of[..] else {
        return Err("not one number a size".into());
    };
    for &(n, rows, places) in &of {
        let first = if rows == LARGE.0 && large > 0 {
            FIRST
        } else {
            0
        };
        if n + first > places {
            return Err(format!(
                "the plans make {n} sums of up to {rows} rows over four cards, and our own kernels have places for {}: {}",
                places - first,
                if rows == LARGE.0 { "one more ends with an error" } else { "NCCL would make the others, and may add the four parts in another order" }
            ));
        }
    }
    let line =
        |(n, rows, places): &(usize, i64, usize)| format!("{n} of {places} of up to {rows} rows");
    Ok(format!(
        "sums over four cards by our own kernels, of so many places: {}",
        of.iter().map(line).collect::<Vec<_>>().join(", ")
    ))
}

/// Checks that there is a place for each sum of the plans of `d`, and returns the
/// line that a start prints about it. A captured plan takes one place for each of its sums; that it
/// really was captured, the session checks.
///
/// # Errors
/// What [`taken`] and [`asked`] refuse, and a plan with such a sum that is not to be captured,
/// since each of its steps would take a place.
pub(crate) fn room(d: &DeploymentWire) -> Result<Option<String>, String> {
    let of = |u: &coral_plan_schema::data::UnitWire| d.contracts.get(u.contract.0 as usize);
    for (q, p) in d
        .plans
        .iter()
        .enumerate()
        .filter(|(_, p)| p.captured.is_none())
    {
        if asked(p.units.iter().filter_map(of))? != [0; SMALL.len() + 1] {
            return Err(format!(
                "plan {q} has a sum over four cards and is not captured, so each of its steps would take a place"
            ));
        }
    }
    taken(asked(d.plans.iter().flat_map(|p| &p.units).filter_map(of))?).map(Some)
}

/// Checks that no plan of `d` has a sum over four cards, for an application that counts none.
///
/// # Errors
/// A plan has one. Without a count the kernels could run out of places, and NCCL would then add the
/// four parts in another order, which no plan would notice.
pub(crate) fn none_of_four(d: &DeploymentWire) -> Result<Option<String>, String> {
    let units = d
        .plans
        .iter()
        .flat_map(|p| &p.units)
        .filter_map(|u| d.contracts.get(u.contract.0 as usize));
    match sums_of_four(units)?.len() {
        0 => Ok(None),
        n => Err(format!(
            "the plans have {n} launches of `{SUM}`, and `NCCL` counts neither places nor memory for them: an \
             application on four cards takes `NCCL_OF_FOUR`"
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use coral_kernel_h100::declared::declared;

    /// The size of the group that uses these sums (`W` in the C file).
    const CARDS: usize = 4;
    /// The C file with the sums, as it is compiled.
    const FILE: &str =
        include_str!("../../../../std/kernels/h100/kernels/nccl/tuner/sum_four/sum_four.c");

    /// The unit that sums a step of `rows` rows over four cards, as the card's kernels declare it.
    fn sum(rows: i64) -> ContractWire {
        let of = (0..8)
            .filter_map(|row| declared("sum_join", row, &[rows]))
            .map(|d| d.contract);
        let mut of = of.filter(|c| c.events.iter().flat_map(|e| &e.launches).count() == CARDS);
        of.next().expect("the sum of four")
    }

    /// What a start says, or refuses, for plans with these sums, each entry as (rows, number of
    /// sums).
    fn of(rows: &[(i64, usize)]) -> Result<String, String> {
        let units: Vec<_> = rows.iter().map(|(r, n)| (sum(*r), *n)).collect();
        taken(asked(
            units.iter().flat_map(|(c, n)| std::iter::repeat_n(c, *n)),
        )?)
    }

    /// **This file and the C file have the same numbers.**
    #[test]
    fn the_places_are_those_of_the_file() {
        let sizes = SMALL
            .map(|(rows, places)| format!("{{{rows}, {places}}}"))
            .join(", ");
        for line in [
            format!("SIZE[{}] = {{{sizes}}};", SMALL.len()),
            format!("#define LARGE_ROWS {}\n", LARGE.0),
            format!("#define LARGE_CALLS {}\n", LARGE.1),
            format!("#define ROW {ROW}\n"),
            format!("#define W {CARDS}\n"),
            format!("#define BYTES {BYTES}\n"),
        ] {
            assert_eq!(FILE.matches(&line).count(), 1, "{line}");
        }
    }

    /// **For each size, a start passes when the last place is taken and is refused, by that size,
    /// with one sum more.** Sums of different row counts share the places of a size.
    #[test]
    fn one_sum_more_than_places_is_refused() {
        let more = |rows: &[(i64, usize)], size: i64| {
            let why = of(rows).expect_err("a sum without a place");
            assert!(why.contains(&format!("sums of up to {size} rows")), "{why}");
        };
        assert!(of(&[(1, 192), (8, 192), (32, 96), (2_048, 16_383)]).is_ok());
        more(&[(1, 193)], 1);
        more(&[(8, 193)], 8);
        more(&[(32, 97)], 32);
        more(&[(33, 16_384)], 4_096);
        // Sums of 5, 6 and 8 rows take the same places.
        assert!(of(&[(5, 100), (6, 92)]).is_ok());
        more(&[(5, 100), (6, 92), (8, 1)], 8);
        assert!(of(&[(1, 2), (33, 1)])
            .expect("room")
            .contains("2 of 192 of up to 1 rows, 0 of 192"));
    }

    /// A sum of more rows than the C file takes is refused, not left to NCCL.
    #[test]
    fn a_sum_that_the_file_does_not_make_is_refused() {
        assert!(of(&[(2_048, 1)]).is_ok());
        assert!(of(&[(4_097, 1)])
            .expect_err("too many rows")
            .contains("1 to 4,096 whole rows"));
    }
}
