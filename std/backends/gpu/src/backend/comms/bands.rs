//! **Band tables**: which algorithm and protocol a collective library runs a call with, by the
//! call's bytes, as it was measured for a group of so many ranks. A device's reviewed tables stand
//! in `std/devices`, and a vendor's crate opens its library under one of them alone ([`measured`]).
//! What belongs to a table beside its text is the vendor's own type.
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use vstd::string::{is_ascii, is_ascii_spec_bytes};

verus! {

/// **A band table, with what a group needs beside it.** After the group's size, each entry of
/// `bands` is `operation:first byte:last byte:algorithm:protocol`, with bytes as the library counts
/// a call: the larger of its send and receive bytes on one rank.
#[derive(Clone, Copy)]
pub struct BandTable<With> {
    /// The table's text, as the tuner plug-in reads it.
    pub bands: &'static str,
    /// What the vendor's library runs under with it: the plug-in that reads it, or the channels
    /// that it was measured with.
    pub with: With,
}

/// Why no table is taken.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Unmeasured {
    /// None of the reviewed tables has this text.
    NoTable,
    /// The group's size is not among those measured, or the table names another.
    NoTuning,
}

/// The digits of `n`, without a zero in front.
pub closed spec fn decimal(n: nat) -> Seq<char>
    decreases n,
{
    if n < 10 {
        seq![(48 + n) as u8 as char]
    } else {
        decimal(n / 10).push((48 + n % 10) as u8 as char)
    }
}

/// `world=<the number>;`, with which the table of a group of `world` ranks begins.
pub closed spec fn head_of(world: u32) -> Seq<char> {
    seq!['w', 'o', 'r', 'l', 'd', '='] + decimal(world as nat) + seq![';']
}

/// The text `bands` is a table for a group of `world` ranks, by the size that the table itself
/// names. A table is plain ASCII, as the plug-in reads it.
pub closed spec fn names_world(bands: &str, world: u32) -> bool {
    is_ascii(bands) && head_of(world).is_prefix_of(bands@)
}

/// [`decimal`].
fn digits(n: u32) -> (r: Vec<char>)
    ensures
        r@ == decimal(n as nat),
    decreases n,
{
    let mut v = if n < 10 {
        Vec::new()
    } else {
        digits(n / 10)
    };
    v.push((48 + (n % 10) as u8) as char);
    assert(v@ =~= decimal(n as nat));
    v
}

/// Whether `bands` is a table for a group of `world` ranks, by the size that the table itself
/// names.
#[must_use]
pub fn banded(world: u32, bands: &str) -> (r: bool)
    ensures
        r == names_world(bands, world),
{
    if !bands.is_ascii() {
        return false;
    }
    let mut head: Vec<char> = vec!['w', 'o', 'r', 'l', 'd', '='];
    head.append(&mut digits(world));
    head.push(';');
    assert(head@ =~= head_of(world));
    let text = bands.as_bytes();
    proof {
        is_ascii_spec_bytes(bands);
    }
    if text.len() < head.len() {
        return false;
    }
    let mut i: usize = 0;
    while i < head.len()
        invariant
            i <= head@.len() <= text@.len(),
            is_ascii(bands),
            head@ == head_of(world),
            text@ =~= Seq::new(bands@.len(), |k: int| bands@[k] as u8),
            forall|j: int| 0 <= j < i ==> head@[j] == bands@[j],
        decreases head@.len() - i,
    {
        assert(text@[i as int] as char == bands@[i as int]);
        if text[i] as char != head[i] {
            return false;
        }
        i += 1;
    }
    assert(head@ =~= bands@.subrange(0, head@.len() as int));
    true
}

/// Whether `n` is one of `all`.
fn among(all: &[u32], n: u32) -> (r: bool)
    ensures
        r == all@.contains(n),
{
    let mut i: usize = 0;
    while i < all.len()
        invariant
            i <= all@.len(),
            forall|j: int| 0 <= j < i ==> all@[j] != n,
        decreases all@.len() - i,
    {
        if all[i] == n {
            return true;
        }
        i += 1;
    }
    false
}

/// **The table of `reviewed` whose text is `bands`**, for a group of `world` ranks: the first one
/// with that text, where the size was measured (it is among `tuned`) and the table names it.
///
/// # Errors
/// A text that none of them has, and a size that is not among `tuned` or that the table does not
/// name.
pub fn measured<With: Copy>(
    world: u32,
    tuned: &[u32],
    reviewed: &[BandTable<With>],
    bands: &str,
) -> (r: Result<BandTable<With>, Unmeasured>)
    ensures
        r matches Ok(t) ==> {
            &&& exists|i: int|
                0 <= i < reviewed@.len() && #[trigger] reviewed@[i] == t && forall|j: int|
                    0 <= j < i ==> (#[trigger] reviewed@[j]).bands@ != bands@
            &&& t.bands@ == bands@ && tuned@.contains(world) && names_world(bands, world)
        },
        r == Err::<BandTable<With>, _>(Unmeasured::NoTable) <==> forall|i: int|
            0 <= i < reviewed@.len() ==> (#[trigger] reviewed@[i]).bands@ != bands@,
        r == Err::<BandTable<With>, _>(Unmeasured::NoTuning) ==> !(tuned@.contains(world)
            && names_world(bands, world)),
{
    let mut i: usize = 0;
    while i < reviewed.len()
        invariant
            i <= reviewed@.len(),
            forall|j: int| 0 <= j < i ==> (#[trigger] reviewed@[j]).bands@ != bands@,
        decreases reviewed@.len() - i,
    {
        let table = reviewed[i];
        if *table.bands == *bands {
            assert(reviewed@[i as int] == table);
            if among(tuned, world) && banded(world, bands) {
                return Ok(table);
            }
            return Err(Unmeasured::NoTuning);
        }
        i += 1;
    }
    Err(Unmeasured::NoTable)
}

} // verus!
#[cfg(test)]
mod tests {
    use super::{banded, digits, measured, BandTable, Unmeasured};

    const TWO: &str = "world=2;ar:0:max:ring:simple";
    const FOUR: &str = "world=4;ar:0:max:ring:simple";
    const REVIEWED: [BandTable<u32>; 3] = [
        BandTable {
            bands: TWO,
            with: 7,
        },
        BandTable {
            bands: FOUR,
            with: 9,
        },
        BandTable {
            bands: FOUR,
            with: 11,
        },
    ];

    #[test]
    fn a_group_takes_the_reviewed_table_of_its_size_and_no_other() {
        let asked = |world, tuned: &[u32], bands| {
            measured(world, tuned, &REVIEWED, bands).map(|t| (t.bands, t.with))
        };
        assert_eq!(asked(2, &[2, 4], TWO), Ok((TWO, 7)));
        assert_eq!(
            asked(4, &[2, 4], FOUR),
            Ok((FOUR, 9)),
            "the first of the text"
        );
        // The table of another size, a size that was not measured, and a text with one letter more.
        assert_eq!(asked(4, &[2, 4], TWO), Err(Unmeasured::NoTuning));
        assert_eq!(asked(4, &[2], FOUR), Err(Unmeasured::NoTuning));
        let more = format!("{TWO} ");
        assert_eq!(asked(2, &[2, 4], &more), Err(Unmeasured::NoTable));
        assert_eq!(asked(2, &[2, 4], ""), Err(Unmeasured::NoTable));
    }

    /// The size is the whole number of the text, as Rust writes it: 2 is not the start of 24, nor
    /// is it 02.
    #[test]
    fn a_table_names_one_size() {
        for world in [0, 1, 2, 9, 10, 24, 100, 4_294_967_295] {
            assert_eq!(digits(world), world.to_string().chars().collect::<Vec<_>>());
            assert!(
                banded(world, &format!("world={world};ar"))
                    && banded(world, &format!("world={world};"))
            );
            for other in [
                "world={}",
                "world=0{};",
                "world={}0;",
                "World={};",
                "world= {};",
                " world={};",
                "{};",
                "",
            ] {
                assert!(
                    !banded(world, &other.replace("{}", &world.to_string())),
                    "{other}, {world}"
                );
            }
        }
        assert!(!banded(2, "world=2;ar:0:max:ring:\u{e9}"), "no plain text");
        assert!(!banded(2, "world=24;ar:0:max:ring:simple") && !banded(24, "world=2;4"));
    }
}
