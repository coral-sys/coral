//! **Whoever gets a request slot next gets the units he is wanted on** ([`next_units`]), whatever
//! store of states the request slots lie in. `heads.rs` asks it of the open session,
//! `tests/engine_units.rs` of the engine's own list of units, without a session.
//!
//! The free units lie on a stack, so one deep in it is nobody's in any step. Here as many as a
//! record takes get a request slot and run a step each, and the step's own tables say which unit
//! each has; the state of each stays then, so that he gets another one. **While a request slot is
//! empty the store keeps its last free unit for whoever gets that request slot**, so no state that
//! stays reaches it: at the end one more gets a request slot and has it.

type R<T> = Result<T, String>;

/// The request slots of a store of states.
pub trait UnitsByRequestSlot {
    /// One who has a request slot.
    type One;
    /// Number `n` gets a request slot.
    ///
    /// # Errors
    /// The store's: no unit is free, say.
    fn admit(&mut self, n: usize) -> R<Self::One>;
    /// They run one step each, those before them have request slots still. By each the unit that
    /// has his state now.
    ///
    /// # Errors
    /// The session's.
    fn step(&mut self, all: &mut [Self::One]) -> R<Vec<u64>>;
    /// His state stays, and his next step writes another unit. `false`: no unit is free for that.
    fn stays(&mut self, one: &Self::One) -> bool;
    /// He leaves, and gives back the units of his states, his last one after the others.
    ///
    /// # Errors
    /// The session's.
    fn leaves(&mut self, one: Self::One) -> R<()>;
}

/// **The first `want.len()` who get a request slot behind this get the units `want`, in their
/// order**: `most` at once and one more hand the units round, for at most `turns` steps each.
/// `false`: they did not come, and all have left.
///
/// # Errors
/// Those of [`UnitsByRequestSlot`].
pub fn next_units(
    s: &mut impl UnitsByRequestSlot,
    (most, turns): (usize, usize),
    want: &[u64],
) -> R<bool> {
    // After states that stayed the wanted ones lie near the top, and not yet side by side: the
    // second time they come without one that stays.
    match round(s, (most, turns), want)? {
        Some(0) => Ok(true),
        Some(_) => Ok(round(s, (most, turns), want)? == Some(0)),
        None => Ok(false),
    }
}

/// Once round: how many steps had one before them. `None`: a wanted unit did not come.
fn round<S: UnitsByRequestSlot>(
    s: &mut S,
    (most, turns): (usize, usize),
    want: &[u64],
) -> R<Option<usize>> {
    let mut open = (0..most).map(|n| s.admit(n)).collect::<R<Vec<S::One>>>()?;
    // Who has a wanted one leaves last, and who can go on to no other unit sits still until then.
    let (mut have, mut still, mut last) = (vec![], vec![], false);
    let mut turn = 0;
    while !open.is_empty() && turn < turns {
        let units = s.step(&mut open)?;
        for (r, unit) in units.iter().enumerate().rev() {
            if let Some(k) = want.iter().position(|u| u == unit) {
                have.push((k, open.remove(r)));
            }
        }
        if have.len() == want.len() || last {
            break;
        }
        // As long as there is a unit for one more. Those without one write over their own.
        if open
            .iter()
            .map(|one| s.stays(one))
            .take_while(|yes| *yes)
            .count()
            == 0
        {
            last = true;
            still.append(&mut open);
            open.push(s.admit(most)?);
        }
        turn += 1;
    }
    still.append(&mut open);
    still.into_iter().rev().try_for_each(|one| s.leaves(one))?;
    let all = have.len() == want.len();
    have.sort_by_key(|x| std::cmp::Reverse(x.0));
    have.into_iter().try_for_each(|(_, one)| s.leaves(one))?;
    Ok(all.then_some(turn))
}
