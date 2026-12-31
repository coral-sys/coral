//! **Does a result hang on where the unit's buffers lie?** ([`elsewhere`]). The plan gives a unit
//! one address for each buffer, and a server's memory begins elsewhere at each start. So the unit
//! runs once more with each buffer that it has in the step's storage [`STEP`] bytes on, and has to
//! give the same bits there. Its old places hold other bytes then: a launch that goes by an address
//! rounded down reads them, and one that writes anywhere but where the moved buffers let it is
//! told. The pool, the tables that the step uploads and the weights stay where they are.
use super::memory::{Held, Unit, FILLS, R};
use super::pointers::STEP;
use super::ranges::{both, bytes, joined, without, Span};
use std::collections::BTreeSet;

/// **A unit that can run on moved buffers.**
pub trait Elsewhere: Unit {
    /// The buffers in the step's storage that its launches are given, whole.
    ///
    /// # Errors
    /// What the engine gives.
    fn buffers(&self) -> R<Vec<Span>>;
    /// Those of its bytes there that it reads as index words: junk in them could send a launch out
    /// of its memory.
    fn index(&self) -> Vec<Span>;
    /// Bytes that the server holds and the unit neither reads nor writes, such as pages of the pool
    /// that no request of the step has: room for its buffers where the storage has none. Each lies
    /// in one allocation.
    ///
    /// # Errors
    /// What the engine gives.
    fn spare(&self) -> R<Vec<Span>>;
    /// Runs it with each pointer into one of the ranges `to` of the storage moved by that range's
    /// bytes, and waits for it.
    ///
    /// # Errors
    /// What the engine gives.
    fn run_moved(&mut self, to: &[(Span, i64)]) -> R<()>;
}

/// What the unit did there.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum There {
    /// The same bits, so many bytes of them, with the buffers moved by these distances.
    Same { bytes: u64, by: Vec<i64> },
    /// The first byte of a result that is another one, by its place in the plan.
    Other(Span),
    /// It wrote where no launch may with the buffers moved.
    Wrote(Span),
    /// Neither the storage nor what is spare has room for them.
    NoRoom,
}

fn shifted(x: &Span, by: i64) -> Option<Span> {
    Some(Span {
        at: x.at.checked_add_signed(by)?,
        ..*x
    })
}

/// The bytes of `x` that lie in a range of `to`, cut by the ranges and in their order: where they
/// were, and where they go.
fn moved(x: &[Span], to: &[(Span, i64)]) -> Option<Vec<(Span, Span)>> {
    let of = |(at, by): &(Span, i64)| {
        both(x, &[*at])
            .into_iter()
            .map(|x| Some((x, shifted(&x, *by)?)))
            .collect::<Vec<_>>()
    };
    to.iter().flat_map(of).collect()
}

/// Whether `x` lies whole in one of `rooms`. Two of them may lie side by side, and no launch takes
/// a buffer over the border of two allocations.
fn lies(x: &Span, rooms: &[Span]) -> bool {
    rooms
        .iter()
        .any(|r| r.gpu == x.gpu && r.at <= x.at && x.end() <= r.end())
}

/// How far `x` has to go to lie at the beginning of `room`: a page of 4,096 bytes and [`STEP`]
/// beside its own place in one, so that a launch which goes by an address rounded down is told
/// there too.
fn far(x: &Span, room: &Span) -> Option<i64> {
    let off = i64::try_from(room.at)
        .ok()?
        .checked_sub(i64::try_from(x.at).ok()?)?;
    off.checked_add((STEP - off).rem_euclid(4096))
}

/// **Where the `buffers` go**, each whole in one of `rooms`: all of them by one distance where that
/// can be, of each GPU by itself; else each by its own, the largest first, and none over another.
/// `None` where one has no room.
pub fn places(buffers: &[Span], rooms: &[Span], spare: &[Span]) -> Option<Vec<(Span, i64)>> {
    let gpus: BTreeSet<usize> = buffers.iter().map(|x| x.gpu).collect();
    let fits = |x: &Span, by: i64| shifted(x, by).filter(|x| lies(x, rooms));
    let all = |of: &[Span], by: i64| of.iter().all(|x| fits(x, by).is_some());
    if let Some(by) = [STEP, -STEP].into_iter().find(|by| all(buffers, *by)) {
        return Some(buffers.iter().map(|x| (*x, by)).collect());
    }
    let one = |gpu: &usize| {
        let own: Vec<Span> = buffers.iter().filter(|x| x.gpu == *gpu).copied().collect();
        let ways = spare
            .iter()
            .filter(|r| r.gpu == *gpu)
            .filter_map(|r| far(own.first()?, r));
        let by = ways.into_iter().find(|by| {
            own.iter()
                .all(|x| shifted(x, *by).is_some_and(|x| lies(&x, spare)))
        })?;
        Some(own.into_iter().map(|x| (x, by)).collect::<Vec<_>>())
    };
    if let Some(of) = gpus.iter().map(one).collect::<Option<Vec<_>>>() {
        return Some(of.concat());
    }
    let mut largest = buffers.to_vec();
    largest.sort_by_key(|x| std::cmp::Reverse(x.bytes));
    let (mut taken, mut out): (Vec<Span>, Vec<(Span, i64)>) = (vec![], vec![]);
    for x in largest {
        let ways = rooms
            .iter()
            .filter(|r| r.gpu == x.gpu)
            .filter_map(|r| far(&x, r));
        let free = |by: &i64| {
            fits(&x, *by)
                .filter(|x| both(&[*x], &joined(taken.clone())).is_empty())
                .map(|x| (*by, x))
        };
        let (by, there) = [STEP, -STEP]
            .into_iter()
            .chain(ways)
            .find_map(|by| free(&by))?;
        taken.push(there);
        out.push((x, by));
    }
    out.sort_unstable();
    Some(out)
}

/// The bytes of each of `x`.
fn get(u: &mut impl Unit, x: &[Span]) -> R<Vec<(Span, Vec<u8>)>> {
    let one = |s: &Span| {
        let mut all = vec![];
        u.get_each(&[*s], &mut |_, b| {
            all.extend_from_slice(b);
            Ok(())
        })?;
        Ok((*s, all))
    };
    x.iter().map(one).collect()
}

/// The first byte that `now` has otherwise than `was`, by its place in `was`.
fn first(was: &[(Span, Vec<u8>)], now: &[(Span, Vec<u8>)]) -> Option<Span> {
    was.iter().zip(now).find_map(|((at, a), (_, b))| {
        let i = a.iter().zip(b).position(|(x, y)| x != y)?;
        Some(Span {
            at: at.at + i as u64,
            bytes: 1,
            ..*at
        })
    })
}

/// **The unit where it lies, and once more with its buffers in other places** ([`places`]). Its
/// memory is put back.
///
/// # Errors
/// What the engine gives.
pub fn elsewhere<U: Elsewhere>(u: &mut U) -> R<There> {
    let buffers = joined(u.buffers()?);
    let storage: Vec<Span> = u
        .held()
        .into_iter()
        .filter(|h| h.0 == Held::Storage)
        .map(|h| h.2)
        .collect();
    let all = joined(storage.clone());
    let spare: Vec<Span> = u
        .spare()?
        .into_iter()
        .flat_map(|x| without(&[x], &all))
        .collect();
    let mut own: Vec<Span> = storage.iter().flat_map(|x| both(&buffers, &[*x])).collect();
    own.sort_unstable();
    let Some(to) = places(&own, &[storage, spare.clone()].concat(), &spare) else {
        return Ok(There::NoRoom);
    };
    let there = joined(
        moved(&buffers, &to)
            .ok_or("no such address")?
            .into_iter()
            .map(|x| x.1)
            .collect(),
    );
    let kept = get(
        u,
        &joined([buffers.clone(), there.clone(), u.may_write()].concat()),
    )?;
    let said = both_places(u, &buffers, there, &kept, &to);
    // Whatever broke off: what stands here now is the next unit's, or nobody's.
    let back = u.put_all(&kept);
    said.and_then(|x| back.map(|()| x))
}

/// The unit run in both places, `there` being where its `buffers` go by `to`. What it changes
/// stays, `kept` is as it was before.
fn both_places<U: Elsewhere>(
    u: &mut U,
    buffers: &[Span],
    there: Vec<Span>,
    kept: &[(Span, Vec<u8>)],
    to: &[(Span, i64)],
) -> R<There> {
    let results = joined(u.outputs());
    let (mine, new): (Vec<Span>, Vec<Span>) = moved(&results, to)
        .ok_or("no such address")?
        .into_iter()
        .unzip();
    let rest = without(&results, buffers);
    let (from, into): (Vec<Span>, Vec<Span>) = moved(buffers, to)
        .ok_or("no such address")?
        .into_iter()
        .unzip();
    let inputs = get(u, &from)?;
    u.run(None)?.whole()?;
    let (right, beside) = (get(u, &mine)?, get(u, &rest)?);
    u.put_all(kept)?;
    let (junk, none) = (FILLS[FILLS.len() - 1], FILLS[1]);
    let index = both(&joined(u.index()), buffers);
    u.fill(buffers, junk)?;
    u.fill(&index, none)?;
    // Old places and new ones lie over each other: a write at an old one mostly lands in another
    // buffer.
    let may = moved(&joined(u.may_write()), to)
        .ok_or("no such address")?
        .into_iter()
        .map(|x| x.1)
        .collect();
    let still = without(&joined([buffers.to_vec(), there].concat()), &joined(may));
    u.put_all(
        &into
            .into_iter()
            .zip(inputs)
            .map(|(at, x)| (at, x.1))
            .collect::<Vec<_>>(),
    )?;
    let old = get(u, &still)?;
    u.run_moved(to)?;
    let now = get(u, &new)?;
    let now: Vec<_> = mine.into_iter().zip(now).map(|(at, x)| (at, x.1)).collect();
    let (now, beside_now, old_now) = (first(&right, &now), get(u, &rest)?, get(u, &still)?);
    let other = now
        .or_else(|| first(&beside, &beside_now))
        .map(There::Other);
    let by: BTreeSet<i64> = to.iter().map(|x| x.1).collect();
    let same = There::Same {
        bytes: bytes(&results),
        by: by.into_iter().collect(),
    };
    Ok(other
        .or_else(|| first(&old, &old_now).map(There::Wrote))
        .unwrap_or(same))
}
