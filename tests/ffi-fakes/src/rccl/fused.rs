//! **FlashInfer's all-reduce with its norm, as far as a hang goes.** It is a kernel, not a
//! library's call: each rank's kernel spins until every peer's words are in its workspace. There is
//! no abort. What was measured on H100s (0.7.3): zeros copied from the host over the whole of the
//! rank's own workspace end it, after a while, and its events say success over wrong words; zeros
//! set by the GPU itself need not. The workspace is spoilt by them, so whatever ran since is void
//! until it is set up again ([`set_up_again`]).
//!
//! A call is counted as any collective is, so [`super::hang::hang_next`] stops one too, and one
//! stream can carry both kinds.
use super::{issuer, made, Coll, Comm, Op, MADE, NEXT_ID};
use std::collections::BTreeMap;
use std::ffi::c_int;
use std::sync::atomic::Ordering;
use std::sync::Mutex;
use std::time::{Duration, Instant};

/// How long after the zeros a call that hangs ends.
pub const ENDS_AFTER: Duration = Duration::from_millis(30);

/// One rank's GPU, and its workspace: the first byte and the length.
type Place = (c_int, (u64, u64));

/// The ranks of a group, and whether zeros went over a workspace of it since it was set up.
struct Group {
    ranks: Vec<Place>,
    void: bool,
}

static GROUPS: Mutex<BTreeMap<u64, Group>> = Mutex::new(BTreeMap::new());

/// **Sets up a workspace on each rank's GPU.** Gives the group's number.
pub fn set_up(ranks: &[Place]) -> u64 {
    let group = NEXT_ID.fetch_add(1, Ordering::Relaxed);
    if let Ok(mut g) = GROUPS.lock() {
        g.insert(
            group,
            Group {
                ranks: ranks.to_vec(),
                void: false,
            },
        );
    }
    group
}

/// **Fills the workspaces of `group` again**, once nothing of it runs any more: calls made from now
/// on are right.
pub fn set_up_again(group: u64) {
    if let Ok(mut m) = MADE.lock() {
        m.colls.retain(|of, _| of.0 != group);
        m.stands.retain(|of, _| of.0 != group);
        m.aborted.retain(|of, _| of.0 != group);
        m.on_stream
            .values_mut()
            .for_each(|on| on.retain(|_, x| issuer(x).0 != group));
        m.at_event
            .values_mut()
            .for_each(|on| on.retain(|x| issuer(x).0 != group));
    }
    if let Some(g) = GROUPS.lock().ok().as_mut().and_then(|g| g.get_mut(&group)) {
        g.void = false;
    }
}

/// Whether what `group` gives is worth nothing.
pub fn void(group: u64) -> bool {
    GROUPS
        .lock()
        .is_ok_and(|g| g.get(&group).is_none_or(|g| g.void))
}

/// **Rank `rank`'s call on `stream`.** `false`: there is no such rank.
pub fn call(group: u64, rank: u32, stream: u64) -> bool {
    let at = GROUPS.lock().ok().and_then(|g| {
        let ranks = &g.get(&group)?.ranks;
        let (device, workspace) = *ranks.get(usize::try_from(rank).ok()?)?;
        Some((
            Comm {
                group,
                rank,
                nranks: u32::try_from(ranks.len()).ok()?,
                device,
            },
            workspace.0,
        ))
    });
    let Some((comm, at)) = at else { return false };
    made(&Coll {
        comm,
        op: Op::AllReduce,
        count: 0,
        dtype: 0,
        redop: 0,
        root: -1,
        send: at,
        recv: at,
        stream,
    });
    true
}

/// The host copied `bytes` to `dst` on a GPU.
pub(crate) fn on_copy(dst: u64, bytes: &[u8]) {
    let Ok(mut groups) = GROUPS.lock() else {
        return;
    };
    let end = dst + bytes.len() as u64;
    let covered = |p: &Place| dst <= p.1 .0 && p.1 .0 + p.1 .1 <= end;
    for (group, g) in groups.iter_mut() {
        for (rank, _) in (0..).zip(&g.ranks).filter(|x| covered(x.1)) {
            if bytes.iter().any(|b| *b != 0) {
                continue;
            }
            g.void = true;
            if let Ok(mut m) = MADE.lock() {
                m.aborted
                    .entry((*group, rank))
                    .or_insert(Instant::now() + ENDS_AFTER);
            }
        }
    }
}

/// The ranks whose workspace is on GPU `device`, as (group, rank).
pub(super) fn on_gpu(device: c_int) -> Vec<(u64, u32)> {
    let Ok(groups) = GROUPS.lock() else {
        return vec![];
    };
    let here = |(group, g): (&u64, &Group)| {
        let mine = (0..).zip(&g.ranks).filter(|(_, p)| p.0 == device);
        mine.map(|(rank, _)| (*group, rank)).collect::<Vec<_>>()
    };
    groups.iter().flat_map(here).collect()
}
