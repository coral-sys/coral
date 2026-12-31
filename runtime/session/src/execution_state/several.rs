//! **What a session on more than one GPU may do** (`as_allowed`): how many records may be in flight
//! at once, and whether a step may take a token on the GPU. The checked root says both
//! ([`MultiGpuLimits`]). Verified startup refuses by name what goes beyond it, before it asks a
//! device for memory, and closes the devices (`check_several`).
//!
//! GPUs that work together wait for each other in collectives. One that hangs is aborted, and on
//! some GPUs a record that was queued after it then runs over tokens that nobody computed, and its
//! event says success. No such token is delivered. The code ensures this, not a proof: once an
//! abort has begun, no wait and no query of the session answers that a record is done (trust
//! assumption `simt-launch`). How the process ends then depends on the GPU and its library, so a
//! root allows more than one record only after a run on its GPU with that many.
//!
//! Only the first GPU samples, and nothing brings its token to the others by an exact copy, so the
//! served roots do not allow a feed on the GPU. One GPU has no collective and all its tokens, so
//! nothing is asked of it.
//!
//! The records that were in flight when a wait failed stay on the path, with their slots and
//! tickets: nothing came back (`path::calls::wait_gives` of `coral-runtime-execution`, the answer
//! `Err`). The path has ended then, and only a close takes it. They go when the close returns,
//! after every GPU has drained, or with every handle given up (`PathParts::close`).
//! `Several::max_in_flight_batches` of a GPU in `coral-server-startup` reads the root's depth, only
//! to refuse early.
use super::calls::SessionRefused;
use coral_plan_ir::data::{DeviceData, DeviceKindData};
use coral_plan_ir::plugin::links::Links;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::links::LinksV;
use vstd::prelude::*;

verus! {

/// Two entries of the device table are GPUs.
#[verifier::opaque]
pub open spec fn several_gpus(ds: Seq<DeviceData>) -> bool {
    exists|i: int, j: int|
        0 <= i < j < ds.len() && !((#[trigger] ds[i]).kind is Host) && !((
        #[trigger] ds[j]).kind is Host)
}

/// What the checked root allows a session on more than one GPU.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MultiGpuLimits {
    /// The most submissions that may be on their way at once.
    pub depth: usize,
    /// Whether a step may take its token on the GPU.
    pub feed: bool,
}

/// **On more than one GPU no more submissions are in flight than `may` says, and the host feeds
/// every step unless `may` says otherwise.** `depth`: how many submissions may be in flight at
/// once; `l`: the rule's links.
#[verifier::opaque]
pub open spec fn as_allowed(
    ds: Seq<DeviceData>,
    depth: nat,
    l: LinksV,
    may: MultiGpuLimits,
) -> bool {
    several_gpus(ds) ==> depth <= may.depth && (l.feed is Some ==> may.feed)
}

/// Whether two entries of the table are GPUs.
fn find_several(ds: &[DeviceData]) -> (b: bool)
    ensures
        b == several_gpus(ds@),
{
    let mut first: Option<usize> = None;
    let mut i: usize = 0;
    proof {
        reveal(several_gpus);
    }
    while i < ds.len()
        invariant
            i <= ds@.len(),
            first matches Some(f) ==> f < i && !(ds@[f as int].kind is Host) && forall|j: int|
                0 <= j < i && j != f ==> (#[trigger] ds@[j]).kind is Host,
            first is None ==> forall|j: int| 0 <= j < i ==> (#[trigger] ds@[j]).kind is Host,
        decreases ds@.len() - i,
    {
        if !matches!(ds[i].kind, DeviceKindData::Host) {
            if let Some(f) = first {
                assert(several_gpus(ds@)) by {
                    reveal(several_gpus);
                    assert(!(ds@[f as int].kind is Host) && !(ds@[i as int].kind is Host));
                }
                return true;
            }
            first = Some(i);
        }
        i += 1;
    }
    false
}

/// **Verified startup's check of a session on more than one GPU**: it refuses a depth above the one
/// that `may` allows, and a rule whose steps may take their token on the GPU if `may` does not
/// allow that, each by its own name. On one GPU it refuses neither.
#[allow(clippy::result_large_err, reason = "a refused open comes once, as the server starts")]
pub(super) fn check_several(
    ds: &[DeviceData],
    depth: usize,
    links: &Links,
    may: MultiGpuLimits,
) -> (r: Result<(), SessionRefused>)
    ensures
        r is Ok <==> as_allowed(ds@, depth as nat, links@, may),
        r matches Err(e) ==> (e is DepthOnSeveral && depth > may.depth) || (e is FeedOnSeveral
            && links@.feed is Some && !may.feed),
{
    proof {
        reveal(as_allowed);
    }
    if !find_several(ds) {
        return Ok(());
    }
    if depth > may.depth {
        return Err(SessionRefused::DepthOnSeveral);
    }
    if links.feed.is_some() && !may.feed {
        return Err(SessionRefused::FeedOnSeveral);
    }
    Ok(())
}

} // verus!
#[cfg(test)]
mod tests {
    use super::*;
    use coral_graph_ir::ids::NodeIx;
    use coral_plan_ir::plugin::links::FeedLink;

    fn host() -> DeviceData {
        DeviceData {
            node: 0,
            kind: DeviceKindData::Host,
            ordinal: 0,
        }
    }

    fn gpu(ordinal: u64) -> DeviceData {
        DeviceData {
            node: 0,
            kind: DeviceKindData::Device {
                backend: "hip:gfx90a".into(),
            },
            ordinal,
        }
    }

    /// The links of a chain of single tokens, whose steps may take their token on the GPU if
    /// `feeds`.
    fn links(feeds: bool) -> Links {
        Links {
            across: 0,
            within: 0,
            kept: vec![],
            input_edge: 0,
            input_node: NodeIx(0),
            input_first: true,
            input_stage: 1,
            first_stage: 1,
            stage: 1,
            fed: true,
            feed: feeds.then_some(FeedLink {
                edge: 2,
                join: NodeIx(6),
                from: NodeIx(5),
            }),
            output: NodeIx(5),
            leaves: vec![],
            load_edge: 1,
            load_stage: 0,
            aux_input_kinds: Vec::new(),
        }
    }

    /// What the served root allows.
    const ONE: MultiGpuLimits = MultiGpuLimits {
        depth: 1,
        feed: false,
    };

    /// The refusal's name, or that there is none.
    fn said(ds: &[DeviceData], depth: usize, feeds: bool, may: MultiGpuLimits) -> &'static str {
        match check_several(ds, depth, &links(feeds), may) {
            Ok(()) => "opens",
            Err(SessionRefused::DepthOnSeveral) => "depth",
            Err(SessionRefused::FeedOnSeveral) => "feed",
            Err(_) => "another name",
        }
    }

    #[test]
    fn several_gpus_run_one_record_at_a_time_and_take_no_token_on_the_gpu() {
        for two in [
            vec![host(), gpu(0), gpu(1)],
            vec![gpu(0), host(), host(), gpu(1)],
        ] {
            assert_eq!(said(&two, 1, false, ONE), "opens");
            assert_eq!(said(&two, 2, false, ONE), "depth");
            assert_eq!(said(&two, 1, true, ONE), "feed");
            assert_eq!(said(&two, 2, true, ONE), "depth");
        }
    }

    /// Each allowance lifts its own refusal and not the other, and a depth above the allowed one is
    /// still refused.
    #[test]
    fn each_allowance_opens_one_refusal() {
        let two = [host(), gpu(0), gpu(1)];
        let (deep, fed) = (
            MultiGpuLimits { depth: 2, ..ONE },
            MultiGpuLimits { feed: true, ..ONE },
        );
        assert_eq!(
            (
                said(&two, 2, false, deep),
                said(&two, 3, false, deep),
                said(&two, 2, true, deep)
            ),
            ("opens", "depth", "feed")
        );
        assert_eq!(
            (said(&two, 1, true, fed), said(&two, 2, true, fed)),
            ("opens", "depth")
        );
    }

    #[test]
    fn one_gpu_is_refused_neither() {
        for one in [vec![host(), gpu(0)], vec![host(), host(), gpu(0), host()]] {
            for (depth, feeds) in [(1, false), (2, false), (1, true), (6, true)] {
                assert_eq!(said(&one, depth, feeds, ONE), "opens");
            }
        }
    }
}
