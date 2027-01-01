//! Adapts the serving roots of the TPU mesh to the shared startup: it opens the root of the
//! application's chips and starts the session.
use crate::{MeshKind, PinsPrograms};
use coral_plan_schema::open::{
    HostCacheSizesWire, OpenConfig, OpenRefusedWire, OpenedWith, SessionConfig,
};
use coral_server_startup::{LoadedSession, NoSession};

/// Reports what a root opened with, before the weights are loaded, and starts the session over
/// them. A macro, since the session of each root is a type of its own.
macro_rules! started {
    ($opened:expr, $session:expr, $on_opened:expr) => {{
        let mut opened = $opened.map_err(|n| NoSession::refused(n.into_parts()))?;
        $on_opened(opened.opened_with().ok_or(NoSession::Stopped)?);
        let mut files = opened.checkpoint_memory();
        let running = opened
            .running($session)
            .map_err(|n| NoSession::not_started(n.into_parts()))?;
        Ok(
            LoadedSession::new(running, coral_shared_tpu::a_step_is_late)
                .holding(move || files.give_back_one()),
        )
    }};
}

/// What a user reads who asks for pages of idle conversations in the host's memory.
const NO_HOST_CACHE: &str = "--host-cache-pages: a server on TPU chips keeps no pages of idle conversations in the host's memory; start without this option";

/// **No page goes to the host's memory and back**: nobody has run that on these chips. So
/// a start that has places for such pages is refused by the name of the option, before a chip
/// opens. A target asks for none itself.
///
/// # Errors
/// The refusal, if `sizes` has a place.
#[allow(
    clippy::result_large_err,
    reason = "a refusal is built once, at the start, and ends it"
)]
pub fn without_a_host_cache(sizes: &HostCacheSizesWire) -> Result<(), OpenRefusedWire> {
    if sizes.pages.iter().all(|n| *n == 0) {
        return Ok(());
    }
    Err(OpenRefusedWire::Startup {
        why: NO_HOST_CACHE.to_owned(),
        numbers: vec![],
    })
}

/// Opens the mesh for `config` with the programs of `P`, by the root of its chips, and starts the
/// session.
#[allow(
    clippy::result_large_err,
    reason = "a refusal is built once, at the start, and ends it"
)]
pub(crate) fn open<P: PinsPrograms>(
    config: OpenConfig,
    session: SessionConfig,
    takes: Option<u64>,
    on_opened: &mut dyn FnMut(OpenedWith),
) -> Result<LoadedSession, NoSession> {
    without_a_host_cache(&session.host_cache_sizes)
        .map_err(|why| NoSession::refused((why, Ok(()))))?;
    let pin = P::KERNEL_MANIFESTS;
    match P::KIND {
        MeshKind::V5e => started!(
            coral_shared_tpu::open_v5e(pin, config, takes),
            session,
            on_opened
        ),
        MeshKind::V6e => started!(
            coral_shared_tpu_v6e::open_v6e(pin, config, takes),
            session,
            on_opened
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Places for pages in the host's memory are refused by the option's name, for whichever store
    /// they are. No places, or a 0 for each store, are a start as every other.
    #[test]
    fn a_host_cache_is_refused_by_the_options_name() {
        let of = |pages: &[u64]| {
            without_a_host_cache(&HostCacheSizesWire {
                pages: pages.to_vec(),
                ..HostCacheSizesWire::default()
            })
        };
        for none in [&[][..], &[0], &[0, 0]] {
            assert_eq!(of(none), Ok(()), "{none:?}");
        }
        for some in [&[1024][..], &[0, 1]] {
            let why = of(some).expect_err("a refusal");
            let OpenRefusedWire::Startup { why, .. } = why else {
                panic!("another refusal: {why:?}");
            };
            assert!(why.starts_with("--host-cache-pages: "), "{why}");
        }
    }
}
