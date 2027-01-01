//! Adapts the serving root for FP8 weights to the shared startup, as `src/session.rs` of
//! coral-server-device-h100 does for that card's common root: it opens the root and starts the
//! session.
use super::root;
use coral_plan_schema::open::{OpenConfig, OpenedWith, SessionConfig};
use coral_server_startup::{LoadedSession, NoSession};

/// Opens the H100 for `config`, tells what it opened with, and starts the session over it.
/// `UNTESTED_DRIVER`: on a driver that Coral was not tested on too, by the operator's word.
#[allow(
    clippy::result_large_err,
    reason = "a refusal is built once, at the start, and ends it"
)]
pub(crate) fn open_and_start<const UNTESTED_DRIVER: bool>(
    config: OpenConfig,
    session: SessionConfig,
    _: Option<u64>,
    on_opened: &mut dyn FnMut(OpenedWith),
) -> Result<LoadedSession, NoSession> {
    let opened = match UNTESTED_DRIVER {
        true => root::open_with_untested_driver(config),
        false => root::open(config),
    };
    let mut opened = opened.map_err(|n| NoSession::refused(n.into_parts()))?;
    on_opened(opened.opened_with().ok_or(NoSession::Stopped)?);
    let mut files = opened.checkpoint_memory();
    let running = opened
        .running(session)
        .map_err(|n| NoSession::not_started(n.into_parts()))?;
    Ok(LoadedSession::new(running, root::a_step_is_late).holding(move || files.give_back_one()))
}
