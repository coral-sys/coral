//! Adapts the H100's serving root to the shared startup: it opens the root and starts the session.
use coral_plan_schema::open::{OpenConfig, OpenedWith, SessionConfig};
use coral_server_startup::{LoadedSession, NoSession};

/// Opens the H100 for `config`, tells what it opened with, and starts the session over it.
/// `UNTESTED_DRIVER`: on a driver that Coral was not tested on too, by the operator's word.
#[allow(
    clippy::result_large_err,
    reason = "a refusal is built once, at the start, and ends it"
)]
pub(crate) fn open<const UNTESTED_DRIVER: bool>(
    config: OpenConfig,
    session: SessionConfig,
    _: Option<u64>,
    on_opened: &mut dyn FnMut(OpenedWith),
) -> Result<LoadedSession, NoSession> {
    let opened = match UNTESTED_DRIVER {
        true => coral_shared_h100::open_with_untested_driver(config),
        false => coral_shared_h100::open(config),
    };
    started(opened, session, on_opened)
}

/// Starts the session over what the root opened.
#[allow(
    clippy::result_large_err,
    reason = "a refusal is built once, at the start, and ends it"
)]
fn started(
    opened: Result<
        coral_shared_h100::LmSession<coral_shared_h100::H100Lm>,
        coral_shared_h100::LmNotOpened,
    >,
    session: SessionConfig,
    on_opened: &mut dyn FnMut(OpenedWith),
) -> Result<LoadedSession, NoSession> {
    let mut opened = opened.map_err(|n| NoSession::refused(n.into_parts()))?;
    on_opened(opened.opened_with().ok_or(NoSession::Stopped)?);
    let mut files = opened.checkpoint_memory();
    let running = opened
        .running(session)
        .map_err(|n| NoSession::not_started(n.into_parts()))?;
    Ok(
        LoadedSession::new(running, coral_shared_h100::a_step_is_late)
            .holding(move || files.give_back_one()),
    )
}
