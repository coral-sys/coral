//! Adapts the pictures' own serving root to the shared startup, as `src/session.rs` of
//! coral-server-device-mi210 does for the card's common root: it opens the root and starts the
//! session.
use coral_gemma3_mi210_session as root;
use coral_plan_schema::open::{OpenConfig, OpenedWith, SessionConfig};
use coral_server_startup::{LoadedSession, NoSession};

/// Opens the MI210s for `config`, tells what they opened with before the weights are loaded, and
/// starts the session over them.
#[allow(
    clippy::result_large_err,
    reason = "a refusal is built once, at the start, and ends it"
)]
pub(crate) fn open_and_start(
    config: OpenConfig,
    session: SessionConfig,
    _: Option<u64>,
    on_opened: &mut dyn FnMut(OpenedWith),
) -> Result<LoadedSession, NoSession> {
    let mut opened = root::open(config).map_err(|n| {
        let (why, closed) = n.into_parts();
        NoSession::Refused { why, closed }
    })?;
    on_opened(opened.opened_with().ok_or(NoSession::Stopped)?);
    let mut files = opened.checkpoint_memory();
    let running = opened.running(session).map_err(|n| {
        let (why, closed) = n.into_parts();
        NoSession::NotStarted {
            why,
            closed: closed.map(|_closed| ()),
        }
    })?;
    Ok(LoadedSession::new(running, root::a_step_is_late).holding(move || files.give_back_one()))
}
