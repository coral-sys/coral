//! Adapts DeepSeek-V4's serving root on the mesh to the shared startup, as `src/session.rs` of
//! coral-server-device-tpu does for the root of dense models: it opens the root and starts the
//! session.
use crate::pins_v6e::KERNEL_MANIFESTS;
use coral_deepseek4_tpu_session::open_deepseek4;
use coral_plan_schema::open::{OpenConfig, OpenedWith, SessionConfig};
use coral_server_device_tpu::{a_step_is_late, without_a_host_cache};
use coral_server_startup::{LoadedSession, NoSession};

/// Opens the mesh for `config` with this target's programs, tells what it opened with, and starts
/// the session over it.
#[allow(
    clippy::result_large_err,
    reason = "a refusal is built once, at the start, and ends it"
)]
pub(crate) fn open_and_start(
    config: OpenConfig,
    session: SessionConfig,
    takes: Option<u64>,
    on_opened: &mut dyn FnMut(OpenedWith),
) -> Result<LoadedSession, NoSession> {
    without_a_host_cache(&session.host_cache_sizes)
        .map_err(|why| NoSession::refused((why, Ok(()))))?;
    let opened = open_deepseek4(KERNEL_MANIFESTS, config, takes);
    let mut opened = opened.map_err(|n| NoSession::refused(n.into_parts()))?;
    on_opened(opened.opened_with().ok_or(NoSession::Stopped)?);
    let mut files = opened.checkpoint_memory();
    let running = opened
        .running(session)
        .map_err(|n| NoSession::not_started(n.into_parts()))?;
    Ok(LoadedSession::new(running, a_step_is_late).holding(move || files.give_back_one()))
}
