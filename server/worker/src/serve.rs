//! Serves a session through a frontend until the server ends.
use crate::engine::ServedEngine;
use crate::log_lines::LAST_LINES;
use coral_runtime_executor::RequestQueue;
use coral_frontend_traits::{Frontend, Listen, Stopped};
use std::sync::mpsc;
use std::time::Duration;

/// How often the server checks whether the session stopped.
const LOOK: Duration = Duration::from_millis(50);
/// How long a server whose session stopped waits for its clients to read how their streams ended.
const LAST_READS: Duration = Duration::from_secs(5);
/// How long the frontend then has to send its last bytes: a stream is dropped before its reply is
/// on the wire.
const LAST_BYTES: Duration = Duration::from_millis(500);

impl<Q: RequestQueue> ServedEngine<Q> {
    /// Serves through `frontend` at `at` until the frontend ends or the session stops, then waits
    /// until the session's devices are closed.
    ///
    /// A session that stops by itself ends the server, since only a new process can open its
    /// devices again. Every client's stream ends with an error first, and new requests are refused
    /// meanwhile. The error is the session's reason, also when only the closing failed. A frontend
    /// that never served is an error too.
    ///
    /// After an error the frontend's thread may still run, since a frontend ends only by itself.
    /// The caller must end the process.
    pub fn serve(
        self,
        frontend: impl Frontend + Send + 'static,
        at: Listen,
    ) -> Result<Stopped, String> {
        let (reason, handle, log) = (self.stop_reason(), self.handle().clone(), self.record_log());
        let last_lines = || log.iter().for_each(|l| l.flush(LAST_LINES));
        let Listen {
            host: [a, b, c, d],
            port,
        } = at;
        let (over, wait) = mpsc::channel();
        std::thread::Builder::new()
            .name("coral-frontend".into())
            .spawn(move || {
                // Nobody receives this once the session has stopped.
                let _nobody = over.send(frontend.serve(self, at));
            })
            .map_err(|e| format!("no thread for the frontend: {e}"))?;
        let ended = loop {
            match wait.recv_timeout(LOOK) {
                Ok(ended) => break Some(ended),
                Err(mpsc::RecvTimeoutError::Disconnected) => break None,
                Err(mpsc::RecvTimeoutError::Timeout) => {
                    if reason.get().is_some() {
                        handle.signals().wait_closed();
                        if handle.clients().wait_gone(LAST_READS) {
                            std::thread::sleep(LAST_BYTES);
                        }
                        last_lines();
                        return Err(reason.get().unwrap_or_default());
                    }
                }
            }
        };
        // A connection's thread may still hold the engine, so this does not wait until the last one
        // drops it.
        handle.signals().stop();
        handle.signals().wait_closed();
        last_lines();
        match (ended, reason.get()) {
            (_, Some(why)) => Err(why),
            (Some(Ok(why)), None) => Ok(why),
            // The frontend's fault does not say what went wrong.
            (Some(Err(_)), None) => Err(format!(
                "the frontend ended with a fault; if it never listened on {a}.{b}.{c}.{d}:{port}, is that taken?"
            )),
            (None, None) => Err("the frontend panicked".into()),
        }
    }
}
