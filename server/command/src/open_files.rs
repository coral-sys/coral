//! Checks the process's limit on open files before the devices open. The frontend lowers its own
//! limits to fit when it starts, but may not print; so the startup looks first, and an operator
//! reads the lowered limits, or the refusal, at once.
//!
//! The frontend counts again once the devices and the engine have opened files of their own, so the
//! numbers printed here are upper bounds. Two cases pass here without a line: limits that fit now
//! and are lowered later, and a limit so low that the frontend then has no room.
use coral_frontend_openai::transport::ServeLimits;

/// What to print about the limit on open files: nothing when every connection that the server takes
/// by default fits. Refused: a limit that leaves no room to serve.
pub(crate) fn look() -> Result<Option<String>, String> {
    let asked = ServeLimits::default();
    let fitted = asked.fitted().map_err(|e| e.to_string())?;
    Ok(lowered(&asked, &fitted))
}

fn lowered(asked: &ServeLimits, fitted: &ServeLimits) -> Option<String> {
    let (n, of) = (fitted.max_connections, asked.max_connections);
    (n < of).then(|| {
        let r = fitted.max_requests;
        let most = format!("at most {n} connections and {r} requests at once, not {of}");
        format!("the limit on open files allows {most} (raise it with ulimit -n)")
    })
}

#[test]
fn only_lowered_limits_are_said() {
    let asked = ServeLimits::default();
    assert_eq!(lowered(&asked, &asked), None);
    let fitted = ServeLimits {
        max_connections: 800,
        max_requests: 700,
        ..asked
    };
    let line = lowered(&asked, &fitted).unwrap_or_default();
    assert!(
        line.contains("at most 800 connections and 700 requests at once, not 5120"),
        "{line}"
    );
}
