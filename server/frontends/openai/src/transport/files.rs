//! **The connection limits against the process's limit on open files.** Every connection is an open
//! file. Past the limit `accept` fails, so the server would answer nobody, not even `GET /health`,
//! before its own limits apply.

use super::ServeLimits;

/// Files left free for the rest of the process (the engine, logs), beyond those that are open when
/// the limits are fitted.
const SPARE: u64 = 64;

/// **The process may open too few files to serve**: not even one request with one `GET /health`
/// beside it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TooFewFiles {
    /// The process's limit on open files.
    pub limit: u64,
    /// How many files were open.
    pub open: u64,
}

impl std::fmt::Display for TooFewFiles {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let TooFewFiles { limit, open } = self;
        write!(
            f,
            "the process may have {limit} files open and has {open}: the server needs {} more (raise it with ulimit -n)",
            SPARE + 2
        )
    }
}

impl std::error::Error for TooFewFiles {}

impl ServeLimits {
    /// **These limits, lowered to what the process's limit on open files allows** (read from
    /// `/proc/self`). They are unchanged where that cannot be read or there is no limit. A server
    /// can call it before it serves, to say what will be lowered.
    pub fn fitted(self) -> Result<ServeLimits, TooFewFiles> {
        let limit = std::fs::read_to_string("/proc/self/limits")
            .ok()
            .and_then(|text| soft_limit(&text));
        let open = std::fs::read_dir("/proc/self/fd")
            .ok()
            .and_then(|files| u64::try_from(files.count()).ok());
        match (limit, open) {
            (Some(limit), Some(open)) => self.fit(limit, open),
            _ => Ok(self),
        }
    }

    /// These limits when `open` files are open and at most `limit` may be. If the connections do
    /// not all fit, one in eight of those that do (at least one) is kept from requests, for `GET
    /// /health`.
    fn fit(self, limit: u64, open: u64) -> Result<ServeLimits, TooFewFiles> {
        let free =
            usize::try_from(limit.saturating_sub(open).saturating_sub(SPARE)).unwrap_or(usize::MAX);
        if self.max_connections <= free {
            return Ok(self);
        }
        if free < 2 {
            return Err(TooFewFiles { limit, open });
        }
        let max_requests = self.max_requests.min(free - (free / 8).max(1));
        Ok(ServeLimits {
            max_connections: free,
            max_requests,
            ..self
        })
    }
}

/// The soft limit on open files in the text of `/proc/self/limits`; `None` when it is `unlimited`
/// or missing.
fn soft_limit(limits: &str) -> Option<u64> {
    limits
        .lines()
        .find_map(|l| l.strip_prefix("Max open files"))?
        .split_whitespace()
        .next()?
        .parse()
        .ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **The limits are lowered to fit and refused when nothing does**; limits that fit are
    /// unchanged.
    #[test]
    fn limits_fit_the_open_files() {
        let caps =
            |r: Result<ServeLimits, TooFewFiles>| r.map(|l| (l.max_connections, l.max_requests));
        let d = ServeLimits::default();
        assert_eq!(caps(d.fit(65_536, 100)), Ok((5120, 4096)));
        assert_eq!(caps(d.fit(5120 + 100 + SPARE, 100)), Ok((5120, 4096)));
        assert_eq!(caps(d.fit(1024, 160)), Ok((800, 700)));
        assert_eq!(
            caps(
                ServeLimits {
                    max_requests: 8,
                    ..d
                }
                .fit(1024, 160)
            ),
            Ok((800, 8))
        );
        assert_eq!(caps(d.fit(SPARE + 12, 10)), Ok((2, 1)));
        let refused = TooFewFiles {
            limit: SPARE + 11,
            open: 10,
        };
        assert_eq!(caps(d.fit(SPARE + 11, 10)), Err(refused));
        assert!(
            refused
                .to_string()
                .contains("may have 75 files open and has 10: the server needs 66 more"),
            "{refused}"
        );
    }

    #[test]
    fn the_soft_limit_is_read() {
        let text = |soft: &str| {
            format!("Limit   Soft Limit  Hard Limit  Units\nMax processes  7  7  processes\nMax open files   {soft}   524288   files\n")
        };
        assert_eq!(soft_limit(&text("1024")), Some(1024));
        assert_eq!(soft_limit(&text("unlimited")), None);
        assert_eq!(soft_limit(""), None);
        let here = std::fs::read_to_string("/proc/self/limits").expect("Linux");
        assert!(here.contains("Max open files") && ServeLimits::default().fitted().is_ok());
    }
}
