//! **What happens when a startup line cannot be written after the session is open**: the session is
//! closed by `OpenedServer::refuse`, whose answer is read, so the exit code still reports devices
//! that did not come to rest.
use super::{cpu, pinned, toy, Cpu, FLAG};
use crate::command::{run_with_premises, ServeTarget, Options, OpenedServer, Say};
use crate::{NotServed, Output, OutsidePlugin, Pinned, PluginKind, Premises, TableFile, PREMISES};
use coral_frontend_traits::{Listen, Stopped};
use std::path::Path;
use std::sync::{Arc, Mutex};

type Ends = Arc<Mutex<Vec<&'static str>>>;

/// The stand-in target, with a session that records how it ended.
struct Watched {
    cpu: Cpu,
    ends: Ends,
}

/// Its session. `inner` is `None` once it was refused, served or dropped.
struct Session {
    inner: Option<Box<dyn OpenedServer>>,
    ends: Ends,
}

impl Session {
    fn end(&mut self, how: &'static str) -> Option<Box<dyn OpenedServer>> {
        let inner = self.inner.take()?;
        self.ends.lock().expect("the ends").push(how);
        Some(inner)
    }
}

impl Drop for Session {
    fn drop(&mut self) {
        let _never_asked = self.end("dropped");
    }
}

impl OpenedServer for Session {
    fn rules(&self) -> Vec<&str> {
        self.inner.as_ref().expect("a session").rules()
    }
    fn outside_plugins(&self) -> Vec<(PluginKind, &str)> {
        self.inner.as_ref().expect("a session").outside_plugins()
    }
    fn refuse(mut self: Box<Self>, why: String) -> NotServed {
        self.end("refused").expect("a session").refuse(why)
    }
    fn serve(mut self: Box<Self>, at: Listen, say: &mut Say<'_>) -> Result<Stopped, NotServed> {
        self.end("served").expect("a session").serve(at, say)
    }
}

impl ServeTarget for Watched {
    fn name(&self) -> &'static str {
        self.cpu.name()
    }
    fn stand_ins(&self) -> &'static [&'static str] {
        self.cpu.stand_ins()
    }
    fn rules(&self) -> Vec<&'static str> {
        self.cpu.rules()
    }
    fn outside_plugins(&self) -> Vec<OutsidePlugin<'_>> {
        self.cpu.outside_plugins()
    }
    fn options(&self) -> Vec<&'static str> {
        self.cpu.options()
    }
    fn switches(&self) -> Vec<String> {
        self.cpu.switches()
    }
    fn find_device(&self, options: &Options<'_>, say: &mut Say<'_>) -> Result<(), String> {
        self.cpu.find_device(options, say)
    }
    fn sha256(&self) -> crate::HashOf {
        toy
    }
    fn file_digest(&self) -> crate::HashOf {
        toy
    }
    fn tables(&self, dir: &Path) -> Result<Vec<TableFile>, String> {
        self.cpu.tables(dir)
    }
    fn open(
        &self,
        checkpoint: &Pinned,
        options: &Options<'_>,
        say: &mut Say<'_>,
    ) -> Result<Box<dyn OpenedServer>, NotServed> {
        let inner = self.cpu.open(checkpoint, options, say)?;
        Ok(Box::new(Session {
            inner: Some(inner),
            ends: Arc::clone(&self.ends),
        }))
    }
}

/// A standard output that, if `closes`, fails from the line `cpu: opening` on.
struct Until {
    closes: bool,
    open: bool,
}
impl std::io::Write for Until {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        self.open &= !(self.closes && bytes.starts_with(b"cpu: opening"));
        if self.open {
            Ok(bytes.len())
        } else {
            Err(std::io::ErrorKind::BrokenPipe.into())
        }
    }
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}
impl Output for Until {
    fn own(&self) -> Option<Box<dyn std::io::Write + Send>> {
        None
    }
}

/// What `coral serve` returns, and how its session ended. `closes`: a startup line is lost.
fn serve(
    name: &str,
    ends: Result<(), &'static str>,
    closes: bool,
) -> (Result<i32, std::io::ErrorKind>, Vec<&'static str>) {
    let (d, _) = pinned(name);
    let args = format!("serve cpu {} 127.0.0.1:8000 {FLAG}", d.display());
    let args: Vec<String> = args.split(' ').map(str::to_string).collect();
    let target = Watched {
        cpu: Cpu { ends, ..cpu() },
        ends: Ends::default(),
    };
    let premises = Premises {
        open: &[],
        trusted: 3,
        rules: PREMISES.rules,
        ops: PREMISES.ops,
        laws: PREMISES.laws,
        test_build: &[],
        flag: Some(FLAG),
        plugin_stamps: &[],
    };
    let code = run_with_premises(
        &args,
        &[&target],
        premises,
        || Ok(None),
        &mut Until { closes, open: true },
    );
    let ended = target.ends.lock().expect("the ends").clone();
    (code.map_err(|e| e.kind()), ended)
}

/// The devices came to rest: the command returns the write error, and the session was closed once
/// and never served. Control: when no line is lost the session is served.
#[test]
fn a_line_lost_at_startup_closes_the_session_once() {
    assert_eq!(
        serve("lost-line", Ok(()), true),
        (Err(std::io::ErrorKind::BrokenPipe), vec!["refused"])
    );
    assert_eq!(
        serve("no-lost-line", Ok(()), false),
        (Ok(crate::CLEAN), vec!["served"])
    );
}

/// The devices did not come to rest: the exit code says so, though no line can be written.
#[test]
fn a_line_lost_at_startup_does_not_hide_devices_not_at_rest() {
    let held = Err("held: a drain failed");
    assert_eq!(
        serve("lost-line-held", held, true),
        (Ok(crate::NOT_AT_REST), vec!["refused"])
    );
}
