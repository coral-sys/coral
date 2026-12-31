//! **How the permit of `mark_unusable` goes astray in plain Rust, and who stops it.** [`Dummy`] is
//! a device on which nothing runs. It says of itself what it joined, and hands a permit on if it
//! was told to whom. A permit of another device type does not compile, which `MarkPermit`'s own
//! examples show. Checked code can do none of this.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "integration test target: helpers fail the test loudly"
)]
use coral_collections::ragged::RaggedRef;
use coral_runtime_plugin::device_order::LaneOrder;
use coral_runtime_plugin::plugin::arena::AllocPermit;
use coral_runtime_plugin::plugin::backend::{
    DevRange, Device, DeviceCollective, DeviceGraph, DeviceMemory, DeviceStream, Drained, Fault,
    PackIn, Waits,
};
use coral_runtime_plugin::plugin::eager::{EagerBackend, MarkPermit, MarkUnusable, OpensEager};
use coral_runtime_plugin::plugin::fill::{HostExecPermit, HostReadPermit};
use coral_runtime_plugin::plugin::joined::{GpuCommunicators, Joined, JoinedCommunicators};
use coral_runtime_plugin::plugin::open::{
    BackendOpener, RegisteredDevice, JoinAnswer, DeviceOpenRefused,
};
use coral_runtime_plugin::plugin::records::{DeviceRecords, BorrowedRecords};
use coral_runtime_submission::tokens::ReplayShape;
use coral_spec::execution::run::EventRef;
use external_simulator::backend::TARGET;
use external_simulator::kernels::COPY;
use external_simulator::session::open_with;
use external_simulator_client::tokens::{Finished, Token};
use external_simulator_eager::{Asked, CountedOpener, JOINED};
use std::sync::{Arc, Mutex, PoisonError};
use vstd::prelude::{Ghost, Seq, Tracked};

/// A device on which nothing runs.
struct Dummy {
    joins: JoinedCommunicators,
    /// Another handle of this type, which gets the permit in place of this one.
    hands_to: Option<Arc<Mutex<Dummy>>>,
    ended: bool,
}

impl Dummy {
    fn of(joins: JoinedCommunicators) -> Dummy {
        Dummy {
            joins,
            hands_to: None,
            ended: false,
        }
    }
}

/// One communicator of two.
fn joined() -> JoinedCommunicators {
    JoinedCommunicators::one(Joined {
        comm: 0,
        group: vec![7; 16],
        rank: 0,
        world: 2,
    })
}

fn never() -> ! {
    unreachable!("nothing runs on this device")
}

impl MarkUnusable for Dummy {
    #[allow(
        clippy::only_used_in_recursion,
        reason = "a permit that is handed on to another handle is what these tests are about"
    )]
    fn mark_unusable(&mut self, permit: MarkPermit<'_, Self>) {
        if let Some(other) = self.hands_to.take() {
            return other
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .mark_unusable(permit);
        }
        // What `mark_unusable` asks of a device that can join.
        assert!(self.joins == JoinedCommunicators::none(), "{JOINED}");
        self.ended = true;
    }
}

impl Device for Dummy {
    type Ticket = Token;
    type Completed = Finished;
    type Packed = ();
    type Slot = ();

    fn opened(&self) {}

    fn device_id(&self) -> u64 {
        never()
    }

    fn copy_digest() -> Vec<u8> {
        COPY.to_vec()
    }
}

impl DeviceRecords for Dummy {
    fn records(&self) -> BorrowedRecords<'_> {
        never()
    }
}

impl DeviceMemory for Dummy {
    fn alloc(&mut self, _: AllocPermit<'_>, _: u64) -> Result<DevRange, Fault> {
        never()
    }

    fn alloc_slot(&mut self, _: AllocPermit<'_>, _: u64, _: u64, _: bool) -> Result<(), Fault> {
        never()
    }

    fn free_slot(&mut self, _: ()) {}

    fn fill_slot<'a>(_: HostExecPermit<'a>, _: &'a mut (), _: &[u8]) {
        never()
    }

    fn slot_read<'a>(_: HostReadPermit<'a>, _: &'a ()) -> Vec<u8> {
        never()
    }

    fn slot_range(_: &()) -> DevRange {
        never()
    }
}

impl DeviceStream for Dummy {
    fn pack(&mut self, _: &PackIn<'_>) -> Result<(), Fault> {
        never()
    }

    fn launch(
        &mut self,
        _: u32,
        _: Ghost<EventRef>,
        _: &(),
        _: &Waits<'_, Self>,
        _: bool,
    ) -> Result<Option<Token>, Fault> {
        never()
    }

    fn upload(
        &mut self,
        _: u32,
        _: Ghost<EventRef>,
        _: (),
        _: &DevRange,
        _: &Waits<'_, Self>,
    ) -> Result<Token, (Fault, Option<()>)> {
        never()
    }

    fn read_into(
        &mut self,
        _: u32,
        _: Ghost<EventRef>,
        _: &DevRange,
        _: (),
        _: &Waits<'_, Self>,
    ) -> Result<Token, (Fault, Option<()>)> {
        never()
    }

    fn saw(&mut self, _: Tracked<Seq<&Finished>>) {
        never()
    }

    fn host_wait(&mut self, _: &Token) -> Result<Tracked<Finished>, Fault> {
        never()
    }

    fn host_query(&mut self, _: &Token) -> Result<Option<Tracked<Finished>>, Fault> {
        never()
    }

    fn no_abort_yet(&self) -> Result<(), Fault> {
        never()
    }

    fn recycle_event(&mut self, _: Token, _: Tracked<&Finished>) -> Option<()> {
        never()
    }

    fn drain(&mut self) -> Result<Drained, Fault> {
        Ok(Drained::Clean)
    }

    fn close(self) -> Result<(), Fault> {
        Ok(())
    }

    fn abandon(self) {}
}

impl DeviceGraph for Dummy {
    type Graph = ();

    fn capture(&mut self, _: &[&()], _: RaggedRef<'_, usize>) -> Result<((), LaneOrder), Fault> {
        never()
    }

    fn replay(
        &mut self,
        _: u32,
        _: &(),
        _: Ghost<ReplayShape>,
        _: &Waits<'_, Self>,
        _: bool,
    ) -> Result<Option<Token>, Fault> {
        never()
    }

    fn destroy_graph(&mut self, _: ()) -> Result<(), Fault> {
        never()
    }
}

impl DeviceCollective for Dummy {
    type Comm = ();

    fn joined_at(&self) -> JoinedCommunicators {
        self.joins.copy()
    }

    fn end_comms(&mut self, _: Vec<()>) -> Result<(), Fault> {
        never()
    }

    fn abort_comm(&mut self) -> Result<(), Fault> {
        self.ended = true;
        Ok(())
    }
}

/// Gives the dummy that it holds, whatever that joined: an opener that lies, if it joined
/// something.
struct Gives(Dummy);

impl OpensEager for Gives {
    type D = Dummy;

    fn target(&self) -> String {
        TARGET.to_string()
    }

    fn close(self) -> Result<(), Fault> {
        Ok(())
    }

    fn open(self, _: RegisteredDevice<EagerBackend<Dummy>>) -> Result<Dummy, DeviceOpenRefused> {
        Ok(self.0)
    }
}

impl BackendOpener for Gives {
    type B = Dummy;
    type Join = ();

    fn target(&self) -> String {
        TARGET.to_string()
    }

    fn asks(&self) -> JoinedCommunicators {
        JoinedCommunicators::none()
    }

    fn close(self) -> Result<(), Fault> {
        Ok(())
    }

    fn open(self, _: RegisteredDevice<Dummy>) -> Result<(Dummy, ()), DeviceOpenRefused> {
        Ok((self.0, ()))
    }

    fn join(b: Dummy, (): ()) -> JoinAnswer<Dummy> {
        Ok((b, GpuCommunicators::new(Vec::new(), Ghost::assume_new())))
    }
}

/// Opens one device by Coral's own start and asks it to abort, which gives it a real permit.
fn aborted<O: OpensEager + Send + 'static>(opener: O)
where
    O::D: Send + 'static,
{
    let opened =
        open_with(TARGET, 1, vec![(0, opener)]).unwrap_or_else(|e| panic!("the device: {e:?}"));
    let mut device = opened.into_parts().devs.remove(0);
    assert!(device.abort_comm().is_ok());
}

/// A device that joined nothing gets a real permit and hands it to `other`, a handle of its own
/// type.
fn smuggled_to(other: Dummy) -> Arc<Mutex<Dummy>> {
    let other = Arc::new(Mutex::new(other));
    aborted(Gives(Dummy {
        hands_to: Some(Arc::clone(&other)),
        ..Dummy::of(JoinedCommunicators::none())
    }));
    other
}

/// **Between two handles of one type, and the other one joined a communicator**: its own check
/// stops the program.
#[test]
#[should_panic(expected = "a device with a live communicator was marked unusable")]
fn a_permit_handed_to_a_joined_handle_of_the_same_type_stops_the_program() {
    smuggled_to(Dummy::of(joined()));
}

/// The same when the other one joined nothing: nobody stops it. No peer waits for that handle.
#[test]
fn a_permit_handed_to_a_handle_that_joined_nothing_marks_it() {
    let other = smuggled_to(Dummy::of(JoinedCommunicators::none()));
    assert!(other.lock().expect("no panic").ended);
}

/// **An opener that lies**: it gives a device that joined something. `Counted`, whose device inside
/// can join, asks it and stops the program.
#[test]
#[should_panic(expected = "a device with a live communicator was marked unusable")]
fn a_joined_device_behind_an_opener_that_lies_stops_the_program() {
    aborted(CountedOpener {
        opener: Gives(Dummy::of(joined())),
        asked: Arc::new(Asked::default()),
    });
}

/// The same with a device that joined nothing: the abort goes through. So the stop above comes from
/// the communicator alone.
#[test]
fn a_device_that_joined_nothing_is_marked() {
    aborted(CountedOpener {
        opener: Gives(Dummy::of(JoinedCommunicators::none())),
        asked: Arc::new(Asked::default()),
    });
}
