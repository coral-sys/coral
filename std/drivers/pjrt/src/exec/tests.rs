//! The calls on a plugin made of functions of this test: what they are given, and what they answer.
use super::*;
use crate::api::tests::{difference, function_takes_its_struct, plugin};
use crate::api::{PluginFunction};
use std::collections::HashMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Weak;
use std::thread;
use std::time::Instant;

#[test]
fn every_struct_lies_as_in_c() {
    macro_rules! calls {
        ($($name:ty),*) => {$(
            assert_eq!(difference::<$name>(), None);
            function_takes_its_struct::<$name>();
        )*};
    }
    calls!(
        EventDestroy,
        EventIsReady,
        EventError,
        EventOnReady,
        BufferFromHostBuffer,
        BufferDestroy,
        BufferDimensions,
        BufferIsDeleted,
        BufferReadyEvent,
        BufferToHostBuffer,
        LoadedExecutableExecute
    );
    assert_eq!(difference::<args::MemoryLayoutTiled>(), None);
    assert_eq!(difference::<MemoryLayout>(), None);
    assert_eq!(difference::<ExecuteOptions>(), None);
}

/// How an event of the test plugin ended: well, or by an error of this code and these words.
type How = Option<(i32, &'static str)>;

/// A callback, and the address that it is called with.
type Asked = (args::OnReadyCallback, usize);

/// What an event of the test plugin is about. It outlives the event object, as XLA's does.
struct Happening {
    fake: &'static Fake,
    state: Mutex<(Option<How>, Vec<Asked>)>,
}

impl Happening {
    fn error(&self, how: How) -> *mut RawError {
        match how {
            None => null_mut(),
            Some((code, words)) => plugin::error(code, words, &self.fake.errors_destroyed),
        }
    }

    /// It ends, and everybody who asked is called, on this thread.
    fn finish(&self, how: How) {
        let mut state = self.state.lock().unwrap();
        assert!(state.0.replace(how).is_none(), "an event ends once");
        let asked = std::mem::take(&mut state.1);
        drop(state);
        for (callback, user) in asked {
            // SAFETY: what the caller of `PJRT_Event_OnReady` gave, once.
            unsafe { callback(self.error(how), user as *mut c_void) };
        }
    }

    fn asked(&self) -> usize {
        self.state.lock().unwrap().1.len()
    }
}

/// An event object of the test plugin.
struct MadeEvent(Arc<Happening>);

/// A buffer object of the test plugin.
struct MadeBuffer {
    fake: &'static Fake,
    dims: Vec<i64>,
    bytes: Vec<u8>,
    deleted: bool,
}

/// What an execution was given.
#[derive(Debug, Default, PartialEq)]
struct Executed {
    arguments: Vec<Vec<usize>>,
    keep: Vec<i64>,
    outputs_were_null: bool,
}

/// The test plugin: what it saw, and how it is to answer.
#[derive(Default)]
struct Fake {
    /// The functions called, in order.
    calls: Mutex<Vec<&'static str>>,
    /// The functions that fail.
    fails: Mutex<HashMap<&'static str, (i32, &'static str)>>,
    /// The functions that say that all went well, and give no object.
    empty: Mutex<Vec<&'static str>>,
    /// Every event made, in order.
    events: Mutex<Vec<Arc<Happening>>>,
    /// Where the host bytes of the last read or copy lie.
    host: Mutex<(usize, usize)>,
    /// The order of dimensions that the last read asked for.
    order: Mutex<Vec<i64>>,
    executed: Mutex<Executed>,
    outputs: AtomicUsize,
    events_destroyed: AtomicUsize,
    buffers_destroyed: AtomicUsize,
    errors_destroyed: AtomicUsize,
}

impl Fake {
    fn called(&'static self, name: &'static str) -> *mut RawError {
        self.calls.lock().unwrap().push(name);
        match self.fails.lock().unwrap().get(name) {
            Some((code, words)) => plugin::error(*code, words, &self.errors_destroyed),
            None => null_mut(),
        }
    }

    fn event(&'static self, name: &'static str) -> *mut RawEvent {
        if self.empty.lock().unwrap().contains(&name) {
            return null_mut();
        }
        let of = Arc::new(Happening {
            fake: self,
            state: Mutex::default(),
        });
        self.events.lock().unwrap().push(of.clone());
        Box::into_raw(Box::new(MadeEvent(of))).cast()
    }

    fn buffer(&'static self, dims: &[i64], bytes: Vec<u8>) -> *mut RawBuffer {
        let made = MadeBuffer {
            fake: self,
            dims: dims.to_vec(),
            bytes,
            deleted: false,
        };
        Box::into_raw(Box::new(made)).cast()
    }

    fn happening(&self, at: usize) -> Arc<Happening> {
        self.events.lock().unwrap()[at].clone()
    }

    fn calls(&self) -> Vec<&'static str> {
        self.calls.lock().unwrap().clone()
    }

    fn fail(&self, name: &'static str) {
        let error = (8, "the plugin says no");
        self.fails.lock().unwrap().insert(name, error);
    }

    fn give_nothing(&self, name: &'static str) {
        self.empty.lock().unwrap().push(name);
    }
}

/// What the plugin says where [`Fake::fail`] was asked for.
fn says_no() -> PjrtError {
    PjrtError {
        code: 8,
        message: "the plugin says no".into(),
    }
}

/// Defines functions of the plugin. Each sees its own argument struct.
macro_rules! functions {
    ($(fn $name:ident($args:ident: $t:ty) $body:block)*) => {$(
        unsafe extern "C" fn $name(args: *mut c_void) -> *mut RawError {
            // SAFETY: the table has each function under the name that its struct belongs to.
            let $args = unsafe { &mut *args.cast::<$t>() };
            $body
        }
    )*};
}

/// # Safety
/// `raw` is an event of the test plugin that is not destroyed.
unsafe fn event_of<'a>(raw: *mut RawEvent) -> &'a MadeEvent {
    // SAFETY: the caller's contract.
    unsafe { &*raw.cast::<MadeEvent>() }
}

/// # Safety
/// `raw` is a buffer of the test plugin that is not destroyed, and nobody else looks at it.
unsafe fn buffer_of<'a>(raw: *mut RawBuffer) -> &'a mut MadeBuffer {
    // SAFETY: the caller's contract.
    unsafe { &mut *raw.cast::<MadeBuffer>() }
}

functions! {
    fn event_destroy(args: EventDestroy) {
        // SAFETY: the caller gives the event up.
        let made = unsafe { Box::from_raw(args.event.cast::<MadeEvent>()) };
        made.0.fake.events_destroyed.fetch_add(1, Ordering::SeqCst);
        made.0.fake.called("PJRT_Event_Destroy")
    }
    fn event_is_ready(args: EventIsReady) {
        // SAFETY: a live event.
        let made = unsafe { event_of(args.event) };
        args.is_ready = made.0.state.lock().unwrap().0.is_some();
        made.0.fake.called("PJRT_Event_IsReady")
    }
    fn event_error(args: EventError) {
        // SAFETY: a live event.
        let made = unsafe { event_of(args.event) };
        let how = made.0.state.lock().unwrap().0.expect("asked for the error of an open event");
        made.0.error(how)
    }
    fn event_on_ready(args: EventOnReady) {
        // SAFETY: a live event.
        let made = unsafe { event_of(args.event) };
        let failed = made.0.fake.called("PJRT_Event_OnReady");
        if !failed.is_null() {
            return failed;
        }
        let callback = args.callback.expect("a callback");
        let mut state = made.0.state.lock().unwrap();
        match state.0 {
            None => state.1.push((callback, args.user_arg as usize)),
            Some(how) => {
                drop(state);
                // SAFETY: what the caller gave.
                unsafe { callback(made.0.error(how), args.user_arg) };
            }
        }
        null_mut()
    }
    fn from_host(args: BufferFromHostBuffer) {
        // SAFETY: the tests give the plugin itself as the client.
        let fake = unsafe { &*args.client.cast::<Fake>() };
        let failed = fake.called("PJRT_Client_BufferFromHostBuffer");
        if !failed.is_null() {
            return failed;
        }
        assert_eq!(args.host_buffer_semantics, IMMUTABLE_UNTIL_TRANSFER_COMPLETES);
        assert!(args.byte_strides.is_null() && args.device_layout.is_null() && args.memory.is_null());
        assert_eq!(args.device as usize, DEVICE);
        assert_eq!(args.r#type, BufferType::S32 as i32);
        // SAFETY: the caller's lengths.
        let dims = unsafe { std::slice::from_raw_parts(args.dims, args.num_dims) };
        *fake.host.lock().unwrap() = (args.data as usize, 0);
        args.done_with_host_buffer = fake.event("done_with_host_buffer");
        if !fake.empty.lock().unwrap().contains(&"buffer") {
            args.buffer = fake.buffer(dims, vec![]);
        }
        null_mut()
    }
    fn buffer_destroy(args: BufferDestroy) {
        // SAFETY: the caller gives the buffer up.
        let made = unsafe { Box::from_raw(args.buffer.cast::<MadeBuffer>()) };
        made.fake.buffers_destroyed.fetch_add(1, Ordering::SeqCst);
        made.fake.called("PJRT_Buffer_Destroy")
    }
    fn dimensions(args: BufferDimensions) {
        // SAFETY: a live buffer.
        let made = unsafe { buffer_of(args.buffer) };
        args.dims = made.dims.as_ptr();
        args.num_dims = made.dims.len();
        null_mut()
    }
    fn is_deleted(args: BufferIsDeleted) {
        // SAFETY: a live buffer.
        let made = unsafe { buffer_of(args.buffer) };
        args.is_deleted = made.deleted;
        made.fake.called("PJRT_Buffer_IsDeleted")
    }
    fn arrival(args: BufferReadyEvent) {
        // SAFETY: a live buffer.
        let made = unsafe { buffer_of(args.buffer) };
        let failed = made.fake.called("PJRT_Buffer_ReadyEvent");
        if failed.is_null() {
            args.event = made.fake.event("arrival");
        }
        failed
    }
    fn to_host(args: BufferToHostBuffer) {
        // SAFETY: a live buffer.
        let made = unsafe { buffer_of(args.src) };
        // SAFETY: the caller always asks for a layout.
        let layout = unsafe { &*args.host_layout };
        assert_eq!((layout.r#type, layout.value.num_tiles), (TILED, 0));
        let (order, count) = (layout.value.minor_to_major, layout.value.minor_to_major_size);
        // SAFETY: the caller's list.
        *made.fake.order.lock().unwrap() = unsafe { std::slice::from_raw_parts(order, count) }.to_vec();
        if args.dst.is_null() {
            args.dst_size = made.bytes.len();
            return made.fake.called("ask the size");
        }
        assert_eq!(args.dst_size, made.bytes.len());
        *made.fake.host.lock().unwrap() = (args.dst as usize, args.dst_size);
        let failed = made.fake.called("PJRT_Buffer_ToHostBuffer");
        if failed.is_null() {
            args.event = made.fake.event("read");
        }
        failed
    }
    fn execute(args: LoadedExecutableExecute) {
        // SAFETY: the tests give the plugin itself as the program.
        let fake = unsafe { &*args.executable.cast::<Fake>() };
        // SAFETY: the caller's options and lists, with the sizes that it tells.
        unsafe {
            let options = &*args.options;
            let keep = std::slice::from_raw_parts(
                options.non_donatable_input_indices,
                options.num_non_donatable_input_indices,
            );
            let lists = std::slice::from_raw_parts(args.argument_lists, args.num_devices);
            let of = |list: &*const *mut RawBuffer| {
                let list = std::slice::from_raw_parts(*list, args.num_args);
                list.iter().map(|raw| *raw as usize).collect()
            };
            *fake.executed.lock().unwrap() = Executed {
                arguments: lists.iter().map(of).collect(),
                keep: keep.to_vec(),
                outputs_were_null: true,
            };
            let failed = fake.called("PJRT_LoadedExecutable_Execute");
            if !failed.is_null() {
                return failed;
            }
            // The program takes its first input for good, unless it is kept.
            if !keep.contains(&0) {
                for list in lists {
                    buffer_of(**list).deleted = true;
                }
            }
            for device in 0..args.num_devices {
                let list = *args.output_lists.add(device);
                for at in 0..fake.outputs.load(Ordering::SeqCst) {
                    if !(*list.add(at)).is_null() {
                        fake.executed.lock().unwrap().outputs_were_null = false;
                    }
                    let last = device + 1 == args.num_devices;
                    if !(last && fake.empty.lock().unwrap().contains(&"output")) {
                        let name = i64::try_from(10 * device + at).unwrap();
                        list.add(at).write(fake.buffer(&[name], vec![]));
                    }
                }
                args.device_complete_events.add(device).write(fake.event("done"));
            }
        }
        null_mut()
    }
}

/// The address that the tests use as a device.
const DEVICE: usize = 0xD0;

fn made() -> (&'static Fake, Api) {
    let mut table = plugin::table();
    let t = &mut *table;
    let set: [(&mut Option<PluginFunction>, PluginFunction); 11] = [
        (&mut t.event_destroy, event_destroy),
        (&mut t.event_is_ready, event_is_ready),
        (&mut t.event_error, event_error),
        (&mut t.event_on_ready, event_on_ready),
        (&mut t.client_buffer_from_host_buffer, from_host),
        (&mut t.buffer_destroy, buffer_destroy),
        (&mut t.buffer_dimensions, dimensions),
        (&mut t.buffer_is_deleted, is_deleted),
        (&mut t.buffer_ready_event, arrival),
        (&mut t.buffer_to_host_buffer, to_host),
        (&mut t.loaded_executable_execute, execute),
    ];
    for (place, function) in set {
        *place = Some(function);
    }
    let fake: &'static Fake = Box::leak(Box::default());
    (fake, plugin::api(table).expect("a table"))
}

fn as_raw<T>(fake: &'static Fake) -> *mut T {
    std::ptr::from_ref(fake).cast_mut().cast()
}

/// Brings `bytes` as `S32` elements.
fn bring(
    fake: &'static Fake,
    api: Api,
    bytes: Arc<Vec<u8>>,
    dims: &[i64],
) -> Result<Buffer, PjrtError> {
    // SAFETY: the test plugin takes itself as the client, and looks at the device's address alone.
    unsafe {
        Buffer::bring(
            api,
            as_raw(fake),
            DEVICE as *mut RawDevice,
            bytes,
            BufferType::S32,
            dims,
        )
    }
}

fn execute_on(
    fake: &'static Fake,
    api: Api,
    inputs: &[DeviceInputs<'_>],
    keep: &[i64],
) -> Result<Started, PjrtError> {
    let outputs = fake.outputs.load(Ordering::SeqCst);
    // SAFETY: the test plugin takes itself as the program, on two devices.
    unsafe { run(api, as_raw(fake), (2, outputs), inputs, keep) }
}

/// Bytes, and a look at whether anybody still has them.
fn lent() -> (Arc<Vec<u8>>, Weak<Vec<u8>>) {
    let bytes: Arc<Vec<u8>> = Arc::new(vec![7u8; 24]);
    let look = Arc::downgrade(&bytes);
    (bytes, look)
}

#[test]
fn the_bytes_are_kept_until_the_plugin_has_done_with_them() {
    let (fake, api) = made();
    let (bytes, look) = lent();
    let start = bytes.as_ptr() as usize;
    let buffer = bring(fake, api, bytes, &[2, 3]).unwrap();
    assert_eq!(fake.host.lock().unwrap().0, start, "no copy was made");
    assert_eq!(fake.events_destroyed.load(Ordering::SeqCst), 1);
    assert!(look.upgrade().is_some(), "the plugin still reads them");
    // The buffer's own end is not the end of the copy.
    buffer.destroy().unwrap();
    assert!(look.upgrade().is_some());
    fake.happening(0).finish(None);
    assert!(look.upgrade().is_none(), "nobody has them any more");
}

/// The library has two events of one transfer: the first gives the host's memory back, the second
/// is the arrival.
#[test]
fn a_buffers_arrival_is_not_the_end_of_the_use_of_the_hosts_memory() {
    let (fake, api) = made();
    let (bytes, look) = lent();
    let buffer = bring(fake, api, bytes, &[6]).unwrap();
    let arrival = buffer.arrival().unwrap();
    let (host_memory, arrives) = (fake.happening(0), fake.happening(1));
    assert_eq!(arrival.ready(), Ok(false));
    // The host's memory is free, and nothing has arrived.
    host_memory.finish(None);
    assert!(look.upgrade().is_none());
    assert_eq!(arrival.ready(), Ok(false));
    // The copy fails after that.
    arrives.finish(Some((8, "no memory on the chip")));
    let failed = PjrtError {
        code: 8,
        message: "no memory on the chip".into(),
    };
    assert_eq!(arrival.ready(), Err(failed.clone()));
    assert_eq!(arrival.wait(SHORT), Err(failed));
}

#[test]
fn an_arrival_ends_well_and_one_that_is_given_up_ends_nothing() {
    let (fake, api) = made();
    let (bytes, look) = lent();
    let buffer = bring(fake, api, bytes, &[6]).unwrap();
    let (first, second) = (buffer.arrival().unwrap(), buffer.arrival().unwrap());
    let destroyed = || fake.events_destroyed.load(Ordering::SeqCst);
    let before = destroyed();
    second.destroy().unwrap();
    assert_eq!(destroyed(), before + 1);
    assert_eq!(fake.buffers_destroyed.load(Ordering::SeqCst), 0);
    assert!(look.upgrade().is_some(), "the plugin still reads them");
    assert_eq!(first.ready(), Ok(false));
    fake.happening(1).finish(None);
    assert_eq!(first.ready(), Ok(true));
    // Without the event there is an error, and the buffer lives on.
    fake.give_nothing("arrival");
    assert_eq!(buffer.arrival().err().map(|e| e.code), Some(13));
    fake.fail("PJRT_Buffer_ReadyEvent");
    assert_eq!(buffer.arrival().err(), Some(says_no()));
    assert_eq!(fake.buffers_destroyed.load(Ordering::SeqCst), 0);
}

#[test]
fn the_bytes_are_kept_for_good_where_nobody_says_that_they_are_free() {
    // The copy fails.
    let (fake, api) = made();
    let (bytes, look) = lent();
    bring(fake, api, bytes, &[6]).unwrap();
    fake.happening(0).finish(Some((13, "the link broke")));
    assert!(look.upgrade().is_some());
    assert_eq!(fake.errors_destroyed.load(Ordering::SeqCst), 1);
    // One of the calls fails.
    for name in ["PJRT_Client_BufferFromHostBuffer", "PJRT_Event_OnReady"] {
        let (fake, api) = made();
        fake.fail(name);
        let (bytes, look) = lent();
        assert_eq!(
            bring(fake, api, bytes, &[6]).err(),
            Some(says_no()),
            "{name}"
        );
        assert!(look.upgrade().is_some(), "{name}");
    }
    // The plugin gives no event, or no buffer.
    for name in ["done_with_host_buffer", "buffer"] {
        let (fake, api) = made();
        fake.give_nothing(name);
        let (bytes, look) = lent();
        assert_eq!(bring(fake, api, bytes, &[6]).err().unwrap().code, 13);
        assert!(look.upgrade().is_some(), "{name}");
    }
}

#[test]
fn bytes_that_do_not_fit_are_refused_before_any_call() {
    let (fake, api) = made();
    for dims in [&[5][..], &[7], &[], &[-2, -3], &[i64::MAX, 4], &[0]] {
        let (bytes, look) = lent();
        let refused = bring(fake, api, bytes, dims).err().expect("a refusal");
        assert_eq!(refused.code, 0);
        assert!(
            refused.message.contains("24 bytes were given for S32"),
            "{refused}"
        );
        assert!(look.upgrade().is_none(), "nobody was given them");
    }
    assert!(fake.calls().is_empty());
    // One element has no lengths.
    let (bytes, _) = lent();
    let one: Arc<Vec<u8>> = Arc::new(bytes[..4].to_vec());
    assert!(bring(fake, api, one, &[]).is_ok());
    assert_eq!(dense_bytes(BufferType::Bf16, &[3, 5]), Some(30));
    assert_eq!(dense_bytes(BufferType::S64, &[3, 0]), Some(0));
}

/// Two devices with two inputs each.
fn inputs(fake: &'static Fake, api: Api) -> Vec<Buffer> {
    let one = |_| Buffer {
        api,
        raw: fake.buffer(&[1], vec![]),
    };
    (0..4).map(one).collect()
}

fn lists(of: &[Buffer]) -> Vec<DeviceInputs<'_>> {
    of.chunks(2)
        .map(|two| DeviceInputs {
            buffers: two.iter().collect(),
        })
        .collect()
}

#[test]
fn an_execution_has_one_list_and_one_event_a_device() {
    let (fake, api) = made();
    fake.outputs.store(3, Ordering::SeqCst);
    let given = inputs(fake, api);
    let started = execute_on(fake, api, &lists(&given), &[]).unwrap();
    let at = |i: usize| given[i].raw as usize;
    let seen = Executed {
        arguments: vec![vec![at(0), at(1)], vec![at(2), at(3)]],
        keep: vec![],
        outputs_were_null: true,
    };
    assert_eq!(*fake.executed.lock().unwrap(), seen);
    let names = |device: &DeviceOutputs| -> Vec<i64> {
        // SAFETY: the plugin's own buffers, alive.
        let name = |b: &Buffer| unsafe { buffer_of(b.raw) }.dims[0];
        device.buffers.iter().map(name).collect()
    };
    let got: Vec<_> = started.outputs.iter().map(names).collect();
    assert_eq!(got, [[0, 1, 2], [10, 11, 12]]);
    // Each device's event is its own.
    assert_eq!(started.done.len(), 2);
    fake.happening(1).finish(None);
    assert_eq!(started.done[0].ready(), Ok(false));
    assert_eq!(started.done[1].ready(), Ok(true));
    // The program took its first input alone.
    let taken: Vec<bool> = given.iter().map(|b| b.is_deleted().unwrap()).collect();
    assert_eq!(taken, [true, false, true, false]);
}

#[test]
fn an_input_that_is_kept_is_named_to_the_plugin() {
    let (fake, api) = made();
    let given = inputs(fake, api);
    let started = execute_on(fake, api, &lists(&given), &[0, 1]).unwrap();
    assert_eq!(fake.executed.lock().unwrap().keep, [0, 1]);
    assert!(started
        .outputs
        .iter()
        .all(|device| device.buffers.is_empty()));
    assert_eq!(given[0].is_deleted(), Ok(false));
}

#[test]
fn an_error_of_an_execution_is_passed_on() {
    let (fake, api) = made();
    fake.outputs.store(1, Ordering::SeqCst);
    fake.fail("PJRT_LoadedExecutable_Execute");
    let given = inputs(fake, api);
    let said = execute_on(fake, api, &lists(&given), &[]).err();
    assert_eq!(said, Some(says_no()));
    assert_eq!(fake.errors_destroyed.load(Ordering::SeqCst), 1);

    // The call went well, and something is missing: this is no refusal, whose code is 0.
    for (name, what) in [
        ("output", "buffer for an output"),
        ("done", "event for a device"),
    ] {
        let (fake, api) = made();
        fake.outputs.store(1, Ordering::SeqCst);
        fake.give_nothing(name);
        let given = inputs(fake, api);
        let said = execute_on(fake, api, &lists(&given), &[]).err().unwrap();
        assert_eq!(said.code, 13);
        assert!(said.message.contains(what), "{said}");
        assert_eq!(fake.buffers_destroyed.load(Ordering::SeqCst), 0);
    }
}

#[test]
fn lists_that_are_no_execution_are_refused_before_any_call() {
    let (fake, api) = made();
    let given = inputs(fake, api);
    let uneven = [
        DeviceInputs {
            buffers: given[..2].iter().collect(),
        },
        DeviceInputs {
            buffers: given[2..3].iter().collect(),
        },
    ];
    let cases = [
        (
            execute_on(fake, api, &lists(&given[..2]), &[]),
            "arguments for 1 devices, and the program runs on 2",
        ),
        (
            execute_on(fake, api, &uneven, &[]),
            "device 1 was given 1 arguments",
        ),
        (
            execute_on(fake, api, &lists(&given), &[1, 2]),
            "argument 2 is to be kept",
        ),
        (
            execute_on(fake, api, &lists(&given), &[-1]),
            "argument -1 is to be kept",
        ),
    ];
    for (said, why) in cases {
        let refused = said.err().expect("a refusal");
        assert_eq!(refused.code, 0);
        assert!(refused.message.contains(why), "{refused}");
    }
    assert!(fake.calls().is_empty());
}

fn event(fake: &'static Fake, api: Api) -> (PjrtEvent, Arc<Happening>) {
    let event = PjrtEvent::of(api, fake.event("an event"));
    let of = fake.events.lock().unwrap().last().unwrap().clone();
    (event, of)
}

const SHORT: Duration = Duration::from_millis(30);
const LONG: Duration = Duration::from_secs(60);

#[test]
fn a_wait_ends_with_its_limit_or_with_the_event() {
    let (fake, api) = made();
    let (event, of) = event(fake, api);
    assert_eq!(event.ready(), Ok(false));
    let begun = Instant::now();
    assert_eq!(event.wait(SHORT), Ok(false));
    assert!(begun.elapsed() >= SHORT);
    // It asked the plugin once whether it is over, and did not ask again and again.
    let asked = |name| fake.calls().iter().filter(|c| **c == name).count();
    assert_eq!(asked("PJRT_Event_IsReady"), 2);
    // The end of the event wakes the waiter. One that nobody woke would still wait when `LONG` has
    // passed.
    let (tell, told) = std::sync::mpsc::channel();
    let waiter = thread::spawn(move || {
        tell.send(event.wait(LONG * 60)).expect("the test listens");
        event
    });
    thread::sleep(SHORT);
    of.finish(None);
    assert_eq!(
        told.recv_timeout(LONG),
        Ok(Ok(true)),
        "nobody woke the waiter"
    );
    let event = waiter.join().unwrap();
    assert_eq!(
        asked("PJRT_Event_OnReady"),
        1,
        "a second wait uses the first callback"
    );
    assert_eq!(event.ready(), Ok(true));
    assert_eq!(event.wait(Duration::ZERO), Ok(true));
    event.destroy().unwrap();
    assert_eq!(fake.events_destroyed.load(Ordering::SeqCst), 1);
}

#[test]
fn a_failed_event_tells_its_error_each_time() {
    let failed = || PjrtError {
        code: 13,
        message: "the chip is lost".into(),
    };
    let how = Some((13, "the chip is lost"));
    // It had failed before anybody asked.
    let (fake, api) = made();
    let (early, of) = event(fake, api);
    of.finish(how);
    assert_eq!(early.ready(), Err(failed()));
    assert_eq!(early.wait(LONG), Err(failed()));
    assert_eq!(fake.errors_destroyed.load(Ordering::SeqCst), 1);
    // It fails while somebody waits.
    let (fake, api) = made();
    let (late, of) = event(fake, api);
    assert_eq!(late.wait(SHORT), Ok(false));
    of.finish(how);
    assert_eq!(late.wait(LONG), Err(failed()));
    assert_eq!(late.ready(), Err(failed()));
    assert_eq!(fake.errors_destroyed.load(Ordering::SeqCst), 1);
}

#[test]
fn a_callback_after_the_event_is_gone_uses_its_own_memory() {
    for destroyed in [true, false] {
        let (fake, api) = made();
        let (event, of) = event(fake, api);
        assert_eq!(event.wait(Duration::ZERO), Ok(false));
        assert_eq!(of.asked(), 1);
        let end = Arc::downgrade(&event.end);
        if destroyed {
            event.destroy().unwrap();
        } else {
            drop(event);
        }
        assert_eq!(
            fake.events_destroyed.load(Ordering::SeqCst),
            usize::from(destroyed)
        );
        assert!(end.upgrade().is_some(), "the callback keeps what it writes");
        of.finish(Some((13, "too late")));
        assert!(end.upgrade().is_none(), "and lets it go");
        assert_eq!(fake.errors_destroyed.load(Ordering::SeqCst), 1);
    }
}

#[test]
fn a_wait_whose_callback_is_refused_says_so() {
    let (fake, api) = made();
    let (event, of) = event(fake, api);
    fake.fail("PJRT_Event_OnReady");
    assert_eq!(event.wait(LONG), Err(says_no()));
    // That was no end of the event.
    assert_eq!(event.ready(), Ok(false));
    of.finish(None);
    assert_eq!(event.wait(LONG), Ok(true));
}

/// A buffer of the plugin with these bytes.
fn filled(fake: &'static Fake, api: Api) -> Buffer {
    let raw = fake.buffer(&[2, 3, 1], (0..24).collect());
    Buffer { api, raw }
}

/// The plugin's copy writes what the last read asked for.
fn write_to_host(fake: &Fake) {
    let (start, size) = *fake.host.lock().unwrap();
    for at in 0..size {
        // SAFETY: the memory of a reading whose event is not over.
        unsafe { (start as *mut u8).add(at).write(u8::try_from(at).unwrap()) };
    }
}

#[test]
fn a_read_back_asks_the_size_and_a_dense_order() {
    let (fake, api) = made();
    let buffer = filled(fake, api);
    let (reading, event) = buffer.read().unwrap();
    assert_eq!(fake.calls(), ["ask the size", "PJRT_Buffer_ToHostBuffer"]);
    assert_eq!(*fake.order.lock().unwrap(), [2, 1, 0]);
    write_to_host(fake);
    fake.happening(0).finish(None);
    assert_eq!(event.wait(LONG), Ok(true));
    assert_eq!(reading.into_bytes().unwrap(), (0..24).collect::<Vec<u8>>());
}

#[test]
fn a_read_back_that_is_not_known_to_have_gone_well_is_an_error() {
    let (fake, api) = made();
    let buffer = filled(fake, api);
    // Nobody saw its end. The memory stays, so the plugin may write it still.
    let (reading, event) = buffer.read().unwrap();
    assert_eq!(event.ready(), Ok(false));
    let early = reading.into_bytes().unwrap_err();
    assert_eq!(early.code, 0);
    assert_eq!(
        early.message,
        "nobody has seen the end of the copy to the host"
    );
    write_to_host(fake);
    // The same when it is dropped.
    let (reading, _event) = buffer.read().unwrap();
    drop(reading);
    write_to_host(fake);
    // It failed.
    let (reading, event) = buffer.read().unwrap();
    fake.happening(2).finish(Some((13, "the link broke")));
    assert!(event.wait(LONG).is_err());
    let failed = reading.into_bytes().unwrap_err();
    assert_eq!(failed.code, 13);
    assert_eq!(
        failed.message,
        "the copy to the host failed: the link broke"
    );
}

#[test]
fn a_read_back_that_does_not_begin_is_an_error() {
    for name in ["ask the size", "PJRT_Buffer_ToHostBuffer"] {
        let (fake, api) = made();
        fake.fail(name);
        assert_eq!(filled(fake, api).read().err(), Some(says_no()), "{name}");
    }
    let (fake, api) = made();
    fake.give_nothing("read");
    assert_eq!(filled(fake, api).read().err().unwrap().code, 13);
}

#[test]
fn an_object_goes_to_another_thread() {
    fn sent<T: Send>() {}
    sent::<Buffer>();
    sent::<PjrtEvent>();
    sent::<PjrtReading>();
    sent::<Started>();
}

#[test]
fn a_dropped_buffer_is_not_destroyed() {
    let (fake, api) = made();
    {
        let _left = filled(fake, api);
    }
    assert_eq!(fake.buffers_destroyed.load(Ordering::SeqCst), 0);
    filled(fake, api).destroy().unwrap();
    assert_eq!(fake.buffers_destroyed.load(Ordering::SeqCst), 1);
}
