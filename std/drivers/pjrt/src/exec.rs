//! **Buffers, executions, events and read-backs.**
//!
//! **What the plugin may still read or write is never freed here.** Host memory that a call was
//! given is let go once the plugin says by an event that it has done with it. Where it does not say
//! so, because a call or the event failed, the memory is kept for the rest of the process.
use crate::api::{Api, RawBuffer, RawClient, RawDevice, RawError, RawEvent, RawLoadedExecutable};
use crate::client::{Executable, PjrtClient};
use crate::library::{CallTaken, OnDevice};
use crate::{BufferType, PjrtError};
use std::cell::Cell;
use std::ffi::c_void;
use std::mem::ManuallyDrop;
use std::ptr::null_mut;
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};
use std::time::Duration;

pub mod args;
use args::{
    BufferDestroy, BufferDimensions, BufferFromHostBuffer, BufferIsDeleted, BufferReadyEvent,
    BufferToHostBuffer, EventDestroy, EventError, EventIsReady, EventOnReady, ExecuteOptions,
    LoadedExecutableExecute, MemoryLayout, IMMUTABLE_UNTIL_TRANSFER_COMPLETES, TILED,
};

/// One buffer on one device.
pub struct Buffer {
    pub(crate) api: Api,
    pub(crate) raw: *mut RawBuffer,
}

// SAFETY: the header ties no object to the thread that made it, and names no call that only one thread
// may make. XLA's `pjrt_client.h` calls its class of buffers, which is what the object holds, thread-safe.
unsafe impl Send for Buffer {}

/// Something that ends: an execution on one device, or a copy.
pub struct PjrtEvent {
    api: Api,
    raw: *mut RawEvent,
    end: Arc<End>,
    /// Whether the plugin was asked to call when it is over.
    asked: Cell<bool>,
}

// SAFETY: the header ties no event to a thread: `PJRT_Event_Await` "blocks the calling thread", whichever
// that is, and `PJRT_Event_OnReady` lets the plugin call from a thread of its own. What the callback
// shares with this object is `End` alone, behind a lock.
unsafe impl Send for PjrtEvent {}

/// Host memory that a read-back fills. If it is dropped before the copy is over, the memory is kept
/// for the rest of the process.
pub struct PjrtReading {
    memory: ManuallyDrop<Vec<u8>>,
    /// The end of the copy, as its event tells it.
    end: Arc<End>,
}

/// The buffers that one device gives, in the program's order.
pub type DeviceOutputs = OnDevice<Buffer>;

/// The buffers that one device gets, in the program's order.
pub type DeviceInputs<'a> = OnDevice<&'a Buffer>;

/// An execution that the plugin took.
pub type Started = CallTaken<Buffer, PjrtEvent>;

/// The plugin said that a call went well, and did not give what the header promises. Its code is
/// `PJRT_Error_Code_INTERNAL`, because the plugin was called.
fn broken(what: &str) -> PjrtError {
    PjrtError {
        code: 13,
        message: format!("the plugin said that the call went well, and gave no {what}"),
    }
}

/// The bytes of one element.
fn element_bytes(element: BufferType) -> usize {
    match element {
        BufferType::Pred | BufferType::S8 | BufferType::U8 | BufferType::F8E4M3Fn => 1,
        BufferType::U16 | BufferType::F16 | BufferType::Bf16 => 2,
        BufferType::S32 | BufferType::U32 | BufferType::F32 => 4,
        BufferType::S64 => 8,
    }
}

/// The bytes of a dense array. `None`: a length below 0, or more bytes than the number holds.
fn dense_bytes(element: BufferType, dims: &[i64]) -> Option<usize> {
    dims.iter().try_fold(element_bytes(element), |n, dim| {
        n.checked_mul(usize::try_from(*dim).ok()?)
    })
}

/// Host bytes that the plugin may still read.
struct Lent {
    api: Api,
    bytes: Arc<Vec<u8>>,
}

/// The plugin has done with the bytes of a [`Lent`].
///
/// # Safety
/// `lent` is a `Box<Lent>` as a raw pointer that this call takes, and `error` is null or an error
/// object that it takes.
unsafe extern "C" fn give_back(error: *mut RawError, lent: *mut c_void) {
    // SAFETY: the caller's contract. The plugin calls once.
    let Lent { api, bytes } = *unsafe { Box::from_raw(lent.cast::<Lent>()) };
    // SAFETY: the header gives the error object to the callback.
    match unsafe { api.outcome(error) } {
        Ok(()) => drop(bytes),
        // A copy that failed does not say who still reads.
        Err(_) => std::mem::forget(bytes),
    }
}

impl Buffer {
    /// Brings `bytes`, dense and the last length running fastest, to the device at place `device`
    /// of the client's list. It keeps `bytes` until the plugin has done with them, and returns
    /// before.
    pub(crate) fn from_host(
        client: &PjrtClient,
        device: usize,
        bytes: Arc<Vec<u8>>,
        element: BufferType,
        dims: &[i64],
    ) -> Result<Buffer, PjrtError> {
        let Some(at) = client.devices.get(device) else {
            return Err(PjrtError::refused(format!(
                "a buffer for device {device}, and the client has {}",
                client.devices.len()
            )));
        };
        // SAFETY: the client is alive, and the device is its own.
        unsafe { Buffer::bring(client.api, client.raw, *at, bytes, element, dims) }
    }

    /// [`from_host`](Self::from_host) by the plugin's own objects.
    ///
    /// # Safety
    /// `client` is a live client of `api`'s plugin, and `device` is one that it may address.
    unsafe fn bring(
        api: Api,
        client: *mut RawClient,
        device: *mut RawDevice,
        bytes: Arc<Vec<u8>>,
        element: BufferType,
        dims: &[i64],
    ) -> Result<Buffer, PjrtError> {
        if dense_bytes(element, dims) != Some(bytes.len()) {
            return Err(PjrtError::refused(format!(
                "{} bytes were given for {element:?} elements of the lengths {dims:?}",
                bytes.len()
            )));
        }
        let mut call = BufferFromHostBuffer::new();
        call.client = client;
        call.data = bytes.as_ptr().cast();
        call.r#type = element as i32;
        call.dims = dims.as_ptr();
        call.num_dims = dims.len();
        call.host_buffer_semantics = IMMUTABLE_UNTIL_TRANSFER_COMPLETES;
        call.device = device;
        // From here on the bytes are let go by `give_back` alone. Every early return keeps them.
        let lent = Box::into_raw(Box::new(Lent { api, bytes }));
        // SAFETY: `dims` outlives the call, and `data` lives until `give_back`. No strides and no layout
        // mean dense, the last length running fastest.
        unsafe { api.call(&mut call)? };
        if call.buffer.is_null() {
            return Err(broken("buffer"));
        }
        // It says that the plugin reads the host's memory no more. The bytes may still be on their
        // way, or lost: whether they came is told by `arrival` alone.
        let host_memory_free = call.done_with_host_buffer;
        if host_memory_free.is_null() {
            return Err(broken("event for the end of its use of the host's memory"));
        }
        let mut then = EventOnReady::new();
        then.event = host_memory_free;
        then.callback = Some(give_back);
        then.user_arg = lent.cast();
        // SAFETY: the event is alive, and `give_back` gets the box that it takes. `lent` is not used here
        // again: the call may have run it already.
        unsafe { api.call(&mut then)? };
        let mut free = EventDestroy::new();
        free.event = host_memory_free;
        // SAFETY: nobody else has the event. A callback that waits is called all the same: XLA's own client
        // of this interface frees the event here too.
        unsafe { api.call(&mut free)? };
        Ok(Buffer {
            api,
            raw: call.buffer,
        })
    }

    /// **The event of its arrival**: over when the buffer holds its bytes on the device, and failed
    /// when it never will. Ask before an execution takes the buffer for good: of a buffer that is
    /// gone the plugin tells a failure at once. That the host's memory is free again is no sign of
    /// it.
    pub(crate) fn arrival(&self) -> Result<PjrtEvent, PjrtError> {
        let mut call = BufferReadyEvent::new();
        call.buffer = self.raw;
        // SAFETY: the object is alive: `destroy` alone frees it, and takes `self`.
        unsafe { self.api.call(&mut call)? };
        if call.event.is_null() {
            return Err(broken("event for the arrival of a buffer"));
        }
        Ok(PjrtEvent::of(self.api, call.event))
    }

    /// Whether the plugin has taken its memory: an execution was given it for good, or it was
    /// deleted.
    #[cfg_attr(
        not(test),
        allow(
            dead_code,
            reason = "the smoke run and the tests ask it, no server does"
        )
    )]
    pub(crate) fn is_deleted(&self) -> Result<bool, PjrtError> {
        let mut call = BufferIsDeleted::new();
        call.buffer = self.raw;
        // SAFETY: the object is alive: `destroy` alone frees it, and takes `self`.
        unsafe { self.api.call(&mut call)? };
        Ok(call.is_deleted)
    }

    /// Begins to copy it to the host. The buffer may be given to an execution for good, or
    /// destroyed, while the copy runs: the plugin has them wait for it on the device, and the copy
    /// brings what the buffer held (seen with libtpu 0.0.55; the header promises it of a destroyed
    /// buffer alone).
    pub(crate) fn read(&self) -> Result<(PjrtReading, PjrtEvent), PjrtError> {
        let mut shape = BufferDimensions::new();
        shape.buffer = self.raw;
        // SAFETY: the object is alive.
        unsafe { self.api.call(&mut shape)? };
        // Without a layout the plugin would write in the order that the device has.
        let mut order: Vec<i64> = Vec::with_capacity(shape.num_dims);
        order.extend((0i64..).take(shape.num_dims));
        order.reverse();
        let mut layout = MemoryLayout::new();
        layout.r#type = TILED;
        layout.value.minor_to_major = order.as_ptr();
        layout.value.minor_to_major_size = order.len();

        let mut size = BufferToHostBuffer::new();
        size.src = self.raw;
        size.host_layout = &raw mut layout;
        // SAFETY: the object is alive, `layout` and `order` outlive the call, and it writes nothing
        // without a `dst`.
        unsafe { self.api.call(&mut size)? };

        // Never freed by an early return: only `into_bytes` takes it out.
        let mut memory = ManuallyDrop::new(vec![0u8; size.dst_size]);
        let mut call = BufferToHostBuffer::new();
        call.src = self.raw;
        call.host_layout = &raw mut layout;
        call.dst = memory.as_mut_ptr().cast();
        call.dst_size = memory.len();
        // SAFETY: as above, and `dst` has `dst_size` bytes that nobody touches before the copy's end.
        unsafe { self.api.call(&mut call)? };
        if call.event.is_null() {
            return Err(broken("event for the end of the copy"));
        }
        let event = PjrtEvent::of(self.api, call.event);
        let end = event.end.clone();
        Ok((PjrtReading { memory, end }, event))
    }

    /// Destroys it, and gives its memory back.
    pub(crate) fn destroy(self) -> Result<(), PjrtError> {
        let mut call = BufferDestroy::new();
        call.buffer = self.raw;
        // SAFETY: the object is alive, and nobody has it after this. The device's memory goes back when
        // "all async operations using the buffer have completed" (`PJRT_Buffer_Delete`).
        unsafe { self.api.call(&mut call) }
    }
}

impl PjrtReading {
    /// The bytes, dense and the last length running fastest. An error, and the memory is kept, when
    /// the copy failed or nobody has seen its event's end.
    pub(crate) fn into_bytes(self) -> Result<Vec<u8>, PjrtError> {
        let how = self.end.how().clone();
        match how {
            Some(Ok(())) => Ok(ManuallyDrop::into_inner(self.memory)),
            Some(Err(e)) => Err(PjrtError {
                code: e.code,
                message: format!("the copy to the host failed: {}", e.message),
            }),
            None => Err(PjrtError::refused(
                "nobody has seen the end of the copy to the host",
            )),
        }
    }
}

/// How something ended, once that is known: what an event's callback and those who wait share.
struct End {
    api: Api,
    how: Mutex<Option<Result<(), PjrtError>>>,
    known: Condvar,
}

impl End {
    fn how(&self) -> MutexGuard<'_, Option<Result<(), PjrtError>>> {
        self.how.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// The first word stays.
    fn set(&self, how: Result<(), PjrtError>) {
        self.how().get_or_insert(how);
        self.known.notify_all();
    }
}

/// An event is over.
///
/// # Safety
/// `end` is an `Arc<End>` as a raw pointer that this call takes, and `error` is null or an error
/// object that it takes.
unsafe extern "C" fn on_end(error: *mut RawError, end: *mut c_void) {
    // SAFETY: the caller's contract. The plugin calls once. The event itself may be gone; this is not.
    let end = unsafe { Arc::from_raw(end.cast_const().cast::<End>()) };
    // SAFETY: the header gives the error object to the callback.
    end.set(unsafe { end.api.outcome(error) });
}

impl PjrtEvent {
    /// The event `raw`, which is nobody else's.
    fn of(api: Api, raw: *mut RawEvent) -> PjrtEvent {
        let end = End {
            api,
            how: Mutex::new(None),
            known: Condvar::new(),
        };
        PjrtEvent {
            api,
            raw,
            end: Arc::new(end),
            asked: Cell::new(false),
        }
    }

    /// Whether it is over, and its error if it failed.
    pub(crate) fn ready(&self) -> Result<bool, PjrtError> {
        if let Some(how) = &*self.end.how() {
            return how.clone().map(|()| true);
        }
        let mut call = EventIsReady::new();
        call.event = self.raw;
        // SAFETY: the event is alive: `destroy` alone frees it, and takes `self`.
        unsafe { self.api.call(&mut call)? };
        if !call.is_ready {
            return Ok(false);
        }
        let mut error = EventError::new();
        error.event = self.raw;
        // SAFETY: as above, and the event is over, which this call asks for.
        let how = unsafe { self.api.call(&mut error) };
        self.end.set(how.clone());
        how.map(|()| true)
    }

    /// Waits for it, for `limit` at most. `false`: the limit passed first.
    pub(crate) fn wait(&self, limit: Duration) -> Result<bool, PjrtError> {
        if self.ready()? {
            return Ok(true);
        }
        if !self.asked.get() {
            let mut then = EventOnReady::new();
            then.event = self.raw;
            then.callback = Some(on_end);
            then.user_arg = Arc::into_raw(self.end.clone()).cast_mut().cast();
            // SAFETY: the event is alive, and `on_end` gets the count that it takes. If the call fails, the
            // count is never given back, because the plugin may have kept the callback.
            unsafe { self.api.call(&mut then)? };
            self.asked.set(true);
        }
        let (how, _) = self
            .end
            .known
            .wait_timeout_while(self.end.how(), limit, |how| how.is_none())
            .unwrap_or_else(PoisonError::into_inner);
        match &*how {
            Some(how) => how.clone().map(|()| true),
            None => Ok(false),
        }
    }

    /// Destroys it.
    pub(crate) fn destroy(self) -> Result<(), PjrtError> {
        let mut call = EventDestroy::new();
        call.event = self.raw;
        // SAFETY: the event is alive, and nobody has it after this. A callback that waits has its own
        // count of `end`.
        unsafe { self.api.call(&mut call) }
    }
}

impl Executable {
    /// Executes it once on all of its devices. The program itself says which inputs it takes for
    /// good. `keep` are the places of inputs that it may not take in this call.
    ///
    /// **It does not say whether the inputs are the program's.** The plugin takes one of other
    /// lengths or of another element type when its padded size on the device is the same (libtpu
    /// 0.0.55 took 8 `S32` for 4, and `F32` for `S32`), and the program then reads what lies there.
    /// This crate cannot refuse it, for the plugin does not tell what a program takes. So the
    /// caller compares each input's element and lengths with the program's before the call.
    pub(crate) fn execute(
        &self,
        inputs: &[DeviceInputs<'_>],
        keep: &[i64],
    ) -> Result<Started, PjrtError> {
        let shape = (self.devices.len(), self.outputs.len());
        // SAFETY: the program is alive, and this is what the plugin told of it.
        unsafe { run(self.api, self.raw, shape, inputs, keep) }
    }
}

/// [`Executable::execute`] by the plugin's own objects.
///
/// # Safety
/// `executable` is a live program of `api`'s plugin that runs on `devices` devices and gives
/// `outputs` buffers on each.
unsafe fn run(
    api: Api,
    executable: *mut RawLoadedExecutable,
    (devices, outputs): (usize, usize),
    inputs: &[DeviceInputs<'_>],
    keep: &[i64],
) -> Result<Started, PjrtError> {
    if inputs.len() != devices {
        return Err(PjrtError::refused(format!(
            "arguments for {} devices, and the program runs on {devices}",
            inputs.len()
        )));
    }
    // The call is told one number of arguments for all devices, and reads as many from each list.
    let count = inputs.first().map_or(0, |first| first.buffers.len());
    if let Some(at) = inputs.iter().position(|i| i.buffers.len() != count) {
        return Err(PjrtError::refused(format!(
            "device {at} was given {} arguments, and device 0 was given {count}",
            inputs[at].buffers.len()
        )));
    }
    let known = |place: &i64| usize::try_from(*place).is_ok_and(|place| place < count);
    if let Some(place) = keep.iter().find(|place| !known(place)) {
        return Err(PjrtError::refused(format!(
            "argument {place} is to be kept, and there are {count}"
        )));
    }

    let arguments: Vec<Vec<*mut RawBuffer>> = inputs
        .iter()
        .map(|device| device.buffers.iter().map(|buffer| buffer.raw).collect())
        .collect();
    let argument_lists: Vec<*const *mut RawBuffer> = arguments.iter().map(Vec::as_ptr).collect();
    let mut made: Vec<Vec<*mut RawBuffer>> = vec![vec![null_mut(); outputs]; inputs.len()];
    let output_lists: Vec<*mut *mut RawBuffer> = made.iter_mut().map(Vec::as_mut_ptr).collect();
    let mut done: Vec<*mut RawEvent> = vec![null_mut(); inputs.len()];

    let mut options = ExecuteOptions::new();
    options.non_donatable_input_indices = keep.as_ptr();
    options.num_non_donatable_input_indices = keep.len();
    let mut call = LoadedExecutableExecute::new();
    call.executable = executable;
    call.options = &raw mut options;
    call.argument_lists = argument_lists.as_ptr();
    call.num_devices = inputs.len();
    call.num_args = count;
    call.output_lists = output_lists.as_ptr();
    call.device_complete_events = done.as_mut_ptr();
    // SAFETY: the program and the buffers are alive. Every list has a place for each device, each inner one
    // for each argument or output, and all of them, with `options` and `keep`, outlive the call, which is
    // as long as the header asks.
    unsafe { api.call(&mut call)? };

    if made.iter().flatten().any(|raw| raw.is_null()) {
        return Err(broken("buffer for an output"));
    }
    if done.iter().any(|raw| raw.is_null()) {
        return Err(broken("event for a device"));
    }
    let outputs = made.into_iter().map(|device| DeviceOutputs {
        buffers: device.into_iter().map(|raw| Buffer { api, raw }).collect(),
    });
    Ok(Started {
        outputs: outputs.collect(),
        done: done
            .into_iter()
            .map(|raw| PjrtEvent::of(api, raw))
            .collect(),
    })
}

#[cfg(test)]
mod tests;
