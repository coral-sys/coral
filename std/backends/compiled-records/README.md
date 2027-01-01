# coral-backend-compiled-records

## Role
The driver of a compiled device is lent only while every call that ran is written down, so nobody can leave a call out.

The one place that writes the log of a device that runs compiled programs. `DeviceStory` owns the driver, the device's `Log` and the ghost story beside it (`coral_backend_compiled_model::story`). A backend holds a `DeviceStory`, and
no log and no driver of its own. So it can write down no call that its driver did not get, tell of no end that the driver did not tell of, and retire nothing while something runs.

## Trust
No `assume`, no trusted item. It calls the trusted functions `record_op`, `record_saw` and `observe_done` of `coral-runtime-submission`, which ask for no evidence themselves. What makes each call true is in the `requires` of
the function here that makes it, in the words of the driver's own list of calls. Read `src/device_story.rs` for this. What a driver's list says is the driver's promise (`KeepsCalls`), so the type names the driver.

## Entry points
- `device_story::DeviceStory`: the driver is lent by `ask` and `ask_more`; `note_launch`, `note_upload`, `note_read` and `note_saw` write; `tell_end` gives evidence; `retire_all` is a drain's word
- `device_story::DeviceStory::keeps`: the invariant; `lemma_keeps_story` gives `keeps_story`, which `theorem_told_device` asks for
- `device_story::LogBook`: the log and the story, to be read by specifications
- `grows`: how a log and its story grow together, and that a ticket's number names one entry
