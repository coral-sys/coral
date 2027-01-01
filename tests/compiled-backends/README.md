# coral-compiled-backends

## Role
A backend of a few lines, of one chip and one program, over the promises of the driver. It shows that the promises are enough for a right story (`coral_backend_compiled_model::story`), and
that a backend that lies has none: each planted fault is one line of it.

## Trust
No `assume`, no trusted item. The driver is a type parameter, so its promises are premises here.

## Entry points
- `small::SmallDevice`: the backend, over `coral_backend_compiled_records::device_story::DeviceStory`, with its planted faults
