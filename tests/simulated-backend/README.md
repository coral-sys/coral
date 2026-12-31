# coral-simulated-backend

## Role
The CPU as a device: device memory and a simulated device that runs a launch by its kernel's code digest,
or a captured graph by the calls it kept. It serves tests
and planted runs, never users. Its kernels and their catalog are `tests/cpu-kernels`.

## Entry points
`backend`. The device is `coral-simulated-driver` (`tests/simulated-driver`).

## Trust
The device is plain Rust, as a GPU is its vendor's. `CpuOpener` opens no file, so its `files_in` is `true` and says nothing.
