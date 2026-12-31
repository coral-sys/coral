# coral-simulated-driver

## Role

The simulated CPU device: verified memory, the kernel table and one kernel run. `tests/simulated-backend` drives it.

## Trust

Assumption `cpu-device`: the kernel table and one kernel run. The memory is verified.

## Entry points

`src/device.rs`: `DeviceMem` (verified device memory), `KernelTable`, `cpu_launch`, `cpu_capture`, `cpu_replay`. Tests: one per refusal in
`src/device/tests.rs`. Rule `submit-records-callsite` names the only files that may call the functions that record.
