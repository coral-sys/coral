# A driver that Coral was not tested on

`coral serve <target> <dir> <address> --allow-untested-driver ..` lets a server start on another build of NVIDIA's driver.
**Such a run is outside Coral's guarantee: nothing is claimed of it.** The option takes no value, is off unless it stands on
the command line of that start, and no environment variable or file of Coral gives it. Only the H100's targets know it.

*What still refuses the start, before any of the driver's code runs:*
- the version is on the list and a file has another SHA-256: a listed build is held to the list with the option too
- the version cannot be read, or is below 580, the least that NVIDIA supports for programs of CUDA 13
- one of the driver's files is missing (`libcuda.so.1`, `libnvidia-ptxjitcompiler.so.1`, `libnvidia-gpucomp.so.<version>`,
  `libnvidia-nvvm70.so.4`, `libnvidia-ml.so.1`), or is of another version than the driver
- `libcuda.so.1` names a library `libnvidia-*` that nobody has looked at

Everything else is checked as without the option: the kernels, cuBLASLt and its recorded choices, NCCL, the checkpoint, the
architecture, the memory, the variables and the captured graphs.

*What the server says:* in its first line, that the run is outside the guarantee; once the GPUs are open, the path and
SHA-256 of each of the driver's files, which a report of a fault should quote; in `GET /health`, the fields `driver` and
`warning`; and in the first line of the record log. On a build that is on the list the option changes nothing, and the first
line says so. It is not refused there, so that one command line serves a group of machines with different drivers.

*Limits.* `libnvidia-ptxjitcompiler.so.1` and `libnvidia-ml.so.1` do not tell the start their version: it goes by the name
of the file that the link leads to. `libnvidia-nvvm70.so.4` has no version in its name either, so it must be the very file
of the tested build. NVIDIA's packages from 590 on name one more library, `libnvidia-tileiras.so`; the start says so.
**If a driver loads that one at the start, or one that its bytes do not name, the start is refused, but that library's
code has run by then.** No untested driver was opened on a card by us.
