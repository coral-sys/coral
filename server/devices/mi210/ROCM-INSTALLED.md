# Starting the server on a machine with ROCm installed

ROCm's runtime looks for a profiling library, `libhsa-amd-aqlprofile64.so.1` (or without the `.1`), wherever the system's loader finds it, and RCCL, on
two GPUs, for `libhsa-runtime64.so`, `libnccl-net.so` and `librccl-profiler.so`. No pin covers what they would find, so the
server refuses to start while the loader would find one, and names the file. A machine whose ROCm packages registered their
folder with the loader (a file in `/etc/ld.so.conf.d`) cannot start the server without this step: hide the loader's list from
the server alone, in a mount of its own; the system's libraries are then found in their own folders.

    unshare --user --map-root-user --mount sh -c 'mount --bind /dev/null /etc/ld.so.cache && exec coral serve mi210 ...'

The server then sees itself as user 0; outside the mount it is the same user as before. A file in the loader's own folders
(`/usr/lib64` and the like) is hidden the same way, with its own path in the place of `/etc/ld.so.cache`. A container without
these files does as well.
