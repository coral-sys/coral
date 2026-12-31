#!/bin/sh
# In a served binary's place: prints the words it was called with, one a line, and ends. A test starts it through with-server.sh, to hold the
# command line that the script writes against the server's own reading of it (tests/plans/tests/llama/mi210_target.rs).
# with-server.sh --recording takes it, since it names the variable CORAL_RECORD_DIR as a recorder's build does.
printf '%s\n' "$@"
