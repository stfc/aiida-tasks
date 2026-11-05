#!/bin/bash
# Runs the xraylarch-bundled FEFF 8.5L (feff8l.sh) under bash. Installed as /usr/local/bin/feff8l-wrapper by the
# Dockerfiles, which substitute the larch bin/linux64 directory for the LARCH_BIN value below at build time.
# The larch `feff8l` console script is not used: it deletes the log*.dat files aiida-feff reads and always exits 0.
# feff8l.sh needs bash (it reads ${BASH_SOURCE[0]}). It takes no arguments and runs in the current folder.
LARCH_BIN="__LARCH_BIN__"
export PATH="$LARCH_BIN:$PATH"
export LD_LIBRARY_PATH="$LARCH_BIN${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
exec bash "$LARCH_BIN/feff8l.sh" "$@"
