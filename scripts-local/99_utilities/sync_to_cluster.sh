#!/usr/bin/env bash

set -euo pipefail

: "${LOCAL_DATA_DIR:?Set LOCAL_DATA_DIR to the local data directory}"
: "${REMOTE_PROJECT_DIR:?Set REMOTE_PROJECT_DIR to user@host:/path/to/project}"

rsync -avP --inplace "$LOCAL_DATA_DIR" "$REMOTE_PROJECT_DIR/"
