#!/usr/bin/env bash

set -euo pipefail

: "${REMOTE_DATA_DIR:?Set REMOTE_DATA_DIR to user@host:/path/to/project/data}"
: "${LOCAL_PROJECT_DIR:?Set LOCAL_PROJECT_DIR to the local project directory}"

rsync -avz --info=progress2 "$REMOTE_DATA_DIR/" "$LOCAL_PROJECT_DIR/data/"
