#!/bin/sh
set -eu

[ "$#" -eq 1 ] || { echo "usage: $0 STUDENT_ID" >&2; exit 2; }
case "$1" in
  *[!A-Za-z0-9_-]*|'') echo "invalid student id" >&2; exit 2 ;;
esac

root=$(CDPATH= cd -- "$(dirname -- "$0")/../.." && pwd)
cd "$root"

[ -f nanoinfer/student/engine.cc ] || {
  echo "missing nanoinfer/student/engine.cc" >&2
  exit 1
}

archive="$root/handin-lab4-$1.tgz"
if [ -e "$archive" ] || [ -L "$archive" ]; then
  echo "archive exists: $archive (rename it before packaging again)" >&2
  exit 1
fi

COPYFILE_DISABLE=1 tar --exclude='.DS_Store' --exclude='__pycache__' --exclude='.git' \
  --exclude='*.pyc' --exclude='*.o' --exclude='*.a' \
  --exclude='*.so' --exclude='*.dylib' --exclude='*.tgz' \
  -czf "$archive" nanoinfer/student

printf 'Created %s\n' "$archive"