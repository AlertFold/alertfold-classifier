#!/bin/sh
# Prints the licenses of the Rust libraries that are compiled into the service. The Docker
# image has them in /usr/share/licenses/alertfold-classifier.
#
#   scripts/licenses.sh [TARGET]
set -eu
sources=${CARGO_HOME:-$HOME/.cargo}/registry/src

list=$(cargo tree --locked -e normal --prefix none --no-dedupe \
    ${1:+--target "$1"} -f '{p}|{l}')
echo "$list" | sort -u | while IFS='|' read -r package license; do
    # shellcheck disable=SC2086 # "name v1.2.3", and sometimes "(proc-macro)".
    set -- $package
    case $1 in alertfold-classifier) continue ;; esac
    folder=$(find "$sources" -mindepth 2 -maxdepth 2 -type d -name "$1-${2#v}" | head -1)
    [ -n "$folder" ] || { echo "error: the source of $1 $2 is missing" >&2; exit 1; }
    printf '\n## %s %s (%s)\n' "$1" "$2" "$license"
    texts=$(find "$folder" -maxdepth 1 -type f \( -iname 'licen*' -o -iname 'copying*' \
        -o -iname 'unlicense*' -o -iname 'notice*' -o -iname 'copyright*' \) | sort)
    if [ -z "$texts" ]; then
        printf '\nIt has no file with its license. %s\n' "https://crates.io/crates/$1"
        continue
    fi
    echo "$texts" | while read -r text; do printf '\n'; cat "$text"; printf '\n'; done
done
