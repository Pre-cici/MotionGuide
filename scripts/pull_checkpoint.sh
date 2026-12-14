#!/usr/bin/env bash
set -euo pipefail
usage='Usage: bash scripts/pull_checkpoint.sh [-p PORT] HOST:/path/to/run [DEST_DIR]'
port=()
while getopts ':p:h' opt; do
    case $opt in
        p) [[ $OPTARG =~ ^[1-9][0-9]{0,4}$ ]] && (( OPTARG <= 65535 )) || { echo "$usage" >&2; exit 2; }; port=(-p "$OPTARG") ;;
        h) echo "$usage"; exit 0 ;;
        *) echo "$usage" >&2; exit 2 ;;
    esac
done
shift "$((OPTIND - 1))"
[[ $# -ge 1 && $# -le 2 && $1 == *:/* ]] || { echo "$usage" >&2; exit 2; }
remote=${1%%:*}
src=${1#*:}; src=${src%/}
[[ -n $remote && $remote != -* && -n $src ]] || { echo "$usage" >&2; exit 2; }
id=${src##*/}
dest=${2:-runs/$id}
quoted_src="'${src//\'/\'\\\'\'}'"
mkdir -p "$dest"
lock=$dest/.pull_checkpoint.lock
if ! mkdir "$lock" 2>/dev/null; then
    echo "Download already locked: $lock (remove only after confirming no download is running)" >&2
    exit 1
fi
trap 'rmdir "$lock"' EXIT
sshargs=(-T -o BatchMode=yes -o ConnectTimeout=8 -o ServerAliveInterval=20 -o ServerAliveCountMax=3 ${port[@]+"${port[@]}"})
meta=$(ssh -n "${sshargs[@]}" "$remote" "cd $quoted_src && stat -c %s last.pt && sha256sum last.pt")
size=${meta%%$'\n'*}
hash=${meta#*$'\n'}
expected=${hash%% *}
ssh -n "${sshargs[@]}" "$remote" "cd $quoted_src || exit 1
set --
for f in summary.json run_config.json train.jsonl; do
    if test -f \"\$f\"; then set -- \"\$@\" \"\$f\"; fi
done
if test -d tensorboard; then set -- \"\$@\" tensorboard; fi
tar -cf - -T /dev/null \"\$@\"" | tar -xf - -C "$dest"
verify() { printf '%s  %s\n' "$expected" "$1" | shasum -a 256 -c; }
if [[ -e "$dest/last.pt" ]]; then
    verify "$dest/last.pt"
    exit
fi
part=$dest/last.pt.download
touch "$part"
for attempt in {1..16}; do
    offset=$(wc -c < "$part")
    (( offset <= size )) || exit 1
    (( offset < size )) || break
    printf '[%s] %s: downloading from %s / %s bytes (attempt %s)\n' "$(date -Iseconds)" "$id" "$offset" "$size" "$attempt"
    if ssh -n "${sshargs[@]}" "$remote" "cd $quoted_src && tail -c +$((offset + 1)) last.pt" >> "$part"; then
        (( $(wc -c < "$part") != size )) || break
    fi
    sleep 10
done
(( $(wc -c < "$part") == size ))
verify "$part"
mv -n "$part" "$dest/last.pt"
printf 'Complete: %s/last.pt\n' "$dest"
