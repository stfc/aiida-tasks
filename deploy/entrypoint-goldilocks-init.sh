#!/bin/sh
# One-shot, runs as root before goldilocks starts (goldilocks-init in docker-compose.goldilocks.yml). Copies the
# aiida-tasks tokens into goldilocks' own home volume at mode 0600, owned by the goldilocks user. The source
# (aiida_config) is only read, never chmod'ed. Safe to re-run: tokens are not rotated here.
set -eu

USER_NAME=goldilocks
SRC=/aiida-config
CFG_DIR=/home/goldilocks/.config/goldilocks

mkdir -p "$CFG_DIR"
chown "$USER_NAME:$USER_NAME" /home/goldilocks/.config "$CFG_DIR"

for role in agent approver; do
    if [ ! -s "$SRC/$role.token" ]; then
        echo "goldilocks-init: $SRC/$role.token is missing; the aiida-tasks init must finish first" >&2
        exit 1
    fi
    install -m 0600 -o "$USER_NAME" -g "$USER_NAME" "$SRC/$role.token" "$CFG_DIR/aiida-$role.token"
done

CFG="$CFG_DIR/config.toml"
if [ ! -f "$CFG" ] || ! grep -q '^\[aiida_tasks\]' "$CFG"; then
    if [ -s "$CFG" ]; then
        printf '\n' >> "$CFG"
    fi
    cat /init/aiida-tasks.toml >> "$CFG"
fi
chown "$USER_NAME:$USER_NAME" "$CFG"
chmod 0600 "$CFG"

echo "goldilocks-init: tokens and aiida-tasks config ready in $CFG_DIR"
