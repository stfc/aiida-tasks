#!/bin/sh
# One-shot setup, safe to re-run. Creates the AiiDA profile only when it is absent, then the
# aiida-tasks config, then the compute presets. Required environment is set in docker-compose.yml.
set -eu

PROFILE="${AIIDA_TASKS_PROFILE:-aiida-tasks}"
CONFIG_DIR="${AIIDA_TASKS_CONFIG_DIR:-/config}"
WORK_DIR="${AIIDA_TASKS_WORK_DIR:-/var/lib/aiida-tasks/work}"

# verdi echoes its arguments and settings, so a password can reach the log. Its output is dropped; on failure
# only a generic line is printed.
run_quiet() {
    label="$1"
    shift
    "$@" >/dev/null 2>&1 || {
        status=$?
        echo "init: $label failed (exit $status); its output is hidden because it can contain secrets" >&2
        exit 1
    }
    echo "init: $label done"
}

mkdir -p "$WORK_DIR"

if verdi profile show "$PROFILE" >/dev/null 2>&1; then
    echo "init: AiiDA profile '$PROFILE' exists, skipping setup"
else
    echo "init: creating AiiDA profile '$PROFILE' (core.psql_dos, RabbitMQ broker)"
    run_quiet "profile setup" verdi profile setup core.psql_dos \
        --non-interactive \
        --profile-name "$PROFILE" \
        --set-as-default \
        --email "${AIIDA_USER_EMAIL:-aiida-tasks@localhost}" \
        --first-name "${AIIDA_USER_FIRST_NAME:-Service}" \
        --last-name "${AIIDA_USER_LAST_NAME:-Account}" \
        --institution "${AIIDA_USER_INSTITUTION:-aiida-tasks}" \
        --database-engine postgresql_psycopg \
        --database-hostname postgres \
        --database-port 5432 \
        --database-username aiida \
        --database-password "$POSTGRES_PASSWORD" \
        --database-name aiida \
        --repository-uri file:///var/lib/aiida-repo \
        --broker none
fi

# aiida-core 2.9 sets the RabbitMQ settings here, not in profile setup. Idempotent; fails if the broker is unreachable.
run_quiet "broker configuration" verdi -p "$PROFILE" profile configure-broker core.rabbitmq \
    --non-interactive \
    --broker-protocol amqp \
    --broker-host rabbitmq \
    --broker-port 5672 \
    --broker-virtual-host "" \
    --broker-username "$RABBITMQ_USER" \
    --broker-password "$RABBITMQ_PASSWORD"

# Idempotent: creates missing files only. The agent token file is created 0600 and never rotated here.
aiida-tasks init-config --dir "$CONFIG_DIR"

if [ ! -s "$CONFIG_DIR/agent.token" ]; then
    echo "init: $CONFIG_DIR/agent.token is missing after init-config" >&2
    exit 1
fi
chmod 0600 "$CONFIG_DIR/agent.token"

# The approver token is never generated here: an init log is readable by anyone who can read container logs, and
# the token authorises approvals. A config without a real hash keeps the all-zero placeholder, which no token
# matches, so nothing can approve until the operator runs `aiida-tasks approver-token` in a terminal.
if grep -Eq '^approver_token_sha256: *"?[0-9a-f]{64}"?' "$CONFIG_DIR/config.yaml" \
    && ! grep -Eq '^approver_token_sha256: *"?0{64}"?' "$CONFIG_DIR/config.yaml"; then
    echo "init: approver token hash present in config.yaml, skipping"
else
    echo "init: no approver token is set, so nothing can be approved yet. Create one in a terminal:"
    echo "init:   docker compose -f deploy/docker-compose.yml run --rm -it service aiida-tasks approver-token --config $CONFIG_DIR/config.yaml"
    echo "init: then restart the service."
fi

aiida-tasks compute apply

# The dft.* tasks pin this SSSP family (PSEUDO_FAMILY in tasks/qe_common.py). Installed once, from the Materials
# Cloud Archive. A failed download is not fatal: only the dft.* tasks need it, and they show as unavailable
# (pseudo_family_missing) until the install succeeds. Re-run init or the command below to retry.
SSSP_LABEL="SSSP/1.3/PBEsol/efficiency"
if AIIDA_PROFILE="$PROFILE" aiida-pseudo list 2>/dev/null | grep -qF "$SSSP_LABEL"; then
    echo "init: pseudo family '$SSSP_LABEL' exists, skipping install"
elif AIIDA_PROFILE="$PROFILE" aiida-pseudo install sssp -v 1.3 -x PBEsol -p efficiency >/dev/null 2>&1; then
    echo "init: pseudo family '$SSSP_LABEL' installed"
else
    echo "init: WARNING: could not install '$SSSP_LABEL' (network?); the dft.* tasks stay unavailable." >&2
    echo "init: retry with: aiida-pseudo install sssp -v 1.3 -x PBEsol -p efficiency" >&2
fi
echo "init: done"
