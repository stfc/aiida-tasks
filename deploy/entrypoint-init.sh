#!/bin/sh
# One-shot setup, safe to re-run. Creates the AiiDA profile only when it is absent, then the
# aiida-tasks config, then the compute presets. Required environment is set in docker-compose.yml.
set -eu

PROFILE="${AIIDA_TASKS_PROFILE:-aiida-tasks}"
CONFIG_DIR="${AIIDA_TASKS_CONFIG_DIR:-/config}"
WORK_DIR="${AIIDA_TASKS_WORK_DIR:-/var/lib/aiida-tasks/work}"

mkdir -p "$WORK_DIR"

if verdi profile show "$PROFILE" >/dev/null 2>&1; then
    echo "init: AiiDA profile '$PROFILE' exists, skipping setup"
else
    echo "init: creating AiiDA profile '$PROFILE' (core.psql_dos, RabbitMQ broker)"
    verdi profile setup core.psql_dos \
        --non-interactive \
        --profile-name "$PROFILE" \
        --set-as-default \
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
        --broker core.rabbitmq \
        --broker-protocol amqp \
        --broker-host rabbitmq \
        --broker-port 5672 \
        --broker-username "$RABBITMQ_USER" \
        --broker-password "$RABBITMQ_PASSWORD"
fi

# Idempotent: creates missing files only. Token files are created 0600 and never rotated here.
aiida-tasks init-config --dir "$CONFIG_DIR"

for token in agent.token approver.token; do
    if [ ! -s "$CONFIG_DIR/$token" ]; then
        echo "init: $CONFIG_DIR/$token is missing after init-config" >&2
        exit 1
    fi
    chmod 0600 "$CONFIG_DIR/$token"
done

aiida-tasks compute apply
echo "init: done"
