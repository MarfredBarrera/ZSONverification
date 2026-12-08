#!/usr/bin/env bash
set -eo pipefail

# shellcheck disable=SC1091
source /opt/apexnav/apexnav-env.sh

for repo in GroundingDINO yolov7; do
    if [ ! -e "${APEX_WS}/${repo}" ]; then
        ln -s "/opt/external/${repo}" "${APEX_WS}/${repo}" 2>/dev/null || true
    fi
done

if [ ! -d "${APEX_WS}/data" ]; then
    echo "warning: ${APEX_WS}/data is not mounted - set APEXNAV_DATA." >&2
fi

exec "$@"
