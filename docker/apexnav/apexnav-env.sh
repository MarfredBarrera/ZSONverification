# shellcheck shell=bash

export APEX_WS=/workspace/ApexNav
export APEX_CORE_VENV=${APEX_CORE_VENV:-/opt/venv/apexnav}
export APEX_VLM_ENV=${APEX_VLM_ENV:-/opt/conda/envs/apexnav_vlm}

if [ -z "${APEX_BASE_PATH:-}" ]; then
    export APEX_BASE_PATH="$PATH"
fi

export PYTHONPATH="${APEX_WS}:${PYTHONPATH}"
export APEX_ROS_PYTHONPATH="$PYTHONPATH"

use_core() {
    export PATH="${APEX_CORE_VENV}/bin:${APEX_BASE_PATH}"
    export VIRTUAL_ENV="${APEX_CORE_VENV}"
    export PYTHONPATH="${APEX_ROS_PYTHONPATH}"
    export APEX_ENV=core
}

use_vlm() {
    export PATH="${APEX_VLM_ENV}/bin:${APEX_BASE_PATH}"
    unset VIRTUAL_ENV
    export PYTHONPATH="${APEX_WS}"
    export APEX_ENV=vlm
}

use_core

if [ -n "${PS1:-}" ]; then
    PS1='[apexnav:${APEX_ENV}] \w\$ '
fi
