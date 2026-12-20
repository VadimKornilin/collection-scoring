#!/bin/bash
set -eu
case "$1" in
  champion|previous) ;;
  *) exit 2 ;;
esac
MODEL_ALIAS="$1" docker compose up -d --no-deps --force-recreate api
.venv/bin/python smoke.py
