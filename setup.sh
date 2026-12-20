#!/bin/bash
set -eu
umask 077
if [ ! -e .env ]; then
  for key in POSTGRES_PASSWORD ADMIN_PASSWORD WEB_SECRET; do
    echo "$key=$(openssl rand -hex 20)"
  done > .env
fi
mkdir -p state
