#!/usr/bin/env sh
set -eu
cd "$(dirname "$0")"
docker compose version >/dev/null
umask 077
if [ ! -e .env ]; then
  token() { od -An -N32 -tx1 /dev/urandom | tr -d ' \n'; }
  printf 'OMNI_ADMIN_PASSWORD=%s\nOMNI_WORKER_TOKEN=%s\n' "$(token)" "$(token)" > .env
fi
docker compose --env-file .env -f docker-compose.yml up -d --build --wait
echo 'OmniInfer http://127.0.0.1:8080 · sign in as admin with OMNI_ADMIN_PASSWORD in deploy/.env'
