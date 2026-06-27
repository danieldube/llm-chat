#!/usr/bin/env bash
set -euo pipefail

LOCAL_PORT="8000"
REMOTE_PORT="8000"
DRY_RUN=false

usage() {
  cat <<'EOF'
Usage:
  scripts/open_runpod_tunnel.sh [--dry-run] [ssh connection...]
  scripts/open_runpod_tunnel.sh [--dry-run] --connection "ssh root@HOST -p PORT -i KEY"

Behavior:
  - If no connection is provided, the script prompts you to paste one.
  - Accepts RunPod style connection strings like:
      ssh root@203.0.113.10 -p 2222 -i ~/.ssh/id_ed25519
  - Opens the tunnel:
      -L 8000:127.0.0.1:8000

Examples:
  scripts/open_runpod_tunnel.sh --connection "ssh root@203.0.113.10 -p 2222 -i ~/.ssh/id_ed25519"
  scripts/open_runpod_tunnel.sh ssh root@203.0.113.10 -p 2222 -i ~/.ssh/id_ed25519
EOF
}

CONNECTION_STRING=""
declare -a CONNECTION_ARGS=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    -h|--help)
      usage
      exit 0
      ;;
    --dry-run)
      DRY_RUN=true
      shift
      ;;
    -c|--connection)
      if [[ $# -lt 2 ]]; then
        echo "error: --connection requires a value" >&2
        exit 1
      fi
      CONNECTION_STRING="$2"
      shift 2
      ;;
    *)
      CONNECTION_ARGS+=("$1")
      shift
      ;;
  esac
done

if [[ -n "$CONNECTION_STRING" && ${#CONNECTION_ARGS[@]} -gt 0 ]]; then
  echo "error: provide either --connection or positional ssh args, not both" >&2
  exit 1
fi

if [[ -n "$CONNECTION_STRING" ]]; then
  # Split user-provided command line into ssh tokens.
  read -r -a CONNECTION_ARGS <<< "$CONNECTION_STRING"
elif [[ ${#CONNECTION_ARGS[@]} -eq 0 ]]; then
  printf "Paste RunPod SSH command: "
  read -r CONNECTION_STRING
  read -r -a CONNECTION_ARGS <<< "$CONNECTION_STRING"
fi

if [[ ${#CONNECTION_ARGS[@]} -eq 0 ]]; then
  echo "error: empty ssh connection input" >&2
  exit 1
fi

if [[ "${CONNECTION_ARGS[0]}" == "ssh" ]]; then
  CONNECTION_ARGS=("${CONNECTION_ARGS[@]:1}")
fi

if [[ ${#CONNECTION_ARGS[@]} -eq 0 ]]; then
  echo "error: missing ssh arguments after 'ssh'" >&2
  exit 1
fi

for i in "${!CONNECTION_ARGS[@]}"; do
  if [[ "${CONNECTION_ARGS[$i]}" == \~/* ]]; then
    CONNECTION_ARGS[$i]="$HOME/${CONNECTION_ARGS[$i]#\~/}"
  fi
done

SSH_COMMAND=(
  ssh
  "${CONNECTION_ARGS[@]}"
  -N
  -L "${LOCAL_PORT}:127.0.0.1:${REMOTE_PORT}"
)

if [[ "$DRY_RUN" == true ]]; then
  printf 'Dry run command:\n'
  printf '  %q' "${SSH_COMMAND[@]}"
  printf '\n'
  exit 0
fi

printf 'Opening tunnel on localhost:%s -> 127.0.0.1:%s\n' "$LOCAL_PORT" "$REMOTE_PORT"
exec "${SSH_COMMAND[@]}"




