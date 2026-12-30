#!/usr/bin/env bash
# Install the standalone dashboard on the GPU host without restarting inference.
set -euo pipefail

HOST="${ASM_GPU_HOST:-ai.home.arpa}"
USER_NAME="${ASM_SSH_USER:-bot}"
SSH_KEY="${ASM_SSH_KEY:-/home/davidroth/.ssh/id_rsa}"
SRC="$(cd "$(dirname "$0")" && pwd)"
REMOTE_ROOT="/home/bot/.local/llm-dashboard"

ssh_cmd() {
  ssh -o BatchMode=yes -o ConnectTimeout=10 -i "$SSH_KEY" "${USER_NAME}@${HOST}" "$@"
}

api_pid_before="$(ssh_cmd 'pgrep -u "$USER" -x inference-api')"
worker_pid_before="$(ssh_cmd "ps --ppid '$api_pid_before' -o pid= | awk 'NR==1 {print \$1}'")"

ssh_cmd "mkdir -p '$REMOTE_ROOT/releases'"
release="$(ssh_cmd "mktemp -d '$REMOTE_ROOT/releases/dashboard.XXXXXXXX'")"
tar -C "$SRC" --exclude '.linux-target' --exclude 'backend/target' --exclude '__pycache__' --exclude 'tests' -cf - \
  backend public README.md CONTRACT.md run | ssh_cmd "tar -C '$release' -xf -"
ssh_cmd "export CARGO_HOME=\"\$HOME/.local/llm-api/cargo\" RUSTUP_HOME=\"\$HOME/.local/llm-api/rustup\"; \
  cd '$release/backend' && cargo build --release --locked && cp target/release/llm-dashboard '$release/llm-dashboard'"
ssh_cmd "chmod 700 '$release/run' '$release/llm-dashboard' && ln -sfn '$release' '$REMOTE_ROOT/current'"

ssh_cmd "cat > '$REMOTE_ROOT/run' << 'EOF'
#!/bin/sh
set -eu
cd \"\$HOME/.local/llm-dashboard/current\"
export DASHBOARD_ROOT=\"\$HOME/.local/llm-dashboard/current\"
exec ./run
EOF
chmod 700 '$REMOTE_ROOT/run'"

ssh_cmd 'crontab -l > /tmp/llm-dashboard.cron'
ssh_cmd 'grep -q "llm-dashboard/run" /tmp/llm-dashboard.cron || {
  printf "%s\n" "@reboot /usr/bin/flock -n -F /home/bot/.local/llm-dashboard/service.lock /usr/bin/systemd-cat -t llm-dashboard /home/bot/.local/llm-dashboard/run" >> /tmp/llm-dashboard.cron
  printf "%s\n" "* * * * * /usr/bin/flock -n -F /home/bot/.local/llm-dashboard/service.lock /usr/bin/systemd-cat -t llm-dashboard /home/bot/.local/llm-dashboard/run" >> /tmp/llm-dashboard.cron
  crontab /tmp/llm-dashboard.cron
}'

ssh_cmd 'if [ -f /home/bot/.local/llm-dashboard/dashboard.pid ]; then pid=$(cat /home/bot/.local/llm-dashboard/dashboard.pid); kill -TERM "$pid" 2>/dev/null || true; sleep 1; fi
pid=$(ss -lntp | awk "/:8081 / { if (match(\$0, /pid=[0-9]+/)) { print substr(\$0, RSTART+4, RLENGTH-4); exit } }")
if [ -n "${pid:-}" ]; then kill -TERM "$pid" 2>/dev/null || true; sleep 1; fi'
ssh_cmd 'nohup /usr/bin/flock -n -F /home/bot/.local/llm-dashboard/service.lock /usr/bin/systemd-cat -t llm-dashboard /home/bot/.local/llm-dashboard/run >/tmp/llm-dashboard-deploy.log 2>&1 &'

for _ in 1 2 3 4 5 6 7 8 9 10; do
  if ssh_cmd 'curl -sf -m 3 -o /dev/null http://127.0.0.1:8081/dashboard'; then
    break
  fi
  sleep 1
done

ssh_cmd 'curl -sf -m 5 -o /dev/null http://127.0.0.1:8081/dashboard'
ssh_cmd 'curl -sf -m 5 -o /dev/null http://127.0.0.1:8081/dashboard/data'
api_pid_after="$(ssh_cmd 'pgrep -u "$USER" -x inference-api')"
worker_pid_after="$(ssh_cmd "ps --ppid '$api_pid_after' -o pid= | awk 'NR==1 {print \$1}'")"

if [[ "$api_pid_before" != "$api_pid_after" || "$worker_pid_before" != "$worker_pid_after" ]]; then
  echo "GPU service PIDs changed: api $api_pid_before->$api_pid_after worker $worker_pid_before->$worker_pid_after" >&2
  exit 1
fi

echo "dashboard http://${HOST}:8081/dashboard"
echo "api pid ${api_pid_after} worker pid ${worker_pid_after} unchanged"
