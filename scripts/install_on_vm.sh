#!/usr/bin/env bash
# Eseguito SULLA VM dentro la cartella del progetto gia' copiata (niente git).
# Uso: sudo bash install_on_vm.sh
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SERVICE_USER="${SERVICE_USER:-ubuntu}"

echo "== progetto: $REPO_DIR  utente: $SERVICE_USER =="
sudo apt-get update -y
sudo apt-get install -y python3 python3-venv python3-pip ca-certificates

echo "== ambiente python =="
sudo -u "$SERVICE_USER" python3 -m venv "$REPO_DIR/.venv"
sudo -u "$SERVICE_USER" "$REPO_DIR/.venv/bin/pip" install --upgrade pip
sudo -u "$SERVICE_USER" "$REPO_DIR/.venv/bin/pip" install -e "$REPO_DIR"

mkdir -p "$REPO_DIR/logs" "$REPO_DIR/data"
sudo chown -R "$SERVICE_USER":"$SERVICE_USER" "$REPO_DIR"

if [ ! -f "$REPO_DIR/.env" ]; then
    echo "ERRORE: manca $REPO_DIR/.env con TELEGRAM_BOT_TOKEN e TELEGRAM_CHAT_ID" >&2
    exit 1
fi
chmod 600 "$REPO_DIR/.env" || true

echo "== dati storici =="
sudo -u "$SERVICE_USER" "$REPO_DIR/.venv/bin/desk" download \
    --source binance --symbol BTCUSDT --intervals 5m --start 2022-01-01
sudo -u "$SERVICE_USER" "$REPO_DIR/.venv/bin/desk" download \
    --source binance_spot --symbol BTCUSDT --intervals 5m --start 2022-01-01
sudo -u "$SERVICE_USER" "$REPO_DIR/.venv/bin/desk" train-core

echo "== systemd =="
cat > /etc/systemd/system/desk.service <<EOF
[Unit]
Description=BTC decision desk
After=network-online.target
Wants=network-online.target

[Service]
Type=simple
User=${SERVICE_USER}
WorkingDirectory=${REPO_DIR}
Environment=PYTHONUNBUFFERED=1
EnvironmentFile=${REPO_DIR}/.env
ExecStart=${REPO_DIR}/.venv/bin/desk live
Restart=always
RestartSec=10
StartLimitIntervalSec=0
StandardOutput=append:${REPO_DIR}/logs/live.log
StandardError=append:${REPO_DIR}/logs/live.log

[Install]
WantedBy=multi-user.target
EOF

sudo systemctl daemon-reload
sudo systemctl enable desk.service
sudo systemctl restart desk.service

echo
echo "Fatto."
echo "  systemctl status desk.service"
echo "  tail -f ${REPO_DIR}/logs/live.log"
