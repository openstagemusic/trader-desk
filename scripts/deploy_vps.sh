#!/usr/bin/env bash
# Deploy the desk on a free always-on Linux VM (e.g. Oracle Cloud Always Free).
# Target: Ubuntu 22.04/24.04 (x86_64 or ARM64).
#
# Uso:
#   export REPO_URL="https://github.com/TUO/USER/trader.git"
#   export TELEGRAM_BOT_TOKEN="..."
#   export TELEGRAM_CHAT_ID="..."
#   curl -fsSL <questo-script> | bash      # oppure: sudo bash scripts/deploy_vps.sh
set -euo pipefail

REPO_DIR="${REPO_DIR:-/opt/trader}"
REPO_URL="${REPO_URL:-https://github.com/CHANGE-ME/trader.git}"
APP_USER="${APP_USER:-ubuntu}"
SERVICE_USER="${SERVICE_USER:-$APP_USER}"
TELEGRAM_BOT_TOKEN="${TELEGRAM_BOT_TOKEN:?imposta TELEGRAM_BOT_TOKEN}"
TELEGRAM_CHAT_ID="${TELEGRAM_CHAT_ID:?imposta TELEGRAM_CHAT_ID}"

echo "== installazione pacchetti =="
sudo apt-get update -y
sudo apt-get install -y python3 python3-venv python3-pip git ca-certificates

echo "== codice =="
if [ -d "$REPO_DIR/.git" ]; then
    sudo -u "$SERVICE_USER" git -C "$REPO_DIR" pull --ff-only
else
    sudo git clone "$REPO_URL" "$REPO_DIR"
    sudo chown -R "$SERVICE_USER":"$SERVICE_USER" "$REPO_DIR"
fi

echo "== ambiente python =="
sudo -u "$SERVICE_USER" python3 -m venv "$REPO_DIR/.venv"
sudo -u "$SERVICE_USER" "$REPO_DIR/.venv/bin/pip" install --upgrade pip
sudo -u "$SERVICE_USER" "$REPO_DIR/.venv/bin/pip" install -e "$REPO_DIR"

echo "== credenziali telegram (.env, chmod 600) =="
sudo -u "$SERVICE_USER" tee "$REPO_DIR/.env" > /dev/null <<EOF
TELEGRAM_BOT_TOKEN=${TELEGRAM_BOT_TOKEN}
TELEGRAM_CHAT_ID=${TELEGRAM_CHAT_ID}
EOF
sudo chmod 600 "$REPO_DIR/.env"
sudo mkdir -p "$REPO_DIR/logs" "$REPO_DIR/data"
sudo chown -R "$SERVICE_USER":"$SERVICE_USER" "$REPO_DIR"

echo "== dati storici (serve per addestrare il modello) =="
sudo -u "$SERVICE_USER" "$REPO_DIR/.venv/bin/desk" download \
    --source binance --symbol BTCUSDT --intervals 5m --start 2022-01-01
sudo -u "$SERVICE_USER" "$REPO_DIR/.venv/bin/desk" download \
    --source binance_spot --symbol BTCUSDT --intervals 5m --start 2022-01-01
sudo -u "$SERVICE_USER" "$REPO_DIR/.venv/bin/desk" train-core

echo "== systemd =="
sudo cp "$REPO_DIR/scripts/desk.service" /etc/systemd/system/desk.service
sudo sed -i "s/^User=.*/User=${SERVICE_USER}/; s|^WorkingDirectory=.*|WorkingDirectory=${REPO_DIR}|; \
    s|^EnvironmentFile=.*|EnvironmentFile=${REPO_DIR}/.env|; \
    s|^ExecStart=.*|ExecStart=${REPO_DIR}/.venv/bin/desk live|; \
    s|^StandardOutput=.*|StandardOutput=append:${REPO_DIR}/logs/live.log|; \
    s|^StandardError=.*|StandardError=append:${REPO_DIR}/logs/live.log|" /etc/systemd/system/desk.service
sudo systemctl daemon-reload
sudo systemctl enable desk.service
sudo systemctl restart desk.service

echo
echo "Fatto. Controlla con:"
echo "  systemctl status desk.service"
echo "  tail -f ${REPO_DIR}/logs/live.log"
