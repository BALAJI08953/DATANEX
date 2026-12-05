#!/usr/bin/env bash
set -euo pipefail

if [[ "$(id -u)" -ne 0 ]]; then
  echo "Run this script with sudo." >&2
  exit 1
fi

APP_DIR=/opt/datanex
DATA_DIR=/var/lib/datanex
SERVICE_USER=datanex
PUBLIC_IPV4="${1:-$(curl -4 -fsS https://api.ipify.org)}"
API_HOST="${PUBLIC_IPV4}.sslip.io"

if [[ ! "$PUBLIC_IPV4" =~ ^([0-9]{1,3}\.){3}[0-9]{1,3}$ ]]; then
  echo "Could not determine a public IPv4 address. Pass it as the first argument." >&2
  exit 1
fi

export DEBIAN_FRONTEND=noninteractive
apt-get update
apt-get install -y ca-certificates curl git gnupg debian-keyring debian-archive-keyring \
  apt-transport-https python3 python3-venv python3-pip ufw libgomp1 libgl1 libglib2.0-0

install -d -m 0755 /usr/share/keyrings
curl -1sLf https://dl.cloudsmith.io/public/caddy/stable/gpg.key \
  | gpg --dearmor --yes -o /usr/share/keyrings/caddy-stable-archive-keyring.gpg
chmod a+r /usr/share/keyrings/caddy-stable-archive-keyring.gpg
curl -1sLf https://dl.cloudsmith.io/public/caddy/stable/debian.deb.txt \
  -o /etc/apt/sources.list.d/caddy-stable.list
apt-get update
apt-get install -y caddy

if ! id "$SERVICE_USER" >/dev/null 2>&1; then
  useradd --system --create-home --home-dir "/home/$SERVICE_USER" --shell /usr/sbin/nologin "$SERVICE_USER"
fi

if [[ ! -d "$APP_DIR/.git" ]]; then
  git clone --branch main --depth 1 https://github.com/BALAJI08953/DATANEX.git "$APP_DIR"
else
  git -C "$APP_DIR" pull --ff-only
fi

python3 -m venv "$APP_DIR/.venv"
"$APP_DIR/.venv/bin/python" -m pip install --upgrade pip
"$APP_DIR/.venv/bin/pip" install -r "$APP_DIR/requirements-api.txt"

install -d -o "$SERVICE_USER" -g "$SERVICE_USER" -m 0750 "$DATA_DIR"
cat >/etc/datanex-api.env <<EOF
DATANEX_ENV=production
DATANEX_DATA_DIR=$DATA_DIR
DATANEX_FRONTEND_ORIGINS=https://balaji08953.github.io
DATANEX_SHOW_DEV_RESET_LINK=false
APP_BASE_URL=https://balaji08953.github.io/DATANEX
EOF
chmod 0640 /etc/datanex-api.env
chown root:"$SERVICE_USER" /etc/datanex-api.env

cat >/etc/systemd/system/datanex-api.service <<EOF
[Unit]
Description=DataNex FastAPI backend
After=network-online.target
Wants=network-online.target

[Service]
Type=simple
User=$SERVICE_USER
Group=$SERVICE_USER
WorkingDirectory=$APP_DIR
EnvironmentFile=/etc/datanex-api.env
ExecStart=$APP_DIR/.venv/bin/uvicorn datanex.api:app --host 127.0.0.1 --port 8002 --workers 1
Restart=on-failure
RestartSec=5
NoNewPrivileges=true
PrivateTmp=true
ProtectSystem=full
ReadWritePaths=$DATA_DIR /home/$SERVICE_USER

[Install]
WantedBy=multi-user.target
EOF

cat >/etc/caddy/Caddyfile <<EOF
$API_HOST {
  encode gzip
  reverse_proxy 127.0.0.1:8002
}
EOF

ufw allow OpenSSH
ufw allow 80/tcp
ufw allow 443/tcp
ufw --force enable
systemctl daemon-reload
systemctl enable --now datanex-api
systemctl enable --now caddy
systemctl reload caddy

echo "DataNex API health check: https://$API_HOST/api/health"
echo "Set GitHub Actions variable VITE_API_BASE_URL to: https://$API_HOST/api"
echo "Also allow inbound TCP 80 and 443 in the Oracle VCN security list or network security group."
