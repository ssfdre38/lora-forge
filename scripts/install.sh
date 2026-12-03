#!/usr/bin/env bash
# Copyright (C) 2026 Daniel Elliott / Barrer Software. All rights reserved.
# SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-LoraForge-Commercial
#
# LoRA Forge Linux x64 Installer (CLI + Headless Web Studio + optional systemd service)
# Usage:
#   curl -fsSL https://raw.githubusercontent.com/ssfdre38/lora-forge/main/scripts/install.sh | bash
#   curl -fsSL https://raw.githubusercontent.com/ssfdre38/lora-forge/main/scripts/install.sh | bash -s -- --systemd
#   curl -fsSL https://raw.githubusercontent.com/ssfdre38/lora-forge/main/scripts/install.sh | bash -s -- --systemd --host 100.64.0.10 --port 8865 --api-key "my-secret"

set -euo pipefail

REPO="ssfdre38/lora-forge"
VERSION="${LORAFORGE_VERSION:-latest}"
SYSTEM_INSTALL=0
ENABLE_SYSTEMD=0
BIND_HOST="127.0.0.1"
BIND_PORT="7865"
API_KEY=""
CUSTOM_SERVER_CFG=0
UNINSTALL=0

json_escape() {
  local s="$1"
  s="${s//\\/\\\\}"
  s="${s//\"/\\\"}"
  s="${s//$'\r'/}"
  s="${s//$'\n'/}"
  s="${s//$'\t'/\\t}"
  printf '%s' "$s"
}

is_loopback_host() {
  case "${1,,}" in
    ""|"127.0.0.1"|"localhost"|"::1"|"[::1]") return 0 ;;
    *) return 1 ;;
  esac
}

while [ "$#" -gt 0 ]; do
  case "$1" in
    --version) VERSION="${2:?Missing value for --version}"; shift 2 ;;
    --system) SYSTEM_INSTALL=1; shift ;;
    --systemd) ENABLE_SYSTEMD=1; shift ;;
    --host|--ip) BIND_HOST="${2:?Missing value for $1}"; CUSTOM_SERVER_CFG=1; shift 2 ;;
    --port) BIND_PORT="${2:?Missing value for --port}"; CUSTOM_SERVER_CFG=1; shift 2 ;;
    --api-key) API_KEY="${2:?Missing value for --api-key}"; CUSTOM_SERVER_CFG=1; shift 2 ;;
    --uninstall) UNINSTALL=1; shift ;;
    -h|--help)
      cat <<'EOF'
LoRA Forge Linux Installer
Options:
  --version <tag>    Install a specific release tag (default: latest)
  --system           Install to /usr/local instead of ~/.local (requires root)
  --systemd          Install & start user systemd service for the Headless Web UI
  --host|--ip <addr> Bind IP address saved to server.json & systemd (default: 127.0.0.1)
  --port <port>      Bind TCP port saved to server.json & systemd (default: 7865)
  --api-key <token>  Bearer API key stored in server.json & env (chmod 600)
  --uninstall        Remove installed binaries and optional user systemd unit
EOF
      exit 0 ;;
    *) echo "Unknown option: $1" >&2; exit 2 ;;
  esac
done

if ! [[ "$BIND_PORT" =~ ^[0-9]+$ ]] || [ "$BIND_PORT" -lt 1 ] || [ "$BIND_PORT" -gt 65535 ]; then
  echo "[LoRA Forge] Invalid --port '${BIND_PORT}'. Expected an integer between 1 and 65535." >&2
  exit 2
fi

if [ "$CUSTOM_SERVER_CFG" -eq 1 ] || [ "$ENABLE_SYSTEMD" -eq 1 ]; then
  if ! is_loopback_host "$BIND_HOST" && [ -z "$API_KEY" ]; then
    echo "[LoRA Forge] Refusing to configure non-loopback bind (${BIND_HOST}) without --api-key." >&2
    exit 2
  fi
fi

if [ "$SYSTEM_INSTALL" -eq 1 ]; then
  BIN_DIR="/usr/local/bin"
  SHARE_DIR="/usr/local/share/lora-forge"
else
  BIN_DIR="${HOME}/.local/bin"
  SHARE_DIR="${HOME}/.local/share/lora-forge/app"
fi

if [ "$UNINSTALL" -eq 1 ]; then
  echo "[LoRA Forge] Uninstalling..."
  if command -v systemctl >/dev/null 2>&1; then
    systemctl --user disable --now lora-forge.service >/dev/null 2>&1 || true
  fi
  rm -f "${HOME}/.config/systemd/user/lora-forge.service"
  rm -f "${BIN_DIR}/lora-forge"
  rm -rf "${SHARE_DIR}"
  echo "[LoRA Forge] Removed binaries and service unit (cached venvs under ~/.local/share/lora-forge/ were preserved)."
  exit 0
fi

OS="$(uname -s)"
ARCH="$(uname -m)"
if [ "$OS" != "Linux" ] || [ "$ARCH" != "x86_64" ]; then
  echo "[LoRA Forge] Prebuilt tarball targets Linux x86_64 (detected ${OS} ${ARCH})." >&2
  echo "Build from source with .NET 10: git clone https://github.com/${REPO}.git && dotnet run -- serve" >&2
  exit 1
fi

if [ "$VERSION" = "latest" ]; then
  echo "[LoRA Forge] Resolving latest GitHub release..."
  VERSION="$(curl -fsSL "https://api.github.com/repos/${REPO}/releases/latest" | sed -n 's/.*"tag_name":[[:space:]]*"\([^"]*\)".*/\1/p' | head -n 1)"
  if [ -z "$VERSION" ]; then
    echo "[LoRA Forge] Could not resolve latest release tag. Pass --version v0.4.4 explicitly." >&2
    exit 1
  fi
fi

ASSET="LoraForge-${VERSION}-linux-x64.tar.gz"
BASE_URL="https://github.com/${REPO}/releases/download/${VERSION}"
TMP_DIR="$(mktemp -d)"
trap 'rm -rf "$TMP_DIR"' EXIT

echo "[LoRA Forge] Downloading ${ASSET} and SHA256SUMS.txt..."
curl -fsSL "${BASE_URL}/${ASSET}" -o "${TMP_DIR}/${ASSET}"
curl -fsSL "${BASE_URL}/SHA256SUMS.txt" -o "${TMP_DIR}/SHA256SUMS.txt"

echo "[LoRA Forge] Verifying SHA-256 checksum..."
(cd "$TMP_DIR" && grep "  ${ASSET}$" SHA256SUMS.txt | sha256sum -c -)

echo "[LoRA Forge] Installing into ${SHARE_DIR}..."
mkdir -p "$BIN_DIR" "$SHARE_DIR"
tar -xzf "${TMP_DIR}/${ASSET}" -C "$TMP_DIR"
EXTRACTED="${TMP_DIR}/LoraForge-${VERSION}-linux-x64"
cp -f "${EXTRACTED}/lora-forge" "${SHARE_DIR}/lora-forge"
chmod +x "${SHARE_DIR}/lora-forge"
for doc in README.md LICENSE NOTICE COMMERCIAL_LICENSE.md RESELL_COMMERCIAL_LICENSE.md SECURITY.md; do
  [ -f "${EXTRACTED}/${doc}" ] && cp -f "${EXTRACTED}/${doc}" "${SHARE_DIR}/${doc}"
done
ln -sf "${SHARE_DIR}/lora-forge" "${BIN_DIR}/lora-forge"

echo ""
"${BIN_DIR}/lora-forge" --version

CONF_DIR="${XDG_CONFIG_HOME:-${HOME}/.config}/lora-forge"
if [ "$CUSTOM_SERVER_CFG" -eq 1 ] || [ "$ENABLE_SYSTEMD" -eq 1 ]; then
  mkdir -p "$CONF_DIR"
  ESC_HOST="$(json_escape "$BIND_HOST")"
  ESC_KEY="$(json_escape "$API_KEY")"
  {
    printf '{\n'
    printf '  "host": "%s",\n' "$ESC_HOST"
    printf '  "port": %s,\n' "$BIND_PORT"
    if [ -n "$API_KEY" ]; then
      printf '  "api_key": "%s",\n' "$ESC_KEY"
    fi
    printf '  "allow_insecure_remote": false\n'
    printf '}\n'
  } > "${CONF_DIR}/server.json.tmp"
  chmod 600 "${CONF_DIR}/server.json.tmp"
  mv -f "${CONF_DIR}/server.json.tmp" "${CONF_DIR}/server.json"
  echo "[LoRA Forge] Saved server config -> ${CONF_DIR}/server.json (${BIND_HOST}:${BIND_PORT})"
fi

if [ "$ENABLE_SYSTEMD" -eq 1 ]; then
  UNIT_DIR="${HOME}/.config/systemd/user"
  mkdir -p "$CONF_DIR" "$UNIT_DIR"
  {
    echo "LORAFORGE_HOST=${BIND_HOST}"
    echo "LORAFORGE_PORT=${BIND_PORT}"
    if [ -n "$API_KEY" ]; then
      echo "LORAFORGE_API_KEY=${API_KEY}"
    fi
  } > "${CONF_DIR}/env"
  chmod 600 "${CONF_DIR}/env"

  cat > "${UNIT_DIR}/lora-forge.service" <<EOF
[Unit]
Description=LoRA Forge Headless Web Studio & REST/SSE API Server
Documentation=https://github.com/${REPO}
After=network-online.target

[Service]
Type=simple
EnvironmentFile=-${CONF_DIR}/env
ExecStart=${BIN_DIR}/lora-forge serve
Restart=on-failure
RestartSec=3
NoNewPrivileges=true

[Install]
WantedBy=default.target
EOF

  if command -v systemctl >/dev/null 2>&1; then
    systemctl --user daemon-reload
    systemctl --user enable --now lora-forge.service
    echo "[LoRA Forge] systemd user service started on http://${BIND_HOST}:${BIND_PORT}/"
  else
    echo "[LoRA Forge] Wrote ${UNIT_DIR}/lora-forge.service (systemctl not found in this container)."
  fi
fi

case ":${PATH}:" in
  *":${BIN_DIR}:"*) ;;
  *)
    echo ""
    echo "NOTE: Add ${BIN_DIR} to your PATH:"
    echo "  export PATH=\"${BIN_DIR}:\$PATH\"" ;;
esac

echo ""
echo "Launch Headless Web UI anytime:"
echo "  lora-forge serve                                         # Uses saved server.json (${BIND_HOST}:${BIND_PORT})"
echo "  lora-forge serve --list-ips                              # List detected local / LAN / VPN IP addresses"
echo "  lora-forge serve --host <ip> --port <port> --save-config # Save custom LAN/VPN IP & port"
echo "On a remote GPU/TPU server, forward the port over SSH:"
echo "  ssh -L ${BIND_PORT}:127.0.0.1:${BIND_PORT} <user>@<server>   # then open http://127.0.0.1:${BIND_PORT}/"
