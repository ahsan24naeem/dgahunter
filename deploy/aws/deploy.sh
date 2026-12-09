#!/bin/bash
# Runs ON the EC2 instance (installed at /opt/dgahunter/deploy.sh by setup_ec2.sh's user-data).
# CI calls it through AWS Systems Manager (no SSH):  deploy.sh <ecr-image-uri>
# Pulls the image, (re)starts the API container and a Caddy reverse proxy that serves
#   https://<public-ip-with-dashes>.sslip.io  (Let's Encrypt cert)  and  http://<public-ip>  (fallback)
set -euo pipefail
IMAGE="${1:?usage: deploy.sh <image-uri>}"
REGISTRY="${IMAGE%%/*}"
APP_DIR=/opt/dgahunter

imds() {
  local token
  token=$(curl -sf -X PUT http://169.254.169.254/latest/api/token -H 'X-aws-ec2-metadata-token-ttl-seconds: 60')
  curl -sf -H "X-aws-ec2-metadata-token: $token" "http://169.254.169.254/latest/meta-data/$1"
}
REGION=$(imds placement/region)
PUBLIC_IP=$(imds public-ipv4)
HOST="${PUBLIC_IP//./-}.sslip.io"

aws ecr get-login-password --region "$REGION" | docker login --username AWS --password-stdin "$REGISTRY"
docker pull "$IMAGE"
docker network inspect dgahunter >/dev/null 2>&1 || docker network create dgahunter

docker rm -f dgahunter-api >/dev/null 2>&1 || true
docker run -d --name dgahunter-api --network dgahunter --restart unless-stopped \
  -e PRIMARY_MODEL=baseline -e FORWARDED_ALLOW_IPS='*' \
  -v dgahunter-logs:/app/logs --memory 900m "$IMAGE"

# Reverse proxy: only restarted when the hostname (public IP) changes, so the TLS cert is kept.
CADDYFILE="$APP_DIR/Caddyfile"
NEW=$(printf '%s {\n\treverse_proxy dgahunter-api:8000\n}\n\nhttp://%s {\n\treverse_proxy dgahunter-api:8000\n}\n' "$HOST" "$PUBLIC_IP")
if [ "$(cat "$CADDYFILE" 2>/dev/null)" != "$NEW" ] || ! docker ps --format '{{.Names}}' | grep -qx caddy; then
  printf '%s' "$NEW" > "$CADDYFILE"
  docker rm -f caddy >/dev/null 2>&1 || true
  docker run -d --name caddy --network dgahunter --restart unless-stopped -p 80:80 -p 443:443 \
    -v "$CADDYFILE":/etc/caddy/Caddyfile:ro -v caddy-data:/data caddy:2.8.4
fi

docker image prune -af --filter "until=1h" >/dev/null 2>&1 || true
for _ in $(seq 1 60); do
  curl -sf "http://127.0.0.1/health" -H "Host: $PUBLIC_IP" >/dev/null && break
  sleep 3
done
echo "deployed $IMAGE -> https://$HOST"
curl -s "http://127.0.0.1/health" -H "Host: $PUBLIC_IP"
