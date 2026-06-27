# RunPod llama.cpp over SSH Tunnel — Compact Manual

Goal: recreate a RunPod Pod running `llama.cpp` with a GGUF model, OpenAI-compatible API, and **no public HTTP API**. Access happens only through an SSH tunnel.

Repository:

```text
git@github.com:danieldube/llama-cpp-runpod-ssh.git
```

Target image:

```text
ghcr.io/danieldube/llama-cpp-runpod-ssh:latest
```

---

## 1. Target runtime

Model:

```text
dphn/dolphin-2.9.3-mistral-nemo-12b-gguf
Q4_K_M
```

Expected model file:

```text
/workspace/models/dolphin-nemo-12b/dolphin-2.9.3-mistral-nemo-12b.Q4_K_M.gguf
```

Recommended GPU:

```text
RTX 4090 24 GB
```

Good alternatives:

```text
RTX A6000 48 GB
A40 48 GB
L40S 48 GB
```

Upgrade path:

```text
RTX 4090 -> RTX A6000/A40 -> L40S -> A100/H100
```

---

## 2. Why this custom image exists

The official image:

```text
ghcr.io/ggml-org/llama.cpp:server-cuda
```

already has `llama-server` as its entrypoint. Therefore the RunPod command field accepts only `llama-server` arguments, for example:

```bash
-m /workspace/model.gguf --host 127.0.0.1 --port 8000 -c 8192 -ngl 999
```

It does **not** support shell setup like:

```bash
bash -lc 'apt-get install openssh-server && llama-server ...'
```

The derived image adds `openssh-server`, starts `sshd`, then forwards all command arguments to the original `llama-server` binary. This preserves the official image syntax.

---

## 3. Repository files

Create:

```text
Dockerfile
start.sh
README.md
.github/workflows/publish.yml
```

### `Dockerfile`

```dockerfile
FROM ghcr.io/ggml-org/llama.cpp:server-cuda

USER root

RUN apt-get update && \
    DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
      openssh-server \
      ca-certificates && \
    mkdir -p /run/sshd && \
    rm -rf /var/lib/apt/lists/*

COPY start.sh /start.sh
RUN chmod +x /start.sh

ENTRYPOINT ["/start.sh"]
```

### `start.sh`

```bash
#!/usr/bin/env bash
set -euo pipefail

log() {
  echo "[runpod-ssh] $*" >&2
}

find_llama_server() {
  if [[ -x /app/llama-server ]]; then
    echo /app/llama-server
    return 0
  fi

  if command -v llama-server >/dev/null 2>&1; then
    command -v llama-server
    return 0
  fi

  log "ERROR: llama-server not found"
  log "PATH=${PATH}"
  ls -la /app >&2 || true
  exit 127
}

prepare_ssh() {
  log "Preparing SSH server"

  mkdir -p /run/sshd /root/.ssh
  chmod 700 /root/.ssh
  touch /root/.ssh/authorized_keys
  chmod 600 /root/.ssh/authorized_keys

  if [[ -n "${PUBLIC_KEY:-}" ]]; then
    log "Adding PUBLIC_KEY"
    printf '%s\n' "${PUBLIC_KEY}" >> /root/.ssh/authorized_keys
  fi

  if [[ -n "${SSH_PUBLIC_KEY:-}" ]]; then
    log "Adding SSH_PUBLIC_KEY"
    printf '%s\n' "${SSH_PUBLIC_KEY}" >> /root/.ssh/authorized_keys
  fi

  awk 'NF && !seen[$0]++' /root/.ssh/authorized_keys > /root/.ssh/authorized_keys.tmp
  mv /root/.ssh/authorized_keys.tmp /root/.ssh/authorized_keys
  chmod 600 /root/.ssh/authorized_keys

  ssh-keygen -A >/dev/null

  cat > /etc/ssh/sshd_config.d/runpod.conf <<'EOF'
PermitRootLogin prohibit-password
PasswordAuthentication no
PubkeyAuthentication yes
AuthorizedKeysFile .ssh/authorized_keys
AllowTcpForwarding yes
GatewayPorts no
PermitTunnel yes
EOF

  /usr/sbin/sshd
  log "SSH server started"
}

main() {
  prepare_ssh

  local llama_server
  llama_server="$(find_llama_server)"

  log "Starting llama-server: ${llama_server} $*"
  exec "${llama_server}" "$@"
}

main "$@"
```

Key property:

```bash
exec "${llama_server}" "$@"
```

The RunPod command remains the same as with the official `server-cuda` image. Do not put `llama-server`, `/app/llama-server`, `bash`, or `/start.sh` into the RunPod command field.

### `.github/workflows/publish.yml`

```yaml
name: Publish container image

on:
  push:
    branches:
      - main
  workflow_dispatch:

permissions:
  contents: read
  packages: write

env:
  IMAGE_NAME: ghcr.io/${{ github.repository_owner }}/llama-cpp-runpod-ssh

jobs:
  publish:
    runs-on: ubuntu-latest

    steps:
      - name: Checkout
        uses: actions/checkout@v4

      - name: Log in to GitHub Container Registry
        uses: docker/login-action@v3
        with:
          registry: ghcr.io
          username: ${{ github.actor }}
          password: ${{ secrets.GITHUB_TOKEN }}

      - name: Extract Docker metadata
        id: meta
        uses: docker/metadata-action@v5
        with:
          images: ${{ env.IMAGE_NAME }}
          tags: |
            type=raw,value=latest
            type=sha,prefix=sha-

      - name: Build and push
        uses: docker/build-push-action@v6
        with:
          context: .
          platforms: linux/amd64
          push: true
          tags: ${{ steps.meta.outputs.tags }}
          labels: ${{ steps.meta.outputs.labels }}
```

Local Docker and Docker Hub are not required. GitHub Actions builds and publishes to GHCR.

---

## 4. Publish image

```bash
git clone git@github.com:danieldube/llama-cpp-runpod-ssh.git
cd llama-cpp-runpod-ssh

git add Dockerfile start.sh README.md .github/workflows/publish.yml
git commit -m "Add RunPod SSH wrapper image"
git push origin main
```

Then verify:

```text
GitHub -> Repository -> Actions -> Publish container image
```

Expected image:

```text
ghcr.io/danieldube/llama-cpp-runpod-ssh:latest
```

Make the GHCR package public, or configure RunPod registry credentials.

---

## 5. SSH key variables

RunPod may already provide:

```text
PUBLIC_KEY
```

Do not overwrite it unless required.

Optional explicit custom key:

```text
SSH_PUBLIC_KEY=<content of ~/.ssh/id_ed25519.pub>
```

The image accepts both `PUBLIC_KEY` and `SSH_PUBLIC_KEY`.

---

## 6. RunPod template

Use a custom Pod template.

```text
Container image:
ghcr.io/danieldube/llama-cpp-runpod-ssh:latest

Volume mount:
/workspace

Volume size:
50-100 GB

HTTP ports:
empty

TCP ports:
22
```

Command for SSH-only API access:

```bash
-m /workspace/models/dolphin-nemo-12b/dolphin-2.9.3-mistral-nemo-12b.Q4_K_M.gguf --host 127.0.0.1 --port 8000 -c 8192 -ngl 999
```

Only for public HTTP debugging:

```bash
-m /workspace/models/dolphin-nemo-12b/dolphin-2.9.3-mistral-nemo-12b.Q4_K_M.gguf --host 0.0.0.0 --port 8000 -c 8192 -ngl 999
```

Do not expose `8000/http` for the SSH-only setup.

---

## 7. Expected healthy log

```text
[runpod-ssh] Preparing SSH server
[runpod-ssh] Adding PUBLIC_KEY
[runpod-ssh] SSH server started
[runpod-ssh] Starting llama-server: /app/llama-server -m /workspace/models/dolphin-nemo-12b/dolphin-2.9.3-mistral-nemo-12b.Q4_K_M.gguf --host 127.0.0.1 --port 8000 -c 8192 -ngl 999
```

After that, llama.cpp should load the GGUF model.

---

## 8. SSH tunnel

Get the external SSH host and port from:

```text
RunPod Pod -> Connect
```

Create tunnel:

```bash
ssh \
  -i ~/.ssh/id_ed25519 \
  -N \
  -L 8000:127.0.0.1:8000 \
  root@<RUNPOD_PUBLIC_IP> \
  -p <RUNPOD_EXTERNAL_SSH_PORT>
```

Local API endpoint:

```text
http://127.0.0.1:8000/v1
```

Test:

```bash
curl http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "messages": [
      {"role": "user", "content": "Hello"}
    ]
  }'
```

If `llama-server` is started with an API key, also add:

```bash
-H "Authorization: Bearer <your-api-key>"
```

---

## 9. OpenAI client example

```python
from openai import OpenAI

client = OpenAI(
    base_url="http://127.0.0.1:8000/v1",
    api_key="not-needed-unless-configured",
)

response = client.chat.completions.create(
    model="dolphin",
    messages=[
        {"role": "user", "content": "Hello"},
    ],
)

print(response.choices[0].message.content)
```

The `model` value is usually required by clients even if the llama.cpp server runs only one model.

---

## 10. Troubleshooting

### `cannot join network of a non running container`

Usually means the main container exited before the RunPod sidecar attached.

Check:

1. Do `[runpod-ssh]` log lines appear?
2. Is the RunPod command only `llama-server` arguments?
3. Is the model path correct?
4. Is the GHCR image public or authenticated?
5. Is the entrypoint not overridden?

### `runc create failed ... /proc/.../ns/user`

Low-level RunPod/container-runtime issue or very early container failure.

Actions:

1. Restart the Pod.
2. Try another host/GPU/region.
3. Test with command:

   ```bash
   --help
   ```

Expected wrapper logs:

```text
[runpod-ssh] Preparing SSH server
[runpod-ssh] SSH server started
[runpod-ssh] Starting llama-server: /app/llama-server --help
```

It is normal that the container exits after printing help.

### Missing model

Verify exact path:

```text
/workspace/models/dolphin-nemo-12b/dolphin-2.9.3-mistral-nemo-12b.Q4_K_M.gguf
```

Common causes:

```text
Volume not mounted at /workspace
Wrong filename
Partial download
Different model directory
```

### Wrong binding

Use this for SSH-only:

```text
--host 127.0.0.1
```

Use this only for public HTTP debugging:

```text
--host 0.0.0.0
```

### Wrong ports

SSH-only:

```text
TCP: 22
HTTP: empty
```

Do not expose:

```text
8000/http
```

### Wrong command field

Correct:

```bash
-m /workspace/model.gguf --host 127.0.0.1 --port 8000 -c 8192 -ngl 999
```

Wrong:

```bash
bash -lc ...
llama-server ...
/app/llama-server ...
/start.sh ...
```

---

## 11. Regeneration checklist

1. Confirm image exists:

   ```text
   ghcr.io/danieldube/llama-cpp-runpod-ssh:latest
   ```

2. Confirm GHCR package is public or registry credentials are configured.

3. Create RunPod custom Pod.

4. Choose GPU:

   ```text
   RTX 4090 24 GB
   ```

5. Set image:

   ```text
   ghcr.io/danieldube/llama-cpp-runpod-ssh:latest
   ```

6. Set command:

   ```bash
   -m /workspace/models/dolphin-nemo-12b/dolphin-2.9.3-mistral-nemo-12b.Q4_K_M.gguf --host 127.0.0.1 --port 8000 -c 8192 -ngl 999
   ```

7. Set ports:

   ```text
   TCP: 22
   HTTP: empty
   ```

8. Mount volume:

   ```text
   /workspace
   ```

9. Keep default `PUBLIC_KEY`; optionally set `SSH_PUBLIC_KEY`.

10. Start Pod and check logs.

11. Open SSH tunnel:

    ```bash
    ssh -i ~/.ssh/id_ed25519 -N -L 8000:127.0.0.1:8000 root@<RUNPOD_PUBLIC_IP> -p <RUNPOD_EXTERNAL_SSH_PORT>
    ```

12. Test:

    ```bash
    curl http://127.0.0.1:8000/v1/chat/completions \
      -H "Content-Type: application/json" \
      -d '{"messages":[{"role":"user","content":"Hello"}]}'
    ```

---

## 12. Security baseline

Recommended:

```text
Expose only 22/tcp.
Bind llama-server to 127.0.0.1.
Use SSH tunnel for API access.
Run input and output filtering outside the model.
```

Avoid unless debugging:

```text
Expose 8000/http.
Bind llama-server to 0.0.0.0.
```