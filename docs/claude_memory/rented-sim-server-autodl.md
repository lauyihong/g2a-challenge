---
name: rented-sim-server-autodl
description: "Rented AutoDL server (2x RTX PRO 6000 Blackwell) for an Isaac Sim replica of the official TOWER sim; access, layout and what the user approved on 2026-10-14"
metadata:
  node_type: memory
  type: reference
  originSessionId: 5d7cefe4-2aed-4081-b311-40031020aa9f
  modified: 2026-10-15T22:34:57.534Z
---

Rented 2026-10-14 by the user for building a local Isaac Sim replica of the official TOWER simulator (error correction / extra data).

- Access: `ssh -i %USERPROFILE%\.ssh\mit_media_tower -p 17157 root@connect.westd.seetacloud.com` (key-only; the user installed the public key). It is an AutoDL container, not a VM; system disk 30 GB overlay, data disk `/root/autodl-tmp` (1.1 TB), CPU quota 44 cores, ~220 GB memory.
- GPUs: 2x RTX PRO 6000 Blackwell Server Edition 96 GB, driver 580.82; graphics/Vulkan/RT-core libraries present in the container (Isaac Sim capable). The user had described it as "A6000"; it is not.
- Isaac Sim 6.2 (pip, Python 3.12) venv at `/root/autodl-tmp/envs/isaacsim62`; work dir `/root/autodl-tmp/tower_sim` (assets/, data/, checkpoints/).
- Network: pypi and pypi.nvidia.com direct; HuggingFace/GitHub need `source /etc/network_turbo`.
- Aliyun root's existing public key (`/root/.ssh/id_ed25519.pub`) is authorized there, so Aliyun can rsync directly (~30 MB/s).
- User approvals (2026-10-14, in chat): accepted the NVIDIA Isaac Sim EULA; allowed copying the public TOWER assets, Task3-2 demonstrations and our trained checkpoints to this server.
- Remote shell loops started over ssh here keep running after the client side ends: Monitor expiry does not stop them. Seen 2026-10-15. Two rules follow:
  - Bound every remote loop, e.g. `for i in $(seq 1 56)`.
  - Never put a pgrep -f pattern verbatim in a command line that another script's pgrep could match; write it as `[b]atch_task3`. A leftover `while pgrep -f "batch_task3.py.*e1_v006_"` loop once matched itself and the queue script's wait, and stalled the replica queue for 25 minutes.
- Never use passwords for any server; the user installs keys. Two MIT machines were also offered: `liuyf23@mib.media.mit.edu` (shared 8x RTX PRO 6000 Max-Q, disks ~full) and `yifeng@18.7.29.28` (single RTX 4080); the user chose the rented server instead.

Related: [[calibrated-env-allowed-as-second-eval]], [[task32-official-endpoint-urls]]

**User decision (2026-10-19 evening):** the two AutoDL GPUs are reserved for the user's own simulator data generation and later RL training. Do not put openpi/JAX training there.
- v007 closed-loop evaluation may still run there, because Isaac rendering needs RTX cards and the Aliyun H20s cannot run it. Keep it to 1–2 Isaac processes and yield when the user's data generation or RL is running.
