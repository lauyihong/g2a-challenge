# 方案 B：MIT 机器直接开放 443，不经 Cloudflare（仅计划，未执行）

状态（2026-10-15 05:40 UTC）：**只是计划**。外部能否连进 18.7.29.28 的高端口还**没有实测**——
临时监听 + 阿里云 `/dev/tcp` 入站测试被本会话的自动权限审核拦下，没有运行（见 README.md）。
下面所有 `sudo` 命令都由**用户本人**执行；Claude 不使用 sudo。

## 0. 思路

- 网关（Python websockets）在用户态自己做 TLS，监听高端口 `19443`；ACME HTTP-01 验证用 `19080`。
- 用户用 iptables 把外部的 `443 → 19443`、`80 → 19080` 重定向过去（只改 nat PREROUTING，不碰其他规则）。
- 证书由用户态 ACME 客户端（`lego`，单个静态二进制，放在 `~/tower_endpoint/bin`）签发，
  续期也在用户态（crontab 或 tmux 循环），不需要 root。
- 官网提交的地址形如 `wss://<主机名或IP>/policy/<路由名>/<密钥>`，完整 URL 只写在
  `~/tower_endpoint/private/URL.txt` 与本机 `submission/TASK32_MODELS_PRIVATE.txt`。

## 1. 先做的检查（用户态，无需 sudo）

```bash
# 端口是否空闲（机器上已有 8443/8081/8090/8787/8888 等他人服务，不要复用）
ss -ltn | grep -E ':(19443|19080)\b' || echo free
# 校园边界防火墙是否放行：在 MIT 上临时监听，再从外部（阿里云或家里）连
python3 -m http.server 19080 --bind 0.0.0.0     # Ctrl-C 结束
# 外部： timeout 5 bash -c 'exec 3<>/dev/tcp/18.7.29.28/19080 && echo OPEN' || echo CLOSED
```

如果高端口从外部就连不上，说明 MIT 网络在边界拦截入站，443/80 多半也一样，需要先向
MIT IS&T / Media Lab 网管申请放行（这一步 iptables 解决不了）。

## 2. 用户执行的 sudo 命令

查看现状（只读）：

```bash
sudo iptables -t nat -S PREROUTING
sudo ufw status verbose          # 若显示 inactive 可跳过 ufw 部分
```

加两条重定向（`-C` 先检查，避免重复添加）：

```bash
sudo iptables -t nat -C PREROUTING -p tcp --dport 443 -j REDIRECT --to-ports 19443 2>/dev/null \
  || sudo iptables -t nat -A PREROUTING -p tcp --dport 443 -j REDIRECT --to-ports 19443
sudo iptables -t nat -C PREROUTING -p tcp --dport 80 -j REDIRECT --to-ports 19080 2>/dev/null \
  || sudo iptables -t nat -A PREROUTING -p tcp --dport 80 -j REDIRECT --to-ports 19080
```

如果 ufw 是 active：REDIRECT 之后 filter 表看到的是改写后的端口，所以放行的是高端口：

```bash
sudo ufw allow 19443/tcp
sudo ufw allow 19080/tcp
```

说明：PREROUTING 只处理从外部进来的包；在本机上测 `https://127.0.0.1:443` 不会被重定向，本机自测直接连 19443。

### 持久化（重启后自动恢复）

这台机器上有 Docker（32768–32773 等端口），**不要**用 `netfilter-persistent save`：
它会把 Docker 动态生成的规则一起存下来，开机时和 Docker 冲突。改用一个只加这两条规则的 systemd 单元：

```bash
sudo tee /etc/systemd/system/tower-443-redirect.service >/dev/null <<'EOF'
[Unit]
Description=Redirect 443->19443 and 80->19080 for the user-space Task3-2 gateway
After=network-online.target
Wants=network-online.target
[Service]
Type=oneshot
RemainAfterExit=yes
ExecStart=/bin/sh -c 'iptables -t nat -C PREROUTING -p tcp --dport 443 -j REDIRECT --to-ports 19443 2>/dev/null || iptables -t nat -A PREROUTING -p tcp --dport 443 -j REDIRECT --to-ports 19443'
ExecStart=/bin/sh -c 'iptables -t nat -C PREROUTING -p tcp --dport 80 -j REDIRECT --to-ports 19080 2>/dev/null || iptables -t nat -A PREROUTING -p tcp --dport 80 -j REDIRECT --to-ports 19080'
ExecStop=-/sbin/iptables -t nat -D PREROUTING -p tcp --dport 443 -j REDIRECT --to-ports 19443
ExecStop=-/sbin/iptables -t nat -D PREROUTING -p tcp --dport 80 -j REDIRECT --to-ports 19080
[Install]
WantedBy=multi-user.target
EOF
sudo systemctl daemon-reload
sudo systemctl enable --now tower-443-redirect.service
```

撤销：`sudo systemctl disable --now tower-443-redirect.service && sudo rm /etc/systemd/system/tower-443-redirect.service && sudo systemctl daemon-reload`。

不推荐的替代：`sudo setcap cap_net_bind_service=+ep <python>` 让进程直接绑 443。
它作用在解释器上（同一个 python 跑的任何脚本都能绑低端口），共享机器上范围太大。

## 3. 证书（全部用户态）

### 选项 1：DuckDNS 域名 + Let's Encrypt（90 天，推荐）

1. 用户在 duckdns.org 登录，建一个子域名（例如 `xxx.duckdns.org`）指向 18.7.29.28，拿到 DuckDNS token。
   token 只存在 `~/tower_endpoint/private/duckdns.env`（chmod 600），不进日志或仓库。
2. 用 DNS-01 验证，**不需要开放 80 端口**：

```bash
. ~/tower_endpoint/private/duckdns.env          # 提供 DUCKDNS_TOKEN
~/tower_endpoint/bin/lego --path ~/tower_endpoint/private/lego --accept-tos --email <用户邮箱> \
  --dns duckdns --domains xxx.duckdns.org run
# 续期（证书剩余 < 30 天时才会真正续），可放进用户 crontab：
~/tower_endpoint/bin/lego --path ~/tower_endpoint/private/lego --email <用户邮箱> \
  --dns duckdns --domains xxx.duckdns.org renew --days 30
```

   `--accept-tos` 表示接受 Let's Encrypt 订户协议，必须由用户本人决定。
3. 不想用 DNS-01 时也可以用 HTTP-01：`--http --http.port :19080`（依赖第 2 节的 80→19080 重定向）。

### 选项 2：IP 地址短期证书（无需域名）

Let's Encrypt 的 IP 地址证书只在 `shortlived` 配置下签发（有效期约 6 天），只能用 HTTP-01 或 TLS-ALPN-01，
所以必须先完成第 2 节的 80（或 443）重定向。lego 需支持 ACME profile 与 IP 标识的版本，用前查当前文档：

```bash
~/tower_endpoint/bin/lego --path ~/tower_endpoint/private/lego --accept-tos --email <用户邮箱> \
  --http --http.port :19080 --domains 18.7.29.28 run --profile shortlived
```

约每 3 天续一次，必须自动化；续期失败 6 天内证书就过期，评测会断。风险比选项 1 大。

### 网关加载证书

网关在 19443 上用 `ssl.SSLContext(PROTOCOL_TLS_SERVER)` 加载
`~/tower_endpoint/private/lego/certificates/<名字>.crt/.key`；续期后需要重启网关才会加载新证书
（重启前确认官网上没有排队、运行中或可补跑的条目引用这个端点）。

## 4. 与 Cloudflare Quick Tunnel 的对比

| | Quick Tunnel（现状） | 方案 B |
|---|---|---|
| 需要 sudo | 否 | 是（两条 iptables 规则，一次性） |
| 域名稳定 | 否，隧道进程重启就变 | 是 |
| 中间环节 | worker → Cloudflare 边缘 → cloudflared → 网关 | worker → 网关 |
| 证书 | Cloudflare 提供 | 用户态 ACME，自行续期 |
| 前提 | 无 | MIT 边界防火墙放行入站 443（未验证） |
