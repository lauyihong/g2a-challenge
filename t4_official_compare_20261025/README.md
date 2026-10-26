# Task4 RAX v3：官网结果与本地 dev 预测对照（t4-discussion-20261025）

本地数字都是 v007t4 复刻里的代理分数（t4_proxy_v0 严格口径 / v0b 支撑口径），不是官方成绩。

## 文件

- `local/`：本地 v3 的逐局结果，从 AutoDL 拷来，只读。
  - `summary_{dev_v3,dev2_v3,e1025_rax3}_task4-{2,3}.json`：原始 summary。
  - `rescore_{dev_v3,dev2_v3}.json`：用 rax_policy_20261024/eval 的本地版 rescore.py 在 AutoDL CPU 上重算的 v0/v0b。
    - AutoDL 上的 t4_proxy.py 是旧版，只有 v0；本地版多一个 v0b 选项，v0 路径相同。
    - 重算结果和 rax_policy_20261024/REPORT.md 的数字逐项一致。
- `fetch_obslog.sh`：把 Aliyun 上两个 v3 端点的 obslog 拷到 `obslog/`（只读）。
- `compare_official_t4.py`：生成 `REPORT_OFFICIAL_T4.md`。

## 对照方法

官网逐局结果没有工况标签（比赛期间不公开场景种子），所以分两层比：

1. **成功数**：官网 10 局（每个工况 1 局）的成功数，和本地 dev_t4_v1 + dev_t4_v2 合并后（每个工况 8 局）按工况成功率算出的分布比。用 Poisson-binomial 分布，成功率取 Jeffreys 估计 (k+0.5)/(n+1)。
2. **逐局**：官网每局的成功、进度、倒塌、完成时间，配上端点 obslog 里程序自己对这一局的推送核验结论。
   - 参照表：本地 80 局里"程序核验全部通过"和代理成败的联表。4-2 上核验没全过的 13 局全部失败；核验全过的 67 局里 59 局成功。
   - 只有官网 attempt id 与 obslog trial_id 完全相同才配对，不按顺序或时间猜着配。

本地预测（v3，每个变体 10 局）：

| 变体 | v0 期望 | v0 90% 区间 | v0b 期望 | v0b 90% 区间 | 高摩擦 / Combined |
|---|---|---|---|---|---|
| 4-2 | 7.4 | 6–8 | 7.9 | 6–9 | 0/8、0/8 |
| 4-3 | 5.8 | 4–7 | 7.3 | 5–9 | 0/8、0–1/8 |

本地成功局的完成时间：4-2 中位 108.8 s（108.7–120.6 s），4-3 中位 163.1 s（152.3–189.6 s）。程序是定时执行的，官网成功局的完成时间如果差得多，说明时序或仿真不一致。

## 用法

1. 官网评完后，由用户本人导出结果（需要登录）：
   ```
   tower result --run <run-id> --json .\official_results\result-rax-t4-2-v3.json
   ```
   4-3 同样导出一份。
2. 然后运行：
   ```
   bash t4_official_compare_20261025/fetch_obslog.sh
   python -I t4_official_compare_20261025/compare_official_t4.py --official 4-2=official_results/result-rax-t4-2-v3.json --official 4-3=official_results/result-rax-t4-3-v3.json --obslog 4-2=t4_official_compare_20261025/obslog/t4-2i30-v3.jsonl --obslog 4-3=t4_official_compare_20261025/obslog/t4-3i30-v3.jsonl
   ```
   本机 python 用 uv 装的 3.12（`%APPDATA%\uv\python\cpython-3.12-windows-x86_64-none\python.exe`）。

## 已验证

- 用假的官网结果文件跑通了全部报告段落（测试文件只放在会话临时目录）。
- 用 10-24 v3 端到端测试的 obslog 验证了逐局重建：4-2 4 局、每局 235 次请求；4-3 2 局、每局 337 次请求，程序全部核验通过，与 REPORT §5 一致。
