---
name: experiment-dashboard-artifact
description: "Where the user's Task3-2 experiment dashboard lives (claude.ai private artifact with db + assets) and how it is refreshed"
metadata:
  node_type: memory
  type: reference
  originSessionId: 5d7cefe4-2aed-4081-b311-40031020aa9f
  modified: 2026-10-15T01:11:01.395Z
---

The user's experiment dashboard "TOWER 3-2 实验台" is a private claude.ai artifact: https://claude.ai/artifact/7MwuRoaEpmSCkZWUphvGeh (created 2026-10-15). The user chose claude.ai over the old Aliyun SSH-forwarded report site because they want to view it anywhere.

- Tabs: experiment queue (cards with created / last-activity times, user edits status and notes on the page), results matrix (model × env/protocol), videos.
- Data lives in the page's db (collections models, runs, experiments, experiment_notes, video_requests, videos, meta); media in its asset store (1 GiB quota). Nothing is embedded in the page source.
- Refresh = rerun `dashboard_20261015/build_data.py` on Aliyun (reconciliation must pass), `node dashboard_20261015/prepare_docs.mjs`, then ArtifactData batch writes. Existing docs need `if_version`. Only `update` Claude-owned fields on experiment cards so page edits survive. Steps are in `dashboard_20261015/README.md`.
- Read back `video_requests` and `experiment_notes` on each refresh; the user uses them to ask for videos and leave notes.

Related: [[rented-sim-server-autodl]], [[codex-delegation-setup]]
