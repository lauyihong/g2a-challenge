#!/bin/bash
# Writes $W/weights_manifest.tsv (repo, commit, relpath, bytes, sha256) for every file in the
# downloaded HF snapshots, plus a total line. Refuses if any *.incomplete blob remains.
set -euo pipefail
source /nvme4/tower-challenge-training/molmoact2_20261020/scripts/env.sh
OUT=$W/weights_manifest.tsv
if find "$HF_HUB_CACHE" -name '*.incomplete' | grep -q .; then
  echo "incomplete blobs present; not writing manifest" >&2; exit 2
fi
printf 'repo\tcommit\tpath\tbytes\tsha256\tlfs_oid_check\n' > "$OUT.tmp"
total=0
for repo in allenai--MolmoAct2 allenai--MolmoAct2-FAST-Tokenizer; do
  for snap in "$HF_HUB_CACHE"/models--$repo/snapshots/*; do
    commit=$(basename "$snap")
    while IFS= read -r -d '' f; do
      rel=${f#"$snap"/}
      bytes=$(stat -L -c %s "$f")
      sha=$(sha256sum -b < "$f" | cut -d' ' -f1)
      blob=$(basename "$(readlink -f "$f")")
      # LFS blobs are stored under their sha256 oid; small git files under a 40-hex git blob id.
      if [[ $blob =~ ^[0-9a-f]{64}$ ]]; then
        if [[ $blob == "$sha" ]]; then chk=lfs_oid_match; else chk=LFS_OID_MISMATCH; fi
      else chk=git_blob; fi
      printf '%s\t%s\t%s\t%s\t%s\t%s\n' "${repo/--//}" "$commit" "$rel" "$bytes" "$sha" "$chk" >> "$OUT.tmp"
      total=$((total + bytes))
    done < <(find -L "$snap" -type f -print0 | sort -z)
  done
done
printf 'TOTAL\t-\t-\t%s\t-\t-\n' "$total" >> "$OUT.tmp"
mv "$OUT.tmp" "$OUT"
sha256sum "$OUT"
column -t -s $'\t' "$OUT" | cut -c1-160
