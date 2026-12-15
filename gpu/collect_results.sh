#!/usr/bin/env bash
# Packs everything worth carrying back to Windows, and nothing that is not.
#
# Checkpoints are gigabytes and reproducible from the adapter plus the config;
# adapters are megabytes. So adapters, metrics, evaluation reports, logs and
# manifests travel; checkpoints stay unless --with-checkpoints is given.
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
WITH_CKPT=0
[ "${1:-}" = "--with-checkpoints" ] && WITH_CKPT=1
STAMP=$(date -u +%Y%m%dT%H%M%SZ)
OUT="$ROOT/boussole-gpu-results-$STAMP.tar.gz"
say "Collecting results"
cd "$ROOT"
LIST=$(mktemp)
for p in runs/*/adapter runs/*/metrics.json runs/*/run.json runs/*/dry_run.json \
         runs/eval runs/logs runs/pipeline_state.json gpu/models.lock.json \
         gpu/requirements.lock.txt training/datasets/manifest.json; do
  [ -e "$p" ] && echo "$p" >> "$LIST"
done
if [ "$WITH_CKPT" = "1" ]; then
  for p in runs/*/checkpoint-*; do [ -e "$p" ] && echo "$p" >> "$LIST"; done
  info "including checkpoints (this will be large)"
else
  info "excluding checkpoints; pass --with-checkpoints to include them"
fi
[ -s "$LIST" ] || die "nothing to collect yet"
tar -czf "$OUT" -T "$LIST"
rm -f "$LIST"
sha256sum "$OUT" | tee "$OUT.sha256"
info "size: $(du -h "$OUT" | cut -f1)"
echo
info "Copy it to Windows with:"
info "  scp '$(hostname):$OUT' ."
info "Then verify and integrate:"
info "  Get-FileHash .\\$(basename "$OUT") -Algorithm SHA256"
info "  .\\deploy\\windows\\Integrate-GpuResults.ps1 -Archive .\\$(basename "$OUT")"
