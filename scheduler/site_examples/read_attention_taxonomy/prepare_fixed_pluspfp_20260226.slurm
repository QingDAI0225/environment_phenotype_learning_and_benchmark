#!/usr/bin/env bash
#SBATCH -J k2PlusPFP20260226
#SBATCH --output=slurm_logs/%x_%j.out
#SBATCH --error=slurm_logs/%x_%j.err
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 24:00:00
set -euo pipefail
PROJECT_ROOT="${PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
export PROJECT_ROOT
PROJECT=${PROJECT_ROOT}
URL=https://genome-idx.s3.amazonaws.com/kraken/k2_pluspfp_20260226.tar.gz
ROOT=$PROJECT/reference/kraken2
DB=$ROOT/k2_pluspfp_full_20260226
EXISTING=${PROJECT_ROOT}/reference/kraken2/k2_pluspfp_20260226.tar.gz
DOWNLOADED=$ROOT/k2_pluspfp_20260226.tar.gz
EXPECTED_ARCHIVE_MD5=33cf0638cfa9cdf331a80ec493bcff08
EXPECTED_ARCHIVE_SIZE=176515776063
mkdir -p "$ROOT"

if [[ -f $DB/REFERENCE_COMPLETE.json ]]; then
  python - "$DB/REFERENCE_COMPLETE.json" <<'PY'
import json,sys
with open(sys.argv[1]) as handle: report=json.load(handle)
assert report['archive_md5']=='33cf0638cfa9cdf331a80ec493bcff08'
assert report['database_files_verified'] is True
print('[SKIP] verified full PlusPFP database already exists')
PY
  exit 0
fi
if [[ -e $DB ]]; then
  echo "[ERROR] database destination exists without completion receipt: $DB" >&2
  exit 1
fi

SOURCE_KIND=existing_verified_archive
if [[ -f $EXISTING ]] && [[ $(stat -c %s "$EXISTING") == "$EXPECTED_ARCHIVE_SIZE" ]] &&
   printf '%s  %s\n' "$EXPECTED_ARCHIVE_MD5" "$EXISTING" | md5sum --check; then
  ARCHIVE=$EXISTING
else
  SOURCE_KIND=fresh_download
  curl --fail --location --retry 8 --retry-all-errors --continue-at - \
    --output "${DOWNLOADED}.part" "$URL"
  test "$(stat -c %s "${DOWNLOADED}.part")" = "$EXPECTED_ARCHIVE_SIZE"
  printf '%s  %s\n' "$EXPECTED_ARCHIVE_MD5" "${DOWNLOADED}.part" | md5sum --check
  mv "${DOWNLOADED}.part" "$DOWNLOADED"
  ARCHIVE=$DOWNLOADED
fi

ARCHIVE_SHA256=$(sha256sum "$ARCHIVE" | awk '{print $1}')
STAGE=$ROOT/.k2_pluspfp_full_20260226.staging.${SLURM_JOB_ID:-manual}
test ! -e "$STAGE"
mkdir -p "$STAGE"
tar -xzf "$ARCHIVE" -C "$STAGE"
test -f "$STAGE/hash.k2d" && test -f "$STAGE/opts.k2d" && test -f "$STAGE/taxo.k2d"
printf '45cf7452d490ef003ccdcb9bfc9c0594  %s\n' "$STAGE/hash.k2d" | md5sum --check
printf '49638f19d399f908808082d109d07bfc  %s\n' "$STAGE/opts.k2d" | md5sum --check
printf '71b64db1ba66f9fea3804963293fb030  %s\n' "$STAGE/taxo.k2d" | md5sum --check
python - "$STAGE" "$ARCHIVE" "$ARCHIVE_SHA256" "$SOURCE_KIND" "$URL" <<'PY'
import datetime,json,sys
from pathlib import Path
root,archive,sha,source,url=sys.argv[1:]
root=Path(root)
report={
  'source_url':url,
  'source_kind':source,
  'archive_path':archive,
  'archive_size_bytes':Path(archive).stat().st_size,
  'archive_md5':'33cf0638cfa9cdf331a80ec493bcff08',
  'archive_sha256':sha,
  'database_files_verified':True,
  'database_files':{
    name:{'bytes':(root/name).stat().st_size,'md5':md5}
    for name,md5 in [
      ('hash.k2d','45cf7452d490ef003ccdcb9bfc9c0594'),
      ('opts.k2d','49638f19d399f908808082d109d07bfc'),
      ('taxo.k2d','71b64db1ba66f9fea3804963293fb030')]},
  'verified_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
}
(root/'REFERENCE_COMPLETE.json').write_text(json.dumps(report,indent=2,sort_keys=True)+'\n')
print(json.dumps(report,sort_keys=True))
PY
mv "$STAGE" "$DB"
touch "$ARCHIVE" "$DB/hash.k2d" "$DB/opts.k2d" "$DB/taxo.k2d" "$DB/REFERENCE_COMPLETE.json"
