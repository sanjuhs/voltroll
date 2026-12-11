#!/usr/bin/env bash
# Download the SKY130A Ciel common files and primitive devices for local smoke tests.
# No standard cell libraries. Use the complete grading image for rollouts.
set -euo pipefail
if [[ $# -ne 1 ]]; then
    echo "usage: $0 EMPTY_PDK_ROOT" >&2
    exit 2
fi
mkdir -p -- "$1"
cd -- "$1"
if [[ -n "$(ls -A)" ]]; then
    echo "Use an empty destination for the test PDK." >&2
    exit 1
fi
rev=1689ac3f2dc763876eaf967227c7dfe831b031ae
url="https://github.com/fossi-foundation/ciel-releases/releases/download/sky130-$rev"
for filename in common.tar.zst sky130_fd_pr.tar.zst; do
    curl --fail --location --retry 2 --proto '=https' --output "$filename" "$url/$filename"
done
sha256sum --check <<'HASHES'
92e3deed352b9a1aa53d47bc8f3de75e40dec013809c109d36ed4e8d13f74036  common.tar.zst
79ac105aa2710acf358572aa3762b065bcdd9ed408dc64f3c32d9fb71cdd287e  sky130_fd_pr.tar.zst
HASHES
for filename in common.tar.zst sky130_fd_pr.tar.zst; do
    tar --zstd --no-same-owner --extract --file="$filename" sky130A/
done
sha256sum --check <<'HASHES'
48de7c677e2c6e7d09b2559279de9f818be71010a4aa933d728eb4db3b133c84  sky130A/libs.tech/combined/sky130.lib.spice
HASHES
printf 'export PDK_ROOT=%q\n' "$PWD"
