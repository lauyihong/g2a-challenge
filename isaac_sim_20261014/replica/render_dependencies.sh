#!/bin/bash
set -eu
mkdir -p /root/autodl-tmp/tower_sim/replica/vendor
cd /root/autodl-tmp/tower_sim/replica/vendor
apt-get download libnvidia-gl-580-server
dpkg-deb -x libnvidia-gl-580-server_*.deb extracted
find extracted -name '*nvoptix*' -o -name '*ngx*'
mkdir -p /usr/share/nvidia
if test -f extracted/usr/share/nvidia/nvoptix.bin; then cp extracted/usr/share/nvidia/nvoptix.bin /usr/share/nvidia/nvoptix.bin; fi
