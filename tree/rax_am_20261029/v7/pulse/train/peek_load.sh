#!/bin/bash
# [v7t4 pulse] Aliyun, read only: who holds the threads and the CPU right now.
uptime
ps -eLo nice,pid,comm --no-headers | awk '$1==5{c[$2" "$3]++} END{for(k in c)print c[k],k}' | sort -rn | head -6
ps -eo pid,nice,nlwp,etimes,pcpu,args --sort=-pcpu | head -14 | cut -c1-170
