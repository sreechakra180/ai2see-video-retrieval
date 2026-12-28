#!/usr/bin/env bash
# All development clips: id, start offset (s), public MEVA source (from CREDIT.txt).
# usage: clips.sh OUTDIR
B=https://mevadata-public-01.s3.amazonaws.com/drops-123-r13
bash "$(dirname "$0")/fetch_clips.sh" "$1" \
  V1 16 $B/2018-03-07/16/2018-03-07.16-50-00.16-55-00.bus.G331.r13.avi \
  V2 52 $B/2018-03-15/14/2018-03-15.14-50-00.14-55-00.school.G424.r13.avi \
  V3 75 $B/2018-03-11/13/2018-03-11.13-50-00.13-54-59.school.G330.r13.avi \
  V4 45 $B/2018-03-12/10/2018-03-12.10-00-01.10-05-01.school.G423.r13.avi
