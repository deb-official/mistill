#!/bin/bash
# DT-001 §6 status on this host: per arm, HD-S / M4 / M2M3 / M5 progress from the artefact markers.
# s6_status.sh <artifacts-dir> [arms...]   (default: every M4-*/ and HD-S-* present)
A="${1:?artifacts dir}"; shift
arms="$*"; [ -z "$arms" ] && arms=$( (ls -d "$A"/M6-* "$A"/M4na-* 2>/dev/null | sed 's#.*/M[46]\(na\)\?-##'; ls -d "$A"/HD-S-*__* 2>/dev/null | sed 's#.*/HD-S-##') | sort -u)
c () { ls "$1"/*/"$2" 2>/dev/null | wc -l; }
printf "%-34s %-9s %-14s %-14s %-14s\n" arm HD-S M4 M2M3 M5
for a in $arms; do
  st="${a%%__*}"; case "$a" in *__base) hs="$A/HD-S-$st" ;; *) hs="$A/HD-S-$a" ;; esac
  h="no"; [ -f "$hs/head_sets_contrast.json" ] && h="done" || { n=$(c "$hs" attr.npz); [ "$n" -gt 0 ] && h="$n/100"; }
  for pre in M6- M4na-; do o="$A/$pre$a"; [ -d "$o" ] || continue
    m4="$(c "$o" pass2.done)"; [ -s "$o/faithfulness2.json" ] && m4="$m4 rd"
    rs="$(c "$o" read.done)"; [ -s "$o/readside.json" ] && rs="$rs rd"
    lc="$(c "$o" locus.done)"; [ -s "$o/locus.json" ] && lc="$lc rd"
    printf "%-34s %-9s %-14s %-14s %-14s\n" "${pre}$a" "$h" "$m4" "$rs" "$lc"
  done
  [ -d "$A/M6-$a" ] || [ -d "$A/M4na-$a" ] || printf "%-34s %-9s %-14s %-14s %-14s\n" "$a" "$h" - - -
done
