#!/usr/bin/env bash
# Early OOM guard for FlashInference / llama.cpp model processes.
# Acts before the kernel OOM killer starts shooting random processes.
set -u

LOG=/var/log/flashmoe-oom-guard.log
INTERVAL=${OOM_GUARD_INTERVAL:-1}
# Thresholds in MiB of MemAvailable.
WARN_MB=${OOM_GUARD_WARN:-6144}
CRIT_MB=${OOM_GUARD_CRIT:-4096}
EMERG_MB=${OOM_GUARD_EMERG:-2560}
# PSI memory pressure (some avg10, percent) that also triggers action.
PSI_SOME=${OOM_GUARD_PSI:-25}

log() { printf '%s %s\n' "$(date -Is)" "$*" >> "$LOG" 2>/dev/null || true; }

avail_mb() {
    awk '/^MemAvailable:/ { printf "%d", $2 / 1024 }' /proc/meminfo
}

psi_some() {
    awk '/^some / { for (i=1;i<=NF;i++) if ($i ~ /^avg10=/) { split($i,a,"="); printf "%d", a[2] } }' \
        /proc/pressure/memory 2>/dev/null || echo 0
}

unload_models() {
    local did=0
    if curl -sf -m 3 -X POST http://127.0.0.1:8045/api/models/unload >/dev/null 2>&1; then
        log "unloaded FlashMoE model via API"
        did=1
    elif systemctl is-active flashmoe-server.service >/dev/null 2>&1; then
        systemctl stop flashmoe-server.service 2>/dev/null || true
        log "stopped flashmoe-server.service (API unreachable)"
        did=1
    fi
    if pgrep -f 'llama-server-next' >/dev/null 2>&1; then
        pkill -f 'llama-server-next' 2>/dev/null || true
        log "killed llama.cpp oracle process"
        did=1
    fi
    if [ "$did" -eq 0 ]; then
        log "no model process to unload"
    fi
}

kill_biggest() {
    # Kill the largest anonymous-RSS user process that is not essential.
    local victim
    victim=$(ps -eo pid=,comm=,rss= --sort=-rss \
        | awk '$1 != 1 && $2 !~ /^(systemd|dbus-daemon|kthreadd|ksoftirqd|migration|rcu_|watchdog|kswapd|flashmoe-oom-guard)$/ && $3 > 200000 { print $1; exit }')
    if [ -n "$victim" ]; then
        log "EMERGENCY: killing PID $victim ($(ps -p "$victim" -o comm= 2>/dev/null))"
        kill -9 "$victim" 2>/dev/null || true
    else
        log "EMERGENCY: no safe victim found"
    fi
}

log "guard started (warn=${WARN_MB}MB crit=${CRIT_MB}MB emerg=${EMERG_MB}MB psi=${PSI_SOME}%)"
crit_latched=0
emerg_latched=0

while true; do
    avail=$(avail_mb)
    psi=$(psi_some)

    if [ "$avail" -lt "$EMERG_MB" ]; then
        if [ "$emerg_latched" -eq 0 ]; then
            log "EMERGENCY: MemAvailable=${avail}MB, PSI=${psi}%"
            unload_models
            kill_biggest
            emerg_latched=1
        fi
    elif [ "$avail" -lt "$CRIT_MB" ] || [ "$psi" -ge "$PSI_SOME" ]; then
        if [ "$crit_latched" -eq 0 ]; then
            log "CRITICAL: MemAvailable=${avail}MB, PSI=${psi}%"
            unload_models
            crit_latched=1
        fi
    elif [ "$avail" -lt "$WARN_MB" ]; then
        if [ "$crit_latched" -eq 1 ]; then
            log "recovered: MemAvailable=${avail}MB"
            crit_latched=0
            emerg_latched=0
        fi
    else
        if [ "$crit_latched" -eq 1 ]; then
            log "recovered: MemAvailable=${avail}MB"
            crit_latched=0
            emerg_latched=0
        fi
    fi
    sleep "$INTERVAL"
done
