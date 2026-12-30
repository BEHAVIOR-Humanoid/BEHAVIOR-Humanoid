#!/usr/bin/env bash
# scripts/setup_pico_ethernet.sh
#
# Set up a direct point-to-point ethernet link between this workstation and a
# PICO 4 / PICO 4 Ultra headset, so teleop runs off the contended Wi-Fi airtime.
# End to end:
#   1. Create / verify a NetworkManager 'shared' profile on the workstation NIC
#      (gives it 10.42.0.1/24, runs dnsmasq for DHCP, sets up NAT to Wi-Fi).
#   2. Wait for cable carrier and the connection to come up.
#   3. Wait for the PICO to DHCP its eth0 from us.
#   4. Connect adb over the new wired IP (uses USB if one-time tcpip setup is needed).
#   5. Disable PICO Wi-Fi so Android makes eth0 the primary network — see
#      "Why disable Wi-Fi" below.
#   6. Verify ping in both directions and PICO internet via NAT.
#
# Why disable Wi-Fi (bh-specific):
#   bh's video path is a PC -> headset DIAL-OUT: the PICO opens the cmd channel
#   (13579) to us and, in OPEN_CAMERA, hands us its own IP:port; pico_stream
#   then opens a FRESH TCP connection TO the PICO to push H.264
#   (h264_pico_server.py `_connect_stream_client` -> sock.connect). That is an
#   unsolicited INBOUND connection to the headset. Android drops unsolicited
#   inbound on any non-primary network, so while Wi-Fi stays primary the PC's
#   dial-out to the PICO's eth0 address is dropped -> tracking works but NO
#   image reaches the headset. Disabling Wi-Fi makes eth0 primary and unblocks
#   the video. (This is the same reason Parrot's Quest setup disables Wi-Fi.)
#
# One-time PICO setup (before first run):
#   - Enable Developer Mode + USB debugging on the PICO (Settings -> Developer,
#     at the end of the settings list; you may first need to register a PICO
#     developer account).
#   - Plug the PICO into this workstation by USB-C once. The PICO shows NO
#     on-headset pop-up; instead, in Settings -> Developer turn ON the
#     "USB data transfer" option. After that, `adb devices` should list it.
#   - Use a USB-C -> ethernet adapter with a well-supported chipset
#     (Realtek RTL8153 / ASIX AX88179). The PICO has one USB-C port, so it holds
#     either the adapter OR the USB-C data cable, not both.
#
# After this script: in the XRoboToolkit PC Service, set the PC Service address
# to 10.42.0.1 so the headset dials the wire (see the printed summary).
#
# Idempotent — safe to re-run.
#
# Override defaults via env:
#   ETH_IFACE=<iface>          workstation NIC the cable plugs into (auto-detected if unset)
#   PROFILE=pico-direct        NetworkManager connection name
#   ADB_PORT=5555              adb tcpip port
#   KEEP_PICO_WIFI=1           do NOT disable PICO Wi-Fi (tracking-only; video will NOT stream)

set -euo pipefail

ETH_IFACE="${ETH_IFACE:-}"
PROFILE="${PROFILE:-pico-direct}"
ADB_PORT="${ADB_PORT:-5555}"
SHARED_PREFIX="10.42.0."

say()  { printf '\033[1;34m›\033[0m %s\n' "$*"; }
ok()   { printf '\033[1;32m✓\033[0m %s\n' "$*"; }
warn() { printf '\033[1;33m!\033[0m %s\n' "$*" >&2; }
die()  { printf '\033[1;31m✗\033[0m %s\n' "$*" >&2; exit 1; }

require_cmd() { command -v "$1" >/dev/null 2>&1 || die "missing required command: $1"; }

require_cmd nmcli
require_cmd adb
require_cmd ip

# Auto-detect the wired ethernet NIC when ETH_IFACE is unset. systemd derives
# predictable names from the PCI slot, so the NIC differs per machine (e.g.
# enp3s0 on one box, enp6s0 on another). A candidate is a real-hardware (has a
# PCI 'device'), non-wireless, ARPHRD_ETHER (type 1) interface; prefer one with
# a cable plugged in (carrier up). Override with ETH_IFACE=... if the guess is wrong.
detect_eth_iface() {
    local path iface carrier
    local -a eths=() up=()
    for path in /sys/class/net/*; do
        iface=$(basename "$path")
        [[ "$(cat "$path/type" 2>/dev/null)" == "1" ]] || continue
        [[ -e "$path/device" ]] || continue
        [[ -d "$path/wireless" || -e "$path/phy80211" ]] && continue
        eths+=("$iface")
        carrier=$(cat "$path/carrier" 2>/dev/null || echo 0)
        [[ "$carrier" == "1" ]] && up+=("$iface")
    done
    if (( ${#up[@]} >= 1 )); then
        (( ${#up[@]} > 1 )) && warn "multiple cabled ethernet NICs (${up[*]}); using ${up[0]} — override with ETH_IFACE=..."
        printf '%s\n' "${up[0]}"; return 0
    fi
    if (( ${#eths[@]} >= 1 )); then
        warn "no ethernet NIC has a cable yet; falling back to ${eths[0]} — override with ETH_IFACE=..."
        printf '%s\n' "${eths[0]}"; return 0
    fi
    return 1
}

if [[ -z "$ETH_IFACE" ]]; then
    ETH_IFACE=$(detect_eth_iface) || die "no wired ethernet interface found (set ETH_IFACE=...)"
    say "auto-detected wired NIC: $ETH_IFACE (override with ETH_IFACE=...)"
fi

[[ -d "/sys/class/net/${ETH_IFACE}" ]] || die "interface ${ETH_IFACE} not found (set ETH_IFACE=...)"

LEASES_FILE="/var/lib/NetworkManager/dnsmasq-${ETH_IFACE}.leases"

# Prompt once for sudo so later non-interactive sudo calls (lease read, nmcli) work.
# Refresh in the background so long-running waits don't outlive the cache window.
say "this script needs sudo for nmcli/dnsmasq lease access"
sudo -v || die "sudo authentication required"
( while true; do sleep 60; sudo -n true 2>/dev/null || exit; done ) &
SUDO_KEEPALIVE_PID=$!
trap 'kill "$SUDO_KEEPALIVE_PID" 2>/dev/null || true' EXIT

setup_profile() {
    if nmcli -g NAME connection show | grep -qx "$PROFILE"; then
        say "NM profile '$PROFILE' already exists"
    else
        say "creating NM profile '$PROFILE' (shared mode on $ETH_IFACE)"
        sudo nmcli connection add type ethernet ifname "$ETH_IFACE" con-name "$PROFILE" \
            ipv4.method shared ipv6.method ignore \
            connection.autoconnect yes connection.autoconnect-priority 100 >/dev/null
    fi

    if nmcli -g NAME connection show | grep -qx "Wired connection 1"; then
        local ac
        ac=$(nmcli -g connection.autoconnect connection show "Wired connection 1")
        if [[ "$ac" == "yes" ]]; then
            say "disabling autoconnect on default 'Wired connection 1' so it won't fight us"
            sudo nmcli connection modify "Wired connection 1" connection.autoconnect no
        fi
    fi
}

wait_for_link() {
    local carrier_path="/sys/class/net/${ETH_IFACE}/carrier"
    if [[ "$(cat "$carrier_path" 2>/dev/null || echo 0)" != "1" ]]; then
        warn "no link on $ETH_IFACE — plug in the cable now:"
        warn "    workstation $ETH_IFACE  ↔  ethernet cable  ↔  USB-C adapter on PICO"
        local i=0
        while [[ "$(cat "$carrier_path" 2>/dev/null || echo 0)" != "1" ]]; do
            sleep 1; i=$((i+1)); (( i > 120 )) && die "timed out waiting for $ETH_IFACE carrier"
        done
    fi
    ok "link up on $ETH_IFACE"

    # ensure pico-direct is the active profile on this NIC
    local active
    active=$(nmcli -g GENERAL.CONNECTION device show "$ETH_IFACE" 2>/dev/null || true)
    if [[ "$active" != "$PROFILE" ]]; then
        say "activating '$PROFILE' on $ETH_IFACE (was: '${active:-none}')"
        sudo nmcli connection up "$PROFILE" >/dev/null
    fi

    # quick sanity: workstation should now own 10.42.0.1
    local addr
    addr=$(ip -br addr show "$ETH_IFACE" | awk '{print $3}')
    [[ "$addr" == "${SHARED_PREFIX}1/24" ]] || warn "unexpected address on $ETH_IFACE: ${addr:-<none>}"
}

wait_for_pico_lease() {
    say "waiting for PICO to DHCP an address from $LEASES_FILE..."
    local i=0
    while ! sudo -n cat "$LEASES_FILE" 2>/dev/null | awk -v p="$SHARED_PREFIX" '$3 ~ "^"p {found=1; exit} END{exit !found}'; do
        sleep 1; i=$((i+1))
        (( i > 60 )) && die "no DHCP lease appeared; check the USB-C ethernet adapter on the PICO is seated and the cable has both ends plugged in (verify with 'adb shell ip -br link' over USB — eth0 should show up; some adapters use chipsets the PICO kernel doesn't support)"
    done
    PICO_IP=$(sudo cat "$LEASES_FILE" | awk -v p="$SHARED_PREFIX" '$3 ~ "^"p {print $3; exit}')
    [[ -n "${PICO_IP:-}" ]] || die "could not parse PICO IP from $LEASES_FILE"
    ok "PICO is at $PICO_IP"
}

setup_adb() {
    # if adbd is already in TCP mode (from a prior run), this connects directly with no USB needed.
    say "trying direct adb connect to ${PICO_IP}:${ADB_PORT}"
    adb connect "${PICO_IP}:${ADB_PORT}" >/dev/null 2>&1 || true
    sleep 1
    if adb -s "${PICO_IP}:${ADB_PORT}" shell true >/dev/null 2>&1; then
        ok "adb connected (PICO already in TCP mode)"
        return
    fi

    # fall back: need USB to flip adbd into TCP mode (one-time per PICO reboot)
    warn "adb-over-wire failed; need USB cable for a one-time tcpip switch"
    warn "  PICO has ONE USB-C port — TEMPORARILY unplug the ethernet adapter and"
    warn "  plug a USB-C data cable from workstation → PICO"
    warn "  NOTE: the PICO shows NO on-headset pop-up when you plug in USB-C. There is"
    warn "  → no prompt to accept — instead PUT ON the PICO, go to Settings → Developer"
    warn "    (at the end of the settings list), and turn ON the 'USB data transfer'"
    warn "    option; that authorizes adb. The script can't proceed until you do."
    local i=0 hinted=0
    while ! adb devices | awk 'NR>1 && $2=="device" && $1 !~ /:/{found=1; exit} END{exit !found}'; do
        if (( ! hinted )) && adb devices | awk 'NR>1 && $2=="unauthorized"{u=1} END{exit !u}'; then
            warn "  USB device detected but UNAUTHORIZED — turn ON 'USB data transfer' in Settings → Developer on the headset (there is no pop-up prompt)"
            hinted=1
        fi
        sleep 2; i=$((i+1))
        (( i > 120 )) && die "no USB adb device authorized after 4 minutes — did you enable Developer Mode + USB debugging on the PICO and turn ON 'USB data transfer' in Settings → Developer?"
    done
    ok "USB adb device authorized"

    say "switching adbd to tcp:${ADB_PORT}"
    adb tcpip "$ADB_PORT" >/dev/null
    sleep 2

    warn "now SWAP BACK on the PICO:"
    warn "  unplug the USB-C data cable, replug the USB-C ethernet adapter"
    say "retrying the wired adb connection (timeout 120s)…"
    i=0
    while true; do
        adb connect "${PICO_IP}:${ADB_PORT}" >/dev/null 2>&1 || true
        if adb -s "${PICO_IP}:${ADB_PORT}" shell true >/dev/null 2>&1; then
            printf '\n'
            ok "adb connected via ${PICO_IP}:${ADB_PORT}"
            return
        fi
        sleep 2; i=$((i+1))
        printf '\r\033[1;34m›\033[0m   still retrying wired adb… %ds / 120s\033[K' "$((i*2))"
        (( i > 60 )) && { printf '\n'; die "adb-over-wire still failing after 2 minutes — check ethernet adapter is replugged and link is up"; }
    done
}

disable_pico_wifi() {
    if [[ "${KEEP_PICO_WIFI:-0}" == "1" ]]; then
        warn "KEEP_PICO_WIFI=1: leaving PICO Wi-Fi enabled — tracking will work but the"
        warn "  H.264 video stream (PC→PICO dial-out) will be DROPPED by Android's"
        warn "  per-network firewall, so no image reaches the headset. Unset to stream video."
        return
    fi
    say "disabling PICO Wi-Fi so eth0 becomes the primary network (Android drops unsolicited inbound on non-primary networks — bh's video stream is a PC→PICO dial-out)"
    adb -s "${PICO_IP}:${ADB_PORT}" shell svc wifi disable
    sleep 2
}

verify() {
    say "verifying bidirectional reachability"
    local ok_w2p=0
    if ping -c 2 -W 2 "$PICO_IP" >/dev/null 2>&1; then
        ok "workstation → PICO ($PICO_IP) ping OK"; ok_w2p=1
    else
        sleep 3
        if ping -c 2 -W 2 "$PICO_IP" >/dev/null 2>&1; then
            ok "workstation → PICO ping OK (after settle)"; ok_w2p=1
        else
            warn "workstation → PICO still failing — try unplug/replug the USB-C adapter, then re-run this script"
        fi
    fi
    adb -s "${PICO_IP}:${ADB_PORT}" shell ping -c 1 -W 2 10.42.0.1 >/dev/null 2>&1 \
        && ok "PICO → workstation (10.42.0.1) ping OK"
    adb -s "${PICO_IP}:${ADB_PORT}" shell ping -c 1 -W 2 8.8.8.8 >/dev/null 2>&1 \
        && ok "PICO → internet via NAT OK"
    return $((1 - ok_w2p))
}

print_summary() {
    cat <<EOF

──────── done ────────
PICO IP (over wire)  : ${PICO_IP}
Workstation IP       : 10.42.0.1
adb endpoint         : ${PICO_IP}:${ADB_PORT}

NEXT — point teleop at the wire:
  In the XRoboToolkit PC Service, set the PC Service address to 10.42.0.1
  (the workstation's wired IP), NOT its Wi-Fi IP. The PICO then dials 10.42.0.1
  for tracking, and pico_stream dials the PICO back over the wire for video.
  Ports are fixed by this repo: 13579 (cmd) / 12345 (H.264 stream).

Start teleoperation from the repo root.
  ./bh teleop

To re-enable PICO Wi-Fi later:
  adb -s ${PICO_IP}:${ADB_PORT} shell svc wifi enable
(but re-enabling Wi-Fi makes it primary again, so the PC→PICO video dial-out
stops streaming until Wi-Fi is off.)

To revert the workstation NIC to a normal LAN cable:
  nmcli connection modify "Wired connection 1" connection.autoconnect yes
  nmcli connection up "Wired connection 1"
EOF
}

main() {
    setup_profile
    wait_for_link
    wait_for_pico_lease
    setup_adb
    disable_pico_wifi
    verify || true
    print_summary
}

main "$@"
