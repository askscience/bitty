#!/usr/bin/env bash
# End-to-end check of a built bitty and stage engine, used by the release workflow on Linux
# and on Windows (Git Bash) before anything is published.
#
#   scripts/ci-smoke.sh <bitty> <bitty-stage> <small model.gguf>
#
# It starts two nodes on this machine, generates through both, restarts the leader and
# generates again (the worker has to register again by itself), then drives the background
# runtime the way the updater does: start, restart, stop.
set -euo pipefail

native() { if command -v cygpath > /dev/null 2>&1; then cygpath -m "$1"; else echo "$1"; fi; }

BITTY="$1"
MODEL="$(native "$3")"
BITTY_STAGE_BIN="$(native "$2")"
export BITTY_STAGE_BIN BITTY_STAGE_THREADS=2
export BITTY_DRAFT_MODEL="$MODEL" BITTY_DRAFT_THREADS=2 BITTY_TIMING=1
# On one machine a pass with guesses costs more than the trip it saves, and the leader would
# send few: the check is that guesses from text work, so they go out every time.
export BITTY_GUESS_COUNT=4
# the splits give the same text as the whole model only with the states in f16
export BITTY_WIRE=f16
WORK="$(mktemp -d)"
DATA="$(native "$WORK")"
PIDS=()

cleanup() {
    for pid in "${PIDS[@]}"; do kill "$pid" 2> /dev/null || true; done
    "$BITTY" stop --data-dir "$DATA/runtime" > /dev/null 2>&1 || true
    sleep 1
    rm -rf "$WORK" 2> /dev/null || true
}
trap cleanup EXIT

show_logs() { for log in "$WORK"/*.log; do echo "--- $log"; tail -n 40 "$log"; done; }
die() { echo "FAILED: $*" >&2; show_logs >&2; exit 1; }

# No call of bitty may hang the release: each one gets a time limit, and a call that runs
# into it fails the check with the logs of the nodes.
limited() {
    local seconds="$1" code=0
    shift
    timeout "$seconds" "$@" || code=$?
    if [ "$code" = 124 ]; then
        echo "TIMED OUT after $seconds seconds: ${*:2}" >&2
        show_logs >&2
    fi
    return "$code"
}

"$BITTY" version

leader() {
    "$BITTY" node --no-iroh --model "$MODEL" --layers 24 --listen 127.0.0.1:50551 --worker-listen 127.0.0.1:50561 \
        --node-id n0 --cluster-token tok --data-dir "$DATA/n0" >> "$WORK/n0.log" 2>&1 &
    LEADER=$!
    PIDS+=("$LEADER")
}
# Without guesses: a pass of several tokens can change a logit by a few tenths, and the
# text is compared after the restart of the leader.
generate() {
    limited 120 "$BITTY" generate --node 127.0.0.1:50551 --cluster-token tok --data-dir "$DATA/client" \
        --prompt "Name three colours." --seed 7 --max-tokens 24 --no-draft "$@" 2> "$WORK/client.log"
}
# the nodes need a moment to load and to find each other: ask until both layer ranges answer
generate_when_ready() {
    local text
    for _ in $(seq 1 30); do
        if text="$(generate)" && [ -n "$text" ] && grep -q "joined scheduler" "$WORK/n1.log"; then
            echo "$text"
            return 0
        fi
        sleep 2
    done
    return 1
}

echo "== two nodes"
leader
worker() {
    "$BITTY" node --no-iroh --model "$MODEL" --layers 24 --join 127.0.0.1:50551 --listen 127.0.0.1:50571 \
        --node-id n1 --cluster-token tok --data-dir "$DATA/n1" >> "$WORK/n1.log" 2>&1 &
    WORKER=$!
    PIDS+=("$WORKER")
}
worker
first="$(generate_when_ready)" || die "no text from two nodes"
echo "$first"

echo "== hidden states in 8, 4, 3 and 2 bits, and guesses lighter than their token"
for wire in q8 q4 q3 q2 q3/q2; do
    small="$(generate --wire "$wire")" || die "no text with --wire $wire"
    [ -n "$small" ] || die "empty text with --wire $wire"
done

echo "== a conversation the workers keep"
said="$(generate --conversation smoke-chat)" || die "no text in the first turn of a conversation"
[ -n "$said" ] || die "empty first turn"
again="$(generate --conversation smoke-chat --prompt "And three more.")" || die "no text in the second turn"
[ -n "$again" ] || die "empty second turn"
grep -q "the conversation goes on" "$WORK/n0.log" || die "the second turn did not go on from the first"
# a worker that restarts has lost the conversation: the leader reads it again
kill "$WORKER"
sleep 2
worker
joined=0
for _ in $(seq 1 30); do
    [ "$(grep -c "joined scheduler" "$WORK/n1.log")" -ge 2 ] && joined=1 && break
    sleep 2
done
[ "$joined" = 1 ] || die "the worker did not come back"
third=""
for _ in $(seq 1 30); do
    third="$(generate --conversation smoke-chat --prompt "Which one is the warmest?")" && [ -n "$third" ] && break
    sleep 2
done
[ -n "$third" ] || die "no text after the worker lost the conversation"
grep -qE "no longer hold the conversation|plan changed since the conversation" "$WORK/n0.log" \
    || die "the leader did not read the conversation again"

echo "== draft model"
# the model is its own draft here: nearly every guess is right, so a pass yields several tokens
drafted="$(limited 120 "$BITTY" generate --node 127.0.0.1:50551 --cluster-token tok --data-dir "$DATA/client" \
    --prompt "Name three colours." --seed 7 --max-tokens 24 --draft 4 2>> "$WORK/client.log")" \
    || die "no text with the draft model"
echo "$drafted"
[ -n "$drafted" ] || die "empty text with the draft model"
grep -q "draft model loaded" "$WORK/n0.log" || die "the leader did not load the draft model"
grep -q "^n1: holds" "$WORK/n0.log" || die "the leader did not log what the worker holds"
kept="$(grep -o "[0-9]* of [0-9]* draft tokens kept" "$WORK/n0.log" | tail -n 1)"
echo "$kept"
[ "${kept%% *}" -ge 8 ] || die "the workers kept too few draft tokens: $kept"

echo "== guesses from text"
# the answer copies the prompt, so the request itself has guesses to give; the second time
# the same answer is also among the earlier ones
repeat() {
    limited 120 "$BITTY" generate --node 127.0.0.1:50551 --cluster-token tok --data-dir "$DATA/client" \
        --prompt "Repeat this sentence exactly, twice: the quick brown fox jumps over the lazy dog." \
        --temperature 0 --max-tokens 40 2>> "$WORK/client.log"
}
copied="$(repeat)" || die "no text with guesses from text"
echo "$copied"
again="$(repeat)" || die "no text the second time"
[ -n "$again" ] || die "empty text the second time"
from_text="$(grep -o "([0-9]* of [0-9]* taken from text" "$WORK/n0.log" | tail -n 1)"
echo "$from_text"
from_text="${from_text#(}"
[ "${from_text%% *}" -ge 4 ] || die "too few guesses from text were kept: $from_text"
[ -n "$(ls "$WORK/n0/guesses" 2> /dev/null)" ] || die "the earlier answers were not saved"

echo "== pipeline"
# the guess for the next token travels behind every token; the text must stay the same,
# with guesses that are right (greedy) and with guesses that are often wrong (sampled)
sampled() {
    limited 180 "$BITTY" generate --node 127.0.0.1:50551 --cluster-token tok --data-dir "$DATA/client" \
        --prompt "Write a short poem about the sea." --seed 11 --max-tokens 48 --temperature "$1" "${@:2}" 2>> "$WORK/client.log"
}
for temperature in 0 1.2; do
    plain="$(sampled "$temperature" --no-draft)" || die "no text at temperature $temperature"
    piped="$(sampled "$temperature" --pipeline)" || die "no text with the pipeline at temperature $temperature"
    [ "$plain" = "$piped" ] || die "the pipeline changed the text at temperature $temperature: '$plain' / '$piped'"
    kept="$(grep -o "[0-9]* of [0-9]* draft tokens kept" "$WORK/n0.log" | tail -n 1)"
    echo "temperature $temperature: $kept"
    guessed="${kept#* of }"
    [ "${guessed%% *}" -ge 20 ] || die "the pipeline sent too few guesses: $kept"
    if [ "$temperature" = 0 ]; then
        [ "${kept%% *}" -ge 20 ] || die "the pipeline kept too few guesses: $kept"
    else
        [ "${kept%% *}" -lt "${guessed%% *}" ] || die "no guess was wrong, the way back was not tried: $kept"
    fi
done

echo "== the leader asks a node for its logs"
limited 60 "$BITTY" ask n1 logs --data-dir "$DATA/n0" || die "bitty ask"
report="$WORK/n0/logs/node-n1.log"
for _ in $(seq 1 20); do [ -f "$report" ] && break; sleep 2; done
grep -q "^node n1 build" "$report" || die "the logs of the worker did not reach the leader"
! grep -q "token=tok" "$report" || die "the report of the worker carries the token"

echo "== leader restart"
kill "$LEADER"
sleep 3
# from here on the prompt goes in pieces of four tokens, one behind the other: the same text
export BITTY_PREFILL_PIECE=4
joins="$(grep -c "joined scheduler" "$WORK/n1.log")"
leader
sleep 10
second="$(generate_when_ready)" || die "no text after the leader restarted"
grep -q "goes in .* pieces" "$WORK/n0.log" || die "the leader did not send the prompt in pieces"
[ "$(grep -c "joined scheduler" "$WORK/n1.log")" -gt "$joins" ] || die "the worker did not register again"
[ "$first" = "$second" ] || die "the text changed after the restart: '$first' / '$second'"

echo "== the head on the leader"
# the last layers hand their hidden state back and the leader finishes the token: the same
# logits, so the same text
kill "$LEADER"
sleep 3
# the plan the leader keeps, with the last layers on the other node, whichever it had
plan="$DATA/n0/plan"
[ -f "$plan" ] || die "the leader kept no plan"
awk '{ print $1, $2, $3, $4 }' "$plan" > "$WORK/plan.before"
awk -v n="$(wc -l < "$plan")" 'NR == 1 { start = $2 } { split($0, f, " "); q[NR] = f[4]; e[NR] = $3 - $2 }
    END { print "n0", 0, e[1], q[1]; print "n1", e[1], e[1] + e[2], q[2] }' "$plan" > "$plan.new"
mv "$plan.new" "$plan"
BITTY_HEAD=leader leader
sleep 10
headed="$(generate_when_ready)" || die "no text with the head on the leader"
grep -q "the head of the model runs on the leader" "$WORK/n0.log" || die "the leader did not open the head"
[ "$first" = "$headed" ] || die "the head on the leader changed the text: '$first' / '$headed'"
for wire in q8 q3; do
    small="$(generate --wire "$wire")" || die "no text with the head on the leader and --wire $wire"
    [ -n "$small" ] || die "empty text with the head on the leader and --wire $wire"
done
for pid in "${PIDS[@]}"; do kill "$pid" 2> /dev/null || true; done
PIDS=()
sleep 3

echo "== the leader names the model"
# the leader serves the registry model, here the small file under its name; the other node runs
# a file of another model in its store
first_part=Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf
put() { mkdir -p "$1"; ln "$3" "$1/$2" 2> /dev/null || cp "$3" "$1/$2"; }
put "$WORK/m0/models/qwen4-35b-a3b/latest" "$first_part" "$3"
put "$WORK/m1/models/qwen4-35b-a3b/latest" "$first_part" "$3"
put "$WORK/m1/models/older-model/latest" older.gguf "$3"
"$BITTY" node --no-iroh --model qwen4-35b-a3b --layers 24 --listen 127.0.0.1:50551 --worker-listen 127.0.0.1:50561 \
    --node-id m0 --cluster-token tok --data-dir "$DATA/m0" > "$WORK/m0.log" 2>&1 &
PIDS+=("$!")
follower() {
    limited 60 "$BITTY" node --no-iroh --model "$1" --layers 24 --join 127.0.0.1:50551 --listen 127.0.0.1:50571 \
        --node-id m1 --cluster-token tok --data-dir "$DATA/m1" >> "$WORK/m1.log" 2>&1
}
other=""
for _ in $(seq 1 20); do
    follower "$(native "$WORK/m1/models/older-model/latest/older.gguf")" || [ "$?" != 124 ] || die "a node with another model did not stop by itself"
    if grep -q "the leader serves qwen4-35b-a3b" "$WORK/m1.log"; then other=seen; break; fi
    sleep 2
done
[ -n "$other" ] || die "a node with another model was not told the model of the leader"
"$BITTY" node --no-iroh --model qwen4-35b-a3b --layers 24 --join 127.0.0.1:50551 --listen 127.0.0.1:50571 \
    --node-id m1 --cluster-token tok --data-dir "$DATA/m1" > "$WORK/m1-again.log" 2>&1 &
PIDS+=("$!")
named=""
for _ in $(seq 1 40); do
    if grep -q "joined scheduler" "$WORK/m1-again.log" && named="$(generate)" && [ -n "$named" ]; then break; fi
    sleep 3
done
[ -n "$named" ] || die "no text after the node took the model of the leader"
sleep 6
kill -0 "${PIDS[1]}" 2> /dev/null || die "the node with the model of the leader did not stay"
for pid in "${PIDS[@]}"; do kill "$pid" 2> /dev/null || true; done
PIDS=()
sleep 3

echo "== background runtime"
state="$WORK/runtime/runtime/runtime.toml"
pid_of() { grep -o 'pid = [0-9]*' "$state" | grep -o '[0-9]*'; }
limited 180 "$BITTY" start --if-started --data-dir "$DATA/runtime"
[ ! -f "$state" ] || die "start --if-started started a node that was never asked for"
limited 180 "$BITTY" start --model "$MODEL" --data-dir "$DATA/runtime" || die "bitty start"
one="$(pid_of)"
limited 180 "$BITTY" start --if-started --data-dir "$DATA/runtime" | grep -q "running" || die "the node is not running after start"
[ "$(pid_of)" = "$one" ] || die "start replaced a node that was running"
limited 180 "$BITTY" restart --if-started --data-dir "$DATA/runtime" || die "bitty restart"
two="$(pid_of)"
[ "$one" != "$two" ] || die "restart kept the old node"
limited 180 "$BITTY" start --if-started --data-dir "$DATA/runtime" | grep -q "running" || die "the node is not running after restart"
limited 180 "$BITTY" stop --data-dir "$DATA/runtime" || die "bitty stop"
[ ! -f "$state" ] || die "stop left the saved state behind"
limited 180 "$BITTY" start --if-started --data-dir "$DATA/runtime"
[ ! -f "$state" ] || die "start --if-started started a node stopped with bitty stop"

echo "== a node left stopped by a failed restart starts again"
# what builds up to 3703246 left behind: restart stopped the node, then its saved model was no
# longer in the registry. The default model is the small file under its name, so no download.
put "$WORK/runtime/models/qwen4-35b-a3b/latest" "$first_part" "$3"
printf 'pid = 1\nmode = "leader"\nmodel = "qwen3.5-35b-a3b"\ntarget = ""\n' > "$WORK/runtime/runtime/stopped.toml"
# to a file, not a pipe: grep -q would close the pipe while bitty still prints (on Windows
# bitty dies on it), and $(...) would wait for the node that started, which keeps the pipe
started="$WORK/started.txt"
limited 180 "$BITTY" start --if-started --data-dir "$DATA/runtime" > "$started" \
    || die "bitty start --if-started failed on a node stopped by a failed restart"
grep -q "running" "$started" || die "a node stopped by a failed restart did not start again"
grep -q 'qwen4-35b-a3b' "$state" || die "the node did not start with the default model"
limited 180 "$BITTY" stop --data-dir "$DATA/runtime" || die "bitty stop"
echo "ok"
