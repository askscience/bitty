# Install and automatic updates

Bitty is two programs: `bitty` (network and orchestration, Rust) and
`bitty-stage` (the patched llama.cpp that computes a range of layers). The
installers put both on a machine and keep them current.

## Linux

```bash
curl -fsSL https://raw.githubusercontent.com/askscience/bitty/qwen-llama-cpp/scripts/install.sh | bash
```

- Binaries: `~/.local/share/bitty/bin` (`bitty`, `bitty-stage`, `bitty-update`).
- Command: `~/.local/bin/bitty` is a link to the first one.
- Updater: a systemd user timer, `bitty-update.timer`. Where there is no systemd
  user session it is a cron job.
- Needs `curl`, `tar` and `sha256sum`. No root.

## Windows

In PowerShell:

```powershell
irm https://raw.githubusercontent.com/askscience/bitty/qwen-llama-cpp/scripts/install.ps1 | iex
```

- Binaries: `%LOCALAPPDATA%\bitty\bin` (`bitty.exe`, `bitty-stage.exe`,
  `bitty-update.ps1`). The folder is added to the user `PATH`: open a new
  terminal after installing.
- Updater: a scheduled task named `bitty-update`.
- Windows 10 or later, 64-bit Intel or AMD. No administrator rights.

The first time a node starts, Windows Firewall may ask whether `bitty.exe` may
accept connections. Nodes that reach each other through iroh work without it,
because every connection is opened from the inside.

Builds up to `747bd74` doubled the backslashes of the paths in `config.toml` and
`runtime\runtime.toml` at every save. After enough restarts the node no longer
started, with `Os { code: 206 ... }` (file name too long). Later builds read the
doubled paths back as they should be, so the updater alone repairs such a
machine.

## What the updater does

Every minute, and when the machine starts (Linux) or the user logs in
(Windows):

1. It reads `VERSION` from the `nightly` release. The same as the installed
   one: nothing else is downloaded.
2. A new one: it downloads the archive, checks it against `SHA256SUMS`, checks
   that the new `bitty` runs, and swaps the files. A failed download or a wrong
   checksum changes nothing.
3. If a node was running it is restarted with `bitty restart --if-started`. It
   comes back in the same role: a worker joins the same cluster again, a leader
   keeps the same invite.
4. `bitty start --if-started` brings the node back if it is not running, which
   is what happens after a reboot or a crash.

Steps 3 and 4 do nothing on a machine where no node was started, or where it
was stopped with `bitty stop`: stopping by hand is remembered. A plain `bitty start` after
that goes back to what the node was doing: a node that had joined a cluster
joins it again.

A restart that cannot start the node again does not count as a stop: the node
stays marked as running, so step 4 tries again every minute and a later build
can bring it back. Builds up to 3703246 left such a node stopped, as if by
`bitty stop`; this happened to the nodes saved with Qwen3.5 when it left the
registry. Step 4 also starts a node that was left stopped with a model name the
registry no longer has, and the node takes the default model.

A new build is published by the `Release` workflow on every push to the
`qwen-llama-cpp` branch, after it has built both programs for Linux and
Windows and run two nodes end to end on each. So a push reaches every machine
within about a minute of the workflow ending, with no command to give.

What happened is in `update.log`, next to the `bin` folder.

The machines of a cluster do not update at the same moment. That is fine:
workers register again by themselves when the leader comes back, and a worker
that is restarting is seen as gone and then as new. A request that is being
answered while a node restarts fails and has to be asked again.

## Settings of one machine

`bitty` reads `NAME=value` lines from the file `env` in its data directory
(`~/.bitty/env`, on Windows `%USERPROFILE%\.bitty\env`). Put the variables
there, not in the shell: a node restarted by the updater does not get the
variables of the terminal that started it the first time.

```
BITTY_STAGE_THREADS=8
BITTY_GPU_LAYERS=12
```

A variable set in the environment wins over the file.

Without `BITTY_STAGE_THREADS` the engine gets one thread per physical core of
the machine. On the eight-core leader that is 316-329 ms per token against
362-386 with the four threads llama.cpp picks by itself.

## Graphics cards

A node uses the graphics card of its machine by itself. The release carries an
engine built with Vulkan, which works with the drivers of AMD, NVIDIA and
Intel cards on Linux and Windows. When the node gets its layers it starts that
engine once to ask which cards it sees and how much of their memory is free,
and counts how many of its layers fit there, from the last one down. The rest
stays on the processor.

A card is not always faster: an old one with little memory can be slower than
the processor next to it. So the node times one token on the processor alone
and one with the card, and keeps the card only when it wins by a tenth or
more. The log says what it did:

```
bitty: graphics card: AMD Radeon RX 5500M (RADV NAVI14), 3993 of 8176 MB free
bitty: 6 of the 10 layers 20..30 (3140 MB of weights) on the graphics card: 14.2 ms a token, 27.9 on the processor alone: the card is used
```

The first load of a range takes longer for this, since the layers are loaded
two or three times. Nothing has to be installed except the driver of the card.
On a machine without a card, without a Vulkan driver, or where the card fails
while the layers load (half as many layers are tried once), the node computes
on the processor as before.

For the plan of the leader a node counts as faster by the share of its layers
the card can hold: a card with room for one layer of ten adds a few percent.

- `BITTY_GPU=off` never uses a card.
- `BITTY_GPU=igpu` also uses a card built into the processor when the machine
  has no other. It is off by default: such a card shares the memory of the
  machine and is often no faster than the processor.
- `BITTY_GPU_LAYERS=N` sets the number of layers by hand, counted from the top
  of the range of the node; 0 keeps all of them on the processor.
- `BITTY_GPU_CHECK=0` skips the timing and trusts the card.
- `BITTY_GPU_RESERVE_MB=512` is the video memory left free on top of the
  weights, for the engine's own buffers and for the desktop.
- `GGML_VK_VISIBLE_DEVICES=0` is llama.cpp's own variable, to pick one card
  when the machine has several.

## A network of machines

```bash
# first machine
bitty share home                      # starts the node, prints the invite

# every other machine
bitty connect 'iroh://...' --name home

# anywhere
bitty run qwen4-35b-a3b "hello"
```

No machine needs the whole 22 GB model. A node downloads the vocabulary and
then only the layers it is given.

### Which machines get layers

A token goes through the machines one after the other. One machine more does
not make the layers faster, it adds a trip over the network. So the planner
uses the machines that are near the leader, and takes one that is far only
while the nearer ones cannot hold the model in the memory they have free. Far
machines come in by how far they are, the nearest first.

Near means that the leader answers in less than 30 ms. Every node measures
this by itself: three times before it registers, and then with every
heartbeat. The shortest of the last eight round trips counts.
`BITTY_NETWORK_RTT_MS=120` in the `env` file of a node gives the number by
hand and turns the measuring off.

A node keeps one connection to its leader and sends every heartbeat on it, so
the number is one round trip and not a handshake. The log of a node says
which build of the engine its processor got (`bitty: engine bitty-stage-avx`),
and whether it found a graphics card.

The number is the trip to the leader, not the trip between two nodes. Two far
nodes that sit beside each other are still counted as two far trips.

A plan that holds is kept: a node is not moved because its link got slower or
faster. The measure counts the next time the leader has to plan.

### The order of the ring

Every node also measures its link to each other node the leader reaches
through iroh: one small request every 20 seconds on a connection kept for it,
the shortest of the last six counts, and a link is sent to the leader after
three rounds. The two directions of a pair are kept apart: iroh can reach a
machine straight from one end and only through a relay from the other (92 ms
one way, 287 ms the other, between the two Windows PCs of the test ring), and
a hand-over goes on the connection of the node that sends. The node beside
the leader is as far from a node as the leader is.

With these the leader adds up the round trips of one pass (leader to the
first node, each node to the next, the last back to the leader) for every
order of the nodes between the first and the last, and takes the shortest.
The first holds the layers that read the token ids and the last a stage file
larger than its layers, so those two stay. It changes the
order of a kept plan only when that saves at least 20% of the trips and at
least 30 ms a pass, when the same order has stayed the shortest for ten
minutes without a break, while no request is running, and not more than once
in 30 minutes (a home line that is busy for a minute measures seconds to
everybody; an order taken on that moved layers in the middle of a request).
`BITTY_RING_ORDER=0` on the leader leaves the order as the plan made it. When
the order changes, each node keeps its
count of layers and its quantization, but the ranges move, so nodes fetch
other layers. The log of the leader says `the ring takes a shorter order`,
with the trips before and after. Nothing moves while a link is not measured.

This is for far machines that are also far from each other: two home PCs in
different countries were seen to hand a token to each other in 250 to 370 ms
through a relay, more than all the layers of the pass.

### Worker to worker, or through the leader

A token can go round the ring from worker to worker, or each worker can send
its result back to the leader, which hands it to the next one. The first saves
a trip on a ring where the machines are near each other; the second wins when
one machine is slow to send to the next one but quick to answer the leader
(the test ring of 2026-12-14: 96 tokens in 33 s through the leader against 48
to 51 s worker to worker). The leader times a pass on both for the plan it has,
keeps the faster, and gives one request in ten to the other to see whether the
links changed. Its log says `the tokens go through the coordinator` (or `from
worker to worker`) with both times when the choice changes. A route that fails
is left until the plan changes. `BITTY_CHAIN=0` keeps every token on the
leader.

### How many layers a machine gets

The layers are shared in proportion to speed, inside what the memory and the
disk of each machine can hold. A layer of the 35B model is about 0.5 GB on
disk and about the same in memory, and more than half of that (about 290 MB a
layer, measured) is memory the system cannot give back under pressure. A node
needs about 1.5 GB more for the engine and its context.

The first limit is 90% of the memory that is free on the machine, so one that
also runs a desktop and a browser keeps working. Only when the layers do not
fit anywhere inside that limit does the planner go further, up to the smaller
of 85% of the whole memory and 125% of the free memory. A machine with no
room for one layer is left out of the ring.

The node has the last word. Before it loads its layers it looks at the memory
free at that moment, and it refuses layers that are past its limit. The leader
then plans again with the number the node gave. The same holds for the disk:
a node first removes the layer files of an older plan, and when the new ones
still do not fit it says how much room it has. An engine that dies while it
loads its layers is taken as the same answer without a number: the leader
plans that machine again with three quarters of what it was given. When the
engine dies a second time the size is not the reason, and the machine gets no
layers until it comes back with another build.

The leader guesses tokens from text it has already seen, the request and the
answers given before, and the ring checks several of them in one pass: on
answers that copy the prompt or come back a pass gives more than one token.
The answers are kept in `guesses/` in the data directory of the leader.
`BITTY_GUESS_CACHE=request` keeps nothing between requests, `off` turns it off.
See "Guesses from text" in [engine/README.md](../engine/README.md).

On a model with an MTP head (Qwen4 has one) the final stage also guesses: after
each pass the head proposes up to 3 tokens that follow, and the next pass checks
them along with its token, so new text gets guesses too. They ride back with the
answer of the final stage and cost no trip of their own. `BITTY_MTP_GUESSES=N`
on the leader changes the number (0 turns them off), `BITTY_MTP=0` on a node
keeps its engine from loading the head. A final stage file cut before the head
had the token embeddings it needs is cut again once.

The head of the model (the LM head and the MTP block) goes to the faster end of
the chain: when the leader is faster than the machine with the last layers,
those layers send their hidden state back and the leader finishes the token.
`BITTY_HEAD=leader` or `BITTY_HEAD=last` on the leader fixes where it goes. See
"The head on the leader" in [engine/README.md](../engine/README.md).

Slower nodes get their layers in a lower quantization of the model (Q3 or
Q2), which they fetch by themselves: smaller weights are read faster and more
of them fit. `BITTY_LOW_QUANT=off` on the leader keeps every node on the model
file. Every stage rounds the residual stream to f16 after every layer, so the
machines send each other half the data without changing the text;
`BITTY_ROUND_F16=0` on every node turns that off. See [engine/README.md](../engine/README.md).

The hidden states can also go in 8, 4, 3 or 2 bits, in blocks of 32 values with
one f16 scale each: for Qwen4 8.5 KB a token in q8, 4.5 KB in q4, 3.5 KB in q3
and 2.5 KB in q2, against 16 KB in f16. It matters most on links through a relay, where reading a long prompt
waits for the bytes. q3 is the default: on the ring of four with two machines
behind a relay it read a prompt of 500 tokens in 58 s against 179 s in f16, and
its sentences held as well as q4. The leader chooses for each request: `--wire
f16`, `q8`, `q4`, `q3` or `q2` on `bitty generate` and `bitty run`, or
`BITTY_WIRE` on the leader for every request. The first stage sends in that format and every stage
after it answers the same way, so nothing is set on the other machines. The text
is no longer the same wherever the model is cut: on Qwen4 cut in two, q8 kept
three answers in six word for word and changed the others to other words of the
same sense.

`--wire q3/q2` (or `BITTY_GUESS_WIRE=q2` on the leader with q3) sends the token
of a pass as q3 and the guesses behind it as q2, a third fewer bytes for each
guess. The token chosen after a kept guess then comes from the lighter state, so
it is off unless asked.

The plan puts the near machines one after the other and the far ones after them,
so each token crosses into the far ones once and back once. Near and far come
from the round trip of the link the requests use, straight or through a relay,
once a request has run; before that, from the time each machine measures to
register.

`BITTY_ALL_NODES=1` on the leader does the opposite: every machine that can
hold a layer gets some, near or far, fast or slow. It is for tests, to measure
a ring of all the machines; a far or slow machine usually makes it slower.

Without it a machine much slower than the fastest (under 15%) stays out, but
only while the others can hold the model without it.

`BITTY_LEAVE_OUT=bitty-1234abcd,bitty-5678ef01` on the leader gives no layers
to those machines. They stay connected. It is for tests, to see what a
machine adds, and for a machine that is known not to work.

The limits are those of the memory of the machine, also when it has a graphics
card. A card is counted, for speed and for room, when the node uses it (see
"Graphics cards" below). A card larger than the memory of the machine then
raises the limit and a smaller one changes nothing.

A download of layers that is cut, by a restart, an update or a line that
drops, goes on from where it was the next time.

A node keeps its name in `node-id` inside its data directory, so after a
restart or an update the leader sees the same machine and not a new one.

The leader keeps its plan, which machine holds which layers, in the file
`plan-NAME` of its data directory, one for each model. The plan changes when a machine joins, when one
stays away, or when a range no longer fits its machine, and for nothing else:
every range that moves is a download of gigabytes. After a restart of the
leader, or when a machine drops out, the leader waits 10 minutes for the
missing machines of the plan before it plans without them
(`BITTY_PLAN_WAIT_SECS`); an update restarts a node in far less. Requests in
that time are answered with what the leader is waiting for. When the leader
drops a plan it writes why in its log (`the kept plan is dropped: ...`).

The leader names the model. A node that registers is told the model of the
leader, by its name in the registry or by the URL of the GGUF. A background node
that runs another model saves that name, ends, and is started again with it by
`bitty start --if-started`, which the updater runs every minute. So the whole
network goes to another model with one command on the leader, for example
`bitty restart --model qwen4-35b-a3b`, and comes back the same way. The layers of
the first model stay on the disks, and the plan of each model has its own file
(`plan-NAME`), so coming back fetches nothing again. A node started with a file
of its own, a path outside the model directory, keeps that file.

Each node tells the leader, with every heartbeat, what it holds of the model and
what it is still fetching. The leader writes it in its log when it changes, and
the progress of a download every five minutes, for example
`bitty-c5e9968c: fetching 10..34, 5120 MiB so far` and later
`bitty-c5e9968c: holds 10..34`. So the state of a far machine can be read on the
leader without going there. A node on an older build says nothing.
`stopped fetching 29..40 at 2381 MiB` is a download that was given up, for
example because the plan changed: nothing has written to it for minutes.

When the plan gives a machine fewer layers than a file it already holds, for
example 36..40 when it has 25..40, the new file is cut out of the old one on
the disk and nothing comes over the network.

### Straight or through a relay

Each node writes in its log how it reaches the next one, and again when that
changes:

```
bitty: link to 90a1b52b49: direct (Ip(192.168.1.20:55424)), round trip 2 ms
bitty: link to 1d0da13c2f: through a relay (Relay(https://use1-1.relay...)), round trip 240 ms
```

A link through a relay makes every token cross a server far away. When the
time per token is far above the time the workers report, look for these lines.

Two machines in different homes often cannot reach each other straight, and
then the relay stays. So each node times a connection to every relay when it
starts and sits behind the nearest one:

```
bitty: relay https://euc1-1.relay.n0.iroh-canary.iroh.link./, 34 ms away
```

`BITTY_RELAY=default` in `~/.bitty/env` leaves the choice to iroh, which has
been seen to pick a relay on the other side of the ocean.

A cluster can also have relays of its own: `BITTY_RELAYS=https://relay.example/`
(URLs separated by commas) in the leader's `~/.bitty/env`. The leader hands them
to every node with the registration and the heartbeats, and each node sits
behind them in place of the public relays: iroh would not choose them by
itself, since it times the public relays over UDP and a relay behind a web
server only over HTTPS, and moves only to a relay a third nearer. The log says
`bitty: this node sits behind the cluster relay URL`. A link opened behind the
public relay stays there even after the node moves, so the node keeps the
relays it was given in `~/.bitty/cluster-relays` and, when one answers, starts
behind it from the first link (`this node starts behind the cluster relay`).
Every 30 s the node
checks that a cluster relay takes a connection; after three misses in a row
the public relays come back (`no cluster relay answers`). They come back too
while the leader does not answer: after three failed calls the node tries the
leader in turn as the invite says, by its id alone (the lookup service knows its
current relay) and behind each cluster relay it knows, and keeps the public
relays until the leader answers (`the leader does not answer behind the cluster
relay`). The invite of a leader with cluster relays names them as well, so a new
node finds the leader behind them before it has the file.

A node learns its public address from a relay through QUIC address discovery on
UDP 7842. Without it on the cluster relay a node only knows its own network
(`no UDP gets out, every link goes through a relay`) and no straight link opens
across two routers, so the cluster relay should run it: `enable_quic_addr_discovery
= true` with a `[tls]` section for the certificate (`cert_mode = "Manual"`,
`quic_bind_addr = "[::]:7842"`, and `dangerous_http_only = true` when a web
server in front serves the relay itself), and UDP 7842 open in the firewall.
`BITTY_RELAY_QUIC_PORT` names another port on the nodes, `0` a relay without it.

A node that cannot reach its leader for three minutes cannot send it its log
either (`bitty ask … logs` goes through the leader), so it sends the log to
`bitty-report` on the server of each cluster relay it knows, at most once every
ten minutes, signed with its key (`the leader is out of reach; this node's log
went to URL`). `BITTY_REPORT_URL` names another address, `0` none. The server
side is `tools/report-server`: it keeps only reports signed by an endpoint id
written in the allowlist file it is given (the relay's own config), the last 20
for each node.

On the test ring,
two endpoints that could only meet through a relay passed 2 MB at 118 KB a
second through the public relay of Frankfurt (round trip 178 ms) and at 1.6 MB
a second through the cluster's own (80 ms). Such a relay is the `iroh-relay` server of the same iroh version
(`cargo install iroh-relay --version 0.98.0 --features server`), which can sit
behind a web server that serves `/relay` and `/ping` with its certificate, and
should let in only the nodes of the cluster (`[access] allowlist` with their
endpoint ids). The public relays passed about 90-100 KB a second on every link
of the ring of test, whatever the QUIC window.

Each node also tells the leader what kind of network it is on, and `bitty
cluster nodes` shows it under the node:

```
network: other machines can reach it straight
network: strict NAT, its public port changes with each machine, so most links go through a relay; set BITTY_PORT and forward that UDP port to this machine
network: no UDP gets out, every link goes through a relay
```

Behind a strict NAT (some routers, mobile networks, many offices) a node is
reached through a relay by every other node, even one on the same street. Then
`BITTY_PORT=4433` in `~/.bitty/env` makes the node always listen on that UDP
port, and forwarding that port on the router to the machine lets the others
reach it straight. Without `BITTY_PORT` the port changes at every start.

With `BITTY_TIMING=1` the leader also writes, after each request, what each
node took to hand a step to the next one, and over which link:

```
hand-overs, ms per pass: bitty-bb92b6b6 to bitty-cc7192e8 (direct 4 ms): 6, the prompt 30, ...; the last worker answers the leader over relay 146 ms
```

"the prompt" is the hand-over of the whole prompt, where the size of the state
counts more than the round trip.

QUIC starts a connection with a window of about 14 KB and spreads what it sends
over the round trip, and the few KB of a token never make that window grow. On a
link through a relay 200 ms away that is about 90 KB a second: a pass with two
more guesses took 400 ms more, and a short prompt seconds on every link. So every
node starts its links with a window of 512 KB; `BITTY_QUIC_WINDOW` sets it in KB,
`0` keeps the default of QUIC.

When the workers are ready the leader sends one token through the ring by
itself, so that the nodes read their weights from the disk and the links open
before the first request: after an update that request waited 10 s, the next
ones 5. The log says `the ring went through a first token in N s`; that token
is not kept with the answers the leader guesses from.

The engine maps its file and reads a page the first time a token needs it, so
the first passes after a load would wait on the disk page by page. A stage maps
the whole file but touches only its own weights: it does not populate the rest
(a node holding the whole model used to read all of it at every start, and the
leader's head alone reached 20 GB). Once loaded, the engine reads its weights
ahead in file order at the speed of the disk; the log says `read N MiB of
weights ahead in S s`. Weights the CPU uses in a repacked copy are read once
for the copy, and their file pages are given back to the system right after.
Weights that would take more than 70% of the memory are not read ahead.
`BITTY_READ_AHEAD=0` turns it off.

`BITTY_DRAFT_MODEL` gives the leader a small model with the same vocabulary as
the big one (Qwen3.5-0.8B has the very tokens of Qwen4). Where the MTP head
answers, the draft is only used by `--pipeline`: its guess for the next token
goes out right behind every token, so that the ring starts on it before the
token comes back.

## The leader's rate limit

The leader answers each caller at most 100 requests a second. Over iroh a
caller is the node's key, over TCP its address. The heartbeats and
registrations of the nodes do not count: they come at a pace the nodes set,
and refusing them would cut the whole network off. When the limit refuses a
caller, the leader's log says who (`rate limit: refusing requests from iroh
1d0da13c2f`) and, every minute while it lasts, how many were refused. A node
whose heartbeat fails waits 2, 4, 8 and up to 30 seconds more before the next.

Until 2026-12-11 every request that came over iroh counted under the one key
`local`, so one node asking too often locked out every node and every command
on the leader.

## Reading and restarting a far machine from the leader

On the leader:

```
bitty ask bitty-1234abcd logs
bitty ask bitty-1234abcd files
bitty ask bitty-1234abcd clean
bitty ask bitty-1234abcd restart
bitty ask bitty-1234abcd update
```

`bitty cluster nodes` shows, under the layers, every node the leader knows: its
build, system, free and total memory, video memory, disk free for layers, the
time to the leader, how long ago its last heartbeat came and whether it is
healthy, then what it holds of the model.

`logs`: with its next heartbeat the node sends its build, the last lines of its
own log and of the log of its updater, each kind of line once and without the
token of the cluster. The leader keeps them in
`~/.bitty/logs/node-bitty-1234abcd.log`. The leader asks by itself when a node
could not load its layers.

A Linux node writes a line in its log when a token took three times its
fastest one or more: `slow step: 700 ms, the fastest took 40 ms`, with the
pages that waited for the disk, the MiB read from it, the pages back from swap,
the load and the memory still available. Layers read back from the disk mean
the machine is short of memory; a high load with no reads means something else
uses its processor.

`files`: the node sends every file of its model store with its size, and its
free disk, to `node-bitty-1234abcd-files.log`.

`clean`: the node removes the stage files it does not use: the stages of any
other model, and of its model every stage but the one its engine runs on, the
vocabulary and a download still going on. Whole model files stay. A node that
has no layers yet keeps the stages of its model, since the leader may be about
to give it some of them. It answers with what went, in
`node-bitty-1234abcd-clean.log`.

`restart`: a node that runs in the background ends, and its updater starts it
again within a minute. A node somebody started in a terminal stays.

`update`: the node runs the updater of its installation at once, so a machine
whose timer or scheduled task does not work is still kept current. The leader
gives this order by itself to a node that registers with a released build
other than its own.

When the engine of a node dies, the error the leader logs says
how it ended (exit code or signal), what the processor of that machine has
(`avx`, `avx2`, `fma`, `f16c`) and the last lines the engine wrote.

Both need this build on the node. An older node ignores them.

To give a machine less than it would get, put one of these in its `env` file
and restart the node:

```
BITTY_AVAILABLE_RAM_MB=6000
BITTY_MAX_LAYERS=6
```

## Options

| Linux | Windows | |
| --- | --- | --- |
| `install.sh --no-auto-update` | `install.ps1 -NoAutoUpdate`, or `$env:BITTY_NO_AUTO_UPDATE=1` before the one-line form | install without the updater |
| `bitty-update --update` | `bitty-update.ps1 -Update` | check now |
| `install.sh --uninstall` | `install.ps1 -Uninstall` | remove binaries and updater; models and settings stay |

Environment: `BITTY_HOME` (where the binaries go), `BITTY_BIN_DIR` (Linux,
where the `bitty` link goes), `BITTY_CHANNEL` (release tag to follow, default
`nightly`).

To pass an option to the one-line form on Linux:

```bash
curl -fsSL https://raw.githubusercontent.com/askscience/bitty/qwen-llama-cpp/scripts/install.sh | bash -s -- --no-auto-update
```

## What the prebuilt binaries are

- x86-64 only. The engine comes in three builds: `bitty-stage` for processors
  with AVX2 (Intel from 2013, AMD from 2015), `bitty-stage-avx` for older ones
  with AVX, `bitty-stage-sse` for the ones with SSE4.2 only. The node looks at
  its processor and starts the one that fits. The older the build the slower
  a layer. `BITTY_STAGE_BIN` names one by hand.
- A node keeps its machine awake while it runs (Windows and Linux with
  systemd), so a machine left alone stays in the ring. `BITTY_ALLOW_SLEEP=1`
  in the `env` file lets it sleep.
- Three more builds of the engine compute on a graphics card through Vulkan:
  `bitty-stage-vulkan`, `bitty-stage-vulkan-avx` and `bitty-stage-vulkan-sse`,
  with the same three levels for the layers that stay on the processor. They need the Vulkan
  library that comes with the driver of the card (`libvulkan.so.1`,
  `vulkan-1.dll`); a machine without it uses the builds above. For another
  backend, such as CUDA, build the engine yourself as described in
  [engine/README.md](../engine/README.md) and point `BITTY_STAGE_BIN` at it in
  the `env` file. The updater keeps updating `bitty` and leaves your engine
  alone.
- The Linux binaries are built on Ubuntu 22.04 and need glibc 2.35 or later.

Other platforms build from source: `cargo build --release -p bitty-cli`, and
the engine as in [engine/README.md](../engine/README.md).

## Checked and not checked

Checked on Linux, on a real machine: install, update, restart of a running
node on update, restart after the node was killed, nothing started after
`bitty stop`, a refused archive with a wrong checksum, uninstall. All of this
by running `bitty-update --update` by hand. Not checked: the systemd timer
itself firing, and the cron fallback.

Checked on Windows only on the GitHub runner, never on a real desktop: the
build, two nodes generating through each other, the leader restart, start,
restart and stop of the background node, install over a `bitty.exe` that is
in use, registering and removing the scheduled task. Not checked there: the
task actually firing in a logged-in session, and whether a node started by
the task survives the end of the task.
