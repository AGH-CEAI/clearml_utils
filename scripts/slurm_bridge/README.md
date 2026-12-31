# ClearML → SLURM bridge

[Back to scripts README](../README.md)

Tasks put into a ClearML queue run on a SLURM cluster, although its nodes cannot reach the ClearML server and nothing may
run permanently on the cluster's head. A short command, `tick`, is started periodically from one of our machines.

```
ClearML queue ── tick ──┬── sbatch / squeue / sacct / scancel
                        └── <buffer> on the disk shared by the head and the nodes ── runner.py + container on a node
```

SLURM keeps the training running between ticks and the data waits in the buffer, so a pause delays the data in ClearML,
but does not lose it. The nodes never get ClearML credentials.

## Usage

```bash
./clearml_slurm_bridge.py --profile coruscant tick         # one pass; run it every 1-2 minutes
./clearml_slurm_bridge.py --profile coruscant status       # what is being followed
./clearml_slurm_bridge.py --profile coruscant push-image geonosis:5000/ceai/vffe:TAG   # optional, a tick does it too
```

Exit code 75 means "the head or the server is unavailable, the next tick continues". The queue named in the profile must
exist. A second `tick` started in parallel does nothing.

One `tick`:
1. sends new metrics, console output, configuration and checkpoints of every run;
2. updates states: job finished → `completed` / `failed` / `stopped`, task aborted in ClearML → `scancel`, node lost or
   classroom user logged in → the job is submitted again;
3. takes new tasks from the queue, up to `max_jobs`.

### Running it periodically

A user timer on our machine is enough (`~/.config/systemd/user/`, then `systemctl --user enable --now slurm-bridge.timer`;
without a login session it also needs `loginctl enable-linger`):

```ini
# slurm-bridge.service
[Service]
Type=oneshot
ExecStart=%h/ceai/clearml_utils/scripts/clearml_slurm_bridge.py --profile coruscant tick
SuccessExitStatus=75

# slurm-bridge.timer
[Timer]
OnBootSec=1min
OnUnitInactiveSec=1min
[Install]
WantedBy=timers.target
```

### Credentials

| `credentials:` | `off_head` | `on_head` |
|---|---|---|
| `tick` works on | the machine that starts it, using SSH to the head | the head, started through SSH |
| ClearML credentials | only on our machine | `~/clearml.conf` on the head (`chmod 600`, a separate key pair) |
| Extra steps | none | `deploy` after every change of the code or the profile |

Both variants use the same command line and the same code; only [`hosts.py`](./hosts.py) differs.

## Profile

Everything that depends on the cluster is in [`profiles/`](./profiles). `--profile` accepts a bundled name or a path.
`entrypoints` describe how to run a kind of task, because a task cannot read its parameters from ClearML on a node:
`{section/name}` in `command` is replaced by the task parameter.

### Resuming

Without `resume_args` a restarted task begins from scratch. If the training script can continue from a checkpoint, set
e.g. `resume_args: "resume={checkpoint}"`: the newest uploaded checkpoint is mounted into the container. The script gets
SIGTERM before it is stopped and has `grace_s` seconds to save a checkpoint.

## Nodes without the shared disk

With `relay: true` the buffer only has to be visible on the head. A run writes to the node's local disk and every tick
copies the new bytes to the buffer through `srun` inside the running job; private image layers and checkpoints to resume
travel the other way, in resumable pieces of at most `push_budget_s` seconds per tick. It needs no key, port or service on
the nodes. The differences from a real shared disk:

- a finished job keeps its node until the next tick collects the data, at most `linger_s`; later (or after `scancel` or a
  time limit) a small job on the same node collects it, for up to `collect_grace_s`;
- if a computer is switched off, the data written since the last tick stays on its disk, and the task restarts from the last
  checkpoint that was copied;
- the first run of a new image waits for its private layers (on coruscant about 3 MB/s: 18 minutes for 2.2 GB, with the
  node reserved).

### Layers copied between nodes

With `lan_interface: enp4s0` a layer crosses the slow links once. One node gets it from its origin (private layers from the
head, public ones from the internet) and the other waiting nodes copy it from that node while it is still arriving. Nodes
that already have a layer share it as well: through the job running there, or through a job `clearml-share` (1 CPU, no GPU,
at most 30 minutes) if there is none. The tick decides who copies from whom and keeps the list in `<buffer>/lan.json`.

Measured on coruscant with a 7.1 GB image (2.2 GB private): 16 minutes until three empty nodes had all layers, at the same
moment; 77 seconds for an empty node when an idle one had them. `podman pull` takes 2 more minutes.

- The transfer is plain HTTP inside the nodes' network, on a random port that is open only while somebody needs it (plus
  10 minutes). The address contains a random token, but **nothing is encrypted**: whoever can watch the network can read
  the image. Leave `lan_interface` empty if that is a problem.
- Every layer is verified by the SHA-256 that came through SLURM, so another computer cannot replace it.
- A node that gets no answer for 3 minutes (firewall, switched off computer) falls back to the origin.
- Private layers stay in the node's cache; on coruscant it is cleaned after 14 days without use.
- Metrics, logs and checkpoints never travel this way.

## Images

The nodes cannot reach our registry. Private layers are copied once to the shared disk; layers that also exist in one of
the `public_repos` are downloaded by the nodes from the internet. Every layer is verified by its SHA-256.

## Limitations

- `Task.init` runs in offline mode: a script that downloads models or datasets from ClearML does not work here.
- Task artifacts, images embedded in Plotly figures and metrics of ClearML models are not transferred.
- The console shown in ClearML comes from the output of the container, not from the SDK's own log.
- Finished runs stay in `<buffer>/done` until somebody deletes them.

## Tests

```bash
uv run --no-project --with pytest --with pyyaml --with requests --with clearml pytest tests
```

With `CLEARML_BRIDGE_TEST_API` and `CLEARML_BRIDGE_TEST_FILES` the scenarios also run against a real server. They create
projects, tasks and queues, so use a disposable one.
