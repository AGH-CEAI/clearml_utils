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
uv run --no-project --with pytest --with pyyaml --with requests pytest tests
```

With `CLEARML_BRIDGE_TEST_API` and `CLEARML_BRIDGE_TEST_FILES` the scenarios also run against a real server. They create
projects, tasks and queues, so use a disposable one.
