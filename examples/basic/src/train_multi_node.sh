#!/bin/bash
# EDIT ME: job name, queue, and resource selection are specific to your cluster's PBS
# setup -- these are just illustrative example values.
#PBS -N multinode-training
#PBS -q gpu
#PBS -l select=2:ncpus=16:ngpus=4:mpiprocs=1
#PBS -l place=scatter
#PBS -l walltime=04:00:00
#PBS -o src/hpc_logs/
#PBS -e src/hpc_logs/

set -euo pipefail

cd "$PBS_O_WORKDIR"

# EDIT ME: module name/version is specific to your cluster.
module load cuda12.9/toolkit/12.9
source "$PBS_O_WORKDIR/.venv/bin/activate"

echo "===== PBS_NODEFILE ====="
cat "$PBS_NODEFILE"
echo "========================"

# Unique allocated nodes
nodes=($(sort -u "$PBS_NODEFILE"))
NNODES=${#nodes[@]}
MASTER_ADDR=${nodes[0]}
# A port for each job, 20000 to 39999, so two jobs that share a node do not collide. It
# comes from the number at the start of PBS_JOBID. To set it: qsub -v master_port=<port>
job_number=${PBS_JOBID:-0}
job_number=${job_number%%[!0-9]*}
MASTER_PORT=${master_port:-$((20000 + 10#${job_number:-0} % 20000))}

echo "Master node : $MASTER_ADDR"
echo "Num nodes   : $NNODES"
echo "Master port : $MASTER_PORT"

# Every rank on every node runs its own `hydra.main`, so the run directory
# (and therefore the checkpoint folder, which is derived from it) must be fixed
# once here and passed down explicitly -- letting each process resolve
# Hydra's `now:` timestamp independently risks different nodes disagreeing
# on the directory. Pass run_dir=<existing outputs/... dir> via `qsub -v` to
# resume a previous run instead of starting a fresh one.
EXPERIMENT=${experiment:-example}
RUN_DIR=${run_dir:-"outputs/${EXPERIMENT}/$(date +%Y-%m-%d_%H-%M-%S)"}
echo "Experiment  : $EXPERIMENT"
echo "Run dir     : $RUN_DIR"

# Each node writes its exit code to $RUN_DIR/node_<i>.exit (see below). Remove the files
# of an earlier job in the same run dir (resume), so they cannot stand in for this one.
mkdir -p "$RUN_DIR"
rm -f "$RUN_DIR"/node_*.exit

# Extra Hydra overrides layered on top of whatever `experiment` selects (epoch count,
# dataset stride, LR, ...), e.g.:
#   qsub -v experiment=example,hydra_overrides="trainer_config.max_epochs=25" src/train_multi_node.sh
# Words are split and unquoted as in a shell, but nothing is expanded or run.
# `qsub -v` splits its list at commas, so a value here cannot contain a comma.
HYDRA_OVERRIDES=${hydra_overrides:-}
echo "Overrides   : $HYDRA_OVERRIDES"

export LOGLEVEL=INFO
export NCCL_DEBUG=INFO

# The command for the nodes goes into a script file, so that no value is parsed by a
# second shell: printf %q and shlex.quote write each one as a literal.
QUOTED_OVERRIDES=$(python -c 'import shlex, sys
print(" ".join(map(shlex.quote, shlex.split(sys.argv[1]))))' "$HYDRA_OVERRIDES")
NODE_SCRIPT="$RUN_DIR/node.sh"
[[ $NODE_SCRIPT == /* ]] || NODE_SCRIPT="$PBS_O_WORKDIR/$NODE_SCRIPT"

{
    echo '#!/bin/bash'
    for name in PBS_O_WORKDIR NNODES MASTER_ADDR MASTER_PORT EXPERIMENT RUN_DIR; do
        printf '%s=%q\n' "$name" "${!name}"
    done
    echo "OVERRIDES=($QUOTED_OVERRIDES)"
    cat <<'NODE'
set -e

node=$1
cd "$PBS_O_WORKDIR"

# EDIT ME: module name/version is specific to your cluster.
module load cuda12.9/toolkit/12.9
source "$PBS_O_WORKDIR/.venv/bin/activate"

export LOGLEVEL=INFO
export NCCL_DEBUG=INFO

# each node counts its own GPUs. A node with none starts 1 CPU process
gpus=$(nvidia-smi -L 2>/dev/null | grep -c '^GPU ') || true
nproc=$((gpus > 0 ? gpus : 1))

echo =========================
echo "HOST=$(hostname)"
echo "NODE_RANK=$PBS_NODENUM"
echo "GPUS=$gpus"
echo "PROCESSES=$nproc"
echo "MASTER_ADDR=$MASTER_ADDR"
echo "MASTER_PORT=$MASTER_PORT"
echo =========================

# capture the exit code, so that set -e cannot skip writing it
rc=0
torchrun \
    --nnodes="$NNODES" \
    --node_rank="$PBS_NODENUM" \
    --nproc_per_node="$nproc" \
    --master_addr="$MASTER_ADDR" \
    --master_port="$MASTER_PORT" \
    -m example_project.main \
    "experiment=$EXPERIMENT" \
    "hydra.run.dir=$RUN_DIR" \
    ${OVERRIDES[@]+"${OVERRIDES[@]}"} || rc=$?
echo "$rc" > "$RUN_DIR/node_$node.exit"
exit "$rc"
NODE
} > "$NODE_SCRIPT"

# Launch one torchrun per node
pids=()
for ((i=0; i<NNODES; i++)); do
    pbsdsh -n "$i" -- bash -l "$NODE_SCRIPT" "$i" &
    pids+=($!)
done

# A bare `wait` always returns 0, and pbsdsh may not pass on the exit status of the
# remote command. So the job fails if pbsdsh fails, or if a node's exit file is
# missing (the node never got to the end) or not 0.
failed=0
for i in "${!pids[@]}"; do
    status=0
    wait "${pids[$i]}" || status=$?
    if [[ $status -ne 0 ]]; then
        echo "Node $i: pbsdsh exited with $status" >&2
        failed=1
    fi
done
for ((i=0; i<NNODES; i++)); do
    exit_file="$RUN_DIR/node_$i.exit"
    if [[ ! -f "$exit_file" ]]; then
        echo "Node $i: no exit status ($exit_file is missing)" >&2
        failed=1
    elif [[ "$(<"$exit_file")" != "0" ]]; then
        echo "Node $i: training exited with $(<"$exit_file")" >&2
        failed=1
    fi
done

if [[ $failed -ne 0 ]]; then
    echo "Job FAILED" >&2
    exit 1
fi
echo "Job finished: all $NNODES nodes exited with 0"