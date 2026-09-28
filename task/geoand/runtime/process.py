import os
import sys
import time
import fcntl
import logging
import tempfile
from geoand.visualization.plots import visualize_results

def _visualization_worker(log_file, x, A_graph, viz_results, n, dataset_name, viz_cfg, run_dir):
    """Background visualization process.

    Detached from the main process so that slow plotting (e.g. spring_layout on
    millions of edges) does not block the next training run.
    """
    import signal
    # Keep running even if the launching terminal closes
    signal.signal(signal.SIGHUP, signal.SIG_IGN)

    # Replace inherited root handlers too: Matplotlib logs through the root
    # logger, not through Python's warnings module or just viz_worker.
    logging.basicConfig(
        level=logging.INFO,
        filename=log_file,
        filemode="a",
        format='[%(asctime)s][%(levelname)s][%(filename)s:%(lineno)d] %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S',
        force=True,
    )
    logger = logging.getLogger("viz_worker")
    logger.info("🎨 Background visualization worker PID=%s", os.getpid())

    try:
        visualize_results(logger, x, A_graph, viz_results, n, dataset_name, viz_cfg, output_dir=run_dir)
    except Exception:
        logger.exception("❌ visualization failed")

def _viz_slot_dir():
    """Lock directory shared by all viz workers of this user on the same GPU.

    Keyed by CUDA_VISIBLE_DEVICES so batches running on different GPUs do not
    contend for each other's slots.
    """
    gpu = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    gpu_key = "".join(ch if ch.isalnum() else "_" for ch in gpu) or "default"
    return os.path.join(tempfile.gettempdir(), f"graph_decoding_viz_slots-{gpu_key}-{os.getuid()}")


def _acquire_viz_slot(n_concurrency, logger=None):
    """Acquire one of n_concurrency inter-process slots; blocks while all are busy.

    Uses flock on lock files: the returned fd holds the lock, and it is
    inherited by the detached viz grandchild, so the slot frees exactly when
    that worker exits (kernel closes the fd, even on kill -9). Returns None
    when the limit is disabled (n_concurrency <= 0).
    """
    if n_concurrency is None or n_concurrency <= 0:
        return None
    slot_dir = _viz_slot_dir()
    os.makedirs(slot_dir, exist_ok=True)
    logged_wait = False
    while True:
        for i in range(n_concurrency):
            fd = os.open(os.path.join(slot_dir, f"slot_{i}.lock"), os.O_CREAT | os.O_RDWR, 0o644)
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                return fd
            except OSError:
                os.close(fd)
        if not logged_wait and logger is not None:
            logger.info("⏳ all %d viz workers busy, waiting for a free slot (dir: %s)...",
                        n_concurrency, slot_dir)
            logged_wait = True
        time.sleep(5.0)


def spawn_detached_viz(log_file, x, A_graph, viz_results, n, dataset_name, viz_cfg, run_dir, n_concurrency=3, logger=None):
    """Start visualization in a detached background process (double fork).

    The grandchild is reparented to init, so nothing waits for it: the main
    process (and the shell script driving it, e.g. run_knn_eball.sh) proceeds
    with the next training run while plotting is still in progress.

    At most n_concurrency detached workers exist at any time: the slot fd
    acquired here is inherited by the grandchild, so the lock (and with it
    the inherited GPU memory of that run) is only released when the worker
    exits. Acquiring may block until a previous worker finishes.
    """
    # May block until a previous viz worker exits (flock slot, per GPU).
    slot_fd = _acquire_viz_slot(n_concurrency, logger=logger)
    # Avoid flushing copies of the parent's buffered output in the child.
    sys.stdout.flush()
    sys.stderr.flush()
    pid = os.fork()
    if pid > 0:
        # The child inherited the lock. Keeping the parent's copy open would
        # prevent later variants in the same process from reusing this slot.
        if slot_fd is not None:
            os.close(slot_fd)
        return

    # First child: fork again, then exit so the grandchild is reparented to
    # init and fully detached from the main process.
    try:
        if os.fork() > 0:
            os._exit(0)
        os.setsid()
    except BaseException:
        os._exit(1)

    # Grandchild: run the visualization; never return to main's code path.
    try:
        # setsid() detaches the session but leaves terminal descriptors open.
        # Redirect even direct/native writes, not just logging messages.
        with open(os.devnull, "rb") as stdin, open(log_file, "ab", buffering=0) as output:
            os.dup2(stdin.fileno(), 0)
            os.dup2(output.fileno(), 1)
            os.dup2(output.fileno(), 2)
        _visualization_worker(log_file, x, A_graph, viz_results, n, dataset_name, viz_cfg, run_dir)
    except BaseException:
        pass
    finally:
        logging.shutdown()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(0)
