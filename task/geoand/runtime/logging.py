import os
import sys
import logging
import datetime
import re
import subprocess


def _make_unique_dir(base_dir, name):
    """Reserve a new directory, including when runs start in the same minute."""
    os.makedirs(base_dir, exist_ok=True)
    suffix = 1
    while True:
        candidate = name if suffix == 1 else f"{name}_{suffix}"
        run_dir = os.path.join(base_dir, candidate)
        try:
            os.mkdir(run_dir)
            return run_dir
        except FileExistsError:
            suffix += 1


def _tmux_session_name():
    if not os.environ.get('TMUX'):
        return None
    command = ['tmux', 'display-message', '-p']
    if os.environ.get('TMUX_PANE'):
        command.extend(['-t', os.environ['TMUX_PANE']])
    command.append('#{session_name}')
    try:
        result = subprocess.run(command, check=True, capture_output=True,
                                text=True, timeout=3)
    except (OSError, subprocess.SubprocessError):
        return None
    return result.stdout.strip() or None


def create_experiment_dir(base_dir='task/geoand/outputs', session_name=None, fallback_name='experiment'):
    """Create outputs/{tmux-session}_{start-time} once per experiment batch."""
    name = session_name or _tmux_session_name() or fallback_name
    # Keep the session name inside one directory component.
    name = re.sub(r'[^\w.-]+', '_', name).strip('._') or 'experiment'
    date_str = datetime.datetime.now().strftime('%Y%m%d_%H%M')
    return _make_unique_dir(base_dir, f'{name}_{date_str}')


def make_run_dir(dataset_name='run', base_dir='task/geoand/outputs', script_name=None,
                 experiment_dir=None, seed=None):
    """Create a dataset directory, including its seed when provided, inside a batch."""
    if script_name is None:
        script_name = os.path.splitext(os.path.basename(sys.argv[0]))[0]
    experiment_dir = experiment_dir or os.environ.get('GRAPH_DECODING_EXPERIMENT_DIR')
    if not experiment_dir:
        experiment_dir = create_experiment_dir(base_dir, fallback_name=script_name)
    date_str = datetime.datetime.now().strftime('%Y%m%d_%H%M')
    seed_part = f'-seed{seed}' if seed is not None else ''
    return _make_unique_dir(experiment_dir, f'{script_name}-{dataset_name}{seed_part}-{date_str}')


def setup_logger(name, dataset_name='moon', log_dir='logs'):
    os.makedirs(log_dir, exist_ok=True)
    log_file = os.path.join(log_dir, '{}.log'.format(dataset_name))

    logging.basicConfig(
        level=logging.INFO,
        format='[%(asctime)s][%(levelname)s][%(filename)s:%(lineno)d] %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S,%f',
        handlers=[
            logging.FileHandler(log_file, mode='w'),
            logging.StreamHandler()
        ]
    )
    return logging.getLogger(name)


# Shared logger handle: cli / compare_recovery assign the configured logger here;
# training and data modules read it at call time via rtlog.logger.
logger = None
