import os
import sys
import logging
import datetime


def make_run_dir(dataset_name='run', base_dir='outputs', script_name=None):
    """Create a per-run output directory: outputs/{script}-{dataset}-{date}"""
    if script_name is None:
        script_name = os.path.splitext(os.path.basename(sys.argv[0]))[0]
    date_str = datetime.datetime.now().strftime('%Y%m%d_%H%M')
    run_dir = os.path.join(base_dir, '{}-{}-{}'.format(script_name, dataset_name, date_str))
    os.makedirs(run_dir, exist_ok=True)
    return run_dir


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
