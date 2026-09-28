import os
import sys
import time
import fcntl
import logging
import tempfile
import datetime
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patheffects as PathEffects
import networkx as nx
from sklearn.metrics import pairwise_distances

def configure_plot_fonts():
    """Prefer Times New Roman, with available serif fonts as fallbacks."""
    plt.rcParams['font.family'] = 'serif'
    plt.rcParams['font.serif'] = ['Times New Roman', 'Liberation Serif', 'DejaVu Serif']

def visualize_results(logger, x, A_graph, viz_results, n, dataset_name="moon", viz_cfg=None, output_dir=None):
    logger.info("🎨 visualization...")

    if viz_cfg is None:
        viz_cfg = {
            "keep_percentile": 97.0,
            "fallback_keep_percentile": 95.0,
            "min_keep_ratio": 0.5,
        }

    rec_simple_eball, loss_simple_eball = viz_results.get("GraphSAGE_SimpleScale_EBALL", (None, 0))
    rec_simple_knn, loss_simple_knn = viz_results.get("GraphSAGE_SimpleScale_KNN", (None, 0))

    c = x[:, 0].argsort().argsort()

    center = np.median(x, axis=0)
    dists = np.linalg.norm(x - center, axis=1)
    pct = float(viz_cfg.get("keep_percentile", 97.0))
    thresh = np.percentile(dists, pct)
    keep_mask = dists <= thresh

    min_keep_ratio = float(viz_cfg.get("min_keep_ratio", 0.5))
    if keep_mask.sum() < max(10, int(min_keep_ratio * n)):
        pct = float(viz_cfg.get("fallback_keep_percentile", 95.0))
        thresh = np.percentile(dists, pct)
        keep_mask = dists <= thresh

    kept_xy = x[keep_mask]
    if kept_xy.shape[0] > 0:
        min_xy = kept_xy.min(axis=0)
        max_xy = kept_xy.max(axis=0)
        pad = (max_xy - min_xy) * 0.05 + 1e-6
        xlim = (min_xy[0] - pad[0], max_xy[0] + pad[0])
        ylim = (min_xy[1] - pad[1], max_xy[1] + pad[1])
    else:
        xlim = None
        ylim = None

    configure_plot_fonts()

    fig = plt.figure(figsize=(20, 4))

    ax = fig.add_subplot(1, 4, 1)
    ax.scatter(x[keep_mask, 0], x[keep_mask, 1], c=c[keep_mask], s=10, rasterized=True)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_facecolor('#eeeeee')
    txt = ax.text(0.05, 0.05, 'Ground Truth', color='k', fontsize=14, weight='bold', transform=ax.transAxes)
    txt.set_path_effects([PathEffects.withStroke(linewidth=5, foreground='#eeeeee')])

    if xlim is not None and ylim is not None:
        ax.set_xlim(xlim)
        ax.set_ylim(ylim)

    if os.path.exists('./imgs/visible.png'):
        visible = plt.imread('./imgs/visible.png')
        visible_ax = fig.add_axes([0.16, 0.77, 0.08, 0.1], anchor='NE', zorder=1)
        visible_ax.imshow(visible)
        visible_ax.axis('off')

    G = nx.DiGraph()
    
    # 重新实现 KNN 构建逻辑作为 Input Graph 示例
    K = int(np.sqrt(n) * np.log2(n) / 10)
    K = max(1, K)
    D = pairwise_distances(x)
    fr_knn = np.arange(n).repeat(K).reshape(-1)
    to_knn = np.argsort(D, axis=1)[:, 1:K + 1].reshape(-1)
    
    G.add_edges_from([(fr_knn[i], to_knn[i]) for i in range(len(fr_knn))])
    ax = fig.add_subplot(1, 4, 2)
    pos = nx.spring_layout(G, k=0.18, seed=0)
    nx.draw_networkx(G, ax=ax, pos=pos, node_size=0.5, node_color='#005aff', labels={i: '' for i in range(n)}, edge_color='#84919e', width=0.0005, arrowsize=0.1)
    txt = ax.text(0.05, 0.05, f'Input Graph', color='k', fontsize=14, weight='bold', transform=ax.transAxes)
    txt.set_path_effects([PathEffects.withStroke(linewidth=5, foreground='w')])
    ax.set_rasterization_zorder(3)

    if rec_simple_eball is not None:
        ax = fig.add_subplot(1, 4, 3)
        ax.scatter(rec_simple_eball[keep_mask, 0], rec_simple_eball[keep_mask, 1], c=c[keep_mask], s=10, rasterized=True)
        ax.set_xticks([])
        ax.set_yticks([])
        txt = ax.text(0.05, 0.05, f'SimpleScale (E-ball) $d_G = {loss_simple_eball:.2f}$', color='k', fontsize=14, weight='bold', transform=ax.transAxes)
        txt.set_path_effects([PathEffects.withStroke(linewidth=5, foreground='w')])
        if xlim is not None and ylim is not None:
            ax.set_xlim(xlim)
            ax.set_ylim(ylim)

    if rec_simple_knn is not None:
        ax = fig.add_subplot(1, 4, 4)
        ax.scatter(rec_simple_knn[keep_mask, 0], rec_simple_knn[keep_mask, 1], c=c[keep_mask], s=10, rasterized=True)
        ax.set_xticks([])
        ax.set_yticks([])
        txt = ax.text(0.05, 0.05, f'SimpleScale (KNN) $d_G = {loss_simple_knn:.2f}$', color='k', fontsize=14, weight='bold', transform=ax.transAxes)
        txt.set_path_effects([PathEffects.withStroke(linewidth=5, foreground='w')])
        if xlim is not None and ylim is not None:
            ax.set_xlim(xlim)
            ax.set_ylim(ylim)

    fig.subplots_adjust()

    if output_dir is None:
        output_dir = 'visualize'
    os.makedirs(output_dir, exist_ok=True)

    save_path = os.path.join(output_dir, '{}.png'.format(dataset_name))
    fig.savefig(save_path, bbox_inches='tight', dpi=300)
    plt.close(fig)
    logger.info(f"📂 Figure saved: {save_path}")


def visualize_scale_distribution(s1, s2, output_dir, logger):
    """Visualize scale factor distribution"""
    os.makedirs(output_dir, exist_ok=True)

    configure_plot_fonts()

    n_nodes, n_dims = s1.shape
    logger.info(f"📊 Scale data dimensions: {n_nodes} nodes × {n_dims} dimensions")

    s1_mean_per_dim = s1.mean(axis=0)
    s1_std_per_dim = s1.std(axis=0)
    s2_mean_per_dim = s2.mean(axis=0)
    s2_std_per_dim = s2.std(axis=0)

    fig, axes = plt.subplots(2, 2, figsize=(16, 12))

    ax1 = axes[0, 0]
    x_dims = np.arange(n_dims)
    ax1.bar(x_dims, s1_mean_per_dim, yerr=s1_std_per_dim, alpha=0.7, capsize=2, color='steelblue')
    ax1.axhline(y=0, color='red', linestyle='--', linewidth=1)
    ax1.set_xlabel('Dimension Index', fontsize=12)
    ax1.set_ylabel('Mean Value', fontsize=12)
    ax1.set_title(f'S1: Mean ± Std per Dimension ({n_dims} dims across {n_nodes} nodes)', fontsize=14)
    ax1.set_xlim(-1, n_dims)

    ax2 = axes[0, 1]
    ax2.bar(x_dims, s2_mean_per_dim, yerr=s2_std_per_dim, alpha=0.7, capsize=2, color='coral')
    ax2.axhline(y=0, color='red', linestyle='--', linewidth=1)
    ax2.set_xlabel('Dimension Index', fontsize=12)
    ax2.set_ylabel('Mean Value', fontsize=12)
    ax2.set_title(f'S2: Mean ± Std per Dimension ({n_dims} dims across {n_nodes} nodes)', fontsize=14)
    ax2.set_xlim(-1, n_dims)

    ax3 = axes[1, 0]
    ax3.hist(s1_mean_per_dim, bins=30, alpha=0.7, color='steelblue', edgecolor='black')
    ax3.axvline(x=s1_mean_per_dim.mean(), color='red', linestyle='--', linewidth=2, label=f'Overall Mean: {s1_mean_per_dim.mean():.4f}')
    ax3.set_xlabel('Mean Value', fontsize=12)
    ax3.set_ylabel('Count', fontsize=12)
    ax3.set_title('S1: Distribution of Dimension Means', fontsize=14)
    ax3.legend()

    ax4 = axes[1, 1]
    ax4.hist(s2_mean_per_dim, bins=30, alpha=0.7, color='coral', edgecolor='black')
    ax4.axvline(x=s2_mean_per_dim.mean(), color='red', linestyle='--', linewidth=2, label=f'Overall Mean: {s2_mean_per_dim.mean():.4f}')
    ax4.set_xlabel('Mean Value', fontsize=12)
    ax4.set_ylabel('Count', fontsize=12)
    ax4.set_title('S2: Distribution of Dimension Means', fontsize=14)
    ax4.legend()

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'scale_dim_distribution.png'), dpi=150, bbox_inches='tight')
    plt.close()
    logger.info(f"✅ Saved: {output_dir}/scale_dim_distribution.png")

    fig, axes = plt.subplots(2, 2, figsize=(16, 12))

    ax1 = axes[0, 0]
    s1_flat = s1.flatten()
    ax1.hist(s1_flat, bins=100, alpha=0.7, color='steelblue', edgecolor='none')
    ax1.axvline(x=s1_flat.mean(), color='red', linestyle='--', linewidth=2, label=f'Mean: {s1_flat.mean():.4f}')
    ax1.axvline(x=np.median(s1_flat), color='green', linestyle='--', linewidth=2, label=f'Median: {np.median(s1_flat):.4f}')
    ax1.set_xlabel('Scale Value', fontsize=12)
    ax1.set_ylabel('Count', fontsize=12)
    ax1.set_title(f'S1: All Values Distribution ({n_nodes} nodes × {n_dims} dims)', fontsize=14)
    ax1.legend()

    ax2 = axes[0, 1]
    s2_flat = s2.flatten()
    ax2.hist(s2_flat, bins=100, alpha=0.7, color='coral', edgecolor='none')
    ax2.axvline(x=s2_flat.mean(), color='red', linestyle='--', linewidth=2, label=f'Mean: {s2_flat.mean():.4f}')
    ax2.axvline(x=np.median(s2_flat), color='green', linestyle='--', linewidth=2, label=f'Median: {np.median(s2_flat):.4f}')
    ax2.set_xlabel('Scale Value', fontsize=12)
    ax2.set_ylabel('Count', fontsize=12)
    ax2.set_title(f'S2: All Values Distribution ({n_nodes} nodes × {n_dims} dims)', fontsize=14)
    ax2.legend()

    ax3 = axes[1, 0]
    s1_node_mean = s1.mean(axis=1)
    ax3.hist(s1_node_mean, bins=50, alpha=0.7, color='steelblue', edgecolor='black')
    ax3.axvline(x=s1_node_mean.mean(), color='red', linestyle='--', linewidth=2, label=f'Mean: {s1_node_mean.mean():.4f}')
    ax3.set_xlabel('Mean Scale Value per Node', fontsize=12)
    ax3.set_ylabel('Count', fontsize=12)
    ax3.set_title('S1: Distribution of Node-wise Means', fontsize=14)
    ax3.legend()

    ax4 = axes[1, 1]
    s2_node_mean = s2.mean(axis=1)
    ax4.hist(s2_node_mean, bins=50, alpha=0.7, color='coral', edgecolor='black')
    ax4.axvline(x=s2_node_mean.mean(), color='red', linestyle='--', linewidth=2, label=f'Mean: {s2_node_mean.mean():.4f}')
    ax4.set_xlabel('Mean Scale Value per Node', fontsize=12)
    ax4.set_ylabel('Count', fontsize=12)
    ax4.set_title('S2: Distribution of Node-wise Means', fontsize=14)
    ax4.legend()

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'scale_value_distribution.png'), dpi=150, bbox_inches='tight')
    plt.close()
    logger.info(f"✅ Saved: {output_dir}/scale_value_distribution.png")

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    ax1 = axes[0]
    im1 = ax1.imshow(s1.T, aspect='auto', cmap='RdBu_r', vmin=-np.abs(s1).max(), vmax=np.abs(s1).max())
    ax1.set_xlabel('Node Index', fontsize=12)
    ax1.set_ylabel('Dimension Index', fontsize=12)
    ax1.set_title('S1 Heatmap: Nodes × Dimensions', fontsize=14)
    plt.colorbar(im1, ax=ax1, label='Scale Value')

    ax2 = axes[1]
    im2 = ax2.imshow(s2.T, aspect='auto', cmap='RdBu_r', vmin=-np.abs(s2).max(), vmax=np.abs(s2).max())
    ax2.set_xlabel('Node Index', fontsize=12)
    ax2.set_ylabel('Dimension Index', fontsize=12)
    ax2.set_title('S2 Heatmap: Nodes × Dimensions', fontsize=14)
    plt.colorbar(im2, ax=ax2, label='Scale Value')

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'scale_heatmap.png'), dpi=150, bbox_inches='tight')
    plt.close()
    logger.info(f"✅ Saved: {output_dir}/scale_heatmap.png")

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    ax1 = axes[0]
    s1_sample = s1[np.random.choice(n_nodes, min(100, n_nodes), replace=False)]
    for i in range(min(10, n_dims)):
        ax1.plot(s1_sample[i], alpha=0.3, linewidth=0.5)
    ax1.plot(s1_sample.mean(axis=0), 'b-', linewidth=2, label='Mean')
    ax1.axhline(y=0, color='red', linestyle='--', linewidth=1)
    ax1.set_xlabel('Dimension Index', fontsize=12)
    ax1.set_ylabel('Scale Value', fontsize=12)
    ax1.set_title('S1: Sample Node Scale Vectors', fontsize=14)
    ax1.legend()

    ax2 = axes[1]
    s2_sample = s2[np.random.choice(n_nodes, min(100, n_nodes), replace=False)]
    for i in range(min(10, n_dims)):
        ax2.plot(s2_sample[i], alpha=0.3, linewidth=0.5)
    ax2.plot(s2_sample.mean(axis=0), 'r-', linewidth=2, label='Mean')
    ax2.axhline(y=0, color='red', linestyle='--', linewidth=1)
    ax2.set_xlabel('Dimension Index', fontsize=12)
    ax2.set_ylabel('Scale Value', fontsize=12)
    ax2.set_title('S2: Sample Node Scale Vectors', fontsize=14)
    ax2.legend()

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'scale_vectors.png'), dpi=150, bbox_inches='tight')
    plt.close()
    logger.info(f"✅ Saved: {output_dir}/scale_vectors.png")

    logger.info("="*60)
    logger.info("📊 Scale Statistics Summary")
    logger.info("="*60)
    logger.info(f"S1 Statistics:")
    logger.info(f"  - Overall Mean: {s1.mean():.6f}")
    logger.info(f"  - Overall Std: {s1.std():.6f}")
    logger.info(f"  - Min: {s1.min():.6f}")
    logger.info(f"  - Max: {s1.max():.6f}")
    logger.info(f"  - Dimension Mean Range: [{s1_mean_per_dim.min():.6f}, {s1_mean_per_dim.max():.6f}]")
    logger.info(f"  - Dimension Std Range: [{s1_std_per_dim.min():.6f}, {s1_std_per_dim.max():.6f}]")

    logger.info(f"S2 Statistics:")
    logger.info(f"  - Overall Mean: {s2.mean():.6f}")
    logger.info(f"  - Overall Std: {s2.std():.6f}")
    logger.info(f"  - Min: {s2.min():.6f}")
    logger.info(f"  - Max: {s2.max():.6f}")
    logger.info(f"  - Dimension Mean Range: [{s2_mean_per_dim.min():.6f}, {s2_mean_per_dim.max():.6f}]")
    logger.info(f"  - Dimension Std Range: [{s2_std_per_dim.min():.6f}, {s2_std_per_dim.max():.6f}]")

    logger.info(f"Scale Effect Analysis (x * (1 + s)):")
    logger.info(f"  - S1: Scale Factor Range [{1+s1.min():.4f}, {1+s1.max():.4f}]")
    logger.info(f"  - S2: Scale Factor Range [{1+s2.min():.4f}, {1+s2.max():.4f}]")

    s1_positive_ratio = (s1 > 0).mean() * 100
    s2_positive_ratio = (s2 > 0).mean() * 100
    logger.info(f"Positive Ratio (Scale Up):")
    logger.info(f"  - S1: {s1_positive_ratio:.2f}%")
    logger.info(f"  - S2: {s2_positive_ratio:.2f}%")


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


def visualize_uniform_scales(scales, output_dir, logger):
    """Display all real scale branches, including the single branch at depth 1."""
    if not scales:
        raise ValueError("At least one scale branch is required")
    os.makedirs(output_dir, exist_ok=True)
    with plt.rc_context():
        configure_plot_fonts()
        count = len(scales)
        columns = min(3, count)
        rows = (count + columns - 1) // columns
        fig, axes = plt.subplots(rows, columns, figsize=(4.5 * columns, 3.1 * rows), squeeze=False)
        for index, (axis, scale) in enumerate(zip(axes.flat, scales), start=1):
            factor = 1 + np.asarray(scale)
            axis.hist(factor.ravel(), bins=60, color='#0167F0', alpha=0.8)
            axis.set(title=f'Block {index}', xlabel='Multiplicative factor (1 + scale)', ylabel='Count')
            axis.spines[['top', 'right']].set_visible(False)
            logger.info(f'Block {index}: factor mean={factor.mean():.6g}, std={factor.std():.6g}')
        for axis in list(axes.flat)[count:]:
            axis.set_visible(False)
        fig.suptitle(f'{count} GraphSAGE blocks / {count} independent density gates')
        fig.tight_layout()
        for extension in ('png', 'pdf'):
            fig.savefig(os.path.join(output_dir, f'all_scale_branches.{extension}'), dpi=300)
        plt.close(fig)
