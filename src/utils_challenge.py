import h5py
import numpy as np

def load_challenge(h5_path, leakage_model="label",
                   train_begin=0, train_end=None,
                   test_begin=0, test_end=None):
    """
    Must return EXACTLY:
        (X_profiling, X_attack),
        (Y_profiling, Y_attack),
        (plt_profiling, plt_attack),
        correct_key
    """

    f = h5py.File(h5_path, "r")

    # ===== LOAD PROFILING =====
    prof_traces = np.array(f["Profiling_traces/traces"], dtype=np.float32)
    prof_meta   = f["Profiling_traces/metadata"]

    if train_end is None:
        train_end = len(prof_traces)

    # Slice region
    prof_traces = prof_traces[train_begin:train_end]
    prof_labels = np.array([m["labels"] for m in prof_meta[train_begin:train_end]], dtype=np.int64)
    prof_plain  = np.array([m["plaintext"][0] for m in prof_meta[train_begin:train_end]], dtype=np.int64)

    # Normalization
    prof_traces /= 255.0

    # ===== LOAD ATTACK =====
    atk_traces = np.array(f["Attack_traces/traces"], dtype=np.float32)
    atk_meta   = f["Attack_traces/metadata"]

    if test_end is None:
        test_end = len(atk_traces)

    atk_traces = atk_traces[test_begin:test_end]
    atk_labels = np.array([m["labels"] for m in atk_meta[test_begin:test_end]], dtype=np.int64)
    atk_plain  = np.array([m["plaintext"][0] for m in atk_meta[test_begin:test_end]], dtype=np.int64)

    atk_traces /= 255.0

    # ===== CORRECT KEY =====
    correct_key = int(prof_meta[0]["key"][0])

    # ===== RETURN IN EXACT EXPECTED FORMAT =====
    return (
        (prof_traces, atk_traces),
        (prof_labels, atk_labels),
        (prof_plain, atk_plain),
        correct_key
    )
