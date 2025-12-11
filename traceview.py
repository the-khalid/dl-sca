import h5py

with h5py.File("F_trace_raw.h5", "r") as f:
    print("Keys in file:", list(f.keys()))
    
    # Explore first dataset
    key = list(f.keys())[0]
    data = f[key]
    # print("Dataset shape:", data.shape)
    # print("Dataset dtype:", data.dtype)

    # Print first few elements
    print("Head:\n", data[:5])
