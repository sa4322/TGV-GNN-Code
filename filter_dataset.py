import h5py
import numpy as np

def filter_poisoned_data(input_h5, output_h5, zero_tolerance=1e-12, threshold=0.60):
    print(f"Reading data from {input_h5}...")
    with h5py.File(input_h5, 'r') as f_in:
        X = f_in['X_r'][:]
        Y = f_in['Y_z'][:]

    num_samples = X.shape[0]
    valid_indices = []

    print("Scanning and amputating dead timesteps...")
    for i in range(num_samples):
        y_zeros = np.sum(np.abs(Y[i]) < zero_tolerance)
        y_ratio = y_zeros / 64.0

        # If it's valid (has actual physical gradients), keep it
        if y_ratio <= threshold:
            valid_indices.append(i)

    print(f"Survival Rate: Kept {len(valid_indices)} physical samples out of {num_samples}.")

    # Create the new H5 file
    print(f"Saving purified dataset to {output_h5}...")
    with h5py.File(output_h5, 'w') as f_out:
        f_out.create_dataset('X_r', data=X[valid_indices])
        f_out.create_dataset('Y_z', data=Y[valid_indices])

    print("Success! Dataset purified.")

if __name__ == "__main__":
    filter_poisoned_data(
        input_h5='./data/TGV_Spectral_Data_Clean.h5', 
        output_h5='./data/TGV_Spectral_Data_Filtered.h5'
    )