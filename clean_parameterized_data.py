import h5py
import numpy as np

def clean_dataset():
    input_h5 = 'data/TGV_Mega_Parameterized.h5'
    output_h5 = 'data/TGV_Clean_Parameterized.h5'

    print(f"Opening {input_h5}...")
    with h5py.File(input_h5, 'r') as f:
        X = f['X_r'][:]
        Y = f['Y_z'][:]

    # Normal pressure is between -1 and 1. Anything over 10.0 is a solver explosion.
    max_vals = np.max(np.abs(Y), axis=1)
    explosion_indices = np.where(max_vals > 10.0)[0]

    if len(explosion_indices) > 0:
        first_explosion_idx = explosion_indices[0]
        # Calculate exactly how many full, safe timesteps there are (63 planes per step)
        safe_timesteps = first_explosion_idx // 63
        safe_cutoff = safe_timesteps * 63

        print(f"\nCFD Explosion detected at array index {first_explosion_idx}!")
        print(f"--> This means Timestep {safe_timesteps} blew up.")
        print(f"--> Safely slicing dataset to keep {safe_timesteps} perfect timesteps (Index 0 to {safe_cutoff}).")

        X_clean = X[:safe_cutoff]
        Y_clean = Y[:safe_cutoff]
    else:
        print("No explosion detected. Dataset is clean!")
        X_clean = X
        Y_clean = Y

    print("\nSaving dataset...")
    with h5py.File(output_h5, 'w') as f:
        f.create_dataset('X_r', data=X_clean)
        f.create_dataset('Y_z', data=Y_clean)

    print(f"SUCCESS: Cleaned dataset saved to {output_h5}")
    print(f"Final Training Shape: {X_clean.shape}")

if __name__ == '__main__':
    clean_dataset()