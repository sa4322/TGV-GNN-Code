import h5py
import numpy as np

def find_explosion_point():
    h5_path = "data/TGV_Mega_Parameterized.h5"
    print(f"Scanning {h5_path} for the divergence point...")
    
    with h5py.File(h5_path, 'r') as f:
        X = f['X_r'][:]
        
        num_samples = X.shape[0]
        num_timesteps = num_samples // 64
        
        print(f"Total flattened samples: {num_samples}")
        print(f"Total reconstructed timesteps: {num_timesteps}\n")
        
        # Scan timestep by timestep
        for t in range(num_timesteps):
            start_idx = t * 64
            end_idx = start_idx + 64
            
            # Grab all 64 planes for this specific timestep
            timestep_data = X[start_idx:end_idx]
            max_val = np.max(np.abs(timestep_data))
            
            # TGV values should practically never exceed 10.0. 
            # If it hits 100.0, the solver has already lost stability.
            if max_val > 100.0:
                print(f"DIVERGENCE DETECTED at Timestep Index: {t}")
                print(f"Max absolute value jumped to: {max_val:.2f}")
                print(f"--> The last SAFE timestep is: {t - 1}")
                print(f"--> Slice the dataset from sample 0 to {(t) * 64}")
                return
                
        print("No explosion found under the threshold of 100.0.")

if __name__ == "__main__":
    find_explosion_point()