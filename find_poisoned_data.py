import h5py
import numpy as np

def scan_dataset(h5_path='./data/TGV_Clean_Parameterized.h5', zero_tolerance=1e-12, threshold=0.60):
    print(f"Scanning {h5_path} for poisoned timesteps...")
    
    with h5py.File(h5_path, 'r') as f:
        X = f['X_r'][:]
        Y = f['Y_z'][:]
        
        num_samples = X.shape[0]
        poisoned_indices = []
        
        for i in range(num_samples):
            # Count how many elements are effectively zero
            x_zeros = np.sum(np.abs(X[i]) < zero_tolerance)
            y_zeros = np.sum(np.abs(Y[i]) < zero_tolerance)
            
            x_ratio = x_zeros / 64.0
            y_ratio = y_zeros / 64.0
            
            # If either the input or target is >60% dead space, flag it
            if x_ratio > threshold or y_ratio > threshold:
                poisoned_indices.append((i, x_ratio, y_ratio))
                
        print(f"\nScan Complete! Found {len(poisoned_indices)} potentially poisoned samples out of {num_samples}.")
        
        if len(poisoned_indices) > 0:
            print("\nFirst 20 corrupted timesteps:")
            for idx, x_r, y_r in poisoned_indices[:20]:
                print(f"Sample Index {idx:05d} | RHS Zeros: {x_r*100:.1f}% | Solution Zeros: {y_r*100:.1f}%")

if __name__ == "__main__":
    scan_dataset()