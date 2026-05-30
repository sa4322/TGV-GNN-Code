import h5py
import numpy as np

def check_data_health():
    print("Scanning TGV_Mega_Parameterized.h5")
    
    h5_path = "data/TGV_Mega_Parameterized.h5"
    
    with h5py.File(h5_path, 'r') as f:
        X = f['X_r'][:]
        Y = f['Y_z'][:]
        
        print(f"Total Samples: {X.shape[0]}")
        print("\n--- INPUTS (X_r) ---")
        print(f"Max Value: {np.max(X):.4e}")
        print(f"Min Value: {np.min(X):.4e}")
        print(f"Mean:      {np.mean(X):.4e}")
        print(f"Std Dev:   {np.std(X):.4e}")
        
        print("\nTARGETS (Y_z)")
        print(f"Max Value: {np.max(Y):.4e}")
        print(f"Min Value: {np.min(Y):.4e}")
        
        # Check for corruptions
        x_nans = np.isnan(X).sum()
        x_infs = np.isinf(X).sum()
        y_nans = np.isnan(Y).sum()
        y_infs = np.isinf(Y).sum()
        
        print("\nCORRUPTION CHECK")
        print(f"NaNs in Inputs:  {x_nans}")
        print(f"Infs in Inputs:  {x_infs}")
        print(f"NaNs in Targets: {y_nans}")
        print(f"Infs in Targets: {y_infs}")

        if x_nans > 0 or x_infs > 0 or y_nans > 0 or y_infs > 0 or np.max(X) > 1e6:
            print("\nFATAL: The CFD explosion has tainted the dataset.")
        else:
            print("\nDATA IS HEALTHY: The issue is the Learning Rate.")

if __name__ == "__main__":
    check_data_health()