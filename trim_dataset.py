import h5py
import os

def trim_dataset():
    original_h5 = "data/TGV_Spectral_Data.h5"
    clean_h5 = "data/TGV_Spectral_Data_Clean.h5"
    safe_samples = 35392  # Exactly 553 healthy timesteps
    
    print(f"Opening original dataset: {original_h5}")
    
    with h5py.File(original_h5, 'r') as f_in:
        X_full = f_in['X_r'][:]
        Y_full = f_in['Y_z'][:]
        
        print(f"Original Input Shape: {X_full.shape}")
        
        # Slice the arrays to drop the corrupted tail
        X_clean = X_full[:safe_samples]
        Y_clean = Y_full[:safe_samples]
        
        print(f"Cleaned Input Shape:  {X_clean.shape}")

    print(f"\nWriting healthy data to: {clean_h5}...")
    with h5py.File(clean_h5, 'w') as f_out:
        f_out.create_dataset('X_r', data=X_clean)
        f_out.create_dataset('Y_z', data=Y_clean)
        
    print("SUCCESS: Dataset trimmed.")

if __name__ == "__main__":
    trim_dataset()