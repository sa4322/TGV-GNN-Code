import torch
from models.baseline_mpnn import BaselineMPNN

def verify():
    # 1. Load the original Python model
    print("Loading original Python model...")
    python_model = BaselineMPNN(in_channels=1, hidden_channels=32, out_channels=1)
    checkpoint = torch.load("spectral_baseline_mpnn_weights.pth", map_location='cpu', weights_only=False)
    python_model.load_state_dict(checkpoint['model_state_dict'])
    python_model.eval()

    # Extract the stats
    r_mean = checkpoint['r_mean']
    r_std = checkpoint['r_std']
    z_mean = checkpoint['z_mean']
    z_std = checkpoint['z_std']

    # 2. Load the wrapped C++ TorchScript model
    print("Loading compiled C++ TorchScript model...")
    cpp_model = torch.jit.load("traced_baseline.pt", map_location='cpu')
    cpp_model.eval()

    # 3. Generate raw dummy data
    dummy_x = torch.randn(64, 1, dtype=torch.float32)
    dummy_edge_index = torch.randint(0, 64, (2, 256), dtype=torch.long)
    dummy_edge_attr = torch.randn(256, 2)

    # 4. Run both models
    with torch.no_grad():
        # C++ model handles its own normalisation now
        cpp_output = cpp_model(dummy_x, dummy_edge_index, dummy_edge_attr)

        # Python model requires manual normalisation to match the wrapper
        normalized_dummy_x = (dummy_x - r_mean) / r_std
        pure_python_output = python_model(normalized_dummy_x, dummy_edge_index, dummy_edge_attr)
        python_output = (pure_python_output * z_std) + z_mean

    # 5. Mathematically compare the results
    is_identical = torch.allclose(python_output, cpp_output, atol=1e-12)

    print("\nVERIFICATION RESULTS")
    if is_identical:
        print("SUCCESS: The C++ model's mathematical output is 100% identical to the Python model.")
    else:
        max_error = torch.max(torch.abs(python_output - cpp_output))
        print(f"FAILURE: Maximum difference: {max_error.item()}")

if __name__ == "__main__":
    verify()