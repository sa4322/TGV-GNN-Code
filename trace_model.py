import torch
import argparse
from models.baseline_mpnn import BaselineMPNN
from models.unet_mpnn import UNetMPNN
from tgv_dataset import TGVSpectralDataset

# --- THE DEPLOYMENT WRAPPER ---
class NektarWrapper(torch.nn.Module):
    def __init__(self, core_model):
        super().__init__()
        self.core_model = core_model

    def forward(self, x, edge_index, edge_attr):
        # Column 0 is physical pressure, Column 1 is the Plane ID label
        pressure = x[:, 0:1]
        plane_id = x[:, 1:2]
        
        # 1. Measure the incoming C++ data
        scale = torch.max(torch.abs(pressure)) + 1e-15
        
        # 2. Scale down the pressure
        pressure_norm = pressure / scale
        
        # 3. Re-attach the Plane ID tag
        x_norm = torch.cat([pressure_norm, plane_id], dim=1)
        
        # 4. Run the Neural Network
        pred_norm = self.core_model(x_norm, edge_index, edge_attr)
        
        # 5. Scale the answer back up to physical reality
        return pred_norm * scale
# ------------------------------

def trace():
    parser = argparse.ArgumentParser(description="Trace PyTorch Model to C++ LibTorch Format")
    parser.add_argument('--model', type=str, default='baseline', choices=['baseline', 'unet'],
                        help="Which model architecture to trace")
    parser.add_argument('--hidden', type=int, default=32, help="Number of hidden channels used in training")
    
    args = parser.parse_args()

    # 1. Define File Paths based on the model
    weights_path = f"spectral_{args.model}_mpnn_weights.pth" 
    output_path = f"traced_{args.model}.pt"

    # 2. Initialise Model
    print(f"Loading {args.model} weights from {weights_path}...")
    if args.model == 'baseline':
        core_model = BaselineMPNN(in_channels=2, hidden_channels=args.hidden, out_channels=1)
    elif args.model == 'unet':
        core_model = UNetMPNN(in_channels=2, hidden_channels=args.hidden, out_channels=1)
        
    # Load Weights and Stats
    checkpoint = torch.load(weights_path, map_location='cpu', weights_only=False)
    core_model.load_state_dict(checkpoint['model_state_dict'])
    core_model.eval()

    deploy_model = NektarWrapper(
        core_model=core_model
    )
    deploy_model.eval()

    # 3. Create Dummy Data using the Column-Major Topology
    print("Loading true physical topology for JIT tracing from dataset class...")
    # Pointed to the new parameterized dataset
    dataset = TGVSpectralDataset(h5_filepath='./data/TGV_Clean_Parameterized.h5', preload=False)
    dummy_edge_index = dataset.edge_index
    dummy_edge_attr = dataset.edge_attr
    
    # The dummy data must simulate the [64, 2] array coming from C++
    dummy_x = torch.randn(64, 2, dtype=torch.float32)

    # 4. Trace the Model
    print(f"Tracing {args.model} model for C++...")
    with torch.no_grad():
        traced_script_module = torch.jit.trace(deploy_model, (dummy_x, dummy_edge_index, dummy_edge_attr))

    # 5. Save the Executable
    traced_script_module.save(output_path)
    print(f"\nSUCCESS: ML hybrid executable saved to {output_path}")

if __name__ == "__main__":
    trace()