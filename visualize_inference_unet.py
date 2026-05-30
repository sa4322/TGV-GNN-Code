import torch
import h5py
import matplotlib.pyplot as plt
import argparse
from models.unet_mpnn import UNetMPNN
from tgv_dataset import TGVSpectralDataset

def visualize_inference(sample_idx):
    device = torch.device('cpu') 

    plt.rcParams.update({
        'font.size': 10,
        'axes.titlesize': 12,
        'axes.labelsize': 10,
        'xtick.labelsize': 9,
        'ytick.labelsize': 9
    })

    # 1. Load the CLEAN PARAMETERIZED data post processing
    h5_path = './data/TGV_Clean_Parameterized.h5'
    with h5py.File(h5_path, 'r') as f:
        raw_x = torch.tensor(f['X_r'][sample_idx], dtype=torch.float32)
        raw_y = torch.tensor(f['Y_z'][sample_idx], dtype=torch.float32).unsqueeze(-1)

    print("Loading topology...")
    try:
        topology = torch.load('./data/true_topology.pt')
        edge_index = topology['edge_index']
        edge_attr = topology['edge_attr']
    except FileNotFoundError:
        print("Warning: true_topology.pt not found. Using default dataset topology.")
        dataset = TGVSpectralDataset(h5_path, preload=False)
        edge_index = dataset.edge_index
        edge_attr = dataset.edge_attr

    print("Loading .pth model...")
    pth_path = "spectral_unet_mpnn_weights.pth"
    checkpoint = torch.load(pth_path, map_location=device, weights_only=False)
    
    pth_model = UNetMPNN(in_channels=2, hidden_channels=32, out_channels=1)
    pth_model.load_state_dict(checkpoint['model_state_dict'])
    pth_model.eval()
    
    print("Loading .pt traced model...")
    pt_path = "traced_unet.pt"

    pt_model = torch.jit.load(pt_path, map_location=device)
    pt_model.eval()

    with torch.no_grad():
        pressure = raw_x[:, 0:1]
        plane_id = raw_x[:, 1:2]
        
        scale = torch.max(torch.abs(pressure)) + 1e-15
        norm_pressure = pressure / scale
        norm_x = torch.cat([norm_pressure, plane_id], dim=1)
        
        pth_pred_norm = pth_model(norm_x, edge_index, edge_attr)
        pth_pred_raw = pth_pred_norm * scale 
        
        # PT Model will have normalisation baked in
        pt_pred_raw = pt_model(raw_x, edge_index, edge_attr)

    print(f"\n--- NUMERICAL VERIFICATION (Sample {sample_idx}) ---")
    print(f"True Y Range: Min {raw_y.min().item():.6f} | Max {raw_y.max().item():.6f}")
    print(f"PTH Model Range: Min {pth_pred_raw.min().item():.6f} | Max {pth_pred_raw.max().item():.6f}")
    print(f"PT Model Range: Min {pt_pred_raw.min().item():.6f} | Max {pt_pred_raw.max().item():.6f}")
    print("--------------------------------------------------\n")

    def format_grid(tensor):
        if tensor.dim() == 2 and tensor.size(1) == 2:
            tensor = tensor[:, 0]
        return tensor.detach().numpy().reshape(8, 8, order='F')

    grids = [
        format_grid(raw_x), 
        format_grid(raw_y), 
        format_grid(pth_pred_raw), 
        format_grid(pt_pred_raw)
    ]
    titles = [f"Input RHS (Sample {sample_idx})", "True Solution", ".pth Prediction", ".pt Prediction"]

    fig, axes = plt.subplots(2, 2, figsize=(10, 10), constrained_layout=True)
    
    axes_flat = axes.flatten()

    for i, ax in enumerate(axes_flat):
        vmax = max(abs(grids[1].max()), abs(grids[1].min()))
        vmin = -vmax
        
        if i == 0: 
            im = ax.imshow(grids[i], cmap='RdBu', origin='lower')
        else:
            im = ax.imshow(grids[i], cmap='RdBu', origin='lower', vmin=vmin, vmax=vmax)
            
        ax.set_title(titles[i])
        # Add the colorbar to the specific subplot
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    save_name = f'inference_check_unet_{sample_idx}.png'
    plt.savefig(save_name, dpi=300)
    print(f"\nSuccess! Saved visualisation to {save_name}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--sample', type=int, default=1500, help='Index of the H5 sample to visualize')
    args = parser.parse_args()
    visualize_inference(args.sample)