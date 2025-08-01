import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from tqdm import tqdm

import matplotlib.pyplot as plt
from torchvision.utils import make_grid, save_image

from torchvision.transforms.functional import to_pil_image
from skimage.metrics import structural_similarity as ssim
import numpy as np

from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import os
import csv
from pathlib import Path

import pickle
import gzip
import json

# change this to preprocessing
from preprocessing import preprocess_image, SHAPE_MAP, FILL_MAP, estimate_border_thickness

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

results_dir = "results_varma"

##MODELS
# --- CNN Backbone (Encoder) ---
class CNNBackbone(nn.Module):
    def __init__(self, in_channels=3, base_channels=64, debug=False):
        super().__init__()
        self.debug = debug
        self.blocks = nn.Sequential(
            nn.Conv2d(in_channels, base_channels, 7, 2, 3),  # 512->256
            nn.GroupNorm(8, base_channels),
            nn.ReLU(inplace=True),

            nn.Conv2d(base_channels, base_channels * 2, 3, 2, 1),  # 256->128
            nn.GroupNorm(8, base_channels * 2),
            nn.ReLU(inplace=True),

            nn.Conv2d(base_channels * 2, base_channels * 4, 3, 2, 1),  # 128->64
            nn.GroupNorm(8, base_channels * 4),
            nn.ReLU(inplace=True),

            nn.Conv2d(base_channels * 4, base_channels * 8, 3, 2, 1),  # 64->32
            nn.GroupNorm(8, base_channels * 8),
            nn.ReLU(inplace = True),

            nn.Conv2d(base_channels * 8, base_channels *8, 3, 2, 1), # 32->16
            nn.GroupNorm(8, base_channels * 8),
            nn.ReLU(inplace = True)

        )
        self.out_channels = base_channels * 8

    def forward(self, x):
        return self.blocks(x)  # [B, C, 16, 16]


# --- ViT Encoder on CNN features ---
class ViTEncoder(nn.Module):
    def __init__(self, cnn_channels=512, embed_dim=512, num_heads=8, num_layers=6, patch_size=2, grid_size = 16, debug=False):
        super().__init__()
        self.debug = debug
        self.patch_size = patch_size
        self.embed_dim = embed_dim
        self.grid_size = grid_size
        self.num_patches = (grid_size // patch_size) ** 2  # 8x* if patch_size=4, 16x16 if patch_size=2

        self.proj = nn.Linear(cnn_channels * patch_size * patch_size, embed_dim)
        self.pos_embed = nn.Parameter(torch.randn(1, self.num_patches, embed_dim))
        encoder_layer = nn.TransformerEncoderLayer(d_model=embed_dim, nhead=num_heads, batch_first=True)
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

    def forward(self, x):
        B, C, H, W = x.shape
        assert H == W == self.grid_size, \
            f"expected {self.grid_size}×{self.grid_size}, got {H}×{W}"


        """
        # Extract patches
        patches = x.unfold(2, self.patch_size, self.patch_size).unfold(3, self.patch_size, self.patch_size)
        patches = patches.contiguous().view(B, C, -1, self.patch_size, self.patch_size)
        patches = patches.permute(0, 2, 1, 3, 4).reshape(B, self.num_patches, -1)
        """

        # after two unfolds:  B, C, gH, gW, p, p
        patches = x.unfold(2, self.patch_size, self.patch_size) \
            .unfold(3, self.patch_size, self.patch_size)

        # reshape to  B, C, N, p, p   then  B, N, C·p²
        patches = patches.contiguous().view(B, C, -1, self.patch_size, self.patch_size)
        patches = patches.permute(0, 2, 1, 3, 4) \
            .reshape(B, -1, C * self.patch_size * self.patch_size)

        # Project and add positional encoding
        if self.debug:
            print("ViT Patches shape: ", patches.shape)
        x = self.proj(patches)
        x = x + self.pos_embed

        x = self.transformer_encoder(x)

        feat_map_size = int(self.num_patches ** 0.5)

        x = x.permute(0, 2, 1).contiguous().view(B, self.embed_dim, feat_map_size, feat_map_size)
        if self.debug:
            print("ViT Output shape: ", x.shape)
        return x # shape: [B, embed_dim, 4, 4] if patch = 4 on 16x16 input


# --- CNN Decoder ---
class CNNDecoder(nn.Module):
    def __init__(self, in_channels=512, base_channels=64, out_channels=3, debug=False):
        super().__init__()
        self.debug = debug
        self.up_blocks = nn.Sequential(
            nn.ConvTranspose2d(in_channels, base_channels * 8, 4, 2, 1),  # 8->16
            nn.GroupNorm(8, base_channels * 8),
            nn.ReLU(inplace=True),

            nn.ConvTranspose2d(base_channels * 8, base_channels * 4, 4, 2, 1),  # 16->32
            nn.GroupNorm(8, base_channels * 4),
            nn.ReLU(inplace=True),

            nn.ConvTranspose2d(base_channels * 4, base_channels * 2, 4, 2, 1),  # 32->64
            nn.GroupNorm(8, base_channels * 2),
            nn.ReLU(inplace=True),

            nn.ConvTranspose2d(base_channels * 2, base_channels, 4, 2, 1),  # 64->128
            nn.GroupNorm(8, base_channels),
            nn.ReLU(inplace=True),

            nn.ConvTranspose2d(base_channels, base_channels // 2, 4, 2, 1),  # 128->256
            nn.GroupNorm(8, base_channels // 2),
            nn.ReLU(inplace=True),

            #nn.ConvTranspose2d(base_channels // 2, base_channels // 4, 4, 2, 1),  # 128 -> 256
            #nn.GroupNorm(8, base_channels // 4),
            #nn.ReLU(inplace=True),

            nn.ConvTranspose2d(base_channels // 2, out_channels, 4, 2, 1),  # 256 -> 512
            nn.Sigmoid(),
        )

    def forward(self, x):
        for i, layer in enumerate(self.up_blocks):
            x = layer(x)
            if self.debug:
                print(f"Layer {i}: Output  size {x.size()}")
        return x
        # return self.up_blocks(x)


# --- Conditioning embedding for shape, fill, rotation ---
class ConditioningEmbedding(nn.Module):
    # def __init__(self, shape_dim=4, fill_dim=2, rot_dim=8, embed_dim=512):
    def __init__(self, shape_dim=4, fill_dim=2, thickness_dim=8, embed_dim=512, debug=False):
        super().__init__()
        self.debug = debug
        # Assuming categorical encodings; you can adjust dims accordingly
        self.shape_emb = nn.Embedding(shape_dim, embed_dim // 4)
        self.fill_emb = nn.Embedding(fill_dim, embed_dim // 4)
        self.thickness_emb = nn.Embedding(thickness_dim, embed_dim // 2)

        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.ReLU(),
            nn.Linear(embed_dim, embed_dim),
        )

    # def forward(self, shape_idx, fill_idx, rot_idx):
    def forward(self, shape_idx, fill_idx, thickness_idx):
        # Embed and concatenate
        shape_e = self.shape_emb(shape_idx)
        fill_e = self.fill_emb(fill_idx)
        thickness_e = self.thickness_emb(thickness_idx)
        # x = torch.cat([shape_e, fill_e, rot_e], dim=-1)
        x = torch.cat([shape_e, fill_e, thickness_e], dim=-1)
        x = self.mlp(x)
        return x  # shape: [B, embed_dim]


# --- DiT Block (Diffusion Transformer) ---

# --- ViT Autoencoder ---

class ViTAutoencoder(nn.Module):
    def __init__(self, cnn_channels = 512, embed_dim = 512, num_heads = 8, num_layers = 4, patch_size = 4, debug=False):
        super().__init__()
        self.debug = debug
        self.cnn_backbone = CNNBackbone()
        self.vit_encoder = ViTEncoder(cnn_channels=self.cnn_backbone.out_channels, grid_size = 16, patch_size = 2)
        self.latent_proj = nn.Conv2d(self.vit_encoder.embed_dim, 512, kernel_size=1)
        self.cond_embed = ConditioningEmbedding()
        self.decoder = CNNDecoder(in_channels=512)
        # self.decoder = CNNDecoder(in_channels=self.vit_encoder.embed_dim)


    def encode(self, x):
        cnn_feats = self.cnn_backbone(x)
        if self.debug:
            print(f"CNN Backbone Output: {cnn_feats.shape}")
        latent = self.vit_encoder(cnn_feats)
        if self.debug:
            print(f"VIT Encoder Output: {latent.shape}")
        latent = self.latent_proj(latent)
        if self.debug:
            print(f"Latent Projection Output: {latent.shape}")
        return latent

    def decode(self, latent):
        recon = self.decoder(latent)
        return recon

    def forward(self, x, shape_idx, fill_idx, thickness_idx):
        # 1. ENcode image to latent shape
        latent = self.encode(x)
        # 2. Inject noise into latent
        noise_level = 0.05  # adjust as needed
        noise = torch.randn_like(latent) * noise_level
        latent = latent + noise  # noisy latent

        
        # 3. Decode predicted latent to image
        recon = self.decode(latent)
        #print(f"Output of CNNDecoder: {recon.shape}")
        return recon



##DATASETS

class ShapeDataset(torch.utils.data.Dataset):

    def __init__(self, root_dir, split=None, transform=None, target_size=(512, 512)):
        """
        root_dir/
             sized_squares_filled/
             train/, val/, test/
            sized_squares_unfilled/
             train/, val/, test/
            ...
        split: one of {"train","val","test"} or None to load all
        """

        self.samples = []
        self.transform = transform
        self.target_size = target_size
        self.root_dir = root_dir
        self.split = split

        for category in os.listdir(root_dir):
            cat_path = os.path.join(root_dir, category)

            if not os.path.isdir(cat_path): continue
             # decide which splits to include
            splits = [split] if split else os.listdir(cat_path)
            for sp in splits:
                spath = os.path.join(cat_path, sp)
                if not os.path.isdir(spath): continue
                for fname in os.listdir(spath):
                    if fname.lower().endswith((".bmp", ".png", ".jpg", ".jpeg")):
                        self.samples.append((
                        os.path.join(spath, fname),
                        category  # still use 'category' for SHAPE_MAP / FILL_MAP
                        ))
        print(f"Loaded {len(self.samples)} images from {root_dir} (split={split})")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        """
        Returns:
            - img_tensor: (C, H, W)
            - shape_idx, fill_idx, rot_idx, thickness (torch tensors)
        """
        image_path, category = self.samples[idx]

        img_tensor, thickness, fill_idx, shape_idx = preprocess_image(image_path, target_size = self.target_size)

        if self.transform:
            img_tensor = self.transform(img_tensor)


        return {
            "image": img_tensor,
            "thickness": torch.tensor(thickness, dtype = torch.long),
            "fill_idx": torch.tensor(fill_idx, dtype = torch.long),
            "shape_idx": torch.tensor(shape_idx, dtype = torch.long),
            "filename": os.path.basename(image_path),
            "category": category
        }


##UTILS

# Visualization
def visualize_reconstruction(inputs, reconstructions, output_path, output_dir="visualize_recon", epoch=0):
    inputs = inputs.detach().cpu()
    reconstructions = reconstructions.detach().cpu()

    # grid_input = make_grid(inputs, nrow=4, normalize=True)
    input_single_image = inputs[0]
    recon_single_image = reconstructions[0]
    # recon_single_image = torch.cat([recon for recon  in reconstructions], dim = 2) #concatenate  along width

    # grid_recon = make_grid(reconstructions, nrow=4, normalize=True)

    # Ensure the output directory exists
    # os.makedirs(output_dir, exist_ok=True)

    # Save input images
    # input_dir = os.path.join(output_dir, f"epoch_{epoch}_visualize_recon")
    # os.makedirs(input_dir, exist_ok=True)

    plt.figure(figsize=(12, 6))
    plt.subplot(1, 2, 1)
    plt.title("Input Images")
    # plt.imshow(grid_input.permute(1, 2, 0))
    plt.imshow(input_single_image.permute(1, 2, 0))
    plt.axis("off")

    plt.subplot(1, 2, 2)
    plt.title("Reconstructed Images")
    plt.imshow(recon_single_image.permute(1, 2, 0))
    plt.axis("off")
    if output_path:
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        plt.savefig(output_path)
        print(f"Visualization saved to {output_path}")

    if output_dir and epoch is not None:
        output_dir = os.path.join(results_dir, output_dir)
        os.makedirs(output_dir, exist_ok=True)
        plt.savefig(os.path.join(output_dir, f"epoch_{epoch}_visualization.png"))
        print(f"Visualization saved to {output_dir}/epoch_{epoch}_visualization.png")
    # plt.savefig(output_path)
    # plt.show()


def compute_iue(original, reconstructed):
    """
    Compute Intersection over Union Error (IUE) for two grayscale/binary images.

    Both inputs are torch tensors of shape (C, H, W), with values in [0, 1].
    Converts them to binary masks using thresholding, computes IoU, then returns 1 - IoU.
    """
    original = (original > 0.5).float()
    reconstructed = (reconstructed > 0.5).float()

    intersection = torch.sum(original * reconstructed)
    union = torch.sum((original + reconstructed) >= 1)

    if union == 0:
        return 1.0  # If both masks are empty (rare), treat as maximum error

    iou = intersection / union
    iue = 1 - iou
    return iue.item()


def plot_loss(losses, output_path):
    os.makedirs(os.path.dirname(output_path), exist_ok = True)
    plt.figure(figsize=(10, 6))
    plt.plot(range(1, len(losses) + 1), losses, marker="o", label="Training Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Loss Trend")
    plt.legend()
    plt.grid()
    plt.savefig(output_path)
    plt.close()
    print(f"loss plot saved to {output_path}")


def save_reconstructed_images(inputs, reconstructions, epoch):
    """
    Save input and reconstructed images to a directory.

    Args:
        inputs (torch.Tensor): Original input images (batch of images).
        reconstructions (torch.Tensor): Reconstructed images (batch of images).
        epoch (int): Current epoch number.
        output_dir (str): Directory to save the images.
    """
    output_dir = os.path.join(results_dir, "reconstructed_images")
    # Ensure the output directory exists
    os.makedirs(output_dir, exist_ok=True)

    # Save input images
    input_dir = os.path.join(output_dir, f"epoch_{epoch}_inputs")
    os.makedirs(input_dir, exist_ok=True)
    for i, img in enumerate(inputs):
        save_image(img, os.path.join(input_dir, f"input_{i}.png"))

    # Save reconstructed images
    recon_dir = os.path.join(output_dir, f"epoch_{epoch}_reconstructions")
    os.makedirs(recon_dir, exist_ok=True)
    for i, img in enumerate(reconstructions):
        save_image(img, os.path.join(recon_dir, f"reconstruction_{i}.png"))


def compute_ssim(img1, img2):
    img1 = to_pil_image(img1.squeeze()).convert("L")
    img2 = to_pil_image(img2.squeeze()).convert("L")
    return ssim(np.array(img1), np.array(img2))


def save_inference_results(model, dataloader, data_root, output_dir="inference_results"):
    """
    Run inference on a dataset and save the reconstructed images.

    Args:
        model (torch.nn.Module): Trained model for inference.
        dataloader (torch.utils.data.DataLoader): DataLoader for the test dataset.
        output_dir (str): Directory to save the inference results.
    """
    model.eval()  # Set the model to evaluation mode
    model.to(device)
    output_dir = os.path.join(results_dir, output_dir)
    os.makedirs(output_dir, exist_ok=True)  # Ensure the output directory exists

    inference_results = []

    with torch.no_grad():  # Disable gradient computation for inference
        for batch_idx, batch in enumerate(dataloader):
            imgs = batch["image"].to(device)
            shape_idx = batch["shape_idx"].to(device)
            fill_idx = batch["fill_idx"].to(device)
            thickness_idx = batch["thickness"].to(device)

            # Sample random timesteps uniformly from [1, 1000]
            t = torch.randint(1, 1000, (imgs.size(0),), device=device)

            # Run the model to get reconstructed images
            recon = model(imgs, shape_idx, fill_idx, thickness_idx)

            ## Save the reconstructed images
            # for i, img in enumerate(recon):
            #    save_path = os.path.join(output_dir, f"batch_{batch_idx}_img_{i}.png")
            #    save_image(img.cpu(), save_path)
            #    print(f"Saved reconstructed image to {save_path}")
            # Store the original and reconstructed images in the results list
            for i in range(imgs.size(0)):
                file_name = batch["filename"][i]
                category = batch["category"][i]

                # construct path to annotation file
                annotation_path = os.path.join(data_root, category, "annotations", file_name)

                if not os.path.exists(annotation_path):
                    print(f"[WARNING] Annotation file not found: {annotation_path}")
                    continue

                # Load annotation image
                original_tensor, _, _, _ = preprocess_image(annotation_path)

                recon_tensor = recon[i].cpu()
                iue_value = compute_iue(original_tensor, recon_tensor)
                inference_results.append({
                    "filename": file_name,
                    "category": category,
                    "iue": iue_value.item(),
                    "original": original_tensor,
                    "reconstructed": recon_tensor
                })

    # Save the results to a .pkl file
    output_file = os.path.join(output_dir, "inference_results.pkl.gz")
    with gzip.open(output_file, "wb") as f:
        pickle.dump(inference_results, f)
    print(f"Inference results saved to {output_file} compressed")


def save_inference_results_as_json(model, dataloader, output_dir="inference_json"):
    model.eval()
    model.to(device)
    output_dir = os.path.join(results_dir, output_dir)
    os.makedirs(output_dir, exist_ok=True)
    results = []

    with torch.no_grad():
        for batch_idx, batch in enumerate(dataloader):
            imgs = batch["image"].to(device)
            shape_idx = batch["shape_idx"].to(device)
            fill_idx = batch["fill_idx"].to(device)
            thickness_idx = batch["thickness"].to(device)

            recon = model(imgs, shape_idx, fill_idx, thickness_idx)

            for i, img in enumerate(recon):
                save_path = os.path.join(output_dir, f"batch_{batch_idx}_img_{i}.png")
                save_image(img.cpu(), save_path)
                results.append({"batch": batch_idx, "image_index": i, "path": save_path})

    with open(os.path.join(output_dir, "inference_results.json"), "w") as f:
        json.dump(results, f, indent=4)
    print(f"Inference results metadata saved to {os.path.join(output_dir, 'inference_results.json')}")


## --- Training Loop Skeleton ---

def validate(model, dataloader, pixel_criterion):
    model.eval()
    val_loss = 0.0
    val_iue = 0.0
    val_ssim = 0.0
    val_batch_losses = []
    with torch.no_grad():
        for batch in dataloader:
            imgs = batch["image"].to(device)
            shape_idx = batch["shape_idx"].to(device)
            fill_idx = batch["fill_idx"].to(device)
            thickness_idx = batch["thickness"].to(device)
            recon = model(imgs, shape_idx, fill_idx, thickness_idx)
            loss = pixel_criterion(recon, imgs)
            val_loss += loss.item()
            val_batch_losses.append(loss.item())
            # IUE metric
            for i in range(imgs.size(0)):
                orig = imgs[i].detach().cpu()
                recon_i = recon[i].detach().cpu()
                val_iue += compute_iue(orig, recon_i)
                val_ssim += ssim(orig.permute(1,2,0).numpy().astype(np.float32), recon_i.permute(1,2,0).numpy().astype(np.float32), data_range=1.0, channel_axis = - 1)
    avg_val_loss = val_loss / len(dataloader)
    avg_val_iue = val_iue / len(dataloader.dataset)
    avg_val_ssim = val_ssim /len(dataloader.dataset)
    return avg_val_loss, val_batch_losses, avg_val_iue, avg_val_ssim


# ---------- CHECKPOINT I/O ----------
def save_checkpoint(epoch, model, optimizer, scheduler=None, path="checkpoint_epoch_{:0.3d}.pth"):
    path = Path(path.format(epoch) if "{}" in path or "{:" in path else path)
    torch.save({
        "epoch": epoch,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": None if scheduler is None else scheduler.state_dict()
    }, path)
    print(f"[✓] Saved checkpoint → {path}")

def load_checkpoint(model, optimizer = None, scheduler=None, path="checkpoint.pth", device="cpu", strict = False):
    ckpt = torch.load(path, map_location=device)
    ckpt_state = ckpt["model"]
    if strict:
        model.load_state_dict(ckpt[ckpt_state])
    else:
        model_state = model.state_dict()
        # keep only weights that exist *and* match shape
        filtered_state = {
            k: v for k, v in ckpt_state.items()
            if k in model_state and v.shape == model_state[k].shape
        }

        missing_keys = set(model_state) - set(filtered_state)
        unexpected_keys = set(ckpt_state) - set(model_state)

        model.load_state_dict(filtered_state, strict=False)

        if missing_keys:
            print(f"[!] Skipped {len(missing_keys)} missing keys.")
        if unexpected_keys:
            print(f"[!] Ignored {len(unexpected_keys)} unexpected keys.")

        # Optimiser / scheduler are optional
    if optimizer is not None and "optimizer" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer"])
    if scheduler is not None and ckpt.get("scheduler") is not None:
        scheduler.load_state_dict(ckpt["scheduler"])

    print(f"[✓] Resumed from {path} (epoch {ckpt['epoch']})")
    return ckpt["epoch"] + 1  # start at next epoch





def train(model, train_loader, val_loader, optimizer, epochs, scheduler, start_epoch):
    os.makedirs(os.path.join(results_dir, "models"), exist_ok = True)
    os.makedirs(os.path.join(results_dir, "loss_plots"), exist_ok = True)
    os.makedirs(os.path.join(results_dir, "visualize_recon"), exist_ok = True)
    model.train()
    model.to(device)
    #mse_loss = nn.MSELoss()
    pixel_criterion = nn.MSELoss() # for ε‑prediction
    #pixel_criterion = nn.BCEWithLogitsLoss()
    epoch_losses = []  # list to store the epoch losses
    val_epoch_losses = []
    epoch_iues = []
    val_epoch_iues = []

    #os.makedirs("models", exist_ok=True)

    for epoch in range(start_epoch, epochs + 1):
        model.train()
        epoch_loss = 0.0
        batch_losses = [] # tracks and plots batch losses for the current epoch
        epoch_iue = 0.0
        #loop = tqdm(dataloader, desc=f"Epoch {epoch}/{epochs}") #for gerneral usage of dataset used
        loop = tqdm(train_loader, desc = f"Epoch {epoch}/{epochs}")  #for  training data alone
        for batch_idx, batch in enumerate(loop):
            #batch = next(iter(dataloader))
            imgs = batch["image"].to(device)
            shape_idx = batch["shape_idx"].to(device)
            fill_idx = batch["fill_idx"].to(device)
            thickness_idx = batch["thickness"].to(device)

            optimizer.zero_grad()

            # recon, pred_noise = model(imgs, t, shape_idx, fill_idx, rot_idx)
            recon = model(imgs, shape_idx, fill_idx, thickness_idx)
            loss = pixel_criterion(recon, imgs)
            loss.backward()

            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            # ----- metrics --------------------------------------------------
            with torch.no_grad():
                # IUE for entire batch
                batch_iue = 0.0
                for i in range(imgs.size(0)):
                    batch_iue += compute_iue(imgs[i].cpu(), recon[i].cpu())
                epoch_iue += batch_iue

            epoch_loss += loss.item()
            batch_losses.append(loss.item())
            loop.set_postfix(loss=loss.item())

            # visualise first batch once per epoch
            if batch_idx == 0:
                vis_path = os.path.join(results_dir,
                                        "visualize_recon",
                                        f"vis_recon_epoch{epoch}.png")
                visualize_reconstruction(imgs.cpu(), recon.cpu(), vis_path)

            """
             #recon = torch.sigmoid(recon_logits)
            #print(f"Input size: {imgs.size()}, Recon size: {recon.size()}")
            # Compute reconstruction loss (simplified)
            # loss = mse_loss(recon, imgs)

            # updated loss
            #loss = pixel_criterion(recon, imgs)
            #pixel_loss = pixel_criterion(pred_noise, noise)  # main objective
            #pixel_loss = pixel_criterion(recon_logits, imgs) * 0.1  # optional weight λ=0.1

            #epoch_loss += loss.item()
            #batch_losses.append(loss.item())

            # optimizer.zero_grad() # already called above
            #loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            with torch.no_grad():
                sample_iue = compute_iue(imgs[0].cpu(), recon[0].cpu())
                print("IUE (sample):", sample_iue)
            optimizer.step()
            # IUE metric for this batch
            batch_iue = 0.0
            for i in range(imgs.size(0)):
                orig = imgs[i].detach().cpu()
                recon_i = recon[i].detach().cpu()
                batch_iue += compute_iue(orig, recon_i)
            epoch_iue += batch_iue

            loop.set_postfix(loss=loss.item())
            # Visualize reconstruction for the first batch of each epoch
            if loop.n == 0:
                visualize_reconstruction(imgs.cpu(), recon.cpu(), output_path = os.path.join(results_dir, "vis_recon", f"vis_recon_epoch{epoch}.png"),
                                         output_dir = "visualize_recon", epoch = epoch)
                save_reconstructed_images(imgs.cpu(), recon.cpu(), epoch)
            """

        # calculate and store avg epoch loss
        avg_epoch_loss = epoch_loss / len(train_loader)
        avg_epoch_iue = epoch_iue /len(train_loader.dataset)
        epoch_losses.append(avg_epoch_loss)
        epoch_iues.append(avg_epoch_iue)
        print(f"Epoch {epoch}/{epochs}, Train Loss: {(avg_epoch_loss):.4f}, Train IUE: {(avg_epoch_iue):.4f} ")

        # --- VALIDATION ---
        avg_val_loss, val_batch_losses, avg_val_iue, avg_val_ssim = validate(model, val_loader, pixel_criterion)
        val_epoch_losses.append(avg_val_loss)
        val_epoch_iues.append(avg_val_iue)
        #val_epoch_ssim.append(avg_val_ssim)
        print(f"Epoch {epoch}/{epochs}, Val Loss: {avg_val_loss:.4f}, Val IUE: {avg_val_iue:.4f}")

        if scheduler is not None:
            # For SequentialLR or Cosine: one step per epoch
            scheduler.step()  # or scheduler.step(avg_val_loss) if using Plateau

        # --- Logging & plots ----------------------------------------------
        plot_loss(batch_losses,
                  os.path.join(results_dir, "loss_plots",
                               f"train_batch_loss_epoch{epoch}.png"))
        plot_loss(val_batch_losses,
                  os.path.join(results_dir, "loss_plots",
                               f"val_batch_loss_epoch{epoch}.png"))

        # Per‑epoch curves
        plot_loss(epoch_losses,
                  os.path.join(results_dir, "loss_plots", "train_loss_curve.png"))
        plot_loss(val_epoch_losses,
                  os.path.join(results_dir, "loss_plots", "val_loss_curve.png"))
        plot_loss(epoch_iues,
                  os.path.join(results_dir, "loss_plots", "train_iue_curve.png"))
        plot_loss(val_epoch_iues,
                  os.path.join(results_dir, "loss_plots", "val_iue_curve.png"))

        # --- Checkpoint ----------------------------------------------------
        save_checkpoint(epoch, model, optimizer, scheduler,
                        path=f"checkpoint_epoch_{epoch}.pth")
        save_checkpoint(epoch, model, optimizer, scheduler,
                        path="checkpoint_latest.pth")

        # Quick SSIM print for first sample
        with torch.no_grad():
            ssim_val = compute_ssim(recon[0].cpu(), imgs[0].cpu())
        print(f"SSIM(sample) {ssim_val:.4f}")

"""
#torch.save(model.state_dict(), os.path.join(results_dir, f"models/model_epoch_{epoch}_.pth"))
        save_checkpoint( epoch, model, optimizer, scheduler, path=f"checkpoint_epoch_{epoch}.pth")
        ssim_val = compute_ssim(recon[0].detach().cpu(), imgs[0].cpu())
        print("SSIM:", ssim_val)
        plot_loss(batch_losses, output_path = os.path.join(results_dir, "loss_plots", f"loss_plot_epoch{epoch}.png"))
        plot_loss(val_batch_losses, output_path = os.path.join(results_dir, "loss_plots", f"val_loss_plot_epoch{epoch}.png"))

        log_path = "training_log.csv"
        write_header = not os.path.exists(log_path)

        with open(log_path, "a", newline="") as f:
            writer = csv.writer(f)
            if write_header:
                writer.writerow([
                    "epoch", "train_loss", "val_loss",
                    "val_iue", "val_ssim",
                ])
            # If you don’t compute val_diff_loss in validate(), set it to 0.0 or None
            writer.writerow([
                epoch,
                avg_epoch_loss,
                avg_val_loss,
                avg_val_iue,
                avg_val_ssim,
            ])
        # --- save full checkpoint ---
        save_checkpoint(epoch, model, optimizer, scheduler, path=f"checkpoint_epoch_{epoch}.pth")
        save_checkpoint(epoch, model, optimizer, scheduler, path="checkpoint_latest.pth")

    plot_loss(epoch_losses, output_path = os.path.join(results_dir, "loss_plots", "loss_plot.png"))
    plot_loss(val_epoch_losses, output_path = os.path.join(results_dir, "loss_plots", "val_loss_plot.png"))
    plot_loss(epoch_iues, output_path=os.path.join(results_dir, "loss_plots", "iue_plot.png"))
    plot_loss(val_epoch_iues, output_path=os.path.join(results_dir, "loss_plots", "val_iue_plot.png"))

"""

# --- Usage Example ---
if __name__ == "__main__":

    # defining the transform
    """
    transform = transforms.Compose([
        transforms.Resize((512, 512)),
        transforms.ToTensor()
    ])
    """
    #tranform = transforms.Resize(512, 512)

    # if you really want to set interpolation too
    from torchvision.transforms import InterpolationMode

    transform = transforms.Resize(
        size=(512, 512),
        interpolation=InterpolationMode.BILINEAR  # or .NEAREST, .BICUBIC, etc.
    )

    # dataset structure by splits
    data_root = "D:\VQ-VAE PITSEC\AMSL Dataset" # contains sized_* folders
    #"D:\VQ-VAE PITSEC\ASML_Dataset_cut"

    train_ds = ShapeDataset(root_dir = data_root, split = "train", transform = transform)
    val_ds = ShapeDataset(root_dir = data_root, split = "val", transform = transform)
    test_ds = ShapeDataset(root_dir = data_root, split = "test", transform = transform)

    train_loader = DataLoader(train_ds, batch_size = 16, shuffle = True, drop_last = True)
    val_loader = DataLoader(val_ds, batch_size = 16, shuffle = False, drop_last = False)
    test_loader = DataLoader(test_ds, batch_size = 16, shuffle = False, drop_last = False)

    epochs = 70
    # build model & optimizer
    model = ViTAutoencoder().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)

    #ckpts = sorted(Path(".").glob("checkpoint_epoch_*.pth"))
    #ckpt_path = ckpts[-1] if ckpts else None  # None ➜ start from scratch#
    ckpt_path = sorted(Path(".").glob("checkpoint_epoch_*.pth"))[-1] if any(Path(".").glob("checkpoint_epoch_*.pth")) else None
    start_epoch = 1
    if ckpt_path is not None:
        start_epoch = load_checkpoint(model, optimizer = None, scheduler = None, path = str(ckpt_path), device = device, strict = False)

    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)

    warmup = torch.optim.lr_scheduler.LinearLR(
        optimizer, start_factor=0.1, total_iters=500
    )
    cosine = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs, eta_min=1e-6
    )
    #scheduler = torch.optim.lr_scheduler.SequentialLR(
    #    optimizer, schedulers=[warmup, cosine], milestones=[500]
    #)
    #scheduler = torch.optim.lr_scheduler.SequentialLR(
    #    optimizer, schedulers=[warmup, cosine], milestones=[500]
    #)

    # re‑create optimiser & scheduler afterwards

    scheduler = torch.optim.lr_scheduler.SequentialLR(
        optimizer,
        schedulers=[warmup, cosine],
        milestones=[500])

    # scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau( optimizer, mode="min", factor=0.5, patience=5, verbose=True)


    # training loop over train_loader
    train(model, train_loader, val_loader, optimizer, epochs=epochs, scheduler=scheduler, start_epoch=start_epoch)
    torch.save(model.state_dict(), "latent_diffusion_autoencoder.pth")

    # inference on test_ds
    model = ViTAutoencoder().to(device)
    model.load_state_dict(torch.load("latent_diffusion_autoencoder.pth"))
    save_inference_results(model, test_loader, data_root=data_root, output_dir="inference_results_pkl")
    save_inference_results_as_json(model, test_loader, output_dir="inference_json")



    """
    #build model & optimizer
    model = ViTAutoencoder().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)

    # training loop over train_loader
    train(model, train_loader, val_loader, optimizer, epochs=50)
    torch.save(model.state_dict(), "latent_diffusion_autoencoder.pth")

    # inference on test_ds
    model = ViTAutoencoder().to(device)
    model.load_state_dict(torch.load("latent_diffusion_autoencoder.pth"))
    save_inference_results(model, test_loader, data_root = data_root, output_dir="inference_results_pkl")
    save_inference_results_as_json(model, test_loader, output_dir="inference_json")
    """









