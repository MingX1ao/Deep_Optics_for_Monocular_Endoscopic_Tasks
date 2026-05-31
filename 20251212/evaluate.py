import torch
from tqdm import tqdm

@torch.inference_mode()
def evaluate(net, dataloader, device, amp, criterion):
    net.eval()
    num_val_batches = len(dataloader)
    total_loss = 0.0

    with torch.autocast(device.type if device.type != 'mps' else 'cpu', enabled=amp):
        for batch in tqdm(dataloader, total=num_val_batches, desc='Validation round', unit='batch', leave=False):
            images, gt_depth = batch['image'], batch['depth']
            
            images = images.to(device=device)
            gt_depth = gt_depth.to(device=device)

            curr_psfs, curr_phase_reg = net.optical.compute_psf_and_reg()
            pred_depth, _ = net(images, curr_psfs, depth_map=gt_depth)
            # pred_depth = net(images)
            loss, _ = criterion(pred_depth, gt_depth, images)
            # loss = criterion(pred_depth, gt_depth)

            total_loss += loss.item()

    net.train()
    return total_loss / max(num_val_batches, 1)

