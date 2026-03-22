import torch
import torch.nn as nn
import torch.nn.functional as F

class ConvCNP(nn.Module):
    """
    True Image Inpainting CNN for Spatial Feature Preservation.
    Physically maps the viewports onto an 18-channel canvas.
    Total in_channels = 6 (Year 0) + 11 (Settlement Viewports) + 1 (Viewport Mask) = 18
    """
    def __init__(self, num_classes=6):
        super().__init__()
        
        self.cnn = nn.Sequential(
            nn.Conv2d(18, 64, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 128, 3, padding=1),
            nn.ReLU(),
            # Dilated convolutions vastly expand the Receptive Field dynamically across 40x40
            nn.Conv2d(128, 256, 3, padding=2, dilation=2),
            nn.ReLU(),
            nn.Conv2d(256, 256, 3, padding=4, dilation=4),
            nn.ReLU(),
            nn.Conv2d(256, 128, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(128, 64, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, num_classes, 3, padding=1)
        )
        
    def forward(self, x_map, context_patches=None, context_pos=None, context_mask=None, temperature=1.0):
        B = x_map.size(0)
        
        # Build the physical canvas to completely remove spatial averaging loss!
        viewport_canvas = torch.zeros(B, 11, 40, 40, device=x_map.device)
        viewport_mask = torch.zeros(B, 1, 40, 40, device=x_map.device)
        
        if context_patches is not None and context_patches.size(1) > 0:
            N = context_patches.size(1)
            for b in range(B):
                for n in range(N):
                    # Do not paste padded context masks
                    if context_mask is not None and context_mask[b, n] == 0.0:
                        continue
                        
                    x = int(context_pos[b, n, 0].item())
                    y = int(context_pos[b, n, 1].item())
                    
                    x = max(0, min(x, 40 - 15))
                    y = max(0, min(y, 40 - 15))
                    
                    viewport_canvas[b, :, y:y+15, x:x+15] = context_patches[b, n]
                    viewport_mask[b, 0, y:y+15, x:x+15] = 1.0
                    
        # Concat the Initial Map (6) with the Context Map (11) and Mask (1)! Total = 18.
        in_tensor = torch.cat([x_map, viewport_canvas, viewport_mask], dim=1)
        
        logits = self.cnn(in_tensor)
        
        probs = F.softmax(logits / temperature, dim=1)
        probs = (probs * 0.94) + 0.01
        
        return probs
