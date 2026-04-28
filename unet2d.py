# # import torch
# # import segmentation_models_pytorch as smp

# # # 1. Define the architecture (MUST MATCH EXACTLY)
# # model = smp.UnetPlusPlus(
# #     encoder_name='resnet34',
# #     encoder_weights=None, # You don't need 'imagenet' here because you're loading your own weights
# #     in_channels=3,
# #     classes=1,
# #     activation='sigmoid',
# # )

# # # 2. Load your weights
# # MODEL_PATH = 'fibroid_unet_combo_best.pth'
# # device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# # model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
# # model.to(device)
# # model.eval()

# import torch.nn as nn
# import segmentation_models_pytorch as smp

# class UNet2D(nn.Module):
#     def __init__(self):
#         super(UNet2D, self).__init__()
#         # This matches the architecture you used on your Mac
#         self.model = smp.UnetPlusPlus(
#             encoder_name='resnet34',
#             encoder_weights=None, # None because we are loading your .pth weights
#             in_channels=3,
#             classes=1,
#             activation='sigmoid',
#         )

#     def forward(self, x):
#         return self.model(x)

import segmentation_models_pytorch as smp

# We inherit directly from the SMP class to keep the names "flat"
class UNet2D(smp.UnetPlusPlus):
    def __init__(self):
        super(UNet2D, self).__init__(
            encoder_name='resnet34',
            encoder_weights=None,
            in_channels=3,
            classes=1,
            activation='sigmoid',
        )