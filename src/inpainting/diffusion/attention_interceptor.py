import torch

class AttentionInterceptor:
    """
    Collects cross-attention maps from diffusion UNet.
    """

    def __init__(self):
        self.attention_maps = []

    def hook(self, module, inputs, output):
        """
        output shape (B, heads, tokens, tokens)
        """
        if isinstance(output, torch.Tensor):
            self.attention_maps.append(output.detach().cpu())

    def register(self, pipe):
        for name, module in pipe.unet.named_modules():
            if hasattr(module, "processor"):
                try:
                    module.register_forward_hook(self.hook)
                except Exception:
                    pass
