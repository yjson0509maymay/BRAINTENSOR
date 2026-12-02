# -*- coding: utf-8 -*-
"""
gradcam3d.py - 3D Grad-CAM for the models in 02_Model_Definition/ablation_models.py.

Serves the same purpose as the "M3d-CAM" heatmap in the NeuroLens mockup
(visualizing the region of interest via the last conv layer's activations x
the predicted class's gradient w.r.t. that layer), but implements the standard
Grad-CAM (Selvaraju et al., 2017) algorithm directly in 3D instead of using the
M3d-CAM package itself - this lets the target layer be picked automatically for
this project's ablation models, which differ in conv-layer count/structure
(Base/Variant1/Variant1_Untuned/Variant2/Variant3).

[Design decisions]
- Target layer = each model's "last conv" module. Whether to hook before or
  after the ReLU varies even across implementations of the original Grad-CAM
  paper; here we follow the standard approach of hooking the conv module's own
  output (pre-ReLU) and applying ReLU to the CAM itself at the end.
- The CAM resolution follows the target layer's spatial resolution as-is
  (e.g. 56^3 for Base, since it's before pooling; 28^3 for Variant2, since it's
  the block-2 conv output), and resizing to the original volume size is left to
  the caller's responsibility (inference.py).
"""
import torch


def get_target_layer(model):
    """Returns the Grad-CAM target (last conv) layer based on the model's class name."""
    cls_name = model.__class__.__name__
    if cls_name == "CNN3D_Base":
        return model.conv2
    if cls_name in ("CNN3D_Variant1", "CNN3D_Variant1_Untuned"):
        return model.conv3
    if cls_name == "CNN3D_Variant2":
        return model.conv5
    if cls_name == "CNN3D_Variant3":
        # [Added 2026-07-26] Supports the final model (Table3 Study2 confirmed
        # configuration). Block 3's last conv (conv7, 256 channels, of the
        # 1024->512->256 sequence) output feeds into classification via
        # pool3/bn3/global_max_pool - same "last conv" criterion as the other
        # variants.
        return model.conv7
    if cls_name == "ResNet3D":
        # [Added 2026-07-28, revised after measurement] Supports Model-2
        # (ResNet) inference. Initially targeted the last block (block4, 3^3
        # resolution right before pool4) following standard practice, but
        # verification on 3 actual samples (one each of Control/Prodromal/PD)
        # showed block4 produced an entirely-zero CAM for all three samples
        # (the pre-ReLU weighted sum was negative across the whole spatial
        # extent - this appears to be structural for channels downsampled to
        # 3^3 at this point). Switching to block2 (right after pool1, 14^3
        # resolution - also convenient to compare against since it matches
        # CNN3D_Variant3's conv7 resolution) produced a proper signal for all
        # three samples (60-99% nonzero ratio), so this was adopted.
        return model.block2
    raise ValueError(f"No Grad-CAM target layer defined for model: {cls_name}")


class GradCAM3D:
    """Grad-CAM for 3D CNNs. Always call close() after use to remove the hooks (avoids accumulation on reuse)."""

    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self._activations = None
        self._gradients = None
        self._grad_handle = None
        self._fwd_handle = target_layer.register_forward_hook(self._save_activation)

    def _save_activation(self, module, inputs, output):
        """[Revised 2026-07-26] Originally registered a register_full_backward_hook
        on target_layer, but CNN3D_Variant3 applies self.relu(inplace=True) right
        after conv7, causing a "Output 0 of BackwardHookFunctionBackward is a view
        and is being modified inplace" RuntimeError (confirmed by measurement,
        found while actually running inference on a Variant3 checkpoint via
        09_Service/inference.py). Since the model's inplace ReLU affects training
        performance, we leave it untouched and instead register_hook directly on
        the output tensor rather than a module-level backward hook - this is a
        standard PyTorch workaround for this inplace-view conflict, and produces
        identical results if applied the same way to the other variants
        (Base/V1/V2) too (grad_output[0] and the tensor's own gradient are the
        same value in this single-output case)."""
        self._activations = output
        if self._grad_handle is not None:
            self._grad_handle.remove()
        self._grad_handle = output.register_hook(self._save_gradient)

    def _save_gradient(self, grad):
        self._gradients = grad.detach()

    def __call__(self, x, class_idx=None):
        """x: tensor of shape (1, 1, D, H, W). If class_idx is None, computes w.r.t. the predicted class.

        Returns: (cam, probs, pred_idx)
          - cam: (d, h, w) numpy, 3D heatmap normalized to 0~1 (at the target layer's resolution)
          - probs: (num_classes,) numpy, softmax probabilities
          - pred_idx: the model's predicted class index (int)
        """
        self.model.zero_grad(set_to_none=True)
        logits = self.model(x)
        probs = torch.softmax(logits, dim=1)
        pred_idx = int(logits.argmax(dim=1).item())
        target_idx = pred_idx if class_idx is None else class_idx

        score = logits[:, target_idx]
        score.backward()

        # Global average pool the gradient over the (D,H,W) axes per channel -> Grad-CAM weights
        weights = self._gradients.mean(dim=(2, 3, 4), keepdim=True)
        cam = (weights * self._activations.detach()).sum(dim=1, keepdim=True)
        cam = torch.relu(cam)[0, 0]

        cam_np = cam.cpu().numpy()
        cam_min, cam_max = cam_np.min(), cam_np.max()
        if cam_max > cam_min:
            cam_np = (cam_np - cam_min) / (cam_max - cam_min)
        else:
            cam_np = cam_np * 0.0

        return cam_np, probs.detach().cpu().numpy()[0], pred_idx

    def close(self):
        self._fwd_handle.remove()
        if self._grad_handle is not None:
            self._grad_handle.remove()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
