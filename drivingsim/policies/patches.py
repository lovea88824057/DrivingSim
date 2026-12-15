"""Load small, model-specific training outputs. Only call once on a fresh baseline."""

import torch


@torch.no_grad()
def apply_patch(policy, file):
    data = torch.load(file, map_location="cpu", weights_only=True)
    if policy.rig == "sparse":
        name = data["key"]
        if not name.endswith(".plan_reg_branch.4.weight"):
            raise ValueError("Expected the SparseDrive trajectory regression layer")
        weight = dict(policy.model.named_parameters())[name]
        delta = data["B"].float() @ data["A"].float()
        if delta.shape != weight[::2].shape or not torch.isfinite(delta).all():
            raise ValueError("Invalid lateral LoRA")
        weight[::2].add_(delta.to(weight))
    elif policy.rig == "front":
        bias = policy.model.action_expert.head.bias
        if (
            data["key"] != "action_expert.head.bias"
            or not torch.equal(data["before"], bias.cpu())
            or not torch.equal(data["before"][1:], data["after"][1:])
            or not torch.isfinite(data["after"]).all()
        ):
            raise ValueError("Incompatible SimWAM patch")
        bias.copy_(data["after"])
    else:
        raise ValueError("Unknown policy")
