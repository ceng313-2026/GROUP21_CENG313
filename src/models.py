import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models


class FocalLoss(nn.Module):
    """
    Focal Loss to address severe class imbalance by down-weighting
    easy-to-classify examples and focusing on hard, misclassified ones.
    """
    def __init__(self, alpha=None, gamma=2.0, reduction="mean"):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, inputs, targets):
        ce_loss = F.cross_entropy(inputs, targets, reduction="none", weight=self.alpha)
        pt = torch.exp(-ce_loss)
        focal_loss = ((1 - pt) ** self.gamma) * ce_loss

        if self.reduction == "mean":
            return focal_loss.mean()
        elif self.reduction == "sum":
            return focal_loss.sum()
        return focal_loss


class BirdCLEFResNet(nn.Module):
    def __init__(self, num_classes, pretrained=True):
        super(BirdCLEFResNet, self).__init__()
        weights = models.ResNet18_Weights.DEFAULT if pretrained else None
        self.backbone = models.resnet18(weights=weights)

        original_conv1 = self.backbone.conv1
        self.backbone.conv1 = nn.Conv2d(
            in_channels=1,
            out_channels=original_conv1.out_channels,
            kernel_size=original_conv1.kernel_size,
            stride=original_conv1.stride,
            padding=original_conv1.padding,
            bias=False,
        )

        if pretrained:
            with torch.no_grad():
                self.backbone.conv1.weight = nn.Parameter(
                    torch.sum(original_conv1.weight, dim=1, keepdim=True)
                )

        in_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Linear(in_features, num_classes)

    def forward(self, x):
        return self.backbone(x)
        
class BirdCLEFEfficientNet(nn.Module):
    def __init__(self, num_classes, pretrained=True, dropout=0.3):
        super(BirdCLEFEfficientNet, self).__init__()
        weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
        self.backbone = models.efficientnet_b0(weights=weights)

        # Adapt the first conv layer from 3 channels to 1 channel
        original_conv = self.backbone.features[0][0]
        new_conv = nn.Conv2d(
            in_channels=1,
            out_channels=original_conv.out_channels,
            kernel_size=original_conv.kernel_size,
            stride=original_conv.stride,
            padding=original_conv.padding,
            bias=False,
        )

        if pretrained:
            with torch.no_grad():
                new_conv.weight = nn.Parameter(
                    torch.sum(original_conv.weight, dim=1, keepdim=True)
                )

        self.backbone.features[0][0] = new_conv

        # Replace the classifier head
        in_features = self.backbone.classifier[1].in_features
        self.backbone.classifier = nn.Sequential(
            nn.Dropout(p=dropout, inplace=True),
            nn.Linear(in_features, num_classes),
        )

    def forward(self, x):
        return self.backbone(x)


class BirdCLEFConvNeXt(nn.Module):
    def __init__(self, num_classes, pretrained=True, dropout=0.3):
        super(BirdCLEFConvNeXt, self).__init__()
        weights = models.ConvNeXt_Tiny_Weights.DEFAULT if pretrained else None
        self.backbone = models.convnext_tiny(weights=weights)

        # Adapt the first stem conv layer from 3 channels to 1 channel
        original_conv = self.backbone.features[0][0]
        new_conv = nn.Conv2d(
            in_channels=1,
            out_channels=original_conv.out_channels,
            kernel_size=original_conv.kernel_size,
            stride=original_conv.stride,
            padding=original_conv.padding,
            bias=(original_conv.bias is not None),
        )

        if pretrained:
            with torch.no_grad():
                new_conv.weight = nn.Parameter(
                    torch.mean(original_conv.weight, dim=1, keepdim=True)
                )
                if original_conv.bias is not None:
                    new_conv.bias = nn.Parameter(original_conv.bias.clone())

        self.backbone.features[0][0] = new_conv

        # Replace the final linear layer in the classifier head
        in_features = self.backbone.classifier[2].in_features
        self.backbone.classifier[2] = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(in_features, num_classes),
        )

    def forward(self, x):
        return self.backbone(x)


def build_model(model_name, num_classes, pretrained=True):
    """
    Factory function to instantiate models by name.
    """
    if model_name == "resnet18":
        return BirdCLEFResNet(num_classes=num_classes, pretrained=pretrained)
    elif model_name == "efficientnet_b0":
        return BirdCLEFEfficientNet(num_classes=num_classes, pretrained=pretrained)
    elif model_name == "convnext_tiny":
        return BirdCLEFConvNeXt(num_classes=num_classes, pretrained=pretrained)
    else:
        raise ValueError(f"Unsupported model_name: {model_name}")


