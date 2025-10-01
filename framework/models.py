"""
Model Architecture Components for 3D Brain Age Prediction

This module contains the neural network architectures used for brain age prediction:
- ResNet3DBlock: Basic 3D residual block
- ResNet3DBackbone: 3D ResNet backbone for feature extraction  
- SEBlock: Squeeze-and-Excitation attention block
- BrainAge3DNet: Complete brain age prediction model

The models support configurable ablation studies and enhanced initialization
for stable training on medical imaging data.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from .config import ModelConfig
from .data import DataAugmentation3D


class ResNet3DBlock(nn.Module):
    """
    A 3D Residual Block for convolutional neural networks.

    This class implements a basic residual block architecture for 3D convolutions,
    commonly used in deep learning models for processing volumetric or temporal
    data. It supports optional downsampling for changing spatial resolution
    in the residual connection.

    Attributes:
        conv1 (nn.Conv3d): First 3D convolutional layer with kernel size 3.
        bn1 (nn.BatchNorm3d): Batch normalization layer following `conv1`.
        relu (nn.ReLU): ReLU activation function applied in-place.
        conv2 (nn.Conv3d): Second 3D convolutional layer with kernel size 3.
        bn2 (nn.BatchNorm3d): Batch normalization layer following `conv2`.
        downsample (Optional[Callable]): Optional layer for downsampling in the
            residual connection, used for matching the dimensionality of the input
            and output tensors.
    """

    def __init__(self, in_channels: int, out_channels: int, stride: int = 1, downsample=None):
        super().__init__()
        self.conv1 = nn.Conv3d(in_channels, out_channels, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm3d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv3d(out_channels, out_channels, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm3d(out_channels)
        self.downsample = downsample

    def forward(self, x):
        identity = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)

        if self.downsample is not None:
            identity = self.downsample(x)

        out += identity
        out = self.relu(out)

        return out


class ResNet3DBackbone(nn.Module):
    """
    Defines a ResNet3DBackbone class for constructing a 3D ResNet-based neural
    network backbone for feature extraction.

    This class provides a configurable 3D ResNet backbone for use in deep learning
    models. It supports the creation of ResNet-style layers, each consisting of a
    series of residual blocks. The design allows the user to configure the number
    of layers and channels at each stage of the network using a configuration
    object. The model includes an initial convolutional layer with batch
    normalization and max-pooling, followed by four main ResNet stages and a
    global average pooling operation to produce a fixed-size feature vector.
    This backbone is commonly used for processing 3D data, such as volumetric
    or video inputs.

    Attributes
    ----------
    config : ModelConfig
        Configuration object that specifies model parameters, such as the number
        of layers and channels for the ResNet backbone.
    conv1 : nn.Conv3d
        The initial 3D convolutional layer.
    bn1 : nn.BatchNorm3d
        Batch normalization layer for the initial convolutional output.
    relu : nn.ReLU
        Activation function applied after batch normalization.
    maxpool : nn.MaxPool3d
        3D max-pooling layer applied after the activation function.
    layer1 : nn.Sequential
        First ResNet stage, a sequence of residual blocks.
    layer2 : nn.Sequential
        Second ResNet stage, a sequence of residual blocks with downsampling.
    layer3 : nn.Sequential
        Third ResNet stage, a sequence of residual blocks with downsampling.
    layer4 : nn.Sequential
        Fourth ResNet stage, a sequence of residual blocks with downsampling.
    global_pool : nn.AdaptiveAvgPool3d
        Global average pooling layer to reduce spatial dimensions to 1x1x1.
    feature_dim : int
        Dimension of the output feature vector.
    """

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        layers = config.RESNET_LAYERS
        channels = config.RESNET_CHANNELS

        # Initial convolution
        self.conv1 = nn.Conv3d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm3d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool3d(kernel_size=3, stride=2, padding=1)

        # ResNet layers
        self.layer1 = self._make_layer(64, channels[0], layers[0])
        self.layer2 = self._make_layer(channels[0], channels[1], layers[1], stride=2)
        self.layer3 = self._make_layer(channels[1], channels[2], layers[2], stride=2)
        self.layer4 = self._make_layer(channels[2], channels[3], layers[3], stride=2)

        self.global_pool = nn.AdaptiveAvgPool3d(1)
        self.feature_dim = channels[3]

    def _make_layer(self, in_channels, out_channels, blocks, stride=1):
        downsample = None
        if stride != 1 or in_channels != out_channels:
            downsample = nn.Sequential(
                nn.Conv3d(in_channels, out_channels, 1, stride, bias=False),
                nn.BatchNorm3d(out_channels)
            )

        layers = []
        layers.append(ResNet3DBlock(in_channels, out_channels, stride, downsample))
        for _ in range(1, blocks):
            layers.append(ResNet3DBlock(out_channels, out_channels))

        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)

        x = self.global_pool(x)
        x = x.view(x.size(0), -1)

        return x


class SEBlock(nn.Module):
    """
    Implements a Squeeze-and-Excitation (SE) block.

    This class defines a Squeeze-and-Excitation block often used in deep
    learning architectures. It applies channel-wise attention mechanisms
    to emphasize informative features and suppress less useful ones, followed
    by dropout regularization.

    Attributes:
        fc (Sequential): A sequential container that defines a fully connected
            network with two linear layers, with the first followed by ReLU
            activation and the second followed by a Sigmoid activation. It
            takes input of shape (batch_size, dim) and outputs the same shape.
        dropout (Dropout): A dropout layer applied after the attention is
            computed. The dropout fraction is set to 0.3.
    """

    def __init__(self, dim, reduction=8):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(dim, dim // reduction),
            nn.ReLU(inplace=True),
            nn.Linear(dim // reduction, dim),
            nn.Sigmoid()
        )
        # Add dropout after SE
        self.dropout = nn.Dropout(0.3)

    def forward(self, x):
        weights = self.fc(x)
        attended = x * weights
        return self.dropout(attended)


class BrainAge3DNet(nn.Module):
    """
    A 3D convolutional neural network model for brain age prediction.

    This model integrates data augmentation, a ResNet3D backbone, and an enhanced
    regression head for robust and precise brain age prediction. It implements
    various conditional components such as SE blocks, layer normalization,
    dropout, and enhanced weight initialization, which can be toggled via an
    ablation configuration.

    Attributes
    ----------
    config : ModelConfig
        Configuration object containing hyperparameters and settings.
    ablation_config : AblationConfig, optional
        Configuration object for ablation studies, enabling selective
        component usage.
    augmentation : DataAugmentation3D
        Data augmentation module for 3D input data with training-specific
        policies.
    backbone : ResNet3DBackbone
        Backbone network for feature extraction, based on 3D ResNet architecture.
    regressor : nn.Sequential
        Enhanced regression head for age prediction, built with conditional SE
        blocks, normalization, and dropout mechanisms.

    Methods
    -------
    _initialize_weights_enhanced():
        Enhanced weight initialization for stable training.
    _initialize_weights_standard():
        Standard weight initialization following PyTorch guidelines.
    forward(x: Tensor) -> dict[str, Tensor]:
        Forward pass through the model, including data augmentation, feature
        extraction, and age prediction.

    """

    def __init__(self, config: ModelConfig, ablation_config=None):
        super().__init__()
        self.config = config
        self.ablation_config = ablation_config

        # Data augmentation
        self.augmentation = DataAugmentation3D(config, ablation_config)

        # Backbone
        self.backbone = ResNet3DBackbone(config)

        # Enhanced regression head with conditional SE attention
        layers = []

        # First layer
        layers.extend([
            nn.Linear(self.backbone.feature_dim, self.backbone.feature_dim // 2),
        ])

        # Conditional LayerNorm
        use_layernorm = ablation_config is None or ablation_config.use_layernorm
        if use_layernorm:
            layers.append(nn.LayerNorm(self.backbone.feature_dim // 2))
        else:
            layers.append(nn.BatchNorm1d(self.backbone.feature_dim // 2))

        layers.append(nn.ReLU(inplace=True))

        # Conditional SE Block
        use_se = ablation_config is None or ablation_config.use_se_blocks
        if use_se:
            layers.append(SEBlock(self.backbone.feature_dim // 2))

        # Conditional Dropout
        use_dropout = ablation_config is None or ablation_config.use_dropout
        if use_dropout:
            layers.append(nn.Dropout(config.DROPOUT_RATE))

        # Second layer
        layers.extend([
            nn.Linear(self.backbone.feature_dim // 2, self.backbone.feature_dim // 4),
        ])

        # More conditional components for second layer
        if use_layernorm:
            layers.append(nn.LayerNorm(self.backbone.feature_dim // 4))
        else:
            layers.append(nn.BatchNorm1d(self.backbone.feature_dim // 4))

        layers.append(nn.ReLU(inplace=True))

        if use_dropout:
            layers.append(nn.Dropout(config.DROPOUT_RATE * 0.5))  # Reduced dropout for later layers

        # Final prediction layer
        layers.append(nn.Linear(self.backbone.feature_dim // 4, 1))

        self.regressor = nn.Sequential(*layers)

        # Initialize weights
        use_enhanced_init = ablation_config is None or ablation_config.use_enhanced_initialization
        if use_enhanced_init:
            self._initialize_weights_enhanced()
        else:
            self._initialize_weights_standard()

    def _initialize_weights_enhanced(self):
        """Enhanced weight initialization for stable training"""
        for module in self.modules():
            if isinstance(module, nn.Conv3d):
                # He initialization for Conv3d with gain adjustment
                nn.init.kaiming_normal_(module.weight, mode='fan_out', nonlinearity='relu')
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

            elif isinstance(module, nn.Linear):
                # Xavier initialization for Linear layers with scale adjustment
                nn.init.xavier_normal_(module.weight, gain=0.8)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

            elif isinstance(module, (nn.BatchNorm3d, nn.BatchNorm1d, nn.LayerNorm)):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)

    def _initialize_weights_standard(self):
        """Standard weight initialization following PyTorch guidelines"""
        for module in self.modules():
            if isinstance(module, nn.Conv3d):
                nn.init.kaiming_normal_(module.weight, mode='fan_out', nonlinearity='relu')
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, 0, 0.01)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(self, x):
        # Handle input format
        if isinstance(x, dict):
            volume = x['volume']
        else:
            volume = x

        # Ensure correct input format [B, C, D, H, W]
        if volume.dim() == 4:  # [B, D, H, W]
            volume = volume.unsqueeze(1)  # [B, 1, D, H, W]

        # Apply data augmentation during training
        if self.training:
            volume = self.augmentation(volume, training=True)

        # Feature extraction
        features = self.backbone(volume)

        # Regression head
        age_pred = self.regressor(features)

        return {
            'age_pred': age_pred.squeeze(-1),  # Remove last dimension for consistency
            'features': features
        } 