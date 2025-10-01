"""
Configuration classes for 3D ResNet Brain Age Prediction Framework

This module contains all configuration classes used throughout the framework:
- DataConfig: Data processing and augmentation parameters
- ModelConfig: Model architecture and normalization parameters
- TrainingConfig: Training hyperparameters and optimization settings
- AblationConfig: Ablation study configurations
"""

import torch
import torch.multiprocessing as mp
import numpy as np

# Global constants
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
RANDOM_STATE = 42

# Global paths for Kaggle environment
INPUT_PATHS = {
    'demographics': [
        '/kaggle/input/oasis-2/oasis_longitudinal_demographics-8d83e569fa2e2d30.xlsx'
    ],
    'nifti_dirs': [
        '/kaggle/input/oasis2-nifti-1-1/nii_volumes',
        '/kaggle/input/oasis2-nifti-1-2/nii_volumes',
        '/kaggle/input/oasis2-nifti-2/nii_volumes'
    ],
    'csv_files': [
        '/kaggle/input/oasis2-nifti-1-1/oasis2_volumes_part1_nifti_subjects_0_50.csv',
        '/kaggle/input/oasis2-nifti-1-2/oasis2_volumes_part1_nifti_subjects_51_100.csv',
        '/kaggle/input/oasis2-nifti-2/oasis2_volumes_part2_nifti.csv'
    ]
}

# Volume cache configuration
VOLUME_CACHE = {}
CACHE_SIZE_LIMIT = 1400


def worker_init_fn(worker_id):
    """
    Initializes a worker process for loading data and sets seeds for reproducibility.

    This function is used in multi-processing contexts to initialize individual worker
    processes. It ensures that each worker has a unique seed to avoid duplicating the
    random state across processes. Additionally, it configures the torch library to
    use shared storage based on 'file_system' strategy and clears the CUDA cache if
    available.

    Args:
        worker_id (int): The unique identifier for the worker process.

    Raises:
        None
    """
    mp.set_sharing_strategy('file_system')

    worker_seed = RANDOM_STATE + worker_id
    np.random.seed(worker_seed)
    torch.manual_seed(worker_seed)

    if torch.cuda.is_available():
        torch.cuda.empty_cache()


class DataConfig:
    """
    Container class for data configuration parameters.

    This class encapsulates various parameters and configurations used for handling and
    processing data, including augmentation and preprocessing. The parameters defined
    here are used to standardize data processing workflows across the application. This
    class includes values such as target image size, intensity clipping percentile,
    voxel spacing, and augmentation settings for improved model robustness.

    Attributes:
        TARGET_SIZE (tuple[int, int, int]): Target dimensions for the data volume.
        INTENSITY_CLIP_PERCENTILE (tuple[int, int]): Percentiles for intensity clipping
            to normalize data.
        VOXEL_SPACING (tuple[float, float, float]): Spacing of voxels in the data.
        MAX_SESSIONS_PER_SUBJECT (int): Maximum number of sessions per subject allowed
            in the dataset.
        FUSION_METHOD (str): Method used for data fusion during processing.

        ROTATION_ANGLE (int): Maximum degree of rotation applied during augmentation.
        TRANSLATION_RANGE (float): Range for translation applied during augmentation.
        NOISE_STD (float): Standard deviation of Gaussian noise added to the data.
        ELASTIC_DEFORM_ALPHA (float): Alpha parameter for elastic deformation.
        SPATIAL_AUG_PROB (float): Probability of applying spatial augmentations.

        MIXUP_ALPHA (float): Alpha parameter for the mixup augmentation technique.
        MIXUP_PROB (float): Probability of applying mixup augmentation.
        
        # Diffusion augmentation parameters
        DIFFUSION_AUG_PROB (float): Probability of applying diffusion augmentation.
        DIFFUSION_AGE_RANGE (tuple): Age range for diffusion model.
        DIFFUSION_SAMPLE_STEPS (int): Number of denoising steps for fast sampling.
    """
    TARGET_SIZE = (96, 96, 96)
    INTENSITY_CLIP_PERCENTILE = (1, 99)
    VOXEL_SPACING = (2.0, 2.0, 2.0)
    MAX_SESSIONS_PER_SUBJECT = 2
    FUSION_METHOD = 'mean'

    # Enhanced data augmentation
    ROTATION_ANGLE = 8        
    TRANSLATION_RANGE = 0.03  
    NOISE_STD = 0.001         
    SPATIAL_AUG_PROB = 0.15   
    ELASTIC_DEFORM_ALPHA = 0.1

    # Mixup augmentation
    MIXUP_ALPHA = 0.1  
    MIXUP_PROB = 0.1   
    
    # Diffusion augmentation
    DIFFUSION_AUG_PROB = 0.02  
    DIFFUSION_AGE_RANGE = (60, 96)  
    DIFFUSION_SAMPLE_STEPS = 15  


class ModelConfig:
    """
    Configuration parameters for a machine learning model.

    This class contains settings for model architecture, training parameters,
    and specific normalization values. It provides methods for normalizing
    and denormalizing age values, with a specific focus on OASIS-2 data.
    This configuration serves as a central repository for tunable parameters
    used during the model's development and training.

    Attributes:
        INPUT_SIZE (tuple of int): Dimensions of the input for the model.
        ARCHITECTURE (str): Name of the model architecture.
        RESNET_LAYERS (list of int): Number of layers in each block of the ResNet3D model.
        RESNET_CHANNELS (list of int): Number of output channels in each ResNet3D block.
        DROPOUT_RATE (float): Dropout rate used in the model for regularization.
        USE_MIXED_PRECISION (bool): Whether to use mixed precision during training.
        AGE_MEAN (float): Mean age used for normalizing age values (specific to OASIS-2 data).
        AGE_STD (float): Standard deviation of age used for normalizing age values.
    """
    INPUT_SIZE = (96, 96, 96)
    ARCHITECTURE = 'resnet3d'

    # ResNet3D parameters
    RESNET_LAYERS = [2, 2, 2, 2]
    RESNET_CHANNELS = [64, 128, 256, 512]

    # Training parameters
    DROPOUT_RATE = 0.2
    USE_MIXED_PRECISION = True

    # Age normalization (OASIS-2 specific)
    AGE_MEAN = 77.0
    AGE_STD = 8.0

    @classmethod
    def normalize_age(cls, age):
        return (age - cls.AGE_MEAN) / cls.AGE_STD

    @classmethod
    def denormalize_age(cls, norm_age):
        return norm_age * cls.AGE_STD + cls.AGE_MEAN


class TrainingConfig:
    """
    Holds configuration parameters for training a machine learning model.

    The TrainingConfig class provides various hyperparameters and settings for training,
    including learning rate, weight decay, batch size, optimization-related parameters,
    contrastive learning settings, and data loading configurations. These settings
    enable fine-tuning and monitoring during the model training process.
    """
    LEARNING_RATE = 1e-5    
    WEIGHT_DECAY = 1e-4
    BATCH_SIZE = 4
    ACCUMULATE_GRAD_BATCHES = 2
    MAX_EPOCHS = 35
    PATIENCE = 12

    GRADIENT_CLIP_VALUE = 2.0
    SCHEDULER_TYPE = 'cosine'
    MAX_LR = 5e-5

    # Warm-up configuration
    WARMUP_EPOCHS = 5
    WARMUP_START_LR = 1e-7

    # Contrastive learning parameters
    CONTRASTIVE_TEMPERATURE = 0.05
    CONTRASTIVE_ALPHA_START = 0.3
    CONTRASTIVE_ALPHA_END = 0.02
    CONTRASTIVE_WARMUP_EPOCHS = 5
    CONTRASTIVE_AGE_SIGMA = 3.0

    # Data loading
    NUM_WORKERS = 4
    PIN_MEMORY = True
    PREFETCH_FACTOR = 2

    # Monitoring
    EVAL_FREQUENCY = 1
    LOG_FREQUENCY = 5

    # Gradient monitoring
    SHOW_GRADIENT_WARNINGS = True
    SHOW_GRADIENT_CRITICAL = True
    GRADIENT_WARNING_THRESHOLD = 10.0
    GRADIENT_CRITICAL_THRESHOLD = 50.0


class AblationConfig:
    """
    Handles configuration for ablation studies in machine learning experiments.

    This class is designed to manage and customize various configurations for
    ablation studies used during experiments. It supports enabling and disabling
    specific components such as SE blocks, contrastive loss, data augmentation,
    and architectural enhancements. Additionally, it provides predefined presets
    for commonly used configurations, allowing for progressive or component-specific
    experiments.

    Attributes:
        experiment_name (str): Name of the current experiment. Default is "baseline".
        use_se_blocks (bool): Flag for enabling/disabling Squeeze-and-Excitation blocks.
        use_contrastive_loss (bool): Flag for enabling/disabling contrastive loss.
        use_mixup (bool): Flag for enabling/disabling mixup data augmentation.
        use_data_augmentation (bool): Flag for enabling/disabling general data augmentation.
        use_layernorm (bool): Flag for enabling/disabling Layer normalization.
        use_enhanced_initialization (bool): Flag for enabling/disabling enhanced weight initialization.
        use_spatial_augmentation (bool): Flag for enabling/disabling spatial data augmentations.
        use_intensity_augmentation (bool): Flag for enabling/disabling intensity-based data augmentations.
        use_diffusion_augmentation (bool): Flag for enabling/disabling diffusion-based data augmentation.
        use_l1_loss (bool): Flag for enabling/disabling L1 loss function in training.
        use_l2_loss (bool): Flag for enabling/disabling L2 loss function in training.
        use_dropout (bool): Flag for enabling/disabling dropout regularization.
        use_batch_norm (bool): Flag for enabling/disabling batch normalization.
        show_gradient_warnings (bool): Flag for displaying gradient-related warnings.
        show_gradient_critical (bool): Flag for displaying gradient-related critical issues.

    Methods:
        create_preset(preset_name: str) -> AblationConfig:
            Create and configure a preset ablation configuration based on given preset name.
        get_output_dir() -> str:
            Retrieve output directory name generated based on the experiment name.
        print_config() -> None:
            Print the current ablation configuration to the console.
    """

    def __init__(self, experiment_name="baseline"):
        self.experiment_name = experiment_name

        # Component flags
        self.use_se_blocks = True
        self.use_contrastive_loss = True
        self.use_mixup = True
        self.use_data_augmentation = True
        self.use_layernorm = True
        self.use_enhanced_initialization = True

        # Advanced augmentation flags
        self.use_spatial_augmentation = True
        self.use_intensity_augmentation = True
        self.use_diffusion_augmentation = True

        # Loss function flags
        self.use_l1_loss = True
        self.use_l2_loss = True

        # Architecture flags
        self.use_dropout = True
        self.use_batch_norm = True

        # Gradient monitoring flags
        self.show_gradient_warnings = False
        self.show_gradient_critical = False

    @classmethod
    def create_preset(cls, preset_name):
        """Create predefined ablation configurations"""
        config = cls(preset_name)

        if preset_name == "baseline":
            # Minimal baseline - no enhancements
            config.use_se_blocks = False
            config.use_contrastive_loss = False
            config.use_mixup = False
            config.use_data_augmentation = False
            config.use_layernorm = False
            config.use_enhanced_initialization = False
            config.use_spatial_augmentation = False
            config.use_intensity_augmentation = False
            config.use_diffusion_augmentation = False
            config.use_dropout = True
            config.use_batch_norm = True

        elif preset_name == "seblock_only":
            # Only SE blocks
            config.use_se_blocks = True
            config.use_contrastive_loss = False
            config.use_mixup = False
            config.use_data_augmentation = False
            config.use_layernorm = False
            config.use_enhanced_initialization = False
            config.use_diffusion_augmentation = False
            config.use_spatial_augmentation = False
            config.use_intensity_augmentation = False
            config.use_dropout = True
            config.use_batch_norm = True

        elif preset_name == "contrastive_only":
            # Only contrastive loss
            config.use_se_blocks = False
            config.use_contrastive_loss = True
            config.use_mixup = False
            config.use_data_augmentation = False
            config.use_layernorm = False
            config.use_enhanced_initialization = False
            config.use_diffusion_augmentation = False
            config.use_spatial_augmentation = False
            config.use_intensity_augmentation = False
            config.use_dropout = True
            config.use_batch_norm = True

        elif preset_name == "mixup_only":
            # Only mixup augmentation
            config.use_se_blocks = False
            config.use_contrastive_loss = False
            config.use_mixup = True
            config.use_data_augmentation = False
            config.use_layernorm = False
            config.use_enhanced_initialization = False
            config.use_diffusion_augmentation = False
            config.use_spatial_augmentation = False
            config.use_intensity_augmentation = False
            config.use_dropout = True
            config.use_batch_norm = True

        elif preset_name == "augmentation_only":
            # Only data augmentation
            config.use_se_blocks = False
            config.use_contrastive_loss = False
            config.use_mixup = False
            config.use_data_augmentation = True
            config.use_spatial_augmentation = True
            config.use_intensity_augmentation = True
            config.use_layernorm = False
            config.use_enhanced_initialization = False
            config.use_diffusion_augmentation = False
            config.use_dropout = True
            config.use_batch_norm = True

        elif preset_name == "diffusion_only":
            # Only diffusion augmentation
            config.use_se_blocks = False
            config.use_contrastive_loss = False
            config.use_mixup = False
            config.use_data_augmentation = False
            config.use_spatial_augmentation = False
            config.use_intensity_augmentation = False
            config.use_layernorm = False
            config.use_enhanced_initialization = False
            config.use_diffusion_augmentation = True
            config.use_dropout = True
            config.use_batch_norm = True

        elif preset_name == "architecture_only":
            # Only architecture improvements (LayerNorm, init) - disable enhanced init for fair comparison
            config.use_se_blocks = False
            config.use_contrastive_loss = False
            config.use_mixup = False
            config.use_data_augmentation = False
            config.use_layernorm = True
            config.use_enhanced_initialization = False  # Disabled for fair comparison
            config.use_diffusion_augmentation = False
            config.use_spatial_augmentation = False
            config.use_intensity_augmentation = False
            config.use_dropout = True
            config.use_batch_norm = True

        elif preset_name == "full_model":
            # All components enabled
            config.use_se_blocks = True
            config.use_contrastive_loss = True
            config.use_mixup = True
            config.use_data_augmentation = True
            config.use_layernorm = True
            config.use_enhanced_initialization = True
            config.use_spatial_augmentation = True
            config.use_intensity_augmentation = True
            config.use_diffusion_augmentation = True
            config.use_dropout = True
            config.use_batch_norm = True

        elif preset_name == "progressive_1":
            # SE + Contrastive
            config.use_se_blocks = True
            config.use_contrastive_loss = True
            config.use_mixup = False
            config.use_data_augmentation = False
            config.use_layernorm = False
            config.use_enhanced_initialization = False
            config.use_diffusion_augmentation = False
            config.use_spatial_augmentation = False
            config.use_intensity_augmentation = False
            config.use_dropout = True
            config.use_batch_norm = True

        elif preset_name == "progressive_2":
            # SE + Contrastive + Mixup
            config.use_se_blocks = True
            config.use_contrastive_loss = True
            config.use_mixup = True
            config.use_data_augmentation = False
            config.use_layernorm = False
            config.use_enhanced_initialization = False
            config.use_diffusion_augmentation = False
            config.use_spatial_augmentation = False
            config.use_intensity_augmentation = False
            config.use_dropout = True
            config.use_batch_norm = True

        elif preset_name == "progressive_3":
            # SE + Contrastive + Mixup + Augmentation
            config.use_se_blocks = True
            config.use_contrastive_loss = True
            config.use_mixup = True
            config.use_data_augmentation = True
            config.use_spatial_augmentation = True
            config.use_intensity_augmentation = True
            config.use_layernorm = False
            config.use_enhanced_initialization = False
            config.use_diffusion_augmentation = False
            config.use_dropout = True
            config.use_batch_norm = True

        return config

    def get_output_dir(self):
        """Get output directory name based on experiment"""
        return f"ablation_{self.experiment_name}"

    def print_config(self):
        """Print current configuration"""
        print(f"Ablation Study: {self.experiment_name}")
        print(f"SE Blocks: {self.use_se_blocks}")
        print(f"Contrastive Loss: {self.use_contrastive_loss}")
        print(f"Mixup: {self.use_mixup}")
        print(f"Data Augmentation: {self.use_data_augmentation}")
        print(f"Spatial Augmentation: {self.use_spatial_augmentation}")
        print(f"Intensity Augmentation: {self.use_intensity_augmentation}")
        print(f"Diffusion Augmentation: {self.use_diffusion_augmentation}")
        print(f"LayerNorm: {self.use_layernorm}")
        print(f"Enhanced Init: {self.use_enhanced_initialization}")
        print(f"Dropout: {self.use_dropout}")
        print(f"Batch Norm: {self.use_batch_norm}")
        print(f"Show Gradient Warnings: {self.show_gradient_warnings}")
        print(f"Show Gradient Critical: {self.show_gradient_critical}")
        
    def get_architecture_summary(self):
        """Get a summary of architectural configurations for debugging"""
        components = []
        if self.use_se_blocks:
            components.append("SE")
        if self.use_contrastive_loss:
            components.append("CL")
        if self.use_mixup:
            components.append("MX")
        if self.use_data_augmentation:
            components.append("DA")
        if self.use_layernorm:
            components.append("LN")
        if self.use_enhanced_initialization:
            components.append("EI")
        if self.use_diffusion_augmentation:
            components.append("DF")
            
        return "_".join(components) if components else "baseline"
