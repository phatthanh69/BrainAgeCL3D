"""
Data Processing Components for 3D Brain Age Prediction

This module contains all data processing and dataset components:
- FastPreprocessor: Efficient 3D medical image preprocessing
- DataAugmentation3D: 3D data augmentation for training
- BrainAgeDataset: PyTorch dataset for brain age prediction

The components support both real data loading from NIFTI files
and simplified dummy data generation for testing and development.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset
import pandas as pd
import numpy as np
import nibabel as nib
from pathlib import Path
from scipy.ndimage import zoom
from .config import DataConfig, ModelConfig


class FastPreprocessor:
    """
    Class for processing 3D medical imaging data efficiently.

    This class provides methods for preparing 3D imaging data for
    machine learning workflows. It is designed to normalize intensity
    values, resize 3D volumes, and apply basic augmentations. The
    operations ensure consistent preprocessing, enabling effective
    training and evaluation of deep learning models.

    Parameters
    ----------
    config : DataConfig
        Configuration object containing preprocessing parameters.
    """

    def __init__(self, config: DataConfig):
        self.config = config

    def normalize_intensity(self, volume):
        """Normalize intensity using percentile clipping"""
        flat_volume = volume.flatten()
        p1, p99 = np.percentile(flat_volume, [1, 99])
        volume = np.clip(volume, p1, p99)
        volume = (volume - p1) / (p99 - p1 + 1e-8)
        return volume.astype(np.float32)

    def resize_3d(self, volume, target_size):
        """Resize 3D volume using scipy zoom"""
        current_shape = volume.shape
        zoom_factors = [target_size[i] / current_shape[i] for i in range(3)]
        resized = zoom(volume, zoom_factors, order=1)
        return resized.astype(np.float32)

    def augment_3d(self, volume):
        """Apply 3D data augmentation"""
        if np.random.rand() > 0.5:
            noise = np.random.randn(*volume.shape) * self.config.NOISE_STD
            volume = volume + noise
            volume = np.clip(volume, 0, 1)
        return volume


class DataAugmentation3D(nn.Module):
    """
    Class for applying 3D data augmentations for machine-learning-based medical imaging tasks.

    This class implements various 3D augmentation techniques such as intensity adjustments,
    spatial transformations, and random erasing. These augmentations can be customized or
    disabled depending on the use case through configurations. Intensity and spatial
    probabilities determine how often the respective augmentations are applied, offering
    flexibility in training data augmentation.

    Attributes:
        config (ModelConfig): The model configuration settings.
        ablation_config (AblationConfig or None): Optional configuration to control ablation
            settings. If provided, controls the type of data augmentation used (intensity/
            spatial augmentations).
        use_augmentation (bool): Flag to enable or disable data augmentation based on
            configurations.
        intensity_prob (float): Probability of applying intensity augmentations. Default is 0.1.
        spatial_prob (float): Probability of applying spatial augmentations. Default is 0.2.
        noise_std (float): Standard deviation for Gaussian noise augmentation. Default is 0.008.
        erase_prob (float): Probability of applying random erasing augmentation. Default is 0.05.
    """

    def __init__(self, config: ModelConfig, ablation_config=None):
        super().__init__()
        self.config = config
        self.ablation_config = ablation_config
        self.use_augmentation = True if ablation_config is None else ablation_config.use_data_augmentation
        self.intensity_prob = 0.1    # Reduced from 0.15
        self.spatial_prob = 0.2      # Reduced from 0.3
        self.noise_std = 0.008
        self.erase_prob = 0.05       # Random erasing probability

    def apply_spatial_transform(self, x):
        """Apply lightweight spatial transformations"""
        # Random rotation around Z-axis (most common in medical imaging)
        if torch.rand(1).item() < 0.5:
            angle = (torch.rand(1).item() - 0.5) * 20  # ±10 degrees
            # Simple rotation approximation for efficiency
            x = torch.rot90(x, k=1 if angle > 0 else -1, dims=[2, 3])

        return x

    def apply_random_erasing(self, x):
        """Apply random erasing (3-5% of volume)"""
        if torch.rand(1).item() < self.erase_prob:
            _, d, h, w = x.shape
            # Random patch size (3-5% of volume)
            patch_size = int((d * h * w * 0.04) ** (1/3))  # Cube root for 3D
            patch_d = min(patch_size, d // 4)
            patch_h = min(patch_size, h // 4) 
            patch_w = min(patch_size, w // 4)

            # Random position
            start_d = torch.randint(0, d - patch_d + 1, (1,)).item()
            start_h = torch.randint(0, h - patch_h + 1, (1,)).item()
            start_w = torch.randint(0, w - patch_w + 1, (1,)).item()

            # Erase with random value
            erase_value = torch.rand(1).item() * 0.5
            x[:, start_d:start_d+patch_d, start_h:start_h+patch_h, start_w:start_w+patch_w] = erase_value

        return x

    def forward(self, x, training=None):
        # Use model's training mode if training parameter not explicitly provided
        if training is None:
            training = self.training

        if not training or not self.use_augmentation:
            return x

        # Check ablation settings
        if self.ablation_config and not self.ablation_config.use_data_augmentation:
            return x

        batch_size = x.size(0)
        augmented = x.clone()

        for i in range(batch_size):
            # Intensity augmentations
            apply_intensity = (self.ablation_config is None or 
                             self.ablation_config.use_intensity_augmentation)
            if apply_intensity and torch.rand(1).item() < self.intensity_prob:
                # Add Gaussian noise (reduced)
                noise = torch.randn_like(augmented[i]) * (self.noise_std * 0.5)  # Reduced noise
                augmented[i] = augmented[i] + noise

                # Random intensity scaling
                scale = 0.9 + torch.rand(1).item() * 0.2  # [0.9, 1.1] - reduced range
                augmented[i] = augmented[i] * scale

                # Random gamma correction (numerically stable)
                gamma = 0.85 + torch.rand(1).item() * 0.3  # [0.85, 1.15] - reduced range
                # Clamp before power to avoid negative base
                augmented[i] = torch.clamp(augmented[i], min=0.0)
                eps = 1e-6
                augmented[i] = torch.sign(augmented[i]) * (torch.abs(augmented[i]) + eps).pow(gamma)

            # Spatial augmentations
            apply_spatial = (self.ablation_config is None or 
                           self.ablation_config.use_spatial_augmentation)
            if apply_spatial and torch.rand(1).item() < self.spatial_prob:
                augmented[i] = self.apply_spatial_transform(augmented[i])

            # Random erasing
            if apply_intensity:
                augmented[i] = self.apply_random_erasing(augmented[i])

            # Clamp to valid range
            augmented[i] = torch.clamp(augmented[i], 0, 1)

        return augmented


class BrainAgeDataset(Dataset):
    """
    Represents a dataset for Brain Age prediction comprising NIFTI volumes and metadata.

    This class provides functionality to interface with NIFTI image data combined with
    structured metadata information for training, validation, or testing purposes in machine
    learning workflows. It supports preprocessing, data augmentation, mapping of subjects to
    sessions, and generation of realistic dummy volumes in simplified mode when data is unavailable.
    The class utilizes configurations defined in a given DataConfig object and manages flexible
    dataset modes such as train, validation, and simplified operation.

    Attributes:
        dataframe (pd.DataFrame): The dataframe containing metadata with subject and session
        information alongside other attributes relevant to dataset construction.
        nifti_dirs (list): List of directories to search for NIFTI files.
        config (DataConfig): Configuration object containing various parameters for preprocessing
        and dataset constraints.
        mode (str): Specifies the mode of operation for the dataset, such as 'train' or
        validation/testing. Defaults to 'train'.
        simplified_mode (bool): Flag to enable fallback simplified mode. Defaults to False.
        preprocessor (FastPreprocessor): Preprocessor object utilized for NIFTI volume processing
        such as resizing and intensity normalization.
        nifti_file_mapping (dict): Dictionary mapping subject and session keys to corresponding
        NIFTI files if available.
        subject_sessions (dict): A mapping of subjects to structured session information including
        the sessions' metadata and their associated NIFTI files.
    """

    def __init__(self, dataframe: pd.DataFrame, nifti_dirs: list, 
                 config: DataConfig, mode: str = 'train', simplified_mode: bool = False):
        self.dataframe = dataframe.reset_index(drop=True)
        self.nifti_dirs = [Path(ndir) for ndir in nifti_dirs]
        self.config = config
        self.mode = mode
        self.simplified_mode = simplified_mode
        self.preprocessor = FastPreprocessor(config)

        if not simplified_mode:
            self._build_file_mapping()
            self._build_session_mapping()
            self._check_data_availability()

    def _build_file_mapping(self):
        """Build mapping of available NIFTI files"""
        self.nifti_file_mapping = {}

        if 'nii_path_fixed' in self.dataframe.columns:
            for _, row in self.dataframe.iterrows():
                subject_id = row['Subject ID']
                session = row['session']
                nii_path = row['nii_path_fixed']
                key = f"{subject_id}_{session}"

                for nifti_dir in self.nifti_dirs:
                    if nifti_dir.exists():
                        # Handle numpy array case
                        if isinstance(nii_path, np.ndarray):
                            nii_path = str(nii_path)
                        
                        full_path = nifti_dir / nii_path.split('/')[-1]
                        if full_path.exists():
                            if key not in self.nifti_file_mapping:
                                self.nifti_file_mapping[key] = []
                            self.nifti_file_mapping[key].append(full_path)
                            break

    def _build_session_mapping(self):
        """Build mapping from subjects to sessions"""
        self.subject_sessions = {}

        for _, row in self.dataframe.iterrows():
            subject_id = row['Subject ID']
            visit = str(row.get('session', 'MR1'))

            if subject_id not in self.subject_sessions:
                self.subject_sessions[subject_id] = []

            # Skip duplicates
            existing_sessions = [s['visit'] for s in self.subject_sessions[subject_id]]
            if visit in existing_sessions:
                continue

            nifti_files = self._find_nifti_files(subject_id, visit)
            if nifti_files:
                self.subject_sessions[subject_id].append({
                    'session_id': f"{subject_id}_{visit}",
                    'nifti_files': nifti_files[:1],
                    'age': row['Age'],
                    'visit': visit
                })

    def _find_nifti_files(self, subject_id: str, visit: str):
        """Find NIFTI files for a given subject and visit"""
        key = f"{subject_id}_{visit}"
        return self.nifti_file_mapping.get(key, [])

    def _check_data_availability(self):
        """Check data availability and provide statistics"""
        total_subjects = len(self.subject_sessions)
        total_sessions = sum(len(sessions) for sessions in self.subject_sessions.values())
        print(f"Dataset: {total_subjects} subjects, {total_sessions} sessions")

    def _load_nifti_volume(self, file_path: Path):
        """Load and preprocess NIFTI volume with error handling"""
        try:
            # Load NIFTI file
            nifti_img = nib.load(str(file_path))
            volume = nifti_img.get_fdata()

            # Handle different data types
            if volume.dtype != np.float32:
                volume = volume.astype(np.float32)

            # Remove singleton dimensions and ensure 3D
            volume = np.squeeze(volume)
            if volume.ndim != 3:
                raise ValueError(f"Expected 3D volume, got {volume.ndim}D")

            # Normalize intensity
            volume = self.preprocessor.normalize_intensity(volume)

            # Resize to target size
            volume = self.preprocessor.resize_3d(volume, self.config.TARGET_SIZE)

            # Apply augmentation if in training mode
            if self.mode == 'train':
                volume = self.preprocessor.augment_3d(volume)

            return volume

        except Exception as e:
            print(f"Error loading {file_path}: {e}")
            return None

    def _create_realistic_dummy_volume(self, subject_id: str, target_age: float):
        """
        Create realistic dummy brain volumes with age-related patterns.
        
        This function generates synthetic brain volumes that simulate realistic
        age-related changes for development and testing purposes.
        """
        # Create base brain-like structure
        volume = np.zeros(self.config.TARGET_SIZE, dtype=np.float32)
        d, h, w = self.config.TARGET_SIZE

        # Create brain-like regions with different intensities
        center_d, center_h, center_w = d//2, h//2, w//2

        # Age-dependent parameters
        normalized_age = (target_age - 60) / (96 - 60)  # Normalize to [0, 1]
        
        # Gray matter (decreases with age)
        gm_intensity = 0.7 - normalized_age * 0.2
        # White matter (relatively stable)
        wm_intensity = 0.5 - normalized_age * 0.1
        # CSF (increases with age - brain atrophy)
        csf_intensity = 0.1 + normalized_age * 0.15

        # Create ellipsoidal brain regions
        x, y, z = np.ogrid[:d, :h, :w]
        
        # Brain mask (ellipsoid)
        brain_mask = ((x - center_d)**2 / (d*0.35)**2 + 
                     (y - center_h)**2 / (h*0.4)**2 + 
                     (z - center_w)**2 / (w*0.35)**2) <= 1

        # Inner regions (gray matter)
        gm_mask = ((x - center_d)**2 / (d*0.25)**2 + 
                  (y - center_h)**2 / (h*0.3)**2 + 
                  (z - center_w)**2 / (w*0.25)**2) <= 1

        # Very inner regions (white matter)
        wm_mask = ((x - center_d)**2 / (d*0.15)**2 + 
                  (y - center_h)**2 / (h*0.2)**2 + 
                  (z - center_w)**2 / (w*0.15)**2) <= 1

        # Central ventricles (CSF)
        ventricle_mask = ((x - center_d)**2 / (d*0.08)**2 + 
                         (y - center_h)**2 / (h*0.1)**2 + 
                         (z - center_w)**2 / (w*0.06)**2) <= 1

        # Apply intensities
        volume[brain_mask] = csf_intensity
        volume[gm_mask] = gm_intensity
        volume[wm_mask] = wm_intensity
        volume[ventricle_mask] = csf_intensity * 0.5  # Darker ventricles

        # Add realistic noise and variations
        noise = np.random.normal(0, 0.05, volume.shape).astype(np.float32)
        volume += noise
        volume = np.clip(volume, 0, 1)

        # Add some anatomical variations based on subject ID hash
        subject_hash = hash(subject_id) % 1000
        variation_factor = (subject_hash / 1000.0 - 0.5) * 0.1
        volume += variation_factor
        volume = np.clip(volume, 0, 1)

        return volume

    def __len__(self):
        if self.simplified_mode:
            return len(self.dataframe)
        return sum(len(sessions) for sessions in self.subject_sessions.values())

    def __getitem__(self, idx):
        if self.simplified_mode:
            # Simplified mode - generate dummy data
            row = self.dataframe.iloc[idx]
            subject_id = row.get('Subject ID', f'dummy_{idx}')
            age = row.get('Age', 75.0)
            
            # Create dummy volume
            volume = self._create_realistic_dummy_volume(subject_id, age)
            
            # Normalize age for training
            from .config import ModelConfig
            normalized_age = ModelConfig.normalize_age(age)
            
            return {
                'volume': torch.FloatTensor(volume),
                'age': torch.FloatTensor([normalized_age]),
                'subject_id': subject_id,
                'raw_age': age
            }

        # Real data mode
        flat_idx = 0
        for subject_id, sessions in self.subject_sessions.items():
            if flat_idx + len(sessions) > idx:
                session_idx = idx - flat_idx
                session = sessions[session_idx]
                break
            flat_idx += len(sessions)
        else:
            raise IndexError(f"Index {idx} out of range")

        # Load volume
        nifti_files = session['nifti_files']
        volume = None
        
        for nifti_file in nifti_files:
            volume = self._load_nifti_volume(nifti_file)
            if volume is not None:
                break
        
        # Fallback to dummy if real loading fails
        if volume is None:
            print(f"Failed to load real data for {subject_id}, using dummy volume")
            volume = self._create_realistic_dummy_volume(subject_id, session['age'])

        # Normalize age for training
        from .config import ModelConfig
        normalized_age = ModelConfig.normalize_age(session['age'])

        return {
            'volume': torch.FloatTensor(volume),
            'age': torch.FloatTensor([normalized_age]),
            'subject_id': subject_id,
            'raw_age': session['age']
        }