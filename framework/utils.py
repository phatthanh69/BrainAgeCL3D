"""
Utility Functions for 3D Brain Age Prediction Framework

This module contains utility functions for data loading, model management,
and data processing:
- Data loading functions for demographics and NIFTI metadata
- Data splitting and DataLoader creation functions  
- Model loading with fallback mechanisms

These utilities support both Kaggle environment paths and
flexible data source management.
"""

import torch
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader

from .config import INPUT_PATHS, worker_init_fn
from .data import BrainAgeDataset


def load_demographics():
    """
    Loads demographic data from a predefined source file.

    This function reads a demographic dataset from an Excel file defined in
    the `INPUT_PATHS` configuration under the 'demographics' key. The resulting
    data is returned as a pandas dataframe for further processing or analysis.

    Returns:
        pandas.DataFrame: The dataframe containing the demographic data.
    """
    for demographics_path in INPUT_PATHS['demographics']:
        demo_path = Path(demographics_path)
        if demo_path.exists():
            df = pd.read_excel(demographics_path)
            return df
    
    # Return empty DataFrame if no file found
    print("Warning: No demographics file found")
    return pd.DataFrame()


def load_nifti_metadata():
    """
    Loads and processes metadata from NIFTI-related CSV and demographic files.

    This function reads multiple CSV files containing metadata, combines them,
    performs data transformations, and optionally incorporates additional
    demographic data as provided. It fixes subject ID formats, corrects NIFTI
    file paths, maps session data to visit numbers, and merges the resulting
    data with subject age information if available.

    Returns an aggregated dataframe with all processed metadata.

    Returns:
        pandas.DataFrame: Combined and processed metadata from the input CSV
        files, optionally merged with demographic data.

    Raises:
        This function suppresses exceptions during file reading and processing
        to ensure continuity, even if some files or operations fail.

    Parameters:
        None
    """
    all_dataframes = []

    for csv_file in INPUT_PATHS['csv_files']:
        csv_path = Path(csv_file)
        if csv_path.exists():
            try:
                df = pd.read_csv(csv_file)
                all_dataframes.append(df)
            except Exception as e:
                print(f"Error loading {csv_file}: {e}")
                continue

    if not all_dataframes:
        print("Warning: No CSV files found")
        return pd.DataFrame()

    combined_df = pd.concat(all_dataframes, ignore_index=True)

    if 'subject' in combined_df.columns:
        combined_df['Subject ID'] = combined_df['subject'].apply(lambda x: f'OAS2_{x:04d}')

    if 'nii_path' in combined_df.columns:
        combined_df['nii_path_fixed'] = combined_df['nii_path'].str.replace('.nii.gz', '.nii')

    # Load demographics for age data
    try:
        demographics_df = load_demographics()

        if not demographics_df.empty:
            # Convert session to Visit number
            if 'session' in combined_df.columns:
                combined_df['Visit'] = combined_df['session'].str.extract(r'MR(\d+)')[0].astype(int)

            # Merging with demographics
            merged_df = combined_df.merge(
                demographics_df[['Subject ID', 'Age', 'Visit']],
                on=['Subject ID', 'Visit'],
                how='left'
            )

            ages_found = merged_df['Age'].notna().sum()

            if ages_found > 0:
                combined_df = merged_df
                print(f"Successfully merged demographics: {ages_found} ages found")
            else:
                # Fallback: use first age per subject
                demo_first = demographics_df.groupby('Subject ID')['Age'].first().reset_index()
                merged_df = combined_df.merge(demo_first, on='Subject ID', how='left')
                ages_found = merged_df['Age'].notna().sum()
                if ages_found > 0:
                    combined_df = merged_df
                    print(f"Using first age per subject: {ages_found} ages found")

    except Exception as e:
        print(f"Error processing demographics: {e}")

    return combined_df


def create_data_splits(df: pd.DataFrame, test_size=0.2, val_size=0.2, random_state=42):
    """
    Splits a DataFrame into training, validation, and test datasets based on provided proportions and ensures
    stratified sampling based on the 'Age' column. The function utilizes defined bins for ages to ensure evenly
    distributed groups across the splits.

    Args:
        df (pd.DataFrame): The input DataFrame containing the data to be split. The DataFrame must contain an
            'Age' column which will be used for stratification.
        test_size (float, optional): Proportion of the dataset to include in the test split. Defaults to 0.2.
        val_size (float, optional): Proportion of the original dataset to include in the validation split.
            This value is adjusted accounting for the test split size. Defaults to 0.2.
        random_state (int, optional): Controls the shuffling applied to the data before applying the split.
            Defaults to 42.

    Returns:
        tuple: A tuple containing three DataFrames: train_df, val_df, and test_df. These are the training,
        validation, and test splits of the input DataFrame, respectively.
    """
    if df.empty or 'Age' not in df.columns:
        print("Warning: Empty dataframe or missing Age column")
        return df, pd.DataFrame(), pd.DataFrame()

    try:
        age_bins = pd.cut(df['Age'], bins=5, labels=False)

        # Train+val vs test
        train_val_df, test_df = train_test_split(
            df, test_size=test_size, stratify=age_bins, random_state=random_state
        )

        # Train vs val
        age_bins_train_val = pd.cut(train_val_df['Age'], bins=5, labels=False)
        train_df, val_df = train_test_split(
            train_val_df, test_size=val_size/(1-test_size), 
            stratify=age_bins_train_val, random_state=random_state
        )

        print(f"Data splits - Train: {len(train_df)}, Val: {len(val_df)}, Test: {len(test_df)}")
        return train_df, val_df, test_df

    except Exception as e:
        print(f"Error in data splitting: {e}")
        # Fallback to simple splits without stratification
        train_val_df, test_df = train_test_split(
            df, test_size=test_size, random_state=random_state
        )
        train_df, val_df = train_test_split(
            train_val_df, test_size=val_size/(1-test_size), random_state=random_state
        )
        return train_df, val_df, test_df


def create_data_loaders(train_df, val_df, data_config, training_config):
    """
    Creates data loaders for the training and validation datasets, configured with
    multiprocessing support for efficient data loading. If multiprocessing fails,
    falls back to single-threaded data loaders.

    The function initializes datasets for training and validation, attempts to
    create data loaders using multiple workers for optimal performance, and tests
    the functionality. In case of an exception, it reverts to single-threaded
    loaders as a fallback mechanism.

    Arguments:
        train_df: DataFrame containing information about the training data.
        val_df: DataFrame containing information about the validation data.
        data_config: Configuration dictionary or object containing dataset-specific
            parameters, such as paths or preprocessing settings.
        training_config: Configuration object with training-specific properties
            such as batch size, number of workers, memory pinning options, and
            prefetch factors.

    Returns:
        A tuple containing:
            - train_loader: DataLoader object for the training dataset.
            - val_loader: DataLoader object for the validation dataset.
    """
    train_dataset = BrainAgeDataset(
        dataframe=train_df,
        nifti_dirs=INPUT_PATHS['nifti_dirs'],
        config=data_config,
        mode='train',
        simplified_mode=False
    )

    val_dataset = BrainAgeDataset(
        dataframe=val_df,
        nifti_dirs=INPUT_PATHS['nifti_dirs'],
        config=data_config,
        mode='val',
        simplified_mode=False
    )

    # Try multiprocessing first, fallback to single-threaded if issues
    try:
        # Optimized DataLoader with multiprocessing
        train_loader = DataLoader(
            train_dataset,
            batch_size=training_config.BATCH_SIZE,
            shuffle=True,
            num_workers=training_config.NUM_WORKERS,
            worker_init_fn=worker_init_fn,
            pin_memory=training_config.PIN_MEMORY,
            prefetch_factor=training_config.PREFETCH_FACTOR,
            persistent_workers=True,  # Keep workers alive between epochs
            drop_last=True
        )

        val_loader = DataLoader(
            val_dataset,
            batch_size=training_config.BATCH_SIZE,
            shuffle=False,
            num_workers=training_config.NUM_WORKERS,
            worker_init_fn=worker_init_fn,
            pin_memory=training_config.PIN_MEMORY,
            prefetch_factor=training_config.PREFETCH_FACTOR,
            persistent_workers=True,  # Keep workers alive between epochs
            drop_last=True
        )

        # Test the loaders to ensure they work
        _ = next(iter(train_loader))
        print(f"DataLoader: Using {training_config.NUM_WORKERS} workers with multiprocessing")

    except Exception as e:
        print(f"Multiprocessing failed ({e}), falling back to single-threaded DataLoader")

        # Fallback to single-threaded
        train_loader = DataLoader(
            train_dataset,
            batch_size=training_config.BATCH_SIZE,
            shuffle=True,
            num_workers=0,
            pin_memory=training_config.PIN_MEMORY,
            drop_last=True
        )

        val_loader = DataLoader(
            val_dataset,
            batch_size=training_config.BATCH_SIZE,
            shuffle=False,
            num_workers=0,
            pin_memory=training_config.PIN_MEMORY,
            drop_last=True
        )

    return train_loader, val_loader


def load_model_with_fallback(model, model_path, ablation_config=None):
    """
    Load model weights with fallback mechanisms for robustness.
    
    This function attempts to load model weights from a checkpoint file
    with multiple fallback strategies to handle various edge cases:
    - Direct state dict loading
    - Extracting from trainer checkpoint
    - Partial loading with mismatched keys
    
    Args:
        model: The model instance to load weights into
        model_path (str): Path to the model checkpoint file
        ablation_config: Optional ablation configuration
        
    Returns:
        bool: True if loading was successful, False otherwise
    """
    model_path = Path(model_path)
    
    if not model_path.exists():
        print(f"Model file not found: {model_path}")
        return False
    
    try:
        # Try direct loading first
        checkpoint = torch.load(model_path, map_location='cpu')
        
        # Handle different checkpoint formats
        if isinstance(checkpoint, dict):
            if 'model_state_dict' in checkpoint:
                state_dict = checkpoint['model_state_dict']
            elif 'state_dict' in checkpoint:
                state_dict = checkpoint['state_dict']
            else:
                state_dict = checkpoint
        else:
            state_dict = checkpoint
            
        # Try to load with strict=True first
        try:
            model.load_state_dict(state_dict, strict=True)
            print(f"Successfully loaded model from {model_path}")
            return True
        except RuntimeError as e:
            print(f"Strict loading failed: {e}")
            
            # Try partial loading
            try:
                model.load_state_dict(state_dict, strict=False)
                print(f"Partially loaded model from {model_path}")
                return True
            except Exception as e2:
                print(f"Partial loading also failed: {e2}")
                return False
                
    except Exception as e:
        print(f"Error loading model from {model_path}: {e}")
        return False 