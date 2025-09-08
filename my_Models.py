import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import scipy
import random
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.feature_selection import f_classif
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import KFold

import Survey_Module

class LinearModel:
    def __init__(self, Survey:Survey_Module.Survey):
        self.Survey = Survey
        n_selected = 16
        self.selected_indices, self.complement_indices, self.JTrain_x, self.JTrain_y, self.JTest_x, self.JTest_y = self._split_to_input_output(
            all_data=Survey.all_data,
            train_dataset_full=Survey.train_dataset_full,
            train_dataset=Survey.train_dataset,
            val_dataset=Survey.val_dataset,
            test_dataset=Survey.test_dataset,
            n_selected=n_selected,
            cross_validation=True
        )


    def _split_to_input_output(self, all_data, train_dataset_full, train_dataset, val_dataset, test_dataset,
                                    n_selected=16, cross_validation:bool=True):
        """
        Randomly selects indices for training and complementary datasets based on a random selection of jokes.

        Parameters:
        all_data (np.ndarray): The full dataset containing jokes.
        train_dataset_full (np.ndarray): The full training dataset containing 80% of the data.
        train_dataset (np.ndarray): The training set containing 72% of the full dataset, with 8% withheld for validation/developer set.
        val_dataset (np.ndarray): The validation set containing 10% of train_dataset.
        test_dataset (np.ndarray): The test set containing the remaining 20% of the full dataset.
        n_selected (int): Number of jokes to select for training.
        cross_validation (bool): If True, returns the full training dataset with selected and complementary indices for cross-validation.

        Returns:
        selected_indices (list): Indices of selected jokes for training.
        complement_indices (list): Indices of complementary jokes not selected for training.
        JTrain_x (np.ndarray): Training dataset features for selected jokes.
        JTrain_y (np.ndarray): Training dataset labels for complementary jokes.
        JDev_x (np.ndarray): Validation dataset features for selected jokes.
        JDev_y (np.ndarray): Validation dataset labels for complementary jokes.
        JTest_x (np.ndarray): Test dataset features for selected jokes.
        JTest_y (np.ndarray): Test dataset labels for complementary jokes.
        """
        
        # Randomly select 16 jokes from the dataset
        random.seed(42)  # For reproducibility
        selected_indices = random.sample(range(len(all_data[0])), n_selected)

        # the y values are will be in the coplement of the x values out of a range from 0 to 41
        mask = ~np.isin(np.arange(0,len(all_data[0])), selected_indices)
        complement_indices = np.where(mask)[0]   # Get indices where the mask is True


        if cross_validation==True:
            # If cross-validation is enabled, we will return the full training dataset with selected and complementary indices
            # because we will split the full training dataset into k-folds later
            JTrain_x = train_dataset_full[:, selected_indices]
            JTest_x = test_dataset[:, selected_indices]

            JTrain_y = train_dataset_full[:, complement_indices]
            JTest_y = test_dataset[:, complement_indices]

            return selected_indices, complement_indices, JTrain_x, JTrain_y, JTest_x, JTest_y
        else:
            # if cross-validation is false, we will return the split train, dev, and test datasets with selected and complementary indices
            JTrain_x = train_dataset[:,selected_indices]
            JDev_x = val_dataset[:,selected_indices]
            JTest_x = test_dataset[:,selected_indices]
        
            JTrain_y = train_dataset[:,complement_indices]
            JDev_y = val_dataset[:,complement_indices]
            JTest_y = test_dataset[:,complement_indices]

        return selected_indices, complement_indices, JTrain_x, JTrain_y, JDev_x, JDev_y, JTest_x, JTest_y
    

    