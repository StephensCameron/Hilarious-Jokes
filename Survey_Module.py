import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import scipy

class Survey:
    """
    Survey class create and hold all respondents and data
    
    """
    def __init__(self, survey_data: pd.DataFrame):
        self.survey_data = survey_data
        self.respondents = self._create_respondents()
        self.all_data = survey_data.to_numpy()
        self.all_data, self.train_dataset_full, self.train_dataset, self.val_dataset, self.test_dataset = self._split_data()

    def _create_respondents(self):
        respondents = []
        for i in range(len(self.survey_data)):
            respondent = Respondent(i, self.survey_data.iloc[i, :])
            respondents.append(respondent)
        return respondents

    def _split_data(self):
        """
        Splits data into training, validation, and test sets.
        
        Parameters:
        self.all_data (np.ndarray): The complete dataset to be split.

        Sets:
        train_dataset_full (np.ndarray): The full training dataset containing 80% of the data.
        train_dataset (np.ndarray): The training set containing 72% of the full dataset, with 8% withheld for validation/developer set.
        val_dataset (np.ndarray): The validation set containing 10% of train_dataset.
        test_dataset (np.ndarray): The test set containing the remaining 20% of the full dataset.
        """
        
        # split the dataset into training and testing sets
        train_size = int(0.8 * len(self.all_data))
        train_dataset_full = self.all_data[:train_size] # Total training dataset with 80% of data

        test_dataset = self.all_data[train_size:] # Remaining 20% of data for testing

        # Split the training dataset into validation and training sets
        val_size = int(0.1 * len(train_dataset_full))
        val_dataset = train_dataset_full[:val_size]
        train_dataset = train_dataset_full[val_size:]

        return self.all_data, train_dataset_full, train_dataset, val_dataset, test_dataset


class Respondent:
    def normalize_responses(self):
        """
        We will normalize the responses to have mean 0.0, and standard deviation of 0.25
        """
        self.mu_naive = np.mean(self.response_array_naive)
        self.sigma_naive = np.std(self.response_array_naive)
        self.response_array = (self.response_array_naive - self.mu_naive) / self.sigma_naive * 0.25

    def __init__(self, RespondentID:int, response_df:pd.DataFrame):
        self.RespondentID = RespondentID
        self.responses_df = response_df
        self.response_array_naive = response_df.to_numpy()
        self.response_array = None
        self.mu_naive = None
        self.sigma_naive = None
        self._normalize_responses()

    def get_response_array_naive(self):
        return self.response_array_naive

    def _normalize_responses(self):
        """
        We will normalize the responses to have mean 0.0, and standard deviation of 0.25
        """
        self.mu_naive = np.mean(self.response_array_naive)
        self.sigma_naive = np.std(self.response_array_naive)
        self.response_array = (self.response_array_naive - self.mu_naive) / self.sigma_naive * 0.25

    def get_response_array(self):
        return self.response_array

    def __compare_normalized__(self, other_Respondent):
        """
        Comparison between two resondants using their normalized response arrays:
        method is to find the magnitude of the residuals between the two arrays
        """
        residuals = np.abs(self.response_array - other_Respondent.response_array)
        return np.dot(residuals, residuals)

    def __compare_naive__(self, other_Respondent):
        """
        Comparison between two resondants using their naive response arrays:
        method is to find the magnitude of the residuals between the two arrays
        """
        residuals = np.abs(self.response_array_naive - other_Respondent.response_array_naive)
        return np.dot(residuals, residuals)