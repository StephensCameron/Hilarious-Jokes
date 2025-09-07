import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import scipy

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
        self.normalize_responses()

    def get_response_array_naive(self):
        return self.response_array_naive

    def normalize_responses(self):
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