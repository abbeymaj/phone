# Importing packages
import sys
import pandas as pd
from src.utils import make_predictions
from src.components.config_entity import FeatureStoreConfig
from src.exception import CustomException

# Creating a class to initiate the model training
class ModelTrainer():
    """
    This class is responsible for initiating the model training process. The
    class will also save the model after training it. In addition to its
    constructor, the class contains two methods - one for splitting the 
    dataset into training and validation tests and another for training
    the model.
    """
    # Creating the constructor for the class
    def __init__(self):
        """
        This is the constructor for the model trainer class.
        """
        # Instantitating the feature store configuration
        self.feature_store_config = FeatureStoreConfig()
    
    # Creating a method to split the dataset into a training and validation set
    def create_feature_target_dataset(self):
        """
        The purpose of this method is to split the dataset into features
        and target datasets. 
        ============================================================================       
        -------------------
        Returns:
        -------------------
        X_train : pandas dataframe - The training feature set.
        X_test : pandas dataframe - The test feature set.
        y_train : pandas dataframe - The training target set.
        y_test : pandas dataframe - The test target set.
        =============================================================================
        """
        try:
            # Fetching the train and test datasets from the feature store
            train_data = pd.read_parquet(self.feature_store_config.xform_train_path)
            test_data = pd.read_parquet(self.feature_store_config.xform_test_path)
            
            # Splitting the train dataset into a feature and target set
            X_train = train_data.copy().drop(columns=['addicted_label'], axis=1)
            y_train = train_data['addicted_label'].copy()
            
            # Splitting the test dataset into a feature and target set
            X_test = test_data.copy().drop(columns=['addicted_label'], axis=1)
            y_test = test_data['addicted_label'].copy()
            
            return X_train, X_test, y_train, y_test
        
        except Exception as e:
            raise CustomException(e, sys) from e
    
    # Creating a method to initiate model training
    def initiate_model_training(self, save_model=True):
        """
        The purpose of this method is to initiate the model training process.
        ===================================================================================
        ------------------------
        Parameters:
        ------------------------
        save_model : bool - This determines if the model should be saved or not.
        
        ------------------------
        Returns:
        ------------------------
        model_path : str - This is the path to the saved model.
        best_params : dict - This is the best hyperparameters for the best model.
        metric : float - This is the metric from the prediction.
        ====================================================================================
        """
        try:
            pass
        
        except Exception as e:
            raise CustomException(e, sys) from e