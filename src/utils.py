# Importing packages
import xgboost as xgb

# Creating a function to make predictions using an XGBoost model
def make_predictions(model, data):
    """
    This function makes predictions, given a dataset and a model. The function coverts a 
    dataset into a DMatrix and then makes predictions using the model.
    ========================================================================================
    ---------------------
    Parameters:
    ---------------------
    dataset : This is the dataset on which predictions need to be made.
    model : This is the model that will be used to make the predictions.
    
    ---------------------
    Returns:
    ---------------------
    y_pred : This is the prediction made by the model.
    =========================================================================================
    """
    dmatrix = xgb.DMatrix(data)
    y_pred = model.predict(dmatrix)
    return y_pred
