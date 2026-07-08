import pandas as pd
import numpy as np
import logging
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import SGDRegressor
from sklearn.naive_bayes import GaussianNB
import category_encoders as ce

logger = logging.getLogger(__name__)

class StrokeDataPreprocessor(BaseEstimator, TransformerMixin):
    """
    A custom scikit-learn compatible transformer that preprocesses the stroke dataset.
    It encapsulates:
    - Ordinal encoding for nominal columns.
    - Custom children age-based smoking status imputation.
    - Regression-based BMI imputation.
    - Naive Bayes-based smoking status imputation.
    - Discretization of age, bmi, and avg_glucose_level.
    - Final feature scaling.
    
    Importantly, all imputers and scalers are fitted strictly on the training set
    to prevent data leakage.
    """
    def __init__(self, random_state: int = 0):
        self.random_state = random_state
        
        # Fitted components
        self.nominal_encoder = None
        self.bmi_scaler = None
        self.bmi_imputer = None
        self.smoking_scaler = None
        self.smoking_imputer = None
        self.smoking_encoder = None
        self.final_scaler = None
        
    def _encode_married(self, val):
        return 1 if val == 'Yes' else 0

    def _discretize_bmi(self, val):
        if val < 18.5:
            return 0
        elif val < 25:
            return 1
        elif val < 30:
            return 2
        elif val < 35:
            return 3
        elif val < 40:
            return 4
        else:
            return 5

    def _discretize_glucose(self, val):
        if val < 132.5:
            return 0
        elif val < 197.5:
            return 1
        else:
            return 2

    def _discretize_age(self, val):
        if val < 6:
            return 0
        elif val < 12:
            return 1
        elif val < 19:
            return 2
        elif val < 27:
            return 3
        elif val < 60:
            return 4
        else:
            return 5

    def fit(self, X: pd.DataFrame, y=None):
        logger.info("Fitting StrokeDataPreprocessor on training data")
        X_fit = X.copy()
        
        # 1. Apply basic mappings (ever_married, work_type children replacement)
        X_fit['ever_married'] = X_fit['ever_married'].apply(self._encode_married)
        X_fit.loc[X_fit['work_type'] == 'children', 'work_type'] = 'Never_worked'
        
        # 2. Fit nominal encoder for gender, Residence_type, work_type
        # We use category_encoders.OrdinalEncoder
        self.nominal_encoder = ce.OrdinalEncoder(cols=['gender', 'Residence_type', 'work_type'])
        X_fit = self.nominal_encoder.fit_transform(X_fit)
        
        # Subtract 1 to match original notebook (which did fit_transform(...) - 1)
        for col in ['gender', 'Residence_type', 'work_type']:
            X_fit[col] = X_fit[col] - 1
            
        # 3. Fit BMI Imputer (SGDRegressor) using scaled features (excluding bmi, smoking_status)
        bmi_null = X_fit['bmi'].isnull()
        X_bmi_fit = X_fit[~bmi_null].copy()
        
        # Features to predict BMI (all except bmi and smoking_status)
        bmi_features = X_fit.columns.drop(['bmi', 'smoking_status'])
        
        self.bmi_scaler = StandardScaler()
        X_bmi_fit_scaled = self.bmi_scaler.fit_transform(X_bmi_fit[bmi_features])
        
        self.bmi_imputer = SGDRegressor(random_state=self.random_state)
        self.bmi_imputer.fit(X_bmi_fit_scaled, X_bmi_fit['bmi'].values.ravel())
        
        # Impute BMI on X_fit to proceed to smoking status imputation
        if bmi_null.any():
            X_bmi_impute_scaled = self.bmi_scaler.transform(X_fit.loc[bmi_null, bmi_features])
            X_fit.loc[bmi_null, 'bmi'] = self.bmi_imputer.predict(X_bmi_impute_scaled)
            
        # 4. Impute smoking_status
        # Rule: Patients under 10 years old have smoking_status = 'never smoked'
        X_fit.loc[X_fit['age'] < 10, 'smoking_status'] = 'never smoked'
        
        # Fit Smoking Imputer (GaussianNB) on non-null smoking_status rows
        smoking_null = X_fit['smoking_status'].isnull()
        X_smoking_fit = X_fit[~smoking_null].copy()
        
        smoking_features = X_fit.columns.drop('smoking_status')
        
        self.smoking_scaler = StandardScaler()
        X_smoking_fit_scaled = self.smoking_scaler.fit_transform(X_smoking_fit[smoking_features])
        
        self.smoking_imputer = GaussianNB()
        self.smoking_imputer.fit(X_smoking_fit_scaled, X_smoking_fit['smoking_status'].values.ravel())
        
        # Impute smoking_status on X_fit
        if smoking_null.any():
            X_smoking_impute_scaled = self.smoking_scaler.transform(X_fit.loc[smoking_null, smoking_features])
            X_fit.loc[smoking_null, 'smoking_status'] = self.smoking_imputer.predict(X_smoking_impute_scaled)
            
        # 5. Fit Ordinal Encoder for smoking_status
        self.smoking_encoder = ce.OrdinalEncoder(cols=['smoking_status'])
        # Fit it on the imputed smoking_status column
        X_fit = self.smoking_encoder.fit_transform(X_fit)
        X_fit['smoking_status'] = X_fit['smoking_status'] - 1
        
        # 6. Discretize age, avg_glucose_level, bmi
        X_fit['bmi'] = X_fit['bmi'].apply(self._discretize_bmi)
        X_fit['avg_glucose_level'] = X_fit['avg_glucose_level'].apply(self._discretize_glucose)
        X_fit['age'] = X_fit['age'].apply(self._discretize_age)
        
        # 7. Fit Final Scaler on all discretized/encoded features
        self.final_scaler = StandardScaler()
        self.final_scaler.fit(X_fit)
        
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        X_trans = X.copy()
        
        # 1. Apply basic mappings (ever_married, work_type children replacement)
        X_trans['ever_married'] = X_trans['ever_married'].apply(self._encode_married)
        X_trans.loc[X_trans['work_type'] == 'children', 'work_type'] = 'Never_worked'
        
        # 2. Transform nominal columns
        X_trans = self.nominal_encoder.transform(X_trans)
        for col in ['gender', 'Residence_type', 'work_type']:
            X_trans[col] = X_trans[col] - 1
            
        # 3. Impute BMI
        bmi_null = X_trans['bmi'].isnull()
        bmi_features = X_trans.columns.drop(['bmi', 'smoking_status'])
        if bmi_null.any():
            X_bmi_impute_scaled = self.bmi_scaler.transform(X_trans.loc[bmi_null, bmi_features])
            X_trans.loc[bmi_null, 'bmi'] = self.bmi_imputer.predict(X_bmi_impute_scaled)
            
        # 4. Impute smoking_status
        X_trans.loc[X_trans['age'] < 10, 'smoking_status'] = 'never smoked'
        smoking_null = X_trans['smoking_status'].isnull()
        smoking_features = X_trans.columns.drop('smoking_status')
        if smoking_null.any():
            X_smoking_impute_scaled = self.smoking_scaler.transform(X_trans.loc[smoking_null, smoking_features])
            X_trans.loc[smoking_null, 'smoking_status'] = self.smoking_imputer.predict(X_smoking_impute_scaled)
            
        # 5. Transform smoking_status encoding
        X_trans = self.smoking_encoder.transform(X_trans)
        X_trans['smoking_status'] = X_trans['smoking_status'] - 1
        
        # 6. Discretize age, avg_glucose_level, bmi
        X_trans['bmi'] = X_trans['bmi'].apply(self._discretize_bmi)
        X_trans['avg_glucose_level'] = X_trans['avg_glucose_level'].apply(self._discretize_glucose)
        X_trans['age'] = X_trans['age'].apply(self._discretize_age)
        
        # 7. Final Scaling
        return self.final_scaler.transform(X_trans)
