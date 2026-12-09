import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder

def clean_and_engineer_features(data):
    
    data = data.copy()
    optical_bands = ['u', 'g', 'r', 'i', 'z']
    data = data[(data[optical_bands] > -9999).all(axis=1)]
    
    # Feature Engineering: Create color indices
    data['u_g'] = data['u'] - data['g']
    data['g_r'] = data['g'] - data['r']
    data['r_i'] = data['r'] - data['i']
    data['i_z'] = data['i'] - data['z']
    
    cols_to_drop = [
        'obj_ID', 'run_ID', 'rerun_ID', 'cam_col', 'field_ID',
        'spec_obj_ID', 'plate', 'MJD', 'fiber_ID', 'alpha', 'delta'
        ]
    
    data = data.drop(columns = cols_to_drop)
    
    return data

def prepare_data_splits(data, test_size = 0.2, random_state = 42):
    
    X = data.drop(columns = ['class'])
    y = data['class']
    
    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y)
    
    X_trin, X_test, Y_train, Y_test = train_test_split(
        X, y_encoded, test_size = test_size, 
        random_state = random_state, stratify = y_encoded
        )
    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_trin)
    X_test_scaled = scaler.transform(X_test)
    
    return X_train_scaled, X_test_scaled, Y_train, Y_test, label_encoder, scaler

if __name__ == "__main__":
    raw_data = pd.read_csv("data/stellar_data.csv")
    clean_data = clean_and_engineer_features(raw_data)
    X_train, X_test, y_train, y_test, scaler, le = prepare_data_splits(clean_data)
    print("Clean:", clean_data.shape, "| Train:", X_train.shape, "| Test:", X_test.shape)