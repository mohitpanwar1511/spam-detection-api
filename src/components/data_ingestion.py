import pandas as pd
from sklearn.model_selection import train_test_split
from src.constant.training_pipeline import TARGET_COLUMN

class DataIngestion:
    def read_data(self, file_path):
        data = pd.read_csv(file_path)
        return data

    def split_data(self, data):
        train_data, test_data = train_test_split(
            data,
            test_size=0.2,
            random_state=42,
            stratify=data[TARGET_COLUMN],
        )
        return train_data, test_data


