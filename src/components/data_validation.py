from src.constant.training_pipeline import FEATURE_COLUMN, TARGET_COLUMN

class DataValidation:
    def validate_columns(self,data):
        required_columns = [FEATURE_COLUMN, TARGET_COLUMN]
        for column in required_columns:
            if column not in data.columns:
                raise ValueError(f"Missing required column: {column}")

        return True