from sklearn import pipeline

from src.components.data_ingestion import DataIngestion
from src.components.data_validation import DataValidation
from src.components.data_transformation import DataTransformation
from src.constant.training_pipeline import FEATURE_COLUMN, TARGET_COLUMN
from src.components.model_trainer import ModelTrainer
from src.components.model_evaluation import ModelEvaluation

class TrainPipeline:
    def run_pipeline(self):
        reader = DataIngestion()
        data = reader.read_data("spamham.csv")

        train_data, test_data = reader.split_data(data)

        checker = DataValidation()
        checker.validate_columns(train_data)
        checker.validate_columns(test_data)

        transformer = DataTransformation()
        X_train = transformer.fit_vectorizer(train_data[FEATURE_COLUMN])
        X_test = transformer.transform_with_vectorizer(test_data[FEATURE_COLUMN])

        y_train = train_data[TARGET_COLUMN]
        y_test = test_data[TARGET_COLUMN]

        trainer = ModelTrainer()
        model = trainer.train_model(X_train, y_train)

        predictions = model.predict(X_test)
        evaluator = ModelEvaluation()
        evaluator.evaluate(y_test, predictions)

        return predictions, y_test, model, transformer

if __name__ == "__main__":
    pipeline = TrainPipeline()
    pipeline.run_pipeline()
        