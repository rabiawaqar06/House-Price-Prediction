import argparse
import json
import warnings
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
	mean_absolute_error,
	mean_absolute_percentage_error,
	mean_squared_error,
	r2_score,
)
from sklearn.model_selection import RandomizedSearchCV, StratifiedShuffleSplit, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import TransformedTargetRegressor

warnings.filterwarnings("ignore")


class RatioFeaturesAdder(BaseEstimator, TransformerMixin):
	"""Add engineered ratio features to numeric housing columns."""

	def __init__(self, numeric_features: list[str]):
		self.numeric_features = numeric_features
		self.rooms_ix = self.numeric_features.index("total_rooms")
		self.bedrooms_ix = self.numeric_features.index("total_bedrooms")
		self.population_ix = self.numeric_features.index("population")
		self.households_ix = self.numeric_features.index("households")

	def fit(self, X, y=None):
		return self

	def transform(self, X):
		rooms_per_household = X[:, self.rooms_ix] / np.maximum(X[:, self.households_ix], 1)
		population_per_household = X[:, self.population_ix] / np.maximum(X[:, self.households_ix], 1)
		bedrooms_per_room = X[:, self.bedrooms_ix] / np.maximum(X[:, self.rooms_ix], 1)
		return np.c_[X, rooms_per_household, population_per_household, bedrooms_per_room]

	def get_feature_names_out(self, input_features=None):
		base_names = list(input_features) if input_features is not None else list(self.numeric_features)
		return np.array(
			base_names
			+ [
				"rooms_per_household",
				"population_per_household",
				"bedrooms_per_room",
			]
		)


def load_data(csv_path: Path) -> pd.DataFrame:
	data = pd.read_csv(csv_path)
	return data


def stratified_split(data: pd.DataFrame, test_size: float, random_state: int):
	data = data.copy()
	data["income_cat"] = pd.cut(
		data["median_income"],
		bins=[0.0, 1.5, 3.0, 4.5, 6.0, np.inf],
		labels=[1, 2, 3, 4, 5],
	)

	splitter = StratifiedShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
	for train_idx, test_idx in splitter.split(data, data["income_cat"]):
		train_set = data.loc[train_idx].drop(columns=["income_cat"])
		test_set = data.loc[test_idx].drop(columns=["income_cat"])
		return train_set, test_set

	raise RuntimeError("Failed to create stratified train-test split.")


def build_preprocessor(numeric_features: list[str], categorical_features: list[str]) -> ColumnTransformer:
	numeric_pipeline = Pipeline(
		steps=[
			("imputer", SimpleImputer(strategy="median")),
			("feature_adder", RatioFeaturesAdder(numeric_features=numeric_features)),
			("scaler", StandardScaler()),
		]
	)

	categorical_pipeline = Pipeline(
		steps=[
			("imputer", SimpleImputer(strategy="most_frequent")),
			("onehot", OneHotEncoder(handle_unknown="ignore")),
		]
	)

	preprocessor = ColumnTransformer(
		transformers=[
			("num", numeric_pipeline, numeric_features),
			("cat", categorical_pipeline, categorical_features),
		]
	)
	return preprocessor


def make_pipeline(model, numeric_features: list[str], categorical_features: list[str]) -> Pipeline:
	return Pipeline(
		steps=[
			("preprocessor", build_preprocessor(numeric_features, categorical_features)),
			(
				"model",
				TransformedTargetRegressor(
					regressor=model,
					func=np.log1p,
					inverse_func=np.expm1,
				),
			),
		]
	)


def evaluate_candidates(X_train, y_train, numeric_features, categorical_features, cv_folds: int, random_state: int):
	candidates = {
		"LinearRegression": LinearRegression(),
		"RandomForest": RandomForestRegressor(
			n_estimators=350,
			random_state=random_state,
			n_jobs=-1,
		),
		"HistGradientBoosting": HistGradientBoostingRegressor(
			learning_rate=0.05,
			max_iter=500,
			random_state=random_state,
		),
	}

	rows = []
	for name, model in candidates.items():
		pipeline = make_pipeline(model, numeric_features, categorical_features)
		cv_scores = cross_validate(
			pipeline,
			X_train,
			y_train,
			cv=cv_folds,
			scoring={"rmse": "neg_root_mean_squared_error", "r2": "r2"},
			n_jobs=-1,
			return_train_score=True,
		)

		rows.append(
			{
				"model": name,
				"cv_rmse_mean": -cv_scores["test_rmse"].mean(),
				"cv_rmse_std": cv_scores["test_rmse"].std(),
				"cv_r2_mean": cv_scores["test_r2"].mean(),
				"cv_train_rmse_mean": -cv_scores["train_rmse"].mean(),
			}
		)

	leaderboard = pd.DataFrame(rows).sort_values("cv_rmse_mean").reset_index(drop=True)
	return leaderboard


def tune_best_model(best_model_name, X_train, y_train, numeric_features, categorical_features, random_state: int):
	if best_model_name == "RandomForest":
		base_model = RandomForestRegressor(random_state=random_state, n_jobs=-1)
		param_distributions = {
			"model__regressor__n_estimators": [300, 500, 700, 900],
			"model__regressor__max_depth": [None, 12, 18, 24],
			"model__regressor__min_samples_split": [2, 5, 10],
			"model__regressor__min_samples_leaf": [1, 2, 4],
			"model__regressor__max_features": ["sqrt", "log2", 0.7, 0.9],
		}
	elif best_model_name == "HistGradientBoosting":
		base_model = HistGradientBoostingRegressor(random_state=random_state)
		param_distributions = {
			"model__regressor__learning_rate": [0.03, 0.05, 0.08, 0.1],
			"model__regressor__max_iter": [300, 500, 700],
			"model__regressor__max_depth": [None, 8, 12, 16],
			"model__regressor__max_leaf_nodes": [15, 31, 63],
			"model__regressor__l2_regularization": [0.0, 0.1, 1.0],
		}
	else:
		pipeline = make_pipeline(LinearRegression(), numeric_features, categorical_features)
		pipeline.fit(X_train, y_train)
		return pipeline, {"note": "LinearRegression selected; no hyperparameter tuning applied."}

	pipeline = make_pipeline(base_model, numeric_features, categorical_features)

	search = RandomizedSearchCV(
		estimator=pipeline,
		param_distributions=param_distributions,
		n_iter=20,
		scoring="neg_root_mean_squared_error",
		random_state=random_state,
		cv=5,
		n_jobs=-1,
		verbose=0,
	)
	search.fit(X_train, y_train)

	tuning_summary = {
		"best_params": search.best_params_,
		"best_cv_rmse": -search.best_score_,
	}
	return search.best_estimator_, tuning_summary


def evaluate_on_test(model, X_test, y_test):
	predictions = model.predict(X_test)
	metrics = {
		"test_rmse": float(np.sqrt(mean_squared_error(y_test, predictions))),
		"test_mae": float(mean_absolute_error(y_test, predictions)),
		"test_mape": float(mean_absolute_percentage_error(y_test, predictions)),
		"test_r2": float(r2_score(y_test, predictions)),
	}
	return metrics, predictions


def create_diagnostic_plots(train_data, y_test, y_pred, output_dir: Path):
	output_dir.mkdir(parents=True, exist_ok=True)

	# Correlation heatmap for numeric columns
	plt.figure(figsize=(10, 8))
	corr = train_data.select_dtypes(include=["number"]).corr(numeric_only=True)
	sns.heatmap(corr, cmap="coolwarm", center=0, square=True)
	plt.title("Correlation Heatmap (Training Data)")
	plt.tight_layout()
	plt.savefig(output_dir / "correlation_heatmap.png", dpi=220)
	plt.close()

	# Predicted vs Actual
	plt.figure(figsize=(8, 6))
	sns.scatterplot(x=y_test, y=y_pred, alpha=0.35)
	min_v = min(y_test.min(), y_pred.min())
	max_v = max(y_test.max(), y_pred.max())
	plt.plot([min_v, max_v], [min_v, max_v], "r--", linewidth=2)
	plt.xlabel("Actual Price")
	plt.ylabel("Predicted Price")
	plt.title("Actual vs Predicted House Prices")
	plt.tight_layout()
	plt.savefig(output_dir / "actual_vs_predicted.png", dpi=220)
	plt.close()

	# Residual distribution
	residuals = y_test - y_pred
	plt.figure(figsize=(8, 6))
	sns.histplot(residuals, bins=40, kde=True)
	plt.title("Residual Distribution")
	plt.xlabel("Residual (Actual - Predicted)")
	plt.tight_layout()
	plt.savefig(output_dir / "residual_distribution.png", dpi=220)
	plt.close()


def save_permutation_importance(model, X_test, y_test, output_path: Path):
	output_path.parent.mkdir(parents=True, exist_ok=True)

	result = permutation_importance(
		model,
		X_test,
		y_test,
		scoring="neg_root_mean_squared_error",
		n_repeats=8,
		random_state=42,
		n_jobs=-1,
	)

	feature_names = model.named_steps["preprocessor"].get_feature_names_out()
	importance_df = pd.DataFrame(
		{
			"feature": feature_names,
			"importance_mean": result.importances_mean,
			"importance_std": result.importances_std,
		}
	).sort_values("importance_mean", ascending=False)

	importance_df.to_csv(output_path, index=False)

	top_k = importance_df.head(15).sort_values("importance_mean")
	plt.figure(figsize=(10, 7))
	plt.barh(top_k["feature"], top_k["importance_mean"])
	plt.xlabel("Permutation Importance (RMSE impact)")
	plt.title("Top 15 Important Features")
	plt.tight_layout()
	plt.savefig(output_path.parent / "top_feature_importance.png", dpi=220)
	plt.close()


def run(args):
	project_root = Path(__file__).resolve().parent
	data_path = project_root / args.data

	artifacts_dir = project_root / "artifacts"
	reports_dir = project_root / "reports"
	figures_dir = reports_dir / "figures"
	artifacts_dir.mkdir(parents=True, exist_ok=True)
	figures_dir.mkdir(parents=True, exist_ok=True)

	data = load_data(data_path)

	train_set, test_set = stratified_split(
		data,
		test_size=args.test_size,
		random_state=args.random_state,
	)

	target_col = "median_house_value"
	X_train = train_set.drop(columns=[target_col])
	y_train = train_set[target_col].copy()
	X_test = test_set.drop(columns=[target_col])
	y_test = test_set[target_col].copy()

	numeric_features = X_train.select_dtypes(include=["number"]).columns.tolist()
	categorical_features = X_train.select_dtypes(exclude=["number"]).columns.tolist()

	print("\n--- Model Benchmarking ---")
	leaderboard = evaluate_candidates(
		X_train,
		y_train,
		numeric_features,
		categorical_features,
		cv_folds=args.cv_folds,
		random_state=args.random_state,
	)
	print(leaderboard)

	best_model_name = leaderboard.iloc[0]["model"]
	print(f"\nBest base model from CV: {best_model_name}")

	print("\n--- Hyperparameter Tuning ---")
	best_model, tuning_summary = tune_best_model(
		best_model_name,
		X_train,
		y_train,
		numeric_features,
		categorical_features,
		random_state=args.random_state,
	)
	print(tuning_summary)

	print("\n--- Final Evaluation on Test Set ---")
	test_metrics, y_pred = evaluate_on_test(best_model, X_test, y_test)
	print(test_metrics)

	# Persist outputs
	leaderboard.to_csv(artifacts_dir / "model_leaderboard.csv", index=False)
	with open(artifacts_dir / "metrics.json", "w", encoding="utf-8") as f:
		json.dump(
			{
				"best_model_name": best_model_name,
				"tuning": tuning_summary,
				"test_metrics": test_metrics,
			},
			f,
			indent=2,
		)

	joblib.dump(best_model, artifacts_dir / "best_model.joblib")

	create_diagnostic_plots(train_set, y_test, y_pred, figures_dir)
	save_permutation_importance(
		model=best_model,
		X_test=X_test,
		y_test=y_test,
		output_path=reports_dir / "feature_importance.csv",
	)

	print("\nSaved artifacts:")
	print(f"- {artifacts_dir / 'best_model.joblib'}")
	print(f"- {artifacts_dir / 'metrics.json'}")
	print(f"- {artifacts_dir / 'model_leaderboard.csv'}")
	print(f"- {reports_dir / 'feature_importance.csv'}")
	print(f"- {figures_dir}")


def parse_args():
	parser = argparse.ArgumentParser(description="End-to-end House Price Prediction training pipeline")
	parser.add_argument("--data", type=str, default="housing.csv", help="Path to housing CSV relative to project root")
	parser.add_argument("--test-size", type=float, default=0.2, help="Test split ratio")
	parser.add_argument("--cv-folds", type=int, default=5, help="Cross-validation folds")
	parser.add_argument("--random-state", type=int, default=42, help="Random seed")
	return parser.parse_args()


if __name__ == "__main__":
	run(parse_args())





