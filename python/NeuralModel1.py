# OBS: Virtual Environment: source ../AccelerometerDataAcq/.venv/Scripts/activate

from __future__ import annotations

import argparse
from importlib.resources import path
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.model_selection import train_test_split
import numpy as np
import glob
from sklearn.preprocessing import LabelEncoder

def parse_args() -> argparse.Namespace:
	parser = argparse.ArgumentParser(
		description="Træn og eksporter Neural Network på accelerometer-data."
	)
	parser.add_argument(
		"--infile",
		default="FeaturesExtracted/features_summary_scaled.csv",
		help="Input CSV med features (typisk den skalerede tabel).",
	)
	parser.add_argument(
		"--label-col",
		default="label",
		help="Kolonnenavn for target label.",
	)
	parser.add_argument(
		"--test-size",
		type=float,
		default=0.2,
		help="Andel af data til test (fx 0.2).",
	)
	parser.add_argument(
		"--data-dir",
		default="DataVerified",
		help="Mappe med rå CSV-filer (søger rekursivt).",
	)
	parser.add_argument(
		"--random-state",
		type=int,
		default=21,
		help="Seed for reproducerbare resultater.",
	)
	return parser.parse_args()


def main() -> None:
	# Parse argumenter og hent data
	args = parse_args()
	# Hvis en rå data-mappe findes, byg X,y fra CSV-filer (x,y,z)
	data_dir = Path(args.data_dir)

	def find_xyz_columns(df: pd.DataFrame) -> tuple[str, str, str] | None:
		candidates_x = ["x", "X", "acc_x", "AccX", "accX", "ax", "Ax"]
		candidates_y = ["y", "Y", "acc_y", "AccY", "accY", "ay", "Ay"]
		candidates_z = ["z", "Z", "acc_z", "AccZ", "accZ", "az", "Az"]
		cols = set(df.columns)
		x_col = next((c for c in candidates_x if c in cols), None)
		y_col = next((c for c in candidates_y if c in cols), None)
		z_col = next((c for c in candidates_z if c in cols), None)
		if x_col and y_col and z_col:
			return x_col, y_col, z_col
		return None

	def build_dataset_from_dir(data_dir: Path, seq_len_total: int = 300) -> tuple[np.ndarray, np.ndarray]:
		"""Læs alle CSV-filer rekursivt under data_dir og returner X (n, seq_len_total)
		hvor hver sample er [x0..xT, y0..yT, z0..zT] og labels som filnavne (stem).
		Hvis en akse er kortere end T bruges zero-padding; hvis længere trimmes til T.
		"""
		seq_per_axis = seq_len_total // 3
		samples: list[np.ndarray] = []
		labels: list[str] = []
		if not data_dir.exists():
			raise FileNotFoundError(f"Data directory not found: {data_dir}")
		# find CSV files
		files = sorted([Path(p) for p in glob.glob(str(data_dir / "**" / "*.csv"), recursive=True)])
		for f in files:
			df_file = pd.read_csv(f)
			cols = find_xyz_columns(df_file)
			if cols is None:
				# skip files without recognizable x,y,z columns
				continue
			x_col, y_col, z_col = cols
			x = df_file[x_col].to_numpy(dtype=float)
			y = df_file[y_col].to_numpy(dtype=float)
			z = df_file[z_col].to_numpy(dtype=float)
			def trim_or_pad(arr: np.ndarray, length: int) -> np.ndarray:
				if arr.shape[0] >= length:
					return arr[:length]
				# pad with zeros
				return np.pad(arr, (0, length - arr.shape[0]), mode="constant", constant_values=0.0)
			xp = trim_or_pad(x, seq_per_axis)
			yp = trim_or_pad(y, seq_per_axis)
			zp = trim_or_pad(z, seq_per_axis)
			sample = np.concatenate([xp, yp, zp])
			samples.append(sample)
			labels.append(f.stem.split("_", 1)[0])
		if not samples:
			raise ValueError(f"Ingen gyldige CSV-filer med x,y,z fundet under {data_dir}")
		X = np.vstack(samples)
		y = np.array(labels)
		return X, y

	if data_dir.exists():
		X, y = build_dataset_from_dir(data_dir, seq_len_total=300)
	else:
		# fallback: læs features CSV som før
		df = pd.read_csv(Path(args.infile))
		if args.label_col not in df.columns:
			raise ValueError(f"Label-kolonne mangler: {args.label_col}")
		y = df[args.label_col]
		drop_columns = [
			args.label_col,
			"file_name",
			"file_path",
			"folder",
		]
		X = df.drop(columns=[col for col in drop_columns if col in df.columns])
		X = X.select_dtypes(include=["number"]).copy()
		if X.empty:
			raise ValueError("Ingen numeriske feature-kolonner fundet til model-træning.")

	# Encode labels (filnavne) til integers så stratify virker
	le = LabelEncoder()
	y_enc = le.fit_transform(y)

	X_train, X_test, y_train, y_test = train_test_split(
		X,
		y_enc,
		test_size=args.test_size,
		random_state=args.random_state,
		stratify=y_enc,
	)

	# Print dataset info
	print(f"Dataset loaded:")
	print(f"  X shape: {X.shape}")
	print(f"  y shape: {y.shape}")
	print(f"  X_train shape: {X_train.shape}")
	print(f"  X_test shape: {X_test.shape}")
	print(f"  Unique labels: {len(le.classes_)}")
	print(f"  Classes: {list(le.classes_[:5])}...")
	print("  Label distribution:")
	for class_name, count in pd.Series(y).value_counts().sort_index().items():
		print(f"    {class_name}: {count}")


	# Model definition og træning
	from tensorflow.keras.models import Sequential
	from tensorflow.keras.layers import Dense, Dropout
	from tensorflow.keras.optimizers import Adam
	from tensorflow.keras.callbacks import EarlyStopping

	model = Sequential([
		Dense(128, activation='relu', input_shape=(300,)),
		Dense(64, activation='relu'),
		Dense(32, activation='relu'),
		Dense(8, activation='softmax')
	])
	
	model.compile(
		optimizer=Adam(learning_rate=0.001),
		loss='sparse_categorical_crossentropy',
		metrics=['accuracy']
	)

	# Early stopping callback for at undgå overfitting
	early_stopping = EarlyStopping(monitor='val_loss', patience=20, restore_best_weights=True)

	# Træn modellen
	model.fit(X_train, y_train, epochs=100, batch_size=16, validation_split=0.2, verbose=1, callbacks=[early_stopping])

	# Evaluer på test-data
	loss, accuracy = model.evaluate(X_test, y_test)
	print(f"Test accuracy: {accuracy:.2%}")
	
	# Confusion matrix
	from sklearn.metrics import confusion_matrix, classification_report
	y_pred = model.predict(X_test, verbose=0)
	y_pred_classes = np.argmax(y_pred, axis=1)
	
	cm = confusion_matrix(y_test, y_pred_classes)
	print("\nConfusion Matrix:")
	print(cm)
	
	print("\nClassification Report:")
	print(classification_report(y_test, y_pred_classes, target_names=le.classes_))
	
	# Gem modellen
	model.save("neural_model1.h5")
	print("Model saved to neural_model1.h5")


if __name__ == "__main__":
	main()