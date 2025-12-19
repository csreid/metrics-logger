import sqlite3
import numpy as np
from pathlib import Path
import json
import time
from typing import Optional, Union, Dict, Any
import matplotlib.figure

from sql import queries


class ExperimentLogger:
	def __init__(self, run_id: str, base_dir: str = ".experiments"):
		self.run_id = run_id
		self.base_dir = Path(base_dir)
		self.run_dir = self.base_dir / run_id
		self.db_path = self.base_dir / "runs.db"

		# Create directories
		self.base_dir.mkdir(exist_ok=True)
		self.run_dir.mkdir(exist_ok=True)

		# Initialize database
		self._init_db()

	def _init_db(self):
		"""Create tables if they don't exist"""
		conn = sqlite3.connect(self.db_path)
		cursor = conn.cursor()

		cursor.execute(queries.CREATE_SCALARS_TABLE)

		cursor.execute(queries.CREATE_ARRAYS_TABLE)

		# Indices for common queries
		cursor.execute(queries.CREATE_SCALARS_INDEX)
		cursor.execute(queries.CREATE_ARRAYS_INDEX)

		conn.commit()
		conn.close()

	def scalar(self, name: str, value: float, step: int):
		"""Log a single scalar value"""
		conn = sqlite3.connect(self.db_path)
		cursor = conn.cursor()

		cursor.execute(
			"""
            INSERT OR REPLACE INTO scalars 
            (run_id, step, timestamp, name, value)
            VALUES (?, ?, ?, ?, ?)
        """,
			(self.run_id, step, time.time(), name, value),
		)

		conn.commit()
		conn.close()

	def scalars(self, name_value_dict: Dict[str, float], step: int):
		"""Log multiple scalars at once"""
		conn = sqlite3.connect(self.db_path)
		cursor = conn.cursor()

		timestamp = time.time()
		cursor.executemany(
			"""
            INSERT OR REPLACE INTO scalars 
            (run_id, step, timestamp, name, value)
            VALUES (?, ?, ?, ?, ?)
        """,
			[
				(self.run_id, step, timestamp, name, value)
				for name, value in name_value_dict.items()
			],
		)

		conn.commit()
		conn.close()

	def _save_array(
		self, name: str, array: np.ndarray, step: int, semantic_type: str
	):
		"""Internal method to save array and log metadata"""
		# Convert to numpy if needed (handles torch tensors, etc)
		if not isinstance(array, np.ndarray):
			if hasattr(array, "cpu"):  # torch tensor
				array = array.detach().cpu().numpy()
			else:
				array = np.array(array)

		# Generate filename
		filename = f"step_{step:06d}_{name}_{semantic_type}.npy"
		file_path = self.run_dir / filename

		# Save array
		np.save(file_path, array)

		# Log metadata
		conn = sqlite3.connect(self.db_path)
		cursor = conn.cursor()

		cursor.execute(
			"""
            INSERT OR REPLACE INTO arrays 
            (run_id, step, timestamp, name, shape, dtype, semantic_type, file_path)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """,
			(
				self.run_id,
				step,
				time.time(),
				name,
				json.dumps(list(array.shape)),
				str(array.dtype),
				semantic_type,
				str(file_path.relative_to(self.base_dir)),
			),
		)

		conn.commit()
		conn.close()

	def image(self, name: str, img: np.ndarray, step: int):
		"""Log an image (HxWxC or CxHxW)"""
		self._save_array(name, img, step, "image")

	def images(self, name: str, imgs: np.ndarray, step: int):
		"""Log multiple images (BxCxHxW or BxHxWxC)"""
		self._save_array(name, imgs, step, "images")

	def video(self, name: str, vid: np.ndarray, step: int):
		"""Log a video (TxCxHxW or Tx HxWxC)"""
		self._save_array(name, vid, step, "video")

	def videos(self, name: str, vids: np.ndarray, step: int):
		"""Log multiple videos (BxTxCxHxW, etc)"""
		self._save_array(name, vids, step, "videos")

	def tensor(
		self,
		name: str,
		tensor: np.ndarray,
		step: int,
		semantic_type: str = "tensor",
	):
		"""Log an arbitrary tensor (embeddings, weights, etc)"""
		self._save_array(name, tensor, step, semantic_type)

	def figure(self, name: str, fig: matplotlib.figure.Figure, step: int):
		"""Log a matplotlib figure by rendering to numpy array"""
		# Render figure to numpy array
		fig.canvas.draw()

		# Get the RGBA buffer
		buf = np.frombuffer(fig.canvas.tostring_rgb(), dtype=np.uint8)
		w, h = fig.canvas.get_width_height()
		img = buf.reshape(h, w, 3)

		self._save_array(name, img, step, "figure")
