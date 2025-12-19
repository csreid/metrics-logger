CREATE_SCALARS_TABLE="""
		CREATE TABLE IF NOT EXISTS scalars (
				run_id TEXT,
				step INTEGER,
				timestamp REAL,
				name TEXT,
				value REAL,
				PRIMARY KEY (run_id, step, name)
		)
"""

CREATE_ARRAYS_TABLE="""
		CREATE TABLE IF NOT EXISTS arrays (
				run_id TEXT,
				step INTEGER,
				timestamp REAL,
				name TEXT,
				shape TEXT,
				dtype TEXT,
				semantic_type TEXT,
				file_path TEXT,
				PRIMARY KEY (run_id, step, name)
		)
"""

CREATE_SCALARS_INDEX="""
	CREATE INDEX IF NOT EXISTS idx_scalars_run_step
	ON scalars(run_id, step)
"""

CREATE_ARRAYS_INDEX="""
	CREATE INDEX IF NOT EXISTS idx_arrays_run_step 
	ON arrays(run_id, step)
"""
