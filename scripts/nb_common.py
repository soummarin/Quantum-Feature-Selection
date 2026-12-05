SETUP = '''
import sys, pathlib, warnings
ROOT = pathlib.Path.cwd().resolve().parent if pathlib.Path.cwd().name == "notebooks" else pathlib.Path.cwd().resolve()
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from src import visualization as viz
pd.set_option("display.width", 170); pd.set_option("display.max_columns", 40)
SEED = 42          # master seed: split, pool, QUBO, QAOA restarts
TABLES = viz.TABLE_DIR
'''
