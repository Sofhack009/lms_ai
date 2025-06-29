import sys
from pathlib import Path

project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))                      
sys.path.insert(0, str(project_root / "backend" / "app"))
sys.path.insert(0, str(project_root / "backend" / "utils"))
sys.path.insert(0, str(project_root / "backend" / "models"))