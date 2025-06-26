import sys
from pathlib import Path

project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))                      # e.g., /home/user/project
sys.path.insert(0, str(project_root / "backend" / "app"))  # for 'app.*' imports if needed
sys.path.insert(0, str(project_root / "backend" / "utils"))  # for
sys.path.insert(0, str(project_root / "backend" / "models"))  # for