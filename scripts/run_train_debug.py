import sys
import traceback
from pathlib import Path

root_dir = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(root_dir))

out_err_path = root_dir / 'results' / 'training' / 'train_error.txt'
out_err_path.parent.mkdir(parents=True, exist_ok=True)

try:
    from scripts.train import main
    main()
except Exception as e:
    with open(out_err_path, 'w') as f:
        f.write(traceback.format_exc())
    print("Caught error during training:", e)
    traceback.print_exc()
