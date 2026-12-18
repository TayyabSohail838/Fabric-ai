from pathlib import Path
from PIL import Image

root = Path(__file__).resolve().parent.parent
source = root / 'real_greige_samples/IMG_7289_2026-12-17/frames_unreviewed/frame_020.jpg'
output = root / '.playwright-test/crops'
output.mkdir(parents=True, exist_ok=True)
with Image.open(source) as image:
    image.crop((600, 0, 1900, 1300)).save(output / 'opening_frame020.jpg', quality=94)
    image.crop((660, 450, 916, 706)).save(output / 'opening_edge_frame020.jpg', quality=94)
    image.crop((500, 1800, 1800, 3100)).save(output / 'plain_frame020.jpg', quality=94)
