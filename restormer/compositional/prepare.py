"""Download just the clean DIV2K samples needed for the pilot (pip install remotezip)."""

from argparse import ArgumentParser
from pathlib import Path

from remotezip import RemoteZip


def fetch(root, split, start, count):
    folder = f"DIV2K_{split}_HR"
    destination = root / folder
    destination.mkdir(parents=True, exist_ok=True)
    missing = [destination / f"{i:04d}.png" for i in range(start, start + count)]
    missing = [path for path in missing if not path.exists()]
    if not missing:
        return
    url = f"https://data.vision.ee.ethz.ch/cvl/DIV2K/{folder}.zip"
    with RemoteZip(url, timeout=90) as archive:
        for path in missing:
            # Read the whole member and verify its zip CRC before writing it.
            payload = archive.read(f"{folder}/{path.name}")
            with path.open("xb") as out:
                out.write(payload)
            print(path, flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("datasets/DIV2K"))
    parser.add_argument("--train", type=int, default=12)
    parser.add_argument("--valid", type=int, default=6)
    args = parser.parse_args()
    if not (0 <= args.train <= 800 and 0 <= args.valid <= 100):
        parser.error("DIV2K has 800 train and 100 validation images")
    fetch(args.root, "train", 1, args.train)
    fetch(args.root, "valid", 801, args.valid)
