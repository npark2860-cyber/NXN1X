"""Install the optional NXN1X phone connection host from the official SnapRYU 1.1 ARM64 ZIP."""

import argparse
import hashlib
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile


RELEASE_BIN = Path(__file__).resolve().parents[1] / "build" / "release" / "bin"
PACKAGE = "SnapRYU-1.1-Windows-ARM64/"
ARCHIVE_SHA256 = "d6f8bbe287335ec3265cfb3d6d419fbb885e71615b4483633bef963151dba00a"
HOST_SHA256 = "a5562c44a9ca4cc92c3cdfdb81af8e63001c95b4ec746d9e6cb9c8142e91fa4c"
LAUNCHER = b'@echo off\r\nsetlocal\r\nset "NXN1X_GO_MODE=1"\r\nstart "" "%~dp0NXN1X.exe"\r\n'


def install(archive_path: Path, bin_dir: Path) -> None:
    if not (bin_dir / "NXN1X.exe").is_file():
        raise ValueError(f"NXN1X.exe is missing from {bin_dir}")

    with archive_path.open("rb") as package:
        if hashlib.file_digest(package, "sha256").hexdigest() != ARCHIVE_SHA256:
            raise ValueError("Expected the official SnapRYU 1.1 Windows ARM64 release archive.")
        with ZipFile(package) as archive:
            host = archive.read(PACKAGE + "snapryu_go_host.dll")
            if hashlib.sha256(host).hexdigest() != HOST_SHA256:
                raise ValueError("The Go host DLL does not match the release manifest.")
            notices = ["LICENSE", "CEMU-LICENSE.txt"]
            notices.extend(
                item.filename.removeprefix(PACKAGE)
                for item in archive.infolist()
                if item.filename.startswith(PACKAGE + "HOST-LICENSES/") and not item.is_dir()
            )
            files = {Path("go-host-licenses") / name: archive.read(PACKAGE + name) for name in notices}

    files[Path("NXN1X-Go.cmd")] = LAUNCHER
    files[Path("nxn1x_go_host.dll")] = host
    with TemporaryDirectory(dir=bin_dir) as scratch:
        for name, data in files.items():
            target = bin_dir / name
            if target.is_file() and target.read_bytes() == data:
                continue
            staged = Path(scratch) / name
            staged.parent.mkdir(parents=True, exist_ok=True)
            staged.write_bytes(data)
            target.parent.mkdir(parents=True, exist_ok=True)
            os.replace(staged, target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="SnapRYU-1.1-Windows-ARM64.zip")
    parser.add_argument("--bin-dir", type=Path, default=RELEASE_BIN, help="Directory containing NXN1X.exe")
    args = parser.parse_args()
    try:
        install(args.archive, args.bin_dir)
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")
    print(args.bin_dir.resolve() / "NXN1X-Go.cmd")
