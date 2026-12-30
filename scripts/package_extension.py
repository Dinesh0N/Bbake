"""Package Bbake as a Blender 5.3 Extension zip archive (platform-aware)."""

from __future__ import annotations

import argparse
import pathlib
import platform
import re
import sys
import tomllib
import zipfile

ROOT = pathlib.Path(__file__).resolve().parent.parent


def detect_platform() -> str:
    machine = platform.machine().lower()
    if sys.platform.startswith("linux"):
        return "linux-arm64" if "aarch64" in machine or "arm64" in machine else "linux-x64"
    if sys.platform == "win32":
        return "windows-arm64" if "arm" in machine else "windows-x64"
    if sys.platform == "darwin":
        return "macos-arm64" if "arm" in machine else "macos-x64"
    return f"{sys.platform}-{machine}"


def read_manifest_version(manifest_path: pathlib.Path) -> str:
    data = tomllib.loads(manifest_path.read_text(encoding="utf-8"))
    return str(data["version"])


def render_platform_manifest(manifest_text: str, plat: str) -> str:
    updated, count = re.subn(
        r'^platforms\s*=\s*\[[^\]]*\]',
        f'platforms = ["{plat}"]',
        manifest_text,
        count=1,
        flags=re.MULTILINE,
    )
    if count == 0:
        updated = manifest_text.rstrip() + f'\nplatforms = ["{plat}"]\n'
    return updated


def main() -> None:
    parser = argparse.ArgumentParser(description="Package Bbake Blender 5.3 extension zip.")
    parser.add_argument("--platform", default="", help="Target Blender platform tag (e.g. linux-x64)")
    parser.add_argument("--version", default="", help="Override version from blender_manifest.toml")
    parser.add_argument("--out-dir", default="", help="Output directory (default: dist/)")
    parser.add_argument("--all-platforms", action="store_true", help="Keep all platforms in manifest")
    args = parser.parse_args()

    manifest_path = ROOT / "blender_manifest.toml"
    version = args.version or read_manifest_version(manifest_path)
    plat = args.platform or detect_platform()
    out_dir = pathlib.Path(args.out_dir) if args.out_dir else (ROOT / "dist")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_zip = out_dir / f"bbake-{version}-{plat}.zip"

    lib_dir = ROOT / "bbake" / "lib"
    native_bins = list(lib_dir.glob("_bbake_native*"))
    if not native_bins:
        raise FileNotFoundError(f"No compiled _bbake_native binary found in {lib_dir}")

    manifest_text = manifest_path.read_text(encoding="utf-8")
    if not args.all_platforms:
        manifest_text = render_platform_manifest(manifest_text, plat)

    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("blender_manifest.toml", manifest_text)
        for path in sorted((ROOT / "bbake").rglob("*")):
            if path.is_dir() or "__pycache__" in path.parts or path.suffix == ".pyc":
                continue
            arcname = path.relative_to(ROOT / "bbake").as_posix()
            zf.write(path, arcname)

    with zipfile.ZipFile(out_zip, "r") as zf:
        bad = zf.testzip()
        if bad is not None:
            raise RuntimeError(f"Corrupt zip entry: {bad}")
        count = len(zf.namelist())

    print(f"Packaged Blender 5.3 extension: {out_zip} ({out_zip.stat().st_size:,} bytes, {count} entries)")


if __name__ == "__main__":
    main()
