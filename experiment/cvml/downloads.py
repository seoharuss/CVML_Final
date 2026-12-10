import shutil
import tarfile
import tempfile
import time
import urllib.request
from pathlib import Path, PurePosixPath

from .common import digest_file, write_json


def download(url, destination, *, expected=None, algorithm="sha256", offline=False):
    """Verified archive reuse; failed transfers cannot become completed files."""
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    receipt = destination.with_name(destination.name + ".receipt.json")
    if destination.exists():
        actual = digest_file(destination, algorithm)
        if expected is not None and actual != expected:
            raise ValueError(f"캐시 체크섬 불일치: {destination}. 파일을 별도 보관 후 다시 실행하세요.")
        if expected is None:
            import json
            if not receipt.exists():
                raise ValueError(f"출처 기록이 없는 캐시입니다: {destination}")
            previous = json.loads(receipt.read_text(encoding="utf-8"))
            if previous["url"] != url or previous["sha256"] != digest_file(destination):
                raise ValueError(f"캐시 출처/해시 불일치: {destination}")
        print(f"검증된 캐시 재사용: {destination.name}", flush=True)
    else:
        if offline:
            raise FileNotFoundError(f"오프라인 캐시 없음: {destination}")
        partial = destination.with_name(destination.name + ".part")
        for attempt in range(1, 4):
            try:
                print(f"다운로드 {attempt}/3: {url}", flush=True)
                request = urllib.request.Request(url, headers={"User-Agent": "CVML-experiment/0.1"})
                with urllib.request.urlopen(request, timeout=60) as response, partial.open("wb") as out:
                    total = int(response.headers.get("Content-Length", 0))
                    received = 0
                    next_notice = 64 * 1024 * 1024
                    while block := response.read(1024 * 1024):
                        out.write(block)
                        received += len(block)
                        if received >= next_notice:
                            print(f"  {received / 2**20:.0f} MiB 수신", flush=True)
                            next_notice += 64 * 1024 * 1024
                    if received == 0 or (total and received != total):
                        raise OSError(f"다운로드 길이 불일치: {received}/{total}")
                actual = digest_file(partial, algorithm)
                if expected is not None and actual != expected:
                    raise ValueError(f"다운로드 체크섬 불일치: {destination.name}")
                partial.replace(destination)
                break
            except (OSError, ValueError):
                if attempt == 3:
                    raise
                time.sleep(attempt)
    provenance = {"url": url, "filename": destination.name,
                  "bytes": destination.stat().st_size, "sha256": digest_file(destination),
                  "expected_checksum": expected, "checksum_algorithm": algorithm,
                  "published_checksum_verified": expected is not None}
    write_json(receipt, provenance)
    return provenance


def safe_extract(archive, destination):
    """Reject traversal, links and device entries, including unsafe unused members."""
    destination = Path(destination).resolve()
    destination.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive, "r:*") as tar:
        members = tar.getmembers()
        total = 0
        for member in members:
            name = PurePosixPath(member.name)
            if name.is_absolute() or ".." in name.parts or "\\" in member.name:
                raise ValueError(f"안전하지 않은 archive 경로: {member.name}")
            if not (member.isdir() or member.isfile()):
                raise ValueError(f"archive 링크/특수 파일은 허용하지 않습니다: {member.name}")
            if not (destination / str(name)).resolve().is_relative_to(destination):
                raise ValueError("archive 경로가 대상 디렉토리를 벗어납니다.")
            total += member.size
        if total > 30 * 2**30 or len(members) > 100000:
            raise ValueError("예상보다 큰 archive입니다.")
        for member in members:
            target = destination / member.name
            if member.isdir():
                target.mkdir(parents=True, exist_ok=True)
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                with tar.extractfile(member) as source, target.open("wb") as output:
                    shutil.copyfileobj(source, output)


def install_component(archive, target, archive_folder, provenance):
    """Install only into a new target; never merge into an existing dataset."""
    target = Path(target)
    marker = target.parent / ("." + target.name + ".source.json")
    if target.exists():
        import json
        if not marker.exists() or json.loads(marker.read_text())["sha256"] != provenance["sha256"]:
            raise ValueError(f"기존 데이터의 출처를 확인할 수 없습니다: {target}. "
                             "직접 준비한 데이터는 --offline으로 검사하세요.")
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".extract-", dir=target.parent) as temporary:
        stage = Path(temporary)
        safe_extract(archive, stage)
        source = stage / archive_folder
        if not source.is_dir():
            raise ValueError(f"archive에 예상 폴더가 없습니다: {archive_folder}")
        source.rename(target)
    write_json(marker, provenance)
