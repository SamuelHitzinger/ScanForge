"""Fetch pinned source archives inside the disposable image; no host git edits."""
import io
from pathlib import Path
import tarfile
import urllib.request


def extract(url, destination):
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(url, timeout=120) as response:
        data = response.read()
    with tarfile.open(fileobj=io.BytesIO(data), mode='r:gz') as archive:
        for member in archive.getmembers():
            parts = Path(member.name).parts[1:]
            if not parts:
                continue
            target = destination.joinpath(*parts).resolve()
            if not target.is_relative_to(destination.resolve()) or member.issym() or member.islnk():
                raise ValueError('Unsafe archive member')
            if member.isdir():
                target.mkdir(parents=True, exist_ok=True)
            elif member.isfile():
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(archive.extractfile(member).read())


if __name__ == '__main__':
    extract('https://codeload.github.com/hbb1/2d-gaussian-splatting/tar.gz/f3e3b9fa67bbd1c75e05167ff37391d8dab2a678', '/opt/2dgs')
    extract('https://codeload.github.com/hbb1/diff-surfel-rasterization/tar.gz/e0ed0207b3e0669960cfad70852200a4a5847f61', '/opt/2dgs/submodules/diff-surfel-rasterization')
    extract('https://gitlab.inria.fr/bkerbl/simple-knn/-/archive/f155ec04131cb579f53443a06879d37115f4612f/simple-knn-f155ec04131cb579f53443a06879d37115f4612f.tar.gz', '/opt/2dgs/submodules/simple-knn')
    extract('https://codeload.github.com/g-truc/glm/tar.gz/0.9.9.8', '/opt/2dgs/submodules/diff-surfel-rasterization/third_party/glm')
