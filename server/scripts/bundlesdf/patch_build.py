"""Compatibility fixes for Ubuntu 22/PCL 1.12/Python 3.11; no algorithm changes."""
from pathlib import Path
import sys


def apply(root):
    root = Path(root)
    for relative in ("src/Frame.cpp", "src/Utils.cpp", "src/Utils.h"):
        path = root / "BundleTrack" / relative
        text = path.read_text()
        # These upstream files use boost pointers exclusively for pcl::PointCloud.
        text = text.replace("boost::shared_ptr<pcl::PointCloud", "std::shared_ptr<pcl::PointCloud")
        text = text.replace("boost::make_shared<pcl::PointCloud", "std::make_shared<pcl::PointCloud")
        text = text.replace("boost::make_shared<PointCloudRGBNormal>", "std::make_shared<PointCloudRGBNormal>")
        if "boost::shared_ptr" in text or "boost::make_shared" in text:
            raise ValueError(f"unreviewed boost pointer use in {relative}")
        path.write_text(text)
    path = root / "BundleTrack/CMakeLists.txt"
    text = path.read_text()
    text = text.replace('${PYTHON_INCLUDE_DIRS}', '${PYTHON_INCLUDE_DIRS}\n    ${pybind11_INCLUDE_DIRS}')
    path.write_text(text)
    path = root / "BundleTrack/src/FeatureManager.cpp"
    text = path.read_text()
    include = '#include <pcl/common/geometry.h>'
    if include not in text:
        text = text.replace('#include "FeatureManager.h"', '#include "FeatureManager.h"\n' + include)
    path.write_text(text)


if __name__ == "__main__":
    apply(sys.argv[1])
