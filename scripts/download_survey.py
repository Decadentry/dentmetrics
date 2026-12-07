"""Download the open survey data of Ramani et al. (Int Dent J 2026) from Zenodo.

Data: Ramani R, Jones B, Chaurasia A, Khazaei Y, Schwärzler J, Uribe S, Schwendicke F, Tichy A.
"Knowledge and awareness of Performance Metrics in Dental Image Analysis: A Cross-Sectional Survey of
Researchers and Clinicians" (dataset, v1.0). Zenodo, 2025. doi:10.5281/zenodo.18111904.
Licence: Creative Commons Attribution 4.0 International (CC BY 4.0). The file is saved to data/ and is
not redistributed with this repository; please cite the dataset and the article (doi:10.1016/j.identj.2026.109566).
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import urllib.request
from pathlib import Path

URL = "https://zenodo.org/api/records/18111904/files/P6_metrics_survey_data_records_RR_01.01.26.xlsx/content"
SHA256 = "af736dfa40f8c6b1f151246cfd513e79031ef98c06711881d64d9e3395a4e04f"


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--out", default=str(Path(__file__).resolve().parents[1] / "data" / "survey.xlsx"))
    a = p.parse_args(argv)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    print("Dataset licence: CC BY 4.0 (Ramani et al., Zenodo doi:10.5281/zenodo.18111904). Please cite it.")
    with urllib.request.urlopen(URL, timeout=60) as r:  # noqa: S310 - fixed https URL
        data = r.read()
    digest = hashlib.sha256(data).hexdigest()
    if digest != SHA256:
        print(f"warning: SHA-256 {digest} differs from the version used for the published results ({SHA256})", file=sys.stderr)
    out.write_bytes(data)
    print(f"saved {out} ({len(data)} bytes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
