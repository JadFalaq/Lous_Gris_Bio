"""Téléchargement des données RÉELLES ouvertes de l'application énergie.

Sources (voir le rapport de phase 1) :

1. PVGIS 5.3 (Commission européenne, JRC), outil ``seriescalc`` :
   production PV horaire estimée (1 kWc, c-Si, pertes 14 %, inclinaison et
   azimut optimaux calculés par PVGIS) à Casablanca, 2011-2014.
   ESTIMATIONS SATELLITAIRES (PVGIS-SARAH3), horodatages en UTC.
   Documentation : https://joint-research-centre.ec.europa.eu/
   photovoltaic-geographical-information-system-pvgis/getting-started-pvgis/
   api-non-interactive-service_en

2. « SmartMeter Energy Consumption Data in London Households »
   (UK Power Networks, Low Carbon London, London Datastore, CC BY 4.0) :
   kWh par demi-heure, 5 567 foyers, nov. 2011 - fév. 2014.
   Sous-ensemble officiel : les 10 premières parties (``LCL-June2015v2_0`` à
   ``_9``) de l'archive « Partitioned LCL Data.zip » (168 parties d'un
   million de lignes), extraites par requêtes HTTP Range sans télécharger
   les 796 Mo de l'archive ; chaque partie est vérifiée par le CRC32 du
   répertoire central de l'archive officielle, puis enregistrée en .csv.gz
   (gzip déterministe, mtime = 0).

Idempotent : un fichier déjà présent n'est pas retéléchargé. Affiche, pour
chaque fichier, l'adresse, la taille et le sha256 ; écrit
``data/energy/MANIFEST.json``.

Usage : .venv/bin/python -B scripts/fetch_energy_data.py
"""

from __future__ import annotations

import gzip
import hashlib
import json
import struct
import sys
import time
import urllib.parse
import urllib.request
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "energy"
UA = "Mozilla/5.0 (compatible; generic-research-client/1.0)"

# ------------------------------------------------------------------ PVGIS
PVGIS_API = "https://re.jrc.ec.europa.eu/api/v5_3/seriescalc"
CASABLANCA_LAT = 33.5883   # GeoNames 2553604 : 33.58831 N
CASABLANCA_LON = -7.6114   # GeoNames 2553604 : 7.61138 W
PVGIS_PARAMS = {
    "lat": CASABLANCA_LAT,
    "lon": CASABLANCA_LON,
    "raddatabase": "PVGIS-SARAH3",
    "startyear": 2011,
    "endyear": 2014,
    "pvcalculation": 1,
    "peakpower": 1,          # kWc
    "loss": 14,              # % (valeur proposée par défaut dans l'interface PVGIS)
    "pvtechchoice": "crystSi",
    "mountingplace": "free",
    "optimalangles": 1,      # inclinaison ET azimut optimaux calculés par PVGIS
    "usehorizon": 1,
    "outputformat": "json",
}
PVGIS_FILE = DATA / "pvgis" / "pvgis_casablanca_2011_2014_1kWp.json"

# ------------------------------------------------------------------ LCL
LCL_ZIP_URL = ("https://data.london.gov.uk/download/vqm0d/"
               "04feba67-f1a3-4563-98d0-f3071e3d56d1/Partitioned%20LCL%20Data.zip")
LCL_PARTS = list(range(10))   # parties officielles _0 à _9
LCL_DIR = DATA / "lcl"


def _get(url: str, rng: tuple[int, int] | None = None, tries: int = 4) -> bytes:
    headers = {"User-Agent": UA}
    if rng is not None:
        headers["Range"] = f"bytes={rng[0]}-{rng[1]}"
    last = None
    for k in range(tries):
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=120) as r:
                data = r.read()
                if rng is not None and r.status != 206:
                    raise RuntimeError(f"le serveur n'a pas honoré Range (statut {r.status})")
                return data
        except Exception as e:  # noqa: BLE001 - on réessaie puis on remonte l'erreur
            last = e
            time.sleep(2 * (k + 1))
    raise RuntimeError(f"échec du téléchargement {url} : {last}")


def _content_length(url: str) -> int:
    req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=60) as r:
        return int(r.headers["Content-Length"])


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch_pvgis() -> dict:
    url = PVGIS_API + "?" + urllib.parse.urlencode(PVGIS_PARAMS)
    if not PVGIS_FILE.exists():
        PVGIS_FILE.parent.mkdir(parents=True, exist_ok=True)
        data = _get(url)
        json.loads(data)  # doit être un JSON valide (sinon message d'erreur PVGIS)
        PVGIS_FILE.write_bytes(data)
        status = "téléchargé"
    else:
        status = "déjà présent"
    return {"source": "PVGIS 5.3 seriescalc", "url": url, "file": str(PVGIS_FILE.relative_to(ROOT)),
            "status": status, "size": PVGIS_FILE.stat().st_size, "sha256": sha256(PVGIS_FILE)}


def _zip_directory(url: str) -> dict[str, tuple]:
    """Lit le répertoire central de l'archive distante (requêtes Range)."""
    total = _content_length(url)
    tail = _get(url, (max(0, total - 65_557), total - 1))
    i = tail.rfind(b"PK\x05\x06")
    if i < 0:
        raise RuntimeError("fin du répertoire central introuvable")
    n, cd_size, cd_off = struct.unpack("<HII", tail[i + 10:i + 20])
    cd = _get(url, (cd_off, cd_off + cd_size - 1))
    out, p = {}, 0
    for _ in range(n):
        (_sig, _vm, _vn, _fl, meth, _tm, _dt, crc, csize, usize, nl, el, cl,
         _dn, _ia, _ea, loff) = struct.unpack("<IHHHHHHIIIHHHHHII", cd[p:p + 46])
        name = cd[p + 46:p + 46 + nl].decode()
        out[name] = (meth, crc, csize, usize, loff)
        p += 46 + nl + el + cl
    return out


def fetch_lcl() -> list[dict]:
    LCL_DIR.mkdir(parents=True, exist_ok=True)
    rows, directory = [], None
    for k in LCL_PARTS:
        member = f"Small LCL Data/LCL-June2015v2_{k}.csv"
        dest = LCL_DIR / f"LCL-June2015v2_{k}.csv.gz"
        info = {"source": "LCL Partitioned (London Datastore)", "url": LCL_ZIP_URL,
                "member": member, "file": str(dest.relative_to(ROOT))}
        if not dest.exists():
            if directory is None:
                directory = _zip_directory(LCL_ZIP_URL)
            meth, crc, csize, usize, loff = directory[member]
            if meth != 8:
                raise RuntimeError(f"{member} : méthode de compression {meth} non gérée")
            head = _get(LCL_ZIP_URL, (loff, loff + 29))
            nl, el = struct.unpack("<HH", head[26:30])
            start = loff + 30 + nl + el
            comp = _get(LCL_ZIP_URL, (start, start + csize - 1))
            raw = zlib.decompress(comp, -15)
            if len(raw) != usize or zlib.crc32(raw) != crc:
                raise RuntimeError(f"{member} : taille ou CRC32 différent de l'archive officielle")
            tmp = dest.with_suffix(".tmp")
            with open(tmp, "wb") as f, gzip.GzipFile(fileobj=f, mode="wb", mtime=0, filename="") as g:
                g.write(raw)
            tmp.replace(dest)
            info.update(status="téléchargé", crc32_officiel=f"{crc:08x}", taille_csv=usize)
        else:
            info.update(status="déjà présent")
        with gzip.open(dest, "rb") as g:
            raw = g.read()
        info.update(size=dest.stat().st_size, sha256=sha256(dest),
                    sha256_csv=hashlib.sha256(raw).hexdigest(),
                    crc32_csv=f"{zlib.crc32(raw):08x}", taille_csv=len(raw))
        rows.append(info)
    return rows


def main() -> int:
    DATA.mkdir(parents=True, exist_ok=True)
    entries = [fetch_pvgis()] + fetch_lcl()
    for e in entries:
        print(f"[{e['status']}] {e['file']}")
        print(f"    adresse : {e['url']}" + (f"  (membre {e['member']})" if "member" in e else ""))
        print(f"    taille  : {e['size']} octets   sha256 : {e['sha256']}")
        if "sha256_csv" in e:
            print(f"    CSV décompressé : {e['taille_csv']} octets, CRC32 {e['crc32_csv']}, "
                  f"sha256 {e['sha256_csv']}")
    (DATA / "MANIFEST.json").write_text(json.dumps(entries, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
