"""100 m wind chunks (ARCO-ERA5, public) for SFNO's development starts.

SFNO needs 100 m u and v wind as inputs. The development initial-condition set (weather/ic13_dev1718) is fetched without
them, because Pangu-Weather does not use them; this script adds the chunks for the starts SFNO's one-year development
rollouts begin from. Chunks are stored byte-for-byte as served, named <variable>__<hour index>.0.0, where the hour
index counts hours since 1900-01-01 00Z (the ARCO-ERA5 time axis).

  python fetch_w100.py --out DATA/weather/sfno_w100_dev/arco [--times 2017010100,2018010100]
"""
import argparse
import datetime as dt
import hashlib
import subprocess
from pathlib import Path

ARCO = 'https://storage.googleapis.com/gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3'
VARS = ['100m_u_component_of_wind', '100m_v_component_of_wind']
T0 = dt.datetime(1900, 1, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--times', default='2017010100,2018010100', help='comma list of YYYYmmddHH')
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for s in a.times.split(','):
        t = dt.datetime.strptime(s, '%Y%m%d%H')
        idx = int((t - T0).total_seconds() // 3600)
        for v in VARS:
            f = out / f'{v}__{idx}.0.0'
            if f.exists() and f.stat().st_size > 0:
                continue
            part = f.with_suffix(f.suffix + '.part')
            subprocess.run(['curl', '-s', '--fail', '-m', '600', '--retry', '5', '-o', str(part), f'{ARCO}/{v}/{idx}.0.0'],
                           check=True)
            part.replace(f)
            print(f.name, f.stat().st_size, flush=True)
    sums = ''.join(f'{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}\n' for p in sorted(out.glob('*__*.0.0')))
    (out.parent / 'SHA256SUMS').write_text(sums)
    (out.parent / 'README').write_text(f'100 m wind chunks from {ARCO} (hour index since 1900-01-01 00Z)\n')


if __name__ == '__main__':
    main()
