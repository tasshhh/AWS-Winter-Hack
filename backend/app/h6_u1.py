"""Original H4 + U1 only. Standard library. Caller verifies actual ETA provenance."""
from array import array
from bisect import bisect_right
from hashlib import sha256
from math import isfinite
from pathlib import Path
import sys

H4 = 'fe262467bc763770b7e58019a7baf91f545353b569346d51021af1b66d170428'
ASSET = '209605489a5a5596bc34d10304685122f52e82dca3707208656208a17dcb2390'
EDGES = (30,60,120,240,480)
COUNTS = (113800,111431,145120,134454,94914,78026)
BOUNDS = (0,113800,225231,370351,504805,599719,677745)

def _q(a, start, n, p):
    pos=(n-1)*p
    j=int(pos)
    x,y=a[start+j],a[start+j+1]
    return x+(y-x)*(pos-j)

class U1:
    def __init__(self, path, h4_manifest_sha256):
        if h4_manifest_sha256 != H4:
            raise ValueError('H6 requires original H4 identity')
        with Path(path).open('rb') as f:
            raw=f.read(5421961)
        if len(raw)!=5421960 or sha256(raw).hexdigest()!=ASSET:
            raise ValueError('Invalid U1 asset')
        a=array('d')
        if a.itemsize!=8:
            raise ValueError('float64 required')
        a.frombytes(raw)
        if sys.byteorder!='little':
            a.byteswap()
        self._a=a
        self._intervals=tuple((_q(a,s,n,.1),_q(a,s,n,.9)) for s,n in zip(BOUNDS,COUNTS))

    @staticmethod
    def bucket(duration_min):
        if isinstance(duration_min,bool) or not isfinite(duration_min) or duration_min<0:
            raise ValueError('Invalid scheduled duration')
        return bisect_right(EDGES,duration_min)

    def offsets(self, duration_min):
        """Return signed q10, q90 in minutes relative to H4 ETA."""
        return self._intervals[self.bucket(duration_min)]

    def counts(self, duration_min, margin_min):
        """Return strict exceedances and denominator, retaining ties as safe."""
        if isinstance(margin_min,bool) or not isfinite(margin_min):
            raise ValueError('Invalid margin')
        i=self.bucket(duration_min)
        lo,hi=BOUNDS[i:i+2]
        return hi-bisect_right(self._a,margin_min,lo,hi),hi-lo

    def probability(self, duration_min, margin_min):
        """Return fraction in [0,1]. Multiply by 100 once for backend policy."""
        k,n=self.counts(duration_min,margin_min)
        return k/n
