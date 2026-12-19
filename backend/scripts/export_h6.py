"""Offline only. Run with Python + NumPy against original local/h6_v1."""
from pathlib import Path
from hashlib import sha256
import json, sys
import numpy as np
from io import BytesIO

def check(ok, msg):
    if not ok:
        raise ValueError(msg)

def main(root, dest):
    def read(rel, expected):
        data=(root/rel).read_bytes()
        check(sha256(data).hexdigest()==expected, rel+' digest mismatch')
        return data
    manifest=json.loads(read('manifest.json','07117b3d6b10b4edd7f3791cbffe4ab1398e62ec526f67f8330acd6708e37058'))
    check(manifest['input_provenance']['h4_manifest']['sha256']=='fe262467bc763770b7e58019a7baf91f545353b569346d51021af1b66d170428','wrong H4')
    meta=json.loads(read('calibrated_u1/u1_distribution_metadata.json','72cff2a37edaf56de32df6d6fe63388b807826cfff3da72bb54753508025ef3e'))
    check(meta['metadata']['duration_edges']==[30,60,120,240,480],'wrong edges')
    payload=read('calibrated_u1/u1_empirical_distributions.npz','4609b5bb77b9b019aa86f8afb57877c94a9a4807814e3b9779ed3dc73d3f8bbb')
    with np.load(BytesIO(payload),allow_pickle=False) as src:
        arrays=[]
        for i,n in enumerate((113800,111431,145120,134454,94914,78026)):
            x=src['bucket_'+str(i)]
            info=meta['buckets'][str(i)]
            check(x.dtype==np.float64 and x.shape==(n,) and np.isfinite(x).all() and (x[1:]>=x[:-1]).all(),'invalid bucket')
            check(info['n_samples']==n and info['n_journeys']>=20 and not info['used_pooled_fallback'],'support')
            arrays.append(x)
        check(np.array_equal(np.sort(np.concatenate(arrays)),src['pooled']),'pool mismatch')
        data=b''.join(x.astype('<f8',copy=False).tobytes() for x in arrays)
    print(len(data),sha256(data).hexdigest())
    if dest.exists():
        check(dest.read_bytes()==data,'refusing to overwrite different file')
    else:
        with dest.open('xb') as f:
            f.write(data)
if __name__=='__main__':
    main(Path(sys.argv[1]),Path(sys.argv[2]))
