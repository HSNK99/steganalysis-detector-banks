#!/usr/bin/env python3
"""Read-only test of recorded input-inventory equality across three frozen banks.

This compares the archived manifest digests; it does not rehash image bytes.
"""
import argparse
import hashlib
import io
import json
from pathlib import Path
import zipfile

BANKS=('reference','w4','enhanced')
PHASES={'validation':9000,'test':9000,'bows2':60000}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--step02-zip',required=True,type=Path)
    a=p.parse_args()
    with zipfile.ZipFile(a.step02_zip) as z:
        all_names=z.namelist()
        result=[]
        for phase,expected in PHASES.items():
            group=[]
            for bank in BANKS:
                prefix=f'source/06_response_matrices/{bank}_bank/p04/'
                files=[n for n in all_names if n.startswith(prefix) and n.endswith(f'{phase}_response_manifest.json')]
                if len(files)!=1:raise RuntimeError(f'Expected exactly one {bank}/{phase} manifest, got {len(files)}')
                data=z.read(files[0]); v=json.loads(data)
                if v.get('rows')!=expected or v.get('bank')!=bank or v.get('payload')!='0.4bpp':
                    raise RuntimeError(f'Invalid bank/payload/count in {bank}/{phase} manifest')
                group.append(v)
                result.append({'phase':phase,'bank':bank,'rows':v['rows'],
                        'manifest_sha256':hashlib.sha256(data).hexdigest(),
                        'input_inventory_sha256':v['input_inventory_sha256'],
                        'row_metadata_sha256':v['row_metadata_sha256']})
            for key in ('input_inventory_sha256','row_metadata_sha256'):
                if len({v[key] for v in group})!=1:raise RuntimeError(f'MISMATCH: {phase}/{key}')
        print('STATUS: RECORDED_MANIFEST_INPUT_SHA_ALIGNMENT_PASS_NOT_IMAGE_BYTE_REHASH')
        print('PHASES:',len(PHASES),'BANK-PHASE MANIFESTS:',len(result))
        print('TRAINING: FALSE; FITTING: FALSE; INFERENCE: FALSE')
if __name__=='__main__':main()
