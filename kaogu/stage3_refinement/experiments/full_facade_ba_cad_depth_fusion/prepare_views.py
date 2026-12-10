"""Replay V3 view selection and preserve its exact window/mask/Lineart split."""
import inspect
import json
from pathlib import Path
import pickle
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
import run_stage3_ba_full_facade as ba


def prepare(cache_output, lineart_cache):
    # Stop the existing entry point immediately after the bridge. The reference
    # alignment, JPEG windows, DTs and masks are computed by the original code.
    source = inspect.getsource(ba.main)
    boundary = '    # --- STEP 3: STAGE 3B'
    assert source.count(boundary) == 1
    context = dict(vars(ba))
    bridge = source.split(boundary, 1)[0]
    bridge += ('    return (col_items, dg_items, op_items, s3a, split_records, split_sha256, '
               'dg_elev_leaks, imgs_by_name, args, (total_tr, total_val))\n')
    exec(compile(bridge, inspect.getsourcefile(ba.main), 'exec'), context)
    sys.argv = [__file__, '--out-dir', str(HERE), '--use-lineart', '--use-context-dougong',
                '--fit-cylinder-surfaces', '--cylinder-surface-v3', '--crop-sz', '192',
                '--lineart-cache-dir', str(lineart_cache)]
    cols, dgs, ops, setup, split, digest, roof, cameras, args, counts = context['main']()
    expected = json.loads((HERE.parent/'full_facade_ba_cyl_surface_v3'/'stage3_ba_facade_report.json').read_text())
    assert digest == expected['bridge_view_stats']['split_sha256']
    assert counts == (1023, 416) and roof == 0
    for items in (cols, ops):
        for item in items.values():
            for view in item['tr_pk']:
                view['pyr'] = None
    with Path(cache_output).open('wb') as f:
        pickle.dump((cols, dgs, ops, setup['bear_to_col'], split, digest, roof, cameras), f, protocol=5)
    print(f'Cached {counts[0]} train and {counts[1]} holdout windows. SHA-256 {digest}', flush=True)


if __name__ == '__main__':
    prepare(*sys.argv[1:])
