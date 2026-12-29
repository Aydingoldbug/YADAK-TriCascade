"""Measure unchanged fold processing and candidate OCR thread settings."""
import argparse
import hashlib
import json
import time
from pathlib import Path

import fold_mesh_case as fold


def measure(source, output, threads, mkldnn=False, batch=None):
    timings = {}
    ocr_errors = []
    start = time.perf_counter()

    def wrap(name, function):
        def timed(*args, **kwargs):
            start = time.perf_counter()
            try:
                return function(*args, **kwargs)
            finally:
                elapsed = time.perf_counter() - start
                timings.setdefault(name, []).append(round(elapsed, 4))
                if name == 'ocr' and args[0].error:
                    ocr_errors.append(args[0].error)
                print(f'{name}: {elapsed:.2f}s', flush=True)
        return timed

    if threads is not None or mkldnn or batch is not None:
        import os
        os.environ['PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK'] = 'True'
        from paddleocr import PaddleOCR
        import paddleocr

        def configured(*args, **kwargs):
            options = {**kwargs, 'cpu_threads': threads or 4, 'enable_mkldnn': mkldnn}
            if batch is not None:
                options['text_recognition_batch_size'] = batch
            return PaddleOCR(*args, **options)

        paddleocr.PaddleOCR = configured
    for name in ('paper_mask', 'mesh_points', 'build_maps', 'internal_crease_candidates', 'ink_text_rows', 'local_polynomial', 'compensate_resampling', 'crop_audit'):
        setattr(fold, name, wrap(name, getattr(fold, name)))
    fold.LocalOCR.__call__ = wrap('ocr', fold.LocalOCR.__call__)
    report = fold.execute(source, output)
    result = dict(cpu_threads=threads, mkldnn=mkldnn, recognition_batch=batch, ocr_errors=ocr_errors, elapsed_seconds=time.perf_counter()-start, stages=timings,
                  status=report['status'], png_sha256={path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in sorted(output.glob('*.png'))})
    (output/'timings.json').write_text(json.dumps(result, indent=2), encoding='utf8')
    print(json.dumps(result, indent=2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('source', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--threads', type=int)
    parser.add_argument('--mkldnn', action='store_true')
    parser.add_argument('--batch', type=int)
    args = parser.parse_args()
    measure(args.source, args.output, args.threads, args.mkldnn, args.batch)
