import collections, hashlib, json, pathlib, re, sys
import numpy as np
from tensorflow.lite.python import schema_py_generated as fb
from tensorflow.lite.tools import flatbuffer_utils

BUILTIN = {v: k for k, v in vars(fb.BuiltinOperator).items() if not k.startswith('_')}
TTYPE = {v: k for k, v in vars(fb.TensorType).items() if not k.startswith('_')}
NPT = {
    'FLOAT32': np.float32, 'FLOAT16': np.float16, 'INT8': np.int8,
    'UINT8': np.uint8, 'INT16': np.int16, 'INT32': np.int32, 'INT64': np.int64
}
WEIGHTED = {'CONV_2D', 'DEPTHWISE_CONV_2D', 'FULLY_CONNECTED', 'TRANSPOSE_CONV'}
KEYWORDS = [
    'tensorflow', 'tflite', 'mlir', 'keras', 'edgetpu', 'converter',
    'serving_default', 'StatefulPartitionedCall'
]


def s(x):
    if x is None:
        return ''
    return x.decode('utf-8', 'replace') if isinstance(x, bytes) else str(x)


def ints(x):
    return [] if x is None else [int(v) for v in x]


def entropy(b):
    if len(b) == 0:
        return 0.0
    c = np.bincount(np.frombuffer(b, dtype=np.uint8), minlength=256).astype(float)
    p = c[c > 0] / c.sum()
    return float(-(p * np.log2(p)).sum())


def main(path, out_dir):
    path, out_dir = pathlib.Path(path), pathlib.Path(out_dir)

    for d in ('json', 'qparams', 'weights', 'strings', 'custom'):
        (out_dir / d).mkdir(parents=True, exist_ok=True)

    stem = path.stem
    raw = path.read_bytes()
    model = flatbuffer_utils.read_model(str(path))
    sg = model.subgraphs[0]
    cache = {}

    def opname(op):
        oc = model.operatorCodes[op.opcodeIndex]
        code = max(int(oc.builtinCode), int(oc.deprecatedBuiltinCode))
        if code == fb.BuiltinOperator.CUSTOM:
            return 'CUSTOM:' + s(oc.customCode)
        return BUILTIN.get(code, 'UNKNOWN_%d' % code)

    def const(idx):
        if idx in cache:
            return cache[idx]
        t = sg.tensors[idx]
        buf = model.buffers[t.buffer]
        dt = NPT.get(TTYPE.get(int(t.type), ''))
        arr = None
        if buf.data is not None and len(buf.data) > 0 and dt is not None:
            arr = np.frombuffer(
                np.asarray(buf.data, dtype=np.uint8).tobytes(), dtype=dt
            )
            shape = [int(v) for v in t.shape] if t.shape is not None else []
            if shape and arr.size == int(np.prod(shape)):
                arr = arr.reshape(shape)
        cache[idx] = arr
        return arr

    ops, produced_by = [], {}
    for i, op in enumerate(sg.operators):
        ops.append({
            'i': i, 'op': opname(op),
            'in': ints(op.inputs), 'out': ints(op.outputs)
        })
        for o in ints(op.outputs):
            produced_by[o] = i

    def resolve(idx, depth=0):
        if idx < 0:
            return None
        if const(idx) is not None:
            return idx
        p = produced_by.get(idx)
        if p is not None and ops[p]['op'] == 'DEQUANTIZE' and depth < 3:
            return resolve(ops[p]['in'][0], depth + 1)
        return None

    def dequant(idx):
        arr = const(idx)
        if arr is None:
            return None
        if arr.dtype in (np.float32, np.float16):
            return arr.astype(np.float32)
        q = sg.tensors[idx].quantization
        if q is None or q.scale is None or len(q.scale) == 0:
            return None
        scale = np.asarray(q.scale, dtype=np.float32)
        zp = (
            np.asarray(q.zeroPoint, dtype=np.float32)
            if q.zeroPoint is not None and len(q.zeroPoint)
            else np.zeros_like(scale)
        )
        if zp.size != scale.size:
            zp = np.full_like(scale, zp[0])
        x = arr.astype(np.float32)
        if scale.size == 1:
            return (x - zp[0]) * scale[0]
        shp = [1] * x.ndim
        shp[int(q.quantizedDimension)] = -1
        return (x - zp.reshape(shp)) * scale.reshape(shp)

    weighted, arrays = [], {}
    for o in ops:
        if o['op'] not in WEIGHTED:
            continue
        k = len(weighted)
        ins = o['in']
        wi = ins[1] if len(ins) > 1 else -1
        bpos = 3 if o['op'] == 'TRANSPOSE_CONV' else 2
        bi = ins[bpos] if len(ins) > bpos else -1
        wr, br = resolve(wi), resolve(bi)
        rec = {
            'k': k, 'op_index': o['i'], 'op': o['op'],
            'w_tensor': wr, 'b_tensor': br
        }
        if wr is not None:
            w = dequant(wr)
            if w is not None:
                arrays['%03d_w' % k] = w
                rec['shape'] = list(w.shape)
            rec['dtype'] = TTYPE.get(int(sg.tensors[wr].type), '?')
            rawq = const(wr)
            if rawq.dtype in (np.int8, np.uint8):
                arrays['%03d_wq' % k] = rawq
        if br is not None:
            b = dequant(br)
            if b is not None:
                arrays['%03d_b' % k] = b
        weighted.append(rec)

    tensors, qp_out, n_const = [], {}, 0
    for i, t in enumerate(sg.tensors):
        arr = const(i)
        row = {
            'i': i, 'name': s(t.name),
            'dtype': TTYPE.get(int(t.type), '?'),
            'shape': ints(t.shape), 'const': arr is not None
        }
        q = t.quantization
        if q is not None and q.scale is not None and len(q.scale) > 0:
            sc = [float(v) for v in q.scale]
            zp = [int(v) for v in q.zeroPoint] if q.zeroPoint is not None else []
            row['q'] = {
                'n': len(sc), 'min': min(sc), 'max': max(sc),
                'axis': int(q.quantizedDimension), 'zp_head': zp[:3]
            }
            qp_out[row['name'] or 't%d' % i] = {
                'scale': sc, 'zp': zp, 'const': arr is not None,
                'axis': int(q.quantizedDimension)
            }
        if arr is not None:
            n_const += int(arr.size)
            row['elements'] = int(arr.size)
            if arr.dtype != np.int64:
                row['zero_frac'] = float((arr == 0).mean())
                row['unique'] = int(np.unique(arr).size)
        tensors.append(row)

    customs = []
    for o, op in zip(ops, sg.operators):
        if o['op'].startswith('CUSTOM'):
            co = op.customOptions
            blob = np.asarray(co, dtype=np.uint8).tobytes() if co is not None else b''
            fn = out_dir / 'custom' / ('%s_op%d.bin' % (stem, o['i']))
            fn.write_bytes(blob)
            customs.append({
                'op_index': o['i'], 'code': o['op'], 'bytes': len(blob),
                'entropy': entropy(blob), 'head_hex': blob[:16].hex(),
                'bytes4to8': blob[4:8].decode('latin-1') if len(blob) >= 8 else '',
                'file': fn.name
            })

    strs = sorted(set(
        m.decode('ascii') for m in re.findall(rb'[\x20-\x7e]{6,}', raw)
    ))
    (out_dir / 'strings' / (stem + '.txt')).write_text('\n'.join(strs))
    low = '\n'.join(strs).lower()
    kw = {k: (k.lower() in low) for k in KEYWORDS}

    meta = {}
    for m in (model.metadata or []):
        d = model.buffers[m.buffer].data
        meta[s(m.name)] = (
            np.asarray(d, dtype=np.uint8).tobytes()[:64].decode('latin-1')
            if d is not None else ''
        )

    sig_count = len(model.signatureDefs) if model.signatureDefs else 0
    names = [r['name'] for r in tensors if r['name']]
    orig = sum(1 for n in names if '/' in n or ':' in n)
    checklist = {
        'description_present': bool(s(model.description).strip()),
        'metadata_present': len(meta) > 0,
        'original_names_kept': bool(names) and orig / len(names) >= 0.5,
        'signatures_named': sig_count > 0,
        'activation_quant_params': any(
            ('q' in r) and not r['const'] for r in tensors
        ),
        'framework_or_toolchain_strings': any(kw.values())
    }

    rec = {
        'file': path.name, 'stem': stem, 'bytes': len(raw),
        'sha256': hashlib.sha256(raw).hexdigest(),
        'entropy_bits_per_byte': entropy(raw),
        'identifier_bytes4to8': raw[4:8].decode('latin-1'),
        'schema_version': int(model.version),
        'description': s(model.description), 'metadata': meta,
        'signature_defs': sig_count, 'n_ops': len(ops),
        'op_hist': dict(collections.Counter(o['op'] for o in ops)),
        'tensor_type_counts': dict(
            collections.Counter(r['dtype'] for r in tensors)
        ),
        'const_elements': n_const, 'n_strings': len(strs),
        'keywords': kw, 'me_checklist': checklist,
        'weighted': weighted, 'customs': customs,
        'ops': ops, 'tensors': tensors
    }

    fix = lambda o: o.item() if hasattr(o, 'item') else str(o)
    (out_dir / 'json' / (stem + '.json')).write_text(
        json.dumps(rec, default=fix)
    )
    (out_dir / 'qparams' / (stem + '.json')).write_text(
        json.dumps(qp_out, default=fix)
    )
    np.savez_compressed(out_dir / 'weights' / (stem + '.npz'), **arrays)
    print(
        stem, 'ops:', len(ops),
        'weighted:', len(weighted), 'custom:', len(customs)
    )


if __name__ == '__main__':
    if len(sys.argv) != 3:
        raise SystemExit(
            'Usage: python analyse_artefact.py MODEL.tflite OUTPUT_DIRECTORY'
        )
    main(sys.argv[1], sys.argv[2])
