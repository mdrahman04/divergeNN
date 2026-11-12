import hashlib, pathlib, random, shutil, sys

SEED = 1234
EXT = {'.jpg', '.jpeg', '.png'}

def list_images(folder):
    return sorted(p for p in pathlib.Path(folder).rglob('*') if p.suffix.lower() in EXT)

def pick(files, n, seed):
    return random.Random(seed).sample(files, n)

def copy_set(files, dst):
    dst.mkdir(parents=True, exist_ok=True)
    with open(dst / 'FILELIST.txt', 'w') as lst:
        for f in files:
            shutil.copy2(f, dst / f.name)
            lst.write(hashlib.sha256(f.read_bytes()).hexdigest() + ' ' + f.name + '\n')

coco, aerial, out = sys.argv[1], sys.argv[2], pathlib.Path(sys.argv[3])
coco_files = list_images(coco)
set_a = pick(coco_files, 200, SEED)
rest = [f for f in coco_files if f not in set(set_a)]
probe = pick(rest, 200, SEED + 1)
set_b = pick(list_images(aerial), 200, SEED + 2)
copy_set(set_a, out / 'calA')
copy_set(set_b, out / 'calB')
copy_set(probe, out / 'probe')
print('sets written:', len(set_a), len(set_b), len(probe))
