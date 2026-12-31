from design48 import *
@functools.lru_cache(None)
def prose_list():
    return json.loads(gzip.decompress(Path('inputs/prose.gz').read_bytes()))
