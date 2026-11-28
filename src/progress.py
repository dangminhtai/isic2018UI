from tqdm.auto import tqdm as _tqdm


def progress(*args, **kwargs):
    return _tqdm(*args, **kwargs)


def set_progress_backend(backend):
    global _tqdm
    _tqdm = backend
