"""Diagnose a failed first launch against a disposable, freshly downloaded checkpoint."""
import os
from pathlib import Path
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
with tempfile.TemporaryDirectory() as home:
    os.environ['MANPROT_HARNESS_HOME'] = home
    import model_store
    from providers import LocalModel
    download = model_store.Download(model_store.DEFAULT).start()
    while download.thread.is_alive():
        download.thread.join(10)
        print(download.progress(), flush=True)
    assert download.state == 'done', download.error
    model = LocalModel(model_store.locate(model_store.DEFAULT), device='cpu', progress=print, tuned=True)
    print(model.model, model.device_label())
    del model
