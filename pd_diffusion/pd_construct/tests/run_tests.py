"""Minimal runner for pd_construct/tests without pytest (for environments without it).

    cd code && python pd_construct/tests/run_tests.py            # every test_*.py
    cd code && python pd_construct/tests/run_tests.py test_losses
Runs the test_* functions, expands @pytest.mark.parametrize; exit code 1 on any failure."""
import pathlib
import sys, time, traceback, types, importlib, inspect
class Skip(Exception): pass
pt = types.ModuleType("pytest")
def parametrize(names, values):
    def deco(f):
        f._params = (names, values); return f
    return deco
pt.mark = types.SimpleNamespace(parametrize=parametrize)
def importorskip(name):
    try: return __import__(name)
    except ImportError: raise Skip(name)
pt.importorskip = importorskip
def skip(msg=""): raise Skip(msg)
pt.skip = skip
sys.modules["pytest"] = pt
sys.path.insert(0, "."); sys.path.insert(0, "pd_construct/tests")
names = sys.argv[1:] or sorted(p.stem for p in pathlib.Path("pd_construct/tests").glob("test_*.py"))
total_fail = 0
for modname in names:
  mod = importlib.import_module(modname)
  ok = fail = skipped = 0; t0 = time.time()
  for name, f in sorted(vars(mod).items()):
    if not (name.startswith("test_") and callable(f)): continue
    cases = [()] if not hasattr(f, "_params") else [(v,) for v in f._params[1]]
    for args in cases:
        try: f(*args); ok += 1
        except Skip as e: skipped += 1; print(f"SKIP {name}: {e}")
        except Exception: fail += 1; print(f"FAIL {name}"); traceback.print_exc(limit=3)
  print(f"{modname}: passed {ok}, failed {fail}, skipped {skipped}, {time.time()-t0:.1f}s", flush=True)
  total_fail += fail
sys.exit(1 if total_fail else 0)
