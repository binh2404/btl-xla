import traceback
try:
    import rembg
    from rembg import remove
    print('REMBG_OK', getattr(rembg, '__version__', 'unknown'))
except Exception:
    print('REMBG_ERROR')
    traceback.print_exc()
