import sys

# Windows konsolu varsayılan olarak cp1254 kullanıyor; Türkçe karakter ve ✓/✗ basabilmek için UTF-8'e çevir.
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8")
