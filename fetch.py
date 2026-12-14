from pathlib import Path
import hashlib,json,urllib.request
for name,(path,expected) in json.load(open("sources.json")).items():
    dst=Path(name);dst.parent.mkdir(exist_ok=True,parents=True)
    if dst.exists() and hashlib.sha256(dst.read_bytes()).hexdigest()==expected:continue
    for host in ("https://hf-mirror.com/","https://huggingface.co/","https://www.modelscope.cn/"):
        try:
            url=host+path
            if "modelscope" in host:
                import re
                url=host+("" if path.startswith("datasets/") else "models/")+re.sub("/resolve/[^/]+/","/resolve/master/",path)
            with urllib.request.urlopen(url,timeout=200) as r:content=r.read()
            if hashlib.sha256(content).hexdigest()!=expected:raise ValueError("SHA256 mismatch")
            dst.write_bytes(content);print(name,"OK");break
        except Exception as e:print(e)
    else:raise RuntimeError(name)
