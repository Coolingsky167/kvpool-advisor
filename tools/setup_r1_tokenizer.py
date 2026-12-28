"""Install only the optional tokenizer and pinned R1 vocabulary for question imports."""
from hashlib import sha256
from pathlib import Path
import subprocess
import sys
from urllib.request import urlopen

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from kvpool_advisor.dataset_import import TOKENIZER_SHA, _r1_tokenizer
from kvpool_advisor.dataset_trace import local_base

REVISION = "56d4cbbb4d29f4355bab4b9a39ccb717a14ad5ad"
URL = f"https://huggingface.co/deepseek-ai/DeepSeek-R1/resolve/{REVISION}/tokenizer.json"


def main():
    base = local_base() / "r1"
    base.mkdir(parents=True, exist_ok=True)
    dest = base / "tokenizer.json"
    if not dest.is_file() or sha256(dest.read_bytes()).hexdigest() != TOKENIZER_SHA:
        with urlopen(URL, timeout=90) as source:
            data = source.read(10_000_000)
        if sha256(data).hexdigest() != TOKENIZER_SHA:
            raise ValueError("下载的分词器与指定的 DeepSeek-R1 版本不一致，未写入文件。")
        dest.write_bytes(data)
    lib = base / "lib"
    if not (lib / "tokenizers" / "__init__.py").is_file():
        subprocess.run([sys.executable, "-m", "pip", "install", "--target", str(lib),
                        "--no-deps", "--only-binary=:all:", "tokenizers==0.22.2"], check=True)
    print(f"DeepSeek-R1 tokenizer · {_r1_tokenizer().get_vocab_size():,} · {base}")


if __name__ == "__main__":
    main()
