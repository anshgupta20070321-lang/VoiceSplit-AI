import urllib.request
import zipfile
import os
import subprocess
import tempfile

url = 'https://github.com/modelscope/ClearerVoice-Studio/archive/refs/heads/main.zip'
zip_path = os.path.join(tempfile.gettempdir(), 'clearvoice2.zip')
extract_path = os.path.join(tempfile.gettempdir(), 'clearvoice_src2')

print('Downloading...')
urllib.request.urlretrieve(url, zip_path)
print('Extracting...')
with zipfile.ZipFile(zip_path, 'r') as z:
    z.extractall(extract_path)
print('Installing...')
subprocess.run([r'.venv\Scripts\pip.exe', 'install', os.path.join(extract_path, 'ClearerVoice-Studio-main', 'clearvoice')], check=True)
print('Done!')
